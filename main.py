import contextlib
import math
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import CONFIG

# ---------- конфиг ----------
MODEL_NAME = CONFIG["MODEL_NAME"]
BLOCK_SIZE = CONFIG["BLOCK_SIZE"]
GRAD_CHECKPOINT = CONFIG.get("GRAD_CHECKPOINT", False)

BATCH_SIZE = CONFIG["BATCH_SIZE"]
GRAD_ACCUM = CONFIG["GRAD_ACCUM"]
MAX_STEPS = CONFIG["MAX_STEPS"]
WARMUP_STEPS = CONFIG["WARMUP_STEPS"]
LEARNING_RATE = CONFIG["LEARNING_RATE"]
MIN_LR_RATIO = CONFIG["MIN_LR_RATIO"]
WEIGHT_DECAY = CONFIG["WEIGHT_DECAY"]
EVAL_INTERVAL = CONFIG["EVAL_INTERVAL"]
EVAL_ITERS = CONFIG["EVAL_ITERS"]
LOG_INTERVAL = CONFIG["LOG_INTERVAL"]
COMPILE = CONFIG.get("COMPILE", False)

# Оптимизации памяти и лимит времени одной сессии (0 = без лимита)
USE_8BIT_ADAM = CONFIG.get("USE_8BIT_ADAM", True)
USE_CHUNKED_LOSS = CONFIG.get("USE_CHUNKED_LOSS", True)
LOSS_CHUNK_TOKENS = CONFIG.get("LOSS_CHUNK_TOKENS", 1024)
MAX_HOURS = CONFIG.get("MAX_HOURS", 0)

TRAIN_BIN = Path("data/cpt/train.bin")
VAL_BIN = Path("data/cpt/val.bin")
CKPT_DIR = Path(CONFIG["CKPT_DIR"])
LAST_CKPT = CKPT_DIR / "ckpt_last.pt"   # веса + оптимизатор + шаг (для продолжения)
BEST_DIR = CKPT_DIR / "best"            # лучшая модель по val loss в формате Hugging Face

# Наборы для оценки: train и val всегда, остальные только если файл непустой и > BLOCK_SIZE
SPLITS = {"train": TRAIN_BIN, "val": VAL_BIN}
_EXTRA_VAL_WARNINGS = []
for _name, _path in CONFIG.get("EXTRA_VAL", {}).items():
    _p = Path(_path)
    if _p.exists():
        _n_tokens = _p.stat().st_size // 4
        if _n_tokens > BLOCK_SIZE:
            SPLITS[f"val_{_name}"] = _p
        else:
            _EXTRA_VAL_WARNINGS.append(
                f"Пропущен набор val_{_name} ({_p}): {_n_tokens} токенов <= BLOCK_SIZE={BLOCK_SIZE}."
            )

# ---------- несколько GPU (запуск через torchrun) ----------
DDP_ON = "RANK" in os.environ
RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
IS_MAIN = RANK == 0

if torch.cuda.is_available():
    DEVICE = torch.device(f"cuda:{LOCAL_RANK}")
    torch.cuda.set_device(DEVICE)
else:
    DEVICE = torch.device("cpu")
USE_AMP = DEVICE.type == "cuda"
# bf16 (Ampere и новее) не требует GradScaler; на T4 и старых картах остаётся fp16
AMP_DTYPE = torch.bfloat16 if USE_AMP and torch.cuda.get_device_capability(DEVICE)[0] >= 8 else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16
if USE_AMP:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ---------- данные ----------
_data_cache = {}


def get_batch(path):
    """Случайные окна по BLOCK_SIZE токенов из бинарника (uint32)."""
    if path not in _data_cache:
        assert path.exists() and path.stat().st_size > 0, f"Файл данных не найден или пуст: {path}"
        _data_cache[path] = np.memmap(path, dtype=np.uint32, mode="r")
    data = _data_cache[path]
    assert len(data) > BLOCK_SIZE, f"В {path} слишком мало токенов ({len(data)} <= BLOCK_SIZE={BLOCK_SIZE})"

    ix = np.random.randint(0, len(data) - BLOCK_SIZE + 1, (BATCH_SIZE,))
    idx = ix[:, None] + np.arange(BLOCK_SIZE)[None, :]
    x = torch.from_numpy(data[idx].astype(np.int64))
    return x.to(DEVICE)


# ---------- модель и экономичный loss ----------
_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer


def load_model(path, dtype):
    # Веса для обучения держим в fp32 (мастер-копия), а считаем в bf16/fp16 через autocast:
    # при чистом bf16/fp16 мелкие обновления (LR ~3e-5) теряются из-за округления.
    model = AutoModelForCausalLM.from_pretrained(path)
    return model.to(dtype)


class ChunkedLossWrapper(torch.nn.Module):
    """
    Считает lm_head и cross_entropy кусками по LOSS_CHUNK_TOKENS токенов.
    Убирает пиковое выделение памяти под все логиты [B, S, 152k] в fp32 (~2-4.5 ГБ).
    """

    def __init__(self, lm, chunk_tokens=1024):
        super().__init__()
        self.lm = lm
        self.chunk_tokens = chunk_tokens

    def forward(self, input_ids, labels=None):
        base = getattr(self.lm, "base_model", None) or getattr(self.lm, "model", None)
        head = self.lm.get_output_embeddings() if hasattr(self.lm, "get_output_embeddings") else None
        if base is None or head is None:
            return self.lm(input_ids=input_ids, labels=labels if labels is not None else input_ids)

        hidden = base(input_ids=input_ids, use_cache=False).last_hidden_state
        shift_hidden = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
        shift_targets = input_ids[:, 1:].reshape(-1)
        total_tokens = shift_targets.numel()

        if total_tokens <= self.chunk_tokens:
            return F.cross_entropy(head(shift_hidden).float(), shift_targets)

        def chunk_loss(h_chunk, t_chunk):
            return F.cross_entropy(head(h_chunk).float(), t_chunk, reduction="sum")

        total_loss = shift_hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, total_tokens, self.chunk_tokens):
            end = min(start + self.chunk_tokens, total_tokens)
            h_chunk = shift_hidden[start:end]
            t_chunk = shift_targets[start:end]
            if torch.is_grad_enabled() and h_chunk.requires_grad:
                total_loss = total_loss + checkpoint(chunk_loss, h_chunk, t_chunk, use_reentrant=False)
            else:
                total_loss = total_loss + chunk_loss(h_chunk, t_chunk)

        return total_loss / total_tokens


def forward_loss(model, x):
    with torch.autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        out = model(input_ids=x, labels=x)
        return out.loss if hasattr(out, "loss") else out


@torch.no_grad()
def generate_text(model, prompt, max_new_tokens=200, temperature=0.8, top_k=40, top_p=0.95,
                  repetition_penalty=1.1):
    tok = get_tokenizer()
    was_training = model.training
    model.eval()
    ids = tok(prompt, return_tensors="pt").input_ids.to(DEVICE)
    with torch.autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        out = model.generate(
            ids, attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens, do_sample=True,
            temperature=temperature, top_k=top_k, top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            use_cache=True,
        )
    if was_training:
        model.train()
    return tok.decode(out[0], skip_special_tokens=True)


# ---------- обучение ----------
def build_optimizer(model):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and "embed" not in name:
            decay.append(p)
        else:
            no_decay.append(p)

    param_groups = [
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]

    if USE_8BIT_ADAM and DEVICE.type == "cuda":
        try:
            import bitsandbytes as bnb
            return (
                bnb.optim.AdamW8bit(
                    param_groups,
                    lr=LEARNING_RATE,
                    betas=(0.9, 0.95),
                ),
                "AdamW8bit",
            )
        except ImportError:
            if IS_MAIN:
                print("ВНИМАНИЕ: bitsandbytes не установлен, использую обычный torch.optim.AdamW.")

    return (
        torch.optim.AdamW(
            param_groups,
            lr=LEARNING_RATE,
            betas=(0.9, 0.95),
            fused=DEVICE.type == "cuda",
        ),
        "AdamW",
    )


def get_lr(step):
    if WARMUP_STEPS > 0 and step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return LEARNING_RATE * (MIN_LR_RATIO + (1 - MIN_LR_RATIO) * cosine)


@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split, path in SPLITS.items():
        total = 0.0
        for _ in range(EVAL_ITERS):
            total += forward_loss(model, get_batch(path)).item()
        out[split] = total / EVAL_ITERS
    model.train()
    return out


def format_losses(losses):
    return " | ".join(f"{k} {v:.4f}" for k, v in losses.items()) + f" | ppl(val) {math.exp(losses['val']):.1f}"


def save_checkpoints(model, optimizer, scaler, step, best_val, is_best, opt_name):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = LAST_CKPT.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "best_val": best_val,
        "optimizer_type": opt_name,
    }, tmp)
    tmp.replace(LAST_CKPT)
    if is_best:
        tmp_dir = CKPT_DIR / "best.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        model.save_pretrained(tmp_dir)
        get_tokenizer().save_pretrained(tmp_dir)
        if BEST_DIR.exists():
            shutil.rmtree(BEST_DIR)
        tmp_dir.rename(BEST_DIR)


def load_checkpoint_safe(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if "weights_only" not in str(exc) and "Unsupported global" not in str(exc):
            raise
        if IS_MAIN:
            print("Повторная загрузка чекпоинта с weights_only=False...")
        return torch.load(path, map_location="cpu", weights_only=False)


def reduce_mean(value):
    """Среднее значение по всем GPU."""
    if not DDP_ON:
        return value
    t = torch.tensor(value, device=DEVICE)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return (t / WORLD_SIZE).item()


def evaluate_all(eval_model):
    return {k: reduce_mean(v) for k, v in estimate_loss(eval_model).items()}


def validate_data_files():
    for path in (TRAIN_BIN, VAL_BIN):
        if not path.exists():
            raise FileNotFoundError(
                f"Не найден {path}. Сначала скачайте и подготовьте данные: "
                "python download_dataset.py && python prepare_data.py"
            )
        n_tokens = path.stat().st_size // 4
        if n_tokens <= BLOCK_SIZE:
            raise ValueError(
                f"В {path} слишком мало токенов ({n_tokens} <= BLOCK_SIZE={BLOCK_SIZE}). "
                "Увеличьте --tokens в prepare_data.py."
            )


def train():
    if DDP_ON:
        dist.init_process_group(backend="nccl" if USE_AMP else "gloo")
    torch.manual_seed(1337)
    np.random.seed(1337 + RANK)

    assert GRAD_ACCUM % WORLD_SIZE == 0, "GRAD_ACCUM должен делиться на число GPU"
    validate_data_files()

    raw_model = load_model(MODEL_NAME, torch.float32).to(DEVICE)
    raw_model.config.use_cache = False
    if GRAD_CHECKPOINT:
        raw_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    loss_module = ChunkedLossWrapper(raw_model, chunk_tokens=LOSS_CHUNK_TOKENS) if USE_CHUNKED_LOSS else raw_model
    optimizer, opt_name = build_optimizer(raw_model)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)

    accum = GRAD_ACCUM // WORLD_SIZE
    tokens_per_step = BATCH_SIZE * BLOCK_SIZE * GRAD_ACCUM

    if IS_MAIN:
        for warn in _EXTRA_VAL_WARNINGS:
            print("ВНИМАНИЕ:", warn)
        n_params = sum(p.numel() for p in raw_model.parameters())
        total_tokens = tokens_per_step * MAX_STEPS
        n_train = len(np.memmap(TRAIN_BIN, dtype=np.uint32, mode="r"))
        epochs = total_tokens / n_train
        dtype_str = str(AMP_DTYPE).split(".")[-1] if USE_AMP else "fp32"
        print(
            f"Модель: {MODEL_NAME} | параметров: {n_params / 1e6:.1f}M | GPU: {WORLD_SIZE} "
            f"| устройство: {DEVICE} | {dtype_str} | оптимизатор: {opt_name} "
            f"| chunked_loss: {USE_CHUNKED_LOSS} | grad_ckpt: {GRAD_CHECKPOINT}"
        )
        print(
            f"Токенов за шаг: {tokens_per_step:,} (batch={BATCH_SIZE}, block={BLOCK_SIZE}, accum={GRAD_ACCUM}) "
            f"| всего: {total_tokens / 1e6:.1f}M | train.bin: {n_train / 1e6:.1f}M ({epochs:.2f} эпох)"
        )
        print("Наборы для оценки:", ", ".join(SPLITS))
        if MAX_HOURS and MAX_HOURS > 0:
            print(f"Лимит времени сессии: {MAX_HOURS} ч (с автосохранением перед выходом)")
        if epochs > 4.0:
            rec_1 = max(1, round(n_train / tokens_per_step))
            rec_3 = max(1, round(3 * n_train / tokens_per_step))
            print(
                f"ВНИМАНИЕ: MAX_STEPS={MAX_STEPS} даст {epochs:.1f} эпох (риск заучивания!). "
                f"Для 1–3 эпох: MAX_STEPS = {rec_1}..{rec_3}."
            )

    step, best_val = 0, float("inf")
    if LAST_CKPT.exists():
        ckpt = load_checkpoint_safe(LAST_CKPT)
        saved_opt = ckpt.get("optimizer_type")
        if saved_opt and saved_opt != opt_name:
            raise RuntimeError(
                f"Чекпоинт {LAST_CKPT} создан с оптимизатором {saved_opt}, "
                f"а сейчас выбран {opt_name}. Удалите {LAST_CKPT} или переключите USE_8BIT_ADAM."
            )
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        del ckpt
        # Сдвигаем сиды по шагу, чтобы при продолжении не повторять батчи из прошлой сессии
        torch.manual_seed(1337 + step * 10_007)
        np.random.seed(1337 + RANK + step * 10_007)
        if IS_MAIN:
            print(f"Продолжаем с шага {step}, лучший val loss: {best_val:.4f}")
    else:
        baseline = evaluate_all(loss_module)
        if IS_MAIN:
            print(f"\n=== до обучения | {format_losses(baseline)} ===\n")

    model = (
        DDP(
            loss_module,
            device_ids=[LOCAL_RANK] if USE_AMP else None,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        if DDP_ON else loss_module
    )
    if COMPILE:
        model = torch.compile(model)

    model.train()
    run_start = time.time()
    t0 = time.time()
    tokens_since = 0
    steps_since_log = 0
    running_loss = torch.zeros((), device=DEVICE)

    while step < MAX_STEPS:
        lr = get_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        for micro in range(accum):
            x = get_batch(TRAIN_BIN)
            skip_sync = DDP_ON and micro < accum - 1
            with (model.no_sync() if skip_sync else contextlib.nullcontext()):
                loss = forward_loss(model, x)
                scaler.scale(loss / accum).backward()
            running_loss += loss.detach() / accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        step += 1
        tokens_since += tokens_per_step
        steps_since_log += 1

        if step % LOG_INTERVAL == 0:
            dt = max(time.time() - t0, 1e-6)
            speed = tokens_since / dt
            eta_min = (MAX_STEPS - step) * tokens_per_step / speed / 60
            if IS_MAIN:
                print(
                    f"шаг {step}/{MAX_STEPS} | loss {running_loss.item() / steps_since_log:.4f} "
                    f"| lr {lr:.2e} | {speed:,.0f} ток/с | осталось ~{eta_min:.1f} мин"
                )
            running_loss.zero_()
            tokens_since, steps_since_log, t0 = 0, 0, time.time()

        time_limit_hit = False
        if MAX_HOURS and MAX_HOURS > 0:
            if IS_MAIN and (time.time() - run_start) / 3600.0 >= MAX_HOURS:
                time_limit_hit = True
            if DDP_ON:
                flag = torch.tensor(int(time_limit_hit), device=DEVICE)
                dist.broadcast(flag, src=0)
                time_limit_hit = bool(flag.item())

        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS or time_limit_hit:
            losses = evaluate_all(loss_module)
            is_best = losses["val"] < best_val
            best_val = min(best_val, losses["val"])

            if IS_MAIN:
                print(f"\n=== шаг {step} | {format_losses(losses)}{' | новый лучший' if is_best else ''} ===")
                save_checkpoints(raw_model, optimizer, scaler, step, best_val, is_best, opt_name)

                for prompt in ("Москва — это", "Привет! Как", "В 1990 году"):
                    sample = generate_text(raw_model, prompt, max_new_tokens=60)
                    print("Пример:", sample.replace("\n", " "))
                print()

            if DDP_ON:
                dist.barrier()

            if time_limit_hit:
                if IS_MAIN:
                    print(f"Остановка по MAX_HOURS={MAX_HOURS} ч. Чекпоинт сохранён на шаге {step}.")
                break

            model.train()
            t0 = time.time()
            tokens_since = 0

    if IS_MAIN:
        print("Обучение завершено. Лучшая модель:", BEST_DIR)
    if DDP_ON:
        dist.destroy_process_group()


# ---------- генерация ----------
def run_generate(prompt):
    path = BEST_DIR if BEST_DIR.exists() else MODEL_NAME
    print(f"[модель: {path}]")
    model = load_model(path, AMP_DTYPE if USE_AMP else torch.float32).to(DEVICE)
    print(generate_text(model, prompt, max_new_tokens=150, temperature=0.6, top_k=10, top_p=0.99))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "generate"
    if mode == "train":
        train()
    elif mode == "generate":
        run_generate(sys.argv[2] if len(sys.argv) > 2 else "Москва — это")
    else:
        print("Использование: python main.py train | python main.py generate \"текст\"")