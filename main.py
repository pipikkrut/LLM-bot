import contextlib
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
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

TRAIN_BIN = Path("data/train.bin")
VAL_BIN = Path("data/val.bin")
CKPT_DIR = Path(CONFIG["CKPT_DIR"])
LAST_CKPT = CKPT_DIR / "ckpt_last.pt"   # веса + оптимизатор + шаг (для продолжения)
BEST_DIR = CKPT_DIR / "best"            # лучшая модель по val loss в формате Hugging Face

# Наборы для оценки: train и val всегда, остальные (например, английский) только если файл непустой и > BLOCK_SIZE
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
# bf16 (карты Ampere и новее) не требует GradScaler и устойчивее fp16; на старых картах остаётся fp16
AMP_DTYPE = torch.bfloat16 if USE_AMP and torch.cuda.get_device_capability(DEVICE)[0] >= 8 else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16
if USE_AMP:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ---------- данные ----------
_data_cache = {}


def get_batch(path):
    """Случайные окна по BLOCK_SIZE токенов из бинарника (uint32: у Qwen словарь ~152k, в uint16 он не влезает)."""
    if path not in _data_cache:
        assert path.exists() and path.stat().st_size > 0, f"Файл данных не найден или пуст: {path}"
        _data_cache[path] = np.memmap(path, dtype=np.uint32, mode="r")
    data = _data_cache[path]
    assert len(data) > BLOCK_SIZE, f"В {path} слишком мало токенов ({len(data)} <= BLOCK_SIZE={BLOCK_SIZE})"

    ix = np.random.randint(0, len(data) - BLOCK_SIZE + 1, (BATCH_SIZE,))
    idx = ix[:, None] + np.arange(BLOCK_SIZE)[None, :]   # все окна за одну операцию
    x = torch.from_numpy(data[idx].astype(np.int64))
    return x.to(DEVICE)


# ---------- модель ----------
_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer


def load_model(path, dtype):
    # Веса для обучения держим в fp32 (мастер-копия), а считаем в bf16/fp16 через autocast:
    # при чистом bf16 мелкие обновления (LR ~3e-5) просто теряются из-за округления.
    model = AutoModelForCausalLM.from_pretrained(path)
    model.config.use_cache = False
    return model.to(dtype)


def forward_loss(model, x):
    # HF сам сдвигает labels на один токен, поэтому метки равны входу
    with torch.autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        return model(input_ids=x, labels=x).loss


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
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LEARNING_RATE, betas=(0.9, 0.95),
        fused=DEVICE.type == "cuda",  # быстрая версия AdamW для GPU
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


def save_checkpoints(model, optimizer, scaler, step, best_val, is_best):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = LAST_CKPT.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "best_val": best_val,
    }, tmp)
    tmp.replace(LAST_CKPT)  # атомарная замена, чтобы файл не побился при обрыве
    if is_best:
        # лучшая модель сохраняется как обычная HF-папка: её можно загрузить через from_pretrained,
        # конвертировать в GGUF или подключить к vLLM
        tmp_dir = CKPT_DIR / "best.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        model.save_pretrained(tmp_dir)
        get_tokenizer().save_pretrained(tmp_dir)
        if BEST_DIR.exists():
            shutil.rmtree(BEST_DIR)
        tmp_dir.rename(BEST_DIR)


def reduce_mean(value):
    """Среднее значение по всем GPU (чтобы val loss был одинаковым на всех процессах)."""
    if not DDP_ON:
        return value
    t = torch.tensor(value, device=DEVICE)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return (t / WORLD_SIZE).item()


def evaluate_all(raw_model):
    return {k: reduce_mean(v) for k, v in estimate_loss(raw_model).items()}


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
                "Увеличьте --tokens в prepare_data.py (для val >= 150k-300k, для теста >= 1M)."
            )


def train():
    if DDP_ON:
        dist.init_process_group(backend="nccl" if USE_AMP else "gloo")
    torch.manual_seed(1337)
    np.random.seed(1337 + RANK)  # у каждой GPU свои случайные окна данных

    assert GRAD_ACCUM % WORLD_SIZE == 0, "GRAD_ACCUM должен делиться на число GPU"
    validate_data_files()

    raw_model = load_model(MODEL_NAME, torch.float32).to(DEVICE)
    raw_model.config.use_cache = False
    if GRAD_CHECKPOINT:
        raw_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = build_optimizer(raw_model)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)

    accum = GRAD_ACCUM // WORLD_SIZE                          # микрошагов на одну GPU
    tokens_per_step = BATCH_SIZE * BLOCK_SIZE * GRAD_ACCUM    # токенов за шаг суммарно по всем GPU

    if IS_MAIN:
        for warn in _EXTRA_VAL_WARNINGS:
            print("ВНИМАНИЕ:", warn)
        n_params = sum(p.numel() for p in raw_model.parameters())
        total_tokens = tokens_per_step * MAX_STEPS
        n_train = len(np.memmap(TRAIN_BIN, dtype=np.uint32, mode="r"))
        epochs = total_tokens / n_train
        print(f"Модель: {MODEL_NAME} | параметров: {n_params / 1e6:.1f}M | GPU: {WORLD_SIZE} "
              f"| устройство: {DEVICE} | {str(AMP_DTYPE).split('.')[-1] if USE_AMP else 'fp32'}")
        print(f"Токенов за шаг: {tokens_per_step:,} | всего за обучение: {total_tokens / 1e6:.1f}M "
              f"| в train.bin: {n_train / 1e6:.1f}M (проходов по данным: {epochs:.2f})")
        print("Наборы для оценки:", ", ".join(SPLITS))
        if epochs > 4.0:
            rec_1 = max(1, round(n_train / tokens_per_step))
            rec_3 = max(1, round(3 * n_train / tokens_per_step))
            print(
                f"ВНИМАНИЕ: MAX_STEPS={MAX_STEPS} даст {epochs:.1f} эпох (риск сильного заучивания!). "
                f"Рекомендуемый диапазон для 1–3 эпох: MAX_STEPS = {rec_1}..{rec_3}."
            )

    step, best_val = 0, float("inf")
    if LAST_CKPT.exists():
        ckpt = torch.load(LAST_CKPT, map_location=DEVICE, weights_only=True)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        if IS_MAIN:
            print(f"Продолжаем с шага {step}, лучший val loss: {best_val:.4f}")
    else:
        # точка отсчёта: как исходная модель справляется с русским (и английским) до дообучения
        baseline = evaluate_all(raw_model)
        if IS_MAIN:
            print(f"\n=== до обучения | {format_losses(baseline)} ===\n")

    model = (DDP(raw_model, device_ids=[LOCAL_RANK] if USE_AMP else None, broadcast_buffers=False, gradient_as_bucket_view=True)
             if DDP_ON else raw_model)
    if COMPILE:
        model = torch.compile(model)  # оценка и генерация идут через raw_model, поэтому не перекомпилируются

    model.train()
    t0 = time.time()
    tokens_since = 0
    running_loss = torch.zeros((), device=DEVICE)  # копим лосс на GPU, без синхронизации на каждом шаге

    while step < MAX_STEPS:
        lr = get_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        for micro in range(accum):
            x = get_batch(TRAIN_BIN)
            # градиенты между GPU синхронизируем только на последнем микрошаге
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

        if step % LOG_INTERVAL == 0:
            dt = max(time.time() - t0, 1e-6)
            speed = tokens_since / dt
            eta_min = (MAX_STEPS - step) * tokens_per_step / speed / 60
            if IS_MAIN:
                print(f"шаг {step}/{MAX_STEPS} | loss {running_loss.item() / LOG_INTERVAL:.4f} "
                      f"| lr {lr:.2e} | {speed:,.0f} ток/с | осталось ~{eta_min:.1f} мин")
            running_loss.zero_()
            tokens_since, t0 = 0, time.time()

        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS:
            losses = evaluate_all(raw_model)
            is_best = losses["val"] < best_val
            best_val = min(best_val, losses["val"])

            if IS_MAIN:
                print(f"\n=== шаг {step} | {format_losses(losses)}{' | новый лучший' if is_best else ''} ===")
                save_checkpoints(raw_model, optimizer, scaler, step, best_val, is_best)

                for prompt in ("Москва — это", "Привет! Как", "В 1990 году"):  # без пробела в конце
                    sample = generate_text(raw_model, prompt, max_new_tokens=60)
                    print("Пример:", sample.replace("\n", " "))
                print()

            if DDP_ON:
                dist.barrier()  # остальные GPU ждут, пока главный процесс сохранит чекпоинт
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
    model = load_model(path, torch.bfloat16 if USE_AMP else torch.float32).to(DEVICE)
    print(generate_text(model, prompt, max_new_tokens=150, temperature=0.6, top_k=10, top_p=0.99))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "generate"
    if mode == "train":
        train()
    elif mode == "generate":
        run_generate(sys.argv[2] if len(sys.argv) > 2 else "Москва — это")
    else:
        print("Использование: python main.py train | python main.py generate \"текст\"")