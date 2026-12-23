"""
LoRA-дообучение Qwen3 (любого размера) на диалогах из prepare_sft.py: база заморожена, обучаются только адаптеры.
Самодостаточный файл: полное дообучение остаётся в main_sft.py, а настройки LoRA лежат в config_lora.py.

  python main_lora.py train                                  # одна GPU / CPU
  python -m torch.distributed.run --standalone --nproc_per_node=2 main_lora.py train   # несколько GPU (Kaggle 2xT4)
  python main_lora.py generate - "Петя: привет|Маша → Петя: го в катку?"               # проба из checkpoints_lora/best (режим blend)

Результат: CKPT_DIR/best = адаптер (adapter_model.safetensors + adapter_config.json + токенизатор), выбранный по val loss.
Слияние адаптера с базой в обычную модель Hugging Face и дальнейшая конвертация в GGUF: merge_lora.py.

Что общего с main_sft.py: данные примерами целиком, loss только по маске (ответ + <|im_end|>), lm_head только на целевых позициях,
нормировка по токенам, детерминированный порядок примеров (точное продолжение с ckpt_last.pt), фиксированный val, контроль забывания.
Что отличается:
  * база грузится сразу в fp16/bf16 и замораживается (в fp32 4B-модель не влезла бы в память CPU/GPU), адаптеры живут в fp32;
  * оптимизатор видит только адаптеры (обычный AdamW, 8-битный не нужен), в ckpt_last.pt лежат только они;
  * сохраняется адаптер (сотни МБ, а не вся модель).
"""
import contextlib
import json
import math
import os
import pickle
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from config_lora import CONFIG

# ---------- конфиг ----------
MODEL_NAME = CONFIG["MODEL_NAME"]
DATA_DIR = Path(CONFIG["DATA_DIR"])
CKPT_DIR = Path(CONFIG["CKPT_DIR"])
BLOCK_SIZE = CONFIG["BLOCK_SIZE"]
GRAD_CHECKPOINT = CONFIG.get("GRAD_CHECKPOINT", False)
BASE_DTYPE_NAME = str(CONFIG.get("BASE_DTYPE", "auto")).lower()

LORA_R = CONFIG.get("LORA_R", 32)
LORA_ALPHA = CONFIG.get("LORA_ALPHA", 2 * LORA_R)
LORA_DROPOUT = CONFIG.get("LORA_DROPOUT", 0.05)
LORA_TARGETS = list(CONFIG.get("LORA_TARGETS", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
LORA_RSLORA = CONFIG.get("LORA_RSLORA", False)

BATCH_SIZE = CONFIG["BATCH_SIZE"]
GRAD_ACCUM = CONFIG["GRAD_ACCUM"]
EPOCHS = CONFIG["EPOCHS"]
MAX_STEPS_OVERRIDE = CONFIG.get("MAX_STEPS")
LEARNING_RATE = CONFIG["LEARNING_RATE"]
MIN_LR_RATIO = CONFIG["MIN_LR_RATIO"]
WARMUP_STEPS = CONFIG["WARMUP_STEPS"]
WEIGHT_DECAY = CONFIG.get("WEIGHT_DECAY", 0.0)
LOSS_CHUNK_TOKENS = CONFIG.get("LOSS_CHUNK_TOKENS", 1024)
SEED = CONFIG.get("SEED", 1337)

EVALS_PER_EPOCH = CONFIG.get("EVALS_PER_EPOCH", 4)
EVAL_MAX_EXAMPLES = CONFIG.get("EVAL_MAX_EXAMPLES", 2000)
EVAL_BATCH_SIZE = CONFIG.get("EVAL_BATCH_SIZE", 8)
GENERAL_VAL = CONFIG.get("GENERAL_VAL", {})
GENERAL_EVAL_WINDOWS = CONFIG.get("GENERAL_EVAL_WINDOWS", 64)
GENERAL_EVAL_BLOCK = CONFIG.get("GENERAL_EVAL_BLOCK", 512)
SAMPLES_PER_EVAL = CONFIG.get("SAMPLES_PER_EVAL", 3)
MAX_HOURS = CONFIG.get("MAX_HOURS", 0)
LOG_INTERVAL = CONFIG.get("LOG_INTERVAL", 5)

LAST_CKPT = CKPT_DIR / "ckpt_last.pt"   # адаптеры + оптимизатор + шаг (для продолжения)
BEST_DIR = CKPT_DIR / "best"            # лучший по val loss адаптер (формат PEFT) + токенизатор
IM_START, IM_END = "<|im_start|>", "<|im_end|>"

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
_DTYPES = {"fp16": torch.float16, "float16": torch.float16, "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
           "fp32": torch.float32, "float32": torch.float32}
if BASE_DTYPE_NAME != "auto" and BASE_DTYPE_NAME not in _DTYPES:
    raise SystemExit(f"BASE_DTYPE: неизвестное значение {BASE_DTYPE_NAME!r}; допустимо auto, fp16, bf16, fp32")
BASE_DTYPE = (AMP_DTYPE if USE_AMP else torch.float32) if BASE_DTYPE_NAME == "auto" else _DTYPES[BASE_DTYPE_NAME]
if USE_AMP and BASE_DTYPE == torch.bfloat16 and AMP_DTYPE == torch.float16:
    raise SystemExit("BASE_DTYPE=bf16 на карте без bf16 (T4): используйте fp16 или auto")
if USE_AMP:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ---------- токенизатор ----------
_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer


def special_ids():
    tok = get_tokenizer()
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    return pad, tok.convert_tokens_to_ids(IM_START), tok.convert_tokens_to_ids(IM_END)


# ---------- данные ----------
class SFTData:
    """Примеры из prepare_sft.py: ids (uint32), mask (uint8, 1 = считать loss), index (границы примеров)."""

    def __init__(self, split, pad_id):
        base = DATA_DIR / split
        for suffix in ("_ids.bin", "_mask.bin", "_index.npy"):
            if not Path(f"{base}{suffix}").exists():
                raise FileNotFoundError(f"Не найден {base}{suffix}. Сначала: python prepare_sft.py")
        self.pad_id = pad_id
        self.ids = np.memmap(f"{base}_ids.bin", dtype=np.uint32, mode="r") if Path(f"{base}_ids.bin").stat().st_size else np.zeros(0, np.uint32)
        self.mask = np.memmap(f"{base}_mask.bin", dtype=np.uint8, mode="r") if Path(f"{base}_mask.bin").stat().st_size else np.zeros(0, np.uint8)
        self.index = np.load(f"{base}_index.npy")
        self.lengths = np.diff(self.index)
        n_all = len(self.lengths)
        if n_all:
            targets = np.add.reduceat(np.asarray(self.mask, dtype=np.int64), self.index[:-1])
            ok = (self.lengths <= BLOCK_SIZE) & (targets > 0) & (self.lengths > 1)
        else:
            targets, ok = np.zeros(0, np.int64), np.zeros(0, bool)
        self.valid = np.nonzero(ok)[0]
        self.skipped = n_all - len(self.valid)
        self.n_tokens = int(self.lengths[self.valid].sum()) if len(self.valid) else 0
        self.n_target_tokens = int(targets[self.valid].sum()) if len(self.valid) else 0

    def __len__(self):
        return len(self.valid)

    def example(self, i):
        a, b = self.index[i], self.index[i + 1]
        return np.asarray(self.ids[a:b], dtype=np.int64), np.asarray(self.mask[a:b], dtype=np.uint8)

    def collate(self, idxs):
        """Правый паддинг до самого длинного примера; labels = токен, где mask == 1, иначе -100."""
        longest = int(max(self.lengths[i] for i in idxs))
        x = np.full((len(idxs), longest), self.pad_id, dtype=np.int64)
        y = np.full((len(idxs), longest), -100, dtype=np.int64)
        for r, i in enumerate(idxs):
            ids, m = self.example(i)
            x[r, :len(ids)] = ids
            y[r, :len(ids)] = np.where(m == 1, ids, -100)
        return torch.from_numpy(x).to(DEVICE), torch.from_numpy(y).to(DEVICE)


class EpochSampler:
    """Эпохи без повторов; позиция в потоке примеров однозначно определяется номером шага (удобно для resume)."""

    def __init__(self, n, per_step):
        self.n, self.per_step, self.perms = n, per_step, {}

    def _perm(self, epoch):
        if epoch not in self.perms:
            self.perms = {k: v for k, v in self.perms.items() if k >= epoch - 1}
            self.perms[epoch] = np.random.default_rng([SEED, epoch]).permutation(self.n)
        return self.perms[epoch]

    def step_examples(self, step):
        start = step * self.per_step
        return [int(self._perm((start + k) // self.n)[(start + k) % self.n]) for k in range(self.per_step)]


def make_step_batches(data, sampler, step):
    """Примеры шага делятся между GPU; внутри GPU сортируются по длине, чтобы в микробатче было меньше паддинга."""
    chosen = [int(data.valid[j]) for j in sampler.step_examples(step)]
    mine = sorted(chosen[RANK::WORLD_SIZE], key=lambda i: data.lengths[i])
    return [mine[k:k + BATCH_SIZE] for k in range(0, len(mine), BATCH_SIZE)]


def fixed_windows(path, n, block):
    """Фиксированные окна обычного текста для контроля забывания (одни и те же при каждой оценке)."""
    p = Path(path)
    if not p.exists() or p.stat().st_size // 4 <= block:
        return None
    data = np.memmap(p, dtype=np.uint32, mode="r")
    starts = np.random.default_rng(4242).integers(0, len(data) - block + 1, n)
    return torch.from_numpy(np.stack([data[s:s + block] for s in starts]).astype(np.int64))


# ---------- модель и экономичный loss ----------
def _version_tuple(v):
    m = re.match(r"(\d+)\.(\d+)", v)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


# в transformers >= 4.56 аргумент называется dtype (torch_dtype устарел), в старых версиях dtype молча игнорируется
_DTYPE_KWARG = "dtype" if _version_tuple(transformers.__version__) >= (4, 56) else "torch_dtype"


def load_model(path, dtype):
    # Грузим сразу в нужном dtype: 4B в fp32 это 16 ГБ на каждый процесс (при 2 GPU = 2 копии в оперативной памяти).
    model = AutoModelForCausalLM.from_pretrained(path, **{_DTYPE_KWARG: dtype})
    return model.to(dtype)


def build_lora_model():
    """База в BASE_DTYPE без градиентов + адаптеры LoRA (fp32) на всех линейных слоях из LORA_TARGETS."""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise SystemExit("Нужен пакет peft: pip install peft") from exc
    base = load_model(MODEL_NAME, BASE_DTYPE).to(DEVICE)
    base.config.use_cache = False
    vocab = base.get_input_embeddings().num_embeddings
    for p in base.parameters():
        p.requires_grad_(False)
    if GRAD_CHECKPOINT:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()   # на случай reentrant-варианта: вход первого блока должен требовать градиент
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, target_modules=LORA_TARGETS,
                     use_rslora=LORA_RSLORA, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg)
    for p in model.parameters():            # адаптеры строго fp32: GradScaler не работает с fp16-градиентами, а мелкие шаги не должны теряться
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return model, vocab


def trainable_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable_state(model, state):
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(params) != set(state):
        raise RuntimeError(
            f"Чекпоинт не подходит к текущим настройкам LoRA (LORA_R / LORA_TARGETS / модель): "
            f"нет в чекпоинте {len(set(params) - set(state))}, лишних {len(set(state) - set(params))}. Удалите {LAST_CKPT}."
        )
    with torch.no_grad():
        for n, p in params.items():
            if p.shape != state[n].shape:
                raise RuntimeError(f"Размер {n}: в чекпоинте {tuple(state[n].shape)}, в модели {tuple(p.shape)}. Удалите {LAST_CKPT}.")
            p.copy_(state[n])


def split_lm(lm):
    """(трансформер без головы, lm_head) и для обычной модели, и для PeftModel (у него base_model = LoraModel, не Qwen3)."""
    inner = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
    return (getattr(inner, "base_model", None) or inner.model), inner.get_output_embeddings()


class SFTLoss(torch.nn.Module):
    """
    Возвращает (сумма CE по целевым токенам, их число). lm_head считается только на целевых позициях и кусками
    по LOSS_CHUNK_TOKENS: логиты [B, S, 152k] по всему контексту не создаются.
    """

    def __init__(self, lm, chunk_tokens=1024):
        super().__init__()
        self.lm = lm
        self.chunk_tokens = chunk_tokens

    def forward(self, input_ids, labels):
        base, head = split_lm(self.lm)
        hidden = base(input_ids=input_ids, use_cache=False).last_hidden_state
        targets = labels[:, 1:]
        valid = targets != -100
        h = hidden[:, :-1][valid]
        t = targets[valid]
        n = t.numel()

        def chunk_loss(h_chunk, t_chunk):
            return F.cross_entropy(head(h_chunk).float(), t_chunk, reduction="sum")

        total = h.new_zeros((), dtype=torch.float32)
        for start in range(0, n, self.chunk_tokens):
            h_chunk, t_chunk = h[start:start + self.chunk_tokens], t[start:start + self.chunk_tokens]
            if torch.is_grad_enabled() and h_chunk.requires_grad:
                total = total + checkpoint(chunk_loss, h_chunk, t_chunk, use_reentrant=False)
            else:
                total = total + chunk_loss(h_chunk, t_chunk)
        return total, n


def forward_loss(model, x, y):
    with torch.autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        return model(x, y)


def reduce_sum(value):
    """Сумма по всем GPU."""
    if not DDP_ON:
        return value
    t = torch.tensor(float(value), device=DEVICE, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.item()


# ---------- оценка ----------
@torch.no_grad()
def eval_examples(loss_module, data, idxs):
    """Средний CE по целевым токенам на фиксированных примерах (результат одинаков при любом числе GPU)."""
    loss_module.eval()
    mine = sorted(idxs[RANK::WORLD_SIZE], key=lambda i: data.lengths[i])
    ce, n = 0.0, 0
    for k in range(0, len(mine), EVAL_BATCH_SIZE):
        x, y = data.collate(mine[k:k + EVAL_BATCH_SIZE])
        s, c = forward_loss(loss_module, x, y)
        ce, n = ce + s.item(), n + c
    ce, n = reduce_sum(ce), reduce_sum(n)
    loss_module.train()
    return ce / max(n, 1)


@torch.no_grad()
def eval_windows(loss_module, windows):
    """Средний CE по всем токенам фиксированных окон обычного текста."""
    loss_module.eval()
    mine = windows[RANK::WORLD_SIZE]
    ce, n = 0.0, 0
    for k in range(0, len(mine), EVAL_BATCH_SIZE):
        x = mine[k:k + EVAL_BATCH_SIZE].to(DEVICE)
        s, c = forward_loss(loss_module, x, x)
        ce, n = ce + s.item(), n + c
    ce, n = reduce_sum(ce), reduce_sum(n)
    loss_module.train()
    return ce / max(n, 1)


def evaluate_all(loss_module, val, val_idxs, general):
    out = {"val": eval_examples(loss_module, val, val_idxs)}
    for name, windows in general.items():
        out[f"val_{name}"] = eval_windows(loss_module, windows)
    return out


def format_losses(losses):
    return " | ".join(f"{k} {v:.4f}" for k, v in losses.items()) + f" | ppl(val) {math.exp(losses['val']):.2f}"


@torch.no_grad()
def show_samples(model, val, idxs, n):
    """Ответы модели на фиксированные примеры val: контекст, ответ модели, эталон."""
    tok = get_tokenizer()
    pad_id, _, im_end = special_ids()
    was_training = model.training
    model.eval()
    for i in idxs[:n]:
        ids, m = val.example(i)
        first = int(np.argmax(m == 1))
        prompt, ref = ids[:first], ids[first:]
        x = torch.from_numpy(prompt)[None].to(DEVICE)
        with torch.autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=80, do_sample=True, temperature=0.8,
                                 top_p=0.95, top_k=50, eos_token_id=im_end, pad_token_id=pad_id, use_cache=True)
        gen = tok.decode(out[0, len(prompt):], skip_special_tokens=True)
        blocks = [b for b in tok.decode(prompt).split(IM_START) if b.strip()]
        context = blocks[-2] if len(blocks) >= 2 and blocks[-1].startswith("assistant") else blocks[-1]
        context = context.replace(IM_END, "").replace("user\n", "", 1).strip()[-220:]
        flat = lambda s: s.replace("\n", " / ")
        print(f"  контекст: {flat(context)}\n  модель:   {flat(gen)}\n  эталон:   {flat(tok.decode(ref, skip_special_tokens=True))}")
    if was_training:
        model.train()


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
    # адаптеров мало (десятки млн параметров), поэтому обычный AdamW: состояния оптимизатора занимают ~0.5 ГБ
    return torch.optim.AdamW(param_groups, lr=LEARNING_RATE, betas=(0.9, 0.95), fused=DEVICE.type == "cuda"), "AdamW"


def get_lr(step, max_steps, warmup):
    if warmup > 0 and step < warmup:
        return LEARNING_RATE * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return LEARNING_RATE * (MIN_LR_RATIO + (1 - MIN_LR_RATIO) * cosine)


def save_checkpoints(model, optimizer, scaler, step, best_val, is_best, opt_name):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = LAST_CKPT.with_suffix(".tmp")
    torch.save({
        "lora_params": trainable_state(model),   # только адаптеры; база не меняется и берётся из MODEL_NAME
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "best_val": best_val,
        "optimizer_type": opt_name,
        "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "targets": LORA_TARGETS, "base": str(MODEL_NAME)},
    }, tmp)
    tmp.replace(LAST_CKPT)
    if is_best:
        tok = get_tokenizer()
        tmp_dir = CKPT_DIR / "best.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        model.save_pretrained(tmp_dir)   # PEFT: adapter_model.safetensors + adapter_config.json (в нём путь к базе)
        tok.save_pretrained(tmp_dir)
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


def train():
    if DDP_ON:
        dist.init_process_group(backend="nccl" if USE_AMP else "gloo")
    torch.manual_seed(SEED)
    np.random.seed(SEED + RANK)

    assert GRAD_ACCUM % WORLD_SIZE == 0, "GRAD_ACCUM должен делиться на число GPU"
    pad_id, im_start_id, im_end_id = special_ids()
    if im_start_id is None or im_end_id is None or im_start_id == get_tokenizer().unk_token_id:
        raise RuntimeError(f"В токенизаторе {MODEL_NAME} нет {IM_START}/{IM_END}")

    train_data = SFTData("train", pad_id)
    val_data = SFTData("val", pad_id)
    if len(train_data) == 0:
        raise RuntimeError(f"В {DATA_DIR}/train нет подходящих примеров (длина <= {BLOCK_SIZE}, есть целевые токены)")
    val_pool = val_data if len(val_data) else train_data
    val_note = "" if len(val_data) else " (val пуст: оценка идёт на train, переобучение не будет видно!)"
    val_idxs = [int(i) for i in np.random.default_rng(SEED + 1).permutation(val_pool.valid)[:EVAL_MAX_EXAMPLES]]
    general = {}
    for name, path in GENERAL_VAL.items():
        w = fixed_windows(path, GENERAL_EVAL_WINDOWS, GENERAL_EVAL_BLOCK)
        if w is not None:
            general[name] = w

    raw_model, vocab = build_lora_model()
    max_id = int(max(train_data.ids.max(), val_data.ids.max() if len(val_data.ids) else 0))
    assert max_id < vocab, f"В данных есть токен {max_id}, а в модели словарь {vocab}: токенизатор данных и модели разный"
    trainable = [p for p in raw_model.parameters() if p.requires_grad]

    loss_module = SFTLoss(raw_model, chunk_tokens=LOSS_CHUNK_TOKENS)
    optimizer, opt_name = build_optimizer(raw_model)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)

    accum = GRAD_ACCUM // WORLD_SIZE
    ex_per_step = BATCH_SIZE * GRAD_ACCUM
    steps_per_epoch = len(train_data) / ex_per_step
    max_steps = int(MAX_STEPS_OVERRIDE) if MAX_STEPS_OVERRIDE else max(1, math.ceil(EPOCHS * steps_per_epoch))
    warmup = min(WARMUP_STEPS, max(1, max_steps // 10))
    eval_interval = max(1, int(steps_per_epoch / EVALS_PER_EPOCH))
    sampler = EpochSampler(len(train_data), ex_per_step)

    if IS_MAIN:
        n_train = sum(p.numel() for p in trainable)
        n_base = sum(p.numel() for p in raw_model.parameters()) - n_train
        amp_str = str(AMP_DTYPE).split(".")[-1] if USE_AMP else "без autocast"
        print(f"Модель: {MODEL_NAME} | база {n_base / 1e6:.0f}M ({str(BASE_DTYPE).split('.')[-1]}, заморожена) + LoRA r={LORA_R} alpha={LORA_ALPHA} "
              f"dropout={LORA_DROPOUT}: обучается {n_train / 1e6:.1f}M ({100 * n_train / n_base:.1f}%) | GPU: {WORLD_SIZE} | устройство: {DEVICE} "
              f"| autocast: {amp_str} | оптимизатор: {opt_name} | lr {LEARNING_RATE:g} | grad_ckpt: {GRAD_CHECKPOINT}")
        print(f"Данные: train {len(train_data):,} примеров ({train_data.n_tokens / 1e6:.2f}M токенов, из них целевых "
              f"{train_data.n_target_tokens / 1e6:.2f}M = {100 * train_data.n_target_tokens / max(1, train_data.n_tokens):.0f}%), "
              f"пропущено длиннее {BLOCK_SIZE} или без цели: {train_data.skipped}")
        print(f"        val {len(val_data):,} примеров, оценка на {len(val_idxs)}{val_note}; контроль забывания: {', '.join(general) or 'нет'}")
        print(f"Шаг: {ex_per_step} примеров (batch={BATCH_SIZE} x accum={GRAD_ACCUM}) | шагов в эпохе: {steps_per_epoch:.1f} "
              f"| всего шагов: {max_steps} ({max_steps / steps_per_epoch:.2f} эпох) | оценка каждые {eval_interval} шагов")
        if MAX_HOURS and MAX_HOURS > 0:
            print(f"Лимит времени сессии: {MAX_HOURS} ч (с автосохранением перед выходом)")

    step, best_val = 0, float("inf")
    if LAST_CKPT.exists():
        ckpt = load_checkpoint_safe(LAST_CKPT)
        if "lora_params" not in ckpt:
            raise RuntimeError(f"{LAST_CKPT} не от main_lora.py (нет адаптеров; возможно, это чекпоинт полного дообучения). "
                               f"Укажите другой CKPT_DIR или удалите файл.")
        load_trainable_state(raw_model, ckpt["lora_params"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        del ckpt
        if IS_MAIN:
            print(f"Продолжаем с шага {step}, лучший val loss: {best_val:.4f}")
    else:
        baseline = evaluate_all(loss_module, val_pool, val_idxs, general)
        if IS_MAIN:
            print(f"\n=== до обучения | {format_losses(baseline)} ===\n")
        if not all(math.isfinite(v) for v in baseline.values()):
            raise RuntimeError(f"Loss до обучения не конечен ({baseline}): в fp16 активации модели переполняются. "
                               f"Попробуйте BASE_DTYPE = 'fp32' (потребуется вдвое больше памяти) или карту с bf16.")

    model = (
        DDP(loss_module, device_ids=[LOCAL_RANK] if USE_AMP else None, broadcast_buffers=False, gradient_as_bucket_view=True)
        if DDP_ON else loss_module
    )
    model.train()
    run_start = time.time()
    t0 = time.time()
    tokens_since, steps_since_log = 0, 0
    running_ce, running_n = torch.zeros((), device=DEVICE, dtype=torch.float64), 0

    while step < max_steps:
        lr = get_lr(step, max_steps, warmup)
        for g in optimizer.param_groups:
            g["lr"] = lr

        micro_batches = [train_data.collate(b) for b in make_step_batches(train_data, sampler, step)]
        n_global = reduce_sum(sum(int((y[:, 1:] != -100).sum()) for _, y in micro_batches))
        scale = WORLD_SIZE / n_global   # DDP усредняет градиенты по GPU, поэтому домножаем на число GPU

        optimizer.zero_grad(set_to_none=True)
        for micro, (x, y) in enumerate(micro_batches):
            skip_sync = DDP_ON and micro < len(micro_batches) - 1
            with (model.no_sync() if skip_sync else contextlib.nullcontext()):
                loss_sum, n = forward_loss(model, x, y)
                scaler.scale(loss_sum * scale).backward()
            running_ce += loss_sum.detach().double()
            running_n += n
            tokens_since += x.numel() * WORLD_SIZE

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(optimizer)
        scaler.update()

        step += 1
        steps_since_log += 1

        if step % LOG_INTERVAL == 0:
            ce, n_tok = reduce_sum(running_ce.item()), reduce_sum(running_n)
            dt = max(time.time() - t0, 1e-6)
            eta_min = (max_steps - step) * dt / steps_since_log / 60
            if IS_MAIN:
                mem = f" | память пик {torch.cuda.max_memory_allocated(DEVICE) / 2**30:.1f} ГБ" if USE_AMP else ""
                print(f"шаг {step}/{max_steps} | loss {ce / max(n_tok, 1):.4f} | lr {lr:.2e} "
                      f"| {tokens_since / dt:,.0f} ток/с (с паддингом) | осталось ~{eta_min:.1f} мин{mem}")
            running_ce.zero_()
            running_n, tokens_since, steps_since_log, t0 = 0, 0, 0, time.time()

        time_limit_hit = False
        if MAX_HOURS and MAX_HOURS > 0:
            if IS_MAIN and (time.time() - run_start) / 3600.0 >= MAX_HOURS:
                time_limit_hit = True
            if DDP_ON:
                flag = torch.tensor(int(time_limit_hit), device=DEVICE)
                dist.broadcast(flag, src=0)
                time_limit_hit = bool(flag.item())

        if step % eval_interval == 0 or step == max_steps or time_limit_hit:
            losses = evaluate_all(loss_module, val_pool, val_idxs, general)
            is_best = losses["val"] < best_val
            best_val = min(best_val, losses["val"])

            if IS_MAIN:
                print(f"\n=== шаг {step} | {format_losses(losses)}{' | новый лучший' if is_best else ''} ===")
                save_checkpoints(raw_model, optimizer, scaler, step, best_val, is_best, opt_name)
                show_samples(raw_model, val_pool, val_idxs, SAMPLES_PER_EVAL)
                print()

            if DDP_ON:
                dist.barrier()

            if time_limit_hit:
                if IS_MAIN:
                    print(f"Остановка по MAX_HOURS={MAX_HOURS} ч. Чекпоинт сохранён на шаге {step}.")
                break

            model.train()
            t0 = time.time()
            tokens_since, steps_since_log = 0, 0

    if IS_MAIN:
        print("Обучение завершено. Лучший адаптер:", BEST_DIR, "(слияние в обычную модель: python merge_lora.py --adapter", BEST_DIR, "--out merged)")
    if DDP_ON:
        dist.destroy_process_group()


# ---------- проба модели ----------
def dataset_uses_name_prefix():
    """Датасет собран с --name-prefix? Тогда ответ named-персоны начинается с «Имя:» (берём из report.json рядом с данными)."""
    try:
        return bool(json.loads((DATA_DIR / "report.json").read_text(encoding="utf-8")).get("params", {}).get("name_prefix"))
    except Exception:
        return False


def build_prompt(persona, lines, name_prefix=False):
    """Промпт в том же формате, что в prepare_sft.py; persona "-" = режим blend."""
    try:
        from prepare_sft import SYS_BLEND, SYS_NAMED
    except ImportError as exc:
        raise SystemExit("Рядом с main_lora.py должен лежать prepare_sft.py (оттуда берутся системные промпты).") from exc
    names = []
    for ln in lines:
        who = re.split(r"\s*(?:→|:)", ln, maxsplit=1)[0].strip()
        if who and who != persona and who not in names:
            names.append(who)
    others = ", ".join(names[:8]) or "—"
    system = (SYS_BLEND[0] if persona == "-" else SYS_NAMED[0]).format(p=persona, others=others)
    head = f"{persona}:" if name_prefix and persona != "-" else ""
    return f"{IM_START}system\n{system}{IM_END}\n{IM_START}user\n" + "\n".join(lines) + f"{IM_END}\n{IM_START}assistant\n{head}"


def run_generate(persona, context):
    from peft import PeftModel
    if not (BEST_DIR / "adapter_config.json").exists():
        raise SystemExit(f"Нет адаптера в {BEST_DIR}: сначала обучение (python main_lora.py train).")
    print(f"[база: {MODEL_NAME} + адаптер {BEST_DIR}]")
    tok = AutoTokenizer.from_pretrained(BEST_DIR)
    base = load_model(MODEL_NAME, BASE_DTYPE).to(DEVICE)
    model = PeftModel.from_pretrained(base, BEST_DIR).eval()
    use_prefix = dataset_uses_name_prefix()
    if use_prefix and persona != "-":
        print(f"[формат: имя «{persona}:» добавляется перед ответом (датасет собран с --name-prefix)]")
    prompt = build_prompt(persona, [ln.strip() for ln in context.split("|") if ln.strip()], use_prefix)
    x = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    im_end = tok.convert_tokens_to_ids(IM_END)
    for k in range(3):
        with torch.no_grad(), torch.autocast(DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=120, do_sample=True, temperature=0.8,
                                 top_p=0.95, top_k=50, eos_token_id=im_end, pad_token_id=pad)
        print(f"--- вариант {k + 1}:\n" + tok.decode(out[0, x.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "train":
        train()
    elif mode == "generate" and len(sys.argv) >= 4:
        run_generate(sys.argv[2], sys.argv[3])
    else:
        print('Использование: python main_lora.py train | python main_lora.py generate - "Петя: привет|Маша → Петя: ку"')