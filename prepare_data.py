"""
Dataset preparation for Qwen3-0.6B-Base Continued Pretraining.

Input:
    data/raw/web
    data/raw/dialogs
    data/raw/prose
    data/raw/education
    data/raw/wikipedia
    data/raw/english

Supported:
    TXT, TXT.GZ, JSONL, JSONL.GZ, JSON, JSON.GZ, CSV, Parquet

Output:
    data/train.bin
    data/val.bin
    data/val_en.bin   (created only if English data produces validation tokens)
    data/dataset_report.json

Run:
    python prepare_data.py --preset test
    python prepare_data.py --preset medium
    python prepare_data.py --preset full
    python prepare_data.py --tokens 30000000

All token files use uint32.
"""

import argparse
import csv
import gzip
import hashlib
import html
import importlib.util
import json
import re
import sqlite3
import unicodedata
from collections import Counter
from pathlib import Path

import langid
import numpy as np
from transformers import AutoTokenizer


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data"

MODEL_NAME = "Qwen/Qwen3-0.6B-Base"

PRESET_TOTAL_TOKENS = {
    "test": 3_000_000,         # проверка пайплайна (~23 шага на эпоху, валидация > BLOCK_SIZE)
    "medium": 50_000_000,      # средний прогон (~375 шагов на эпоху)
    "full": 500_000_000,       # полноценное дообучение (~3800 шагов на эпоху)
}
DEFAULT_PRESET = "test"

VAL_RATIO = 0.02
RANDOM_SEED = 1337

# Целевое распределение по токенам.
SOURCES = [
    {
        "name": "web",
        "folder": "web",
        "weight": 0.45,
        "language": "ru",
        "min_chars": 150,
        "min_words": 25,
        "min_letters": 60,
    },
    {
        "name": "dialogs",
        "folder": "dialogs",
        "weight": 0.20,
        "language": "ru",
        "min_chars": 20,
        "min_words": 3,
        "min_letters": 8,
    },
    {
        "name": "prose",
        "folder": "prose",
        "weight": 0.12,
        "language": "ru",
        "min_chars": 100,
        "min_words": 18,
        "min_letters": 45,
    },
    {
        "name": "education",
        "folder": "education",
        "weight": 0.10,
        "language": "ru",
        "min_chars": 150,
        "min_words": 25,
        "min_letters": 60,
    },
    {
        "name": "wikipedia",
        "folder": "wikipedia",
        "weight": 0.05,
        "language": "ru",
        "min_chars": 150,
        "min_words": 25,
        "min_letters": 60,
    },
    {
        "name": "english",
        "folder": "english",
        "weight": 0.08,
        "language": "en",
        "min_chars": 100,
        "min_words": 15,
        "min_letters": 40,
    },
    # Опционально, если всё же используете технический срез (не больше 5%):
    # {
    #     "name": "technical",
    #     "folder": "technical",
    #     "weight": 0.05,
    #     "language": "ru",
    #     "min_chars": 150,
    #     "min_words": 25,
    #     "min_letters": 60,
    # },
]

# Фильтры качества.
MAX_DOCUMENT_CHARS = 100_000

MIN_CYRILLIC_RATIO = 0.30
MIN_LATIN_RATIO = 0.55

MIN_LETTER_RATIO = 0.35
MAX_DIGIT_RATIO = 0.40

MIN_WORDS_FOR_DIVERSITY_CHECK = 20
MIN_UNIQUE_WORD_RATIO = 0.12
MAX_TOP_WORD_RATIO = 0.25

MIN_LINE_CHARS_FOR_DEDUP = 35
MAX_DUPLICATE_LINE_RATIO = 0.60

TOKENIZE_BATCH_SIZE = 32
MAX_TOKENS_PER_DOCUMENT = 10_000
TXT_BLOCK_TARGET_CHARS = 15_000
FOLDER_INTERLEAVE_CHARS = 32_768

PRINT_EVERY_DOCUMENTS = 2_000

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".txt.gz",
    ".jsonl",
    ".jsonl.gz",
    ".json",
    ".json.gz",
    ".csv",
    ".parquet",
}

TEXT_KEYS = (
    "text",
    "content",
    "document",
    "article",
    "body",
    "paragraph",
    "raw_content",
)

TRAIN_BIN = OUTPUT_DIR / "train.bin"
VAL_BIN = OUTPUT_DIR / "val.bin"
VAL_EN_BIN = OUTPUT_DIR / "val_en.bin"

REPORT_PATH = OUTPUT_DIR / "dataset_report.json"
DEDUP_DB = OUTPUT_DIR / "dedup.sqlite"

TOKEN_DTYPE = np.uint32

# Используем полный набор языков langid (без set_languages(["ru", "uk", "be", "en"])),
# чтобы болгарский/сербский/казахский не определялись как русский, а немецкий/французский — как английский.

_tokenizer = None


# ============================================================
# TOKENIZER
# ============================================================

def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        print("Loading Qwen tokenizer...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
        if _tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer has no EOS token.")
        print(f"Vocabulary: {len(_tokenizer):,}")
        print(f"EOS ID: {_tokenizer.eos_token_id}")
        print("Binary dtype: uint32")
    return _tokenizer


# ============================================================
# INPUT FILES
# ============================================================

def get_extension(path: Path):
    name = path.name.lower()

    for ext in (".jsonl.gz", ".json.gz", ".txt.gz"):
        if name.endswith(ext):
            return ext

    return path.suffix.lower()


def discover_files(root: Path):
    if not root.exists():
        return []

    candidates = [root] if root.is_file() else [
        p for p in root.rglob("*")
        if p.is_file()
    ]

    return [
        p for p in sorted(candidates)
        if get_extension(p) in SUPPORTED_EXTENSIONS
    ]


def open_text(path: Path):
    if path.name.lower().endswith(".gz"):
        return gzip.open(
            path,
            "rt",
            encoding="utf-8",
            errors="replace",
        )

    return open(
        path,
        "r",
        encoding="utf-8",
        errors="replace",
    )


def extract_text(obj):
    if isinstance(obj, str):
        return obj

    if not isinstance(obj, dict):
        return None

    for key in TEXT_KEYS:
        value = obj.get(key)

        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list):
            parts = [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
            if parts:
                return "\n".join(parts)

    question = obj.get("question")
    answer = obj.get("answer")
    if isinstance(question, str) and isinstance(answer, str):
        q = question.strip()
        a = answer.strip()
        if q and a:
            return f"— {q}\n— {a}"

    return None


def read_txt(path: Path, split_on_blank_lines: bool = False):
    """
    Для dialogs (split_on_blank_lines=True): пустые строки разделяют отдельные диалоги/сообщения.
    Для книг, статей и прозы: абзацы объединяются в связные блоки до ~15k символов,
    разрыв только по явным разделителям (===, \f) или при достижении лимита размера.
    """
    with open_text(path) as file:
        buffer = []
        size = 0

        for raw_line in file:
            line = raw_line.rstrip()
            stripped = line.strip()

            if stripped in ("\f", "===", "---"):
                if buffer:
                    yield "\n".join(buffer)
                    buffer = []
                    size = 0
                continue

            if not stripped:
                if split_on_blank_lines:
                    if buffer:
                        yield "\n".join(buffer)
                        buffer = []
                        size = 0
                else:
                    if size >= TXT_BLOCK_TARGET_CHARS and buffer:
                        yield "\n".join(buffer)
                        buffer = []
                        size = 0
                    elif buffer and buffer[-1] != "":
                        buffer.append("")
                continue

            buffer.append(line)
            size += len(line) + 1

            if size >= 20_000:
                yield "\n".join(buffer)
                buffer = []
                size = 0

        if buffer:
            yield "\n".join(buffer)


def read_jsonl(path: Path):
    with open_text(path) as file:
        for line in file:
            if not line.strip():
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = extract_text(obj)

            if text:
                yield text


def read_json(path: Path):
    # For very large datasets prefer JSONL or Parquet.
    with open_text(path) as file:
        try:
            obj = json.load(file)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return

    if isinstance(obj, list):
        records = obj

    elif isinstance(obj, dict) and isinstance(obj.get("data"), list):
        records = obj["data"]

    elif isinstance(obj, dict) and isinstance(obj.get("records"), list):
        records = obj["records"]

    else:
        records = [obj]

    for record in records:
        text = extract_text(record)

        if text:
            yield text


def read_csv(path: Path):
    with open(
        path,
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline="",
    ) as file:

        for row in csv.DictReader(file):
            text = extract_text(row)

            if text:
                yield text


def read_parquet(path: Path):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    columns = set(parquet.schema_arrow.names)

    text_column = next(
        (key for key in TEXT_KEYS if key in columns),
        None,
    )

    if text_column is not None:
        for batch in parquet.iter_batches(batch_size=512, columns=[text_column]):
            for value in batch.column(0).to_pylist():
                if isinstance(value, str) and value.strip():
                    yield value
                elif isinstance(value, list):
                    parts = [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
                    if parts:
                        yield "\n".join(parts)
        return

    if "question" in columns and "answer" in columns:
        for batch in parquet.iter_batches(batch_size=512, columns=["question", "answer"]):
            qs = batch.column(0).to_pylist()
            ans = batch.column(1).to_pylist()
            for q, a in zip(qs, ans):
                if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
                    yield f"— {q.strip()}\n— {a.strip()}"
        return

    print(f"Skipping Parquet without text column: {path}")


def iter_documents(path: Path, split_txt_on_blank_lines: bool = False):
    ext = get_extension(path)

    if ext in (".txt", ".txt.gz"):
        yield from read_txt(path, split_on_blank_lines=split_txt_on_blank_lines)

    elif ext in (".jsonl", ".jsonl.gz"):
        yield from read_jsonl(path)

    elif ext in (".json", ".json.gz"):
        yield from read_json(path)

    elif ext == ".csv":
        yield from read_csv(path)

    elif ext == ".parquet":
        yield from read_parquet(path)


def iter_source_documents(source: dict):
    """
    Если в папке источника несколько файлов (например, taiga_social.jsonl и
    russian_dialogues.jsonl в dialogs/), читаем их по кругу порциями символов,
    чтобы первый по алфавиту файл не съел всю квоту целиком.
    """
    files = source["files"]
    split_txt = source["name"] == "dialogs"

    if len(files) <= 1 or len(files) > 32:
        for file_path in files:
            print("File:", file_path)
            yield from iter_documents(file_path, split_txt_on_blank_lines=split_txt)
        return

    for file_path in files:
        print("File (interleaved):", file_path)

    iterators = [iter_documents(file_path, split_txt_on_blank_lines=split_txt) for file_path in files]
    while iterators:
        next_iterators = []
        for it in iterators:
            chunk_chars = 0
            exhausted = False
            while chunk_chars < FOLDER_INTERLEAVE_CHARS:
                try:
                    doc = next(it)
                except StopIteration:
                    exhausted = True
                    break
                chunk_chars += len(doc)
                yield doc
            if not exhausted:
                next_iterators.append(it)
        iterators = next_iterators


# ============================================================
# CLEANING
# ============================================================

SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)

HTML_TAG_RE = re.compile(r"<[^>]{1,500}>")

MARKDOWN_LINK_RE = re.compile(
    r"!?\[([^\]]*)\]\([^)]+\)"
)

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+)",
    re.IGNORECASE,
)

EMAIL_RE = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)

# Считаем все слова (включая однобуквенные «я», «и», «в», «к», «а», «I», «a»).
WORD_RE = re.compile(
    r"[а-яёa-z]+",
    re.IGNORECASE,
)

BOILERPLATE_RE = re.compile(
    r"^\s*(cookie|принять все cookies|политика конфиденциальности|"
    r"пользовательское соглашение|все права защищены|"
    r"подписаться на рассылку|зарегистрироваться|войти в аккаунт|"
    r"читать далее|на главную|главное меню|реклама)\s*$",
    re.IGNORECASE,
)


def clean_text(raw: str):
    if not isinstance(raw, str):
        return None

    text = unicodedata.normalize(
        "NFC",
        html.unescape(raw),
    )

    text = SCRIPT_STYLE_RE.sub(" ", text)
    text = MARKDOWN_LINK_RE.sub(r"\1", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)

    cleaned = []

    for char in text:
        category = unicodedata.category(char)

        if char in "\n\r\t":
            cleaned.append(char)

        elif category in ("Cc", "Cf", "Cs"):
            continue

        else:
            cleaned.append(char)

    text = "".join(cleaned)

    lines = []
    seen_long_lines = set()

    long_lines_total = 0
    duplicate_long_lines = 0

    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()

        if not line:
            continue

        if BOILERPLATE_RE.match(line):
            continue

        if len(line) < 2:
            continue

        if not re.search(r"[A-Za-zА-Яа-яЁё]", line):
            continue

        # Дедуплицируем внутри документа только длинные строки (шапки/навигацию),
        # чтобы не удалять повторяющиеся короткие реплики («Да.», «Нет.», «Что?»).
        if len(line) >= MIN_LINE_CHARS_FOR_DEDUP:
            long_lines_total += 1
            key = line.casefold()
            if key in seen_long_lines:
                duplicate_long_lines += 1
                continue
            seen_long_lines.add(key)

        lines.append(line)

    if long_lines_total and (duplicate_long_lines / long_lines_total) > MAX_DUPLICATE_LINE_RATIO:
        return None

    text = "\n".join(lines).strip()

    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)

    if len(text) > MAX_DOCUMENT_CHARS:
        text = text[:MAX_DOCUMENT_CHARS]

    return text or None


# ============================================================
# LANGUAGE AND QUALITY FILTERS
# ============================================================

def script_ratios(text: str):
    letters = [
        char for char in text
        if char.isalpha()
    ]

    if not letters:
        return 0, 0.0, 0.0

    cyrillic = sum(
        ("а" <= char.lower() <= "я")
        or char.lower() == "ё"
        for char in letters
    )

    latin = sum(
        "a" <= char.lower() <= "z"
        for char in letters
    )

    return (
        len(letters),
        cyrillic / len(letters),
        latin / len(letters),
    )


def is_good_document(text: str, source: dict):
    language = source["language"]

    if not text or len(text) < source["min_chars"]:
        return False, "too_short"

    letters_count, cyrillic_ratio, latin_ratio = script_ratios(text)

    if letters_count < source["min_letters"]:
        return False, "too_few_letters"

    if letters_count / max(1, len(text)) < MIN_LETTER_RATIO:
        return False, "low_letter_ratio"

    digit_ratio = sum(
        char.isdigit() for char in text
    ) / max(1, len(text))

    if digit_ratio > MAX_DIGIT_RATIO:
        return False, "too_many_digits"

    words = WORD_RE.findall(text.lower())

    if len(words) < source["min_words"]:
        return False, "too_few_words"

    # Повторы и разнообразие проверяем только на достаточно длинных текстах
    # (и по словам >= 2 букв), иначе короткие диалоги из 3-10 слов отсеются по 1/3 > 0.25.
    long_words = [w for w in words if len(w) >= 2]
    if len(long_words) >= MIN_WORDS_FOR_DIVERSITY_CHECK:
        unique_ratio = len(set(long_words)) / len(long_words)
        if unique_ratio < MIN_UNIQUE_WORD_RATIO:
            return False, "low_word_diversity"

        top_word_ratio = Counter(long_words).most_common(1)[0][1] / len(long_words)
        if top_word_ratio > MAX_TOP_WORD_RATIO:
            return False, "repetitive_text"

    if language == "ru":
        if cyrillic_ratio < MIN_CYRILLIC_RATIO:
            return False, "low_cyrillic_ratio"
    else:
        if latin_ratio < MIN_LATIN_RATIO:
            return False, "low_latin_ratio"

    # langid ненадёжен на коротких репликах (< 100 символов).
    if len(text) >= 100:
        detected, _score = langid.classify(text[:5000])

        if detected != language:
            return False, f"language_{detected}"

    return True, "ok"


# ============================================================
# DEDUPLICATION
# ============================================================

class Deduplicator:

    def __init__(self, path: Path):
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE seen (hash TEXT PRIMARY KEY)")
        self.count = 0

    def add_if_new(self, text: str):
        normalized = " ".join(text.casefold().split())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

        cursor = self.db.execute(
            "INSERT OR IGNORE INTO seen(hash) VALUES (?)",
            (digest,),
        )

        self.count += 1
        if self.count % 5000 == 0:
            self.db.commit()

        return cursor.rowcount == 1, digest

    def close(self):
        self.db.commit()
        self.db.close()


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_documents(texts):
    tok = get_tokenizer()
    return tok(
        texts,
        add_special_tokens=False,
        truncation=False,
        padding=False,
    )["input_ids"]


def is_validation_document(digest: str, val_ratio: float = VAL_RATIO):
    value = int(digest[:8], 16) % 10_000
    return value < int(val_ratio * 10_000)


# ============================================================
# TRAINING STEP ESTIMATE
# ============================================================

def read_training_config():
    config_path = ROOT / "config.py"

    if not config_path.exists():
        return None

    try:
        spec = importlib.util.spec_from_file_location("_training_config", config_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = getattr(module, "CONFIG", None)
        if isinstance(config, dict):
            return config
    except Exception as exc:
        print("Could not read config.py:", exc)

    return None


def estimate_training_steps(train_tokens: int):
    config = read_training_config()
    if not config:
        return None

    block_size = config.get("BLOCK_SIZE")
    batch_size = config.get("BATCH_SIZE")
    grad_accum = config.get("GRAD_ACCUM", config.get("GRADIENT_ACCUMULATION_STEPS"))

    if not all(isinstance(v, int) and v > 0 for v in (block_size, batch_size, grad_accum)):
        return None

    tokens_per_step = block_size * batch_size * grad_accum
    steps_per_epoch = train_tokens / tokens_per_step

    return {
        "block_size": block_size,
        "batch_size": batch_size,
        "gradient_accumulation": grad_accum,
        "configured_max_steps": config.get("MAX_STEPS"),
        "tokens_per_optimizer_step": tokens_per_step,
        "steps_per_epoch": round(steps_per_epoch, 2),
        "steps_for_1_epoch": max(1, round(steps_per_epoch)),
        "steps_for_2_epochs": max(1, round(steps_per_epoch * 2)),
        "steps_for_3_epochs": max(1, round(steps_per_epoch * 3)),
    }


# ============================================================
# BUILD DATASET
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Clean, deduplicate, and tokenize raw datasets into uint32 bins for Qwen3."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_TOTAL_TOKENS.keys()),
        default=DEFAULT_PRESET,
        help="Target token scale preset (default: test).",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=None,
        help="Custom total target tokens including validation (overrides --preset).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=VAL_RATIO,
        help="Validation document fraction (default: 0.02).",
    )
    return parser.parse_args()


def prepare_dataset(total_tokens: int, val_ratio: float = VAL_RATIO):
    if total_tokens <= 0:
        raise ValueError("total_tokens must be positive.")
    if not (0.0 < val_ratio < 0.5):
        raise ValueError("val_ratio must be in (0, 0.5).")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = get_tokenizer()
    eos_id = tok.eos_token_id

    active_sources = []
    for source in SOURCES:
        source_path = RAW_DIR / source["folder"]
        files = discover_files(source_path)

        if files:
            active_sources.append({
                **source,
                "path": source_path,
                "files": files,
            })
        else:
            print(f"Skipping empty source: {source['name']} ({source_path})")

    if not active_sources:
        raise FileNotFoundError(f"No supported files found under {RAW_DIR}")

    if not any(s["language"] == "ru" for s in active_sources):
        raise RuntimeError("No Russian sources found.")

    has_english = any(s["language"] == "en" for s in active_sources)
    if not has_english:
        print("WARNING: English replay source is missing.")

    weight_sum = sum(float(s["weight"]) for s in active_sources)
    if weight_sum <= 0:
        raise ValueError("Invalid source weights.")

    remaining_tokens = total_tokens
    for index, source in enumerate(active_sources):
        source["weight_normalized"] = float(source["weight"]) / weight_sum
        if index == len(active_sources) - 1:
            source["quota"] = remaining_tokens
        else:
            source["quota"] = int(total_tokens * source["weight_normalized"])
            remaining_tokens -= source["quota"]

    print(f"\nTarget total tokens: {total_tokens:,} (val_ratio={val_ratio:.2%})")
    print("Active distribution:")
    for source in active_sources:
        print(
            f"  {source['name']:12s} "
            f"{source['weight_normalized']:.1%} "
            f"{source['quota']:,} tokens"
        )

    for path in (TRAIN_BIN, VAL_BIN, VAL_EN_BIN, DEDUP_DB):
        path.unlink(missing_ok=True)

    rejection_counts = Counter()
    source_report = {}

    total_seen = 0
    total_kept = 0
    total_train = 0
    total_val_ru = 0
    total_val_en = 0

    dedup = Deduplicator(DEDUP_DB)

    try:
        with (
            open(TRAIN_BIN, "wb") as train_file,
            open(VAL_BIN, "wb") as val_file,
            open(VAL_EN_BIN, "wb") as val_en_file,
        ):
            for source in active_sources:
                name = source["name"]
                quota = source["quota"]

                seen = 0
                kept = 0
                written = 0
                train_count = 0
                val_count = 0

                text_batch = []
                hash_batch = []

                print(f"\n--- Processing {name} ---")

                def flush_batch():
                    nonlocal kept, written, train_count, val_count
                    nonlocal total_kept, total_train, total_val_ru, total_val_en

                    if not text_batch:
                        return

                    token_batches = tokenize_documents(text_batch)

                    for token_ids, digest in zip(token_batches, hash_batch):
                        remaining = quota - written
                        if remaining <= 1:
                            break

                        if len(token_ids) < 2:
                            rejection_counts["too_few_tokens"] += 1
                            continue

                        usable = min(
                            len(token_ids),
                            MAX_TOKENS_PER_DOCUMENT,
                            remaining - 1,
                        )
                        if usable < 2:
                            continue

                        ids = token_ids[:usable] + [eos_id]
                        array = np.asarray(ids, dtype=TOKEN_DTYPE)
                        is_val = is_validation_document(digest, val_ratio)

                        if source["language"] == "en":
                            if is_val:
                                array.tofile(val_en_file)
                                val_count += len(array)
                                total_val_en += len(array)
                            else:
                                array.tofile(train_file)
                                train_count += len(array)
                                total_train += len(array)
                        else:
                            if is_val:
                                array.tofile(val_file)
                                val_count += len(array)
                                total_val_ru += len(array)
                            else:
                                array.tofile(train_file)
                                train_count += len(array)
                                total_train += len(array)

                        written += len(array)
                        kept += 1
                        total_kept += 1

                    text_batch.clear()
                    hash_batch.clear()

                for raw in iter_source_documents(source):
                    if written >= quota:
                        break

                    seen += 1
                    total_seen += 1

                    text = clean_text(raw)
                    if not text:
                        rejection_counts["empty_after_cleaning"] += 1
                        continue

                    good, reason = is_good_document(text, source)
                    if not good:
                        rejection_counts[reason] += 1
                        continue

                    unique, digest = dedup.add_if_new(text)
                    if not unique:
                        rejection_counts["duplicate"] += 1
                        continue

                    text_batch.append(text)
                    hash_batch.append(digest)

                    if len(text_batch) >= TOKENIZE_BATCH_SIZE:
                        flush_batch()

                    if seen % PRINT_EVERY_DOCUMENTS == 0:
                        print(
                            f"Seen={seen:,} | "
                            f"Kept={kept:,} | "
                            f"Tokens={written:,}/{quota:,}"
                        )

                flush_batch()

                source_report[name] = {
                    "language": source["language"],
                    "target_share": source["weight_normalized"],
                    "target_tokens": quota,
                    "actual_tokens": written,
                    "train_tokens": train_count,
                    "validation_tokens": val_count,
                    "documents_seen": seen,
                    "documents_kept": kept,
                    "quota_fulfillment": written / max(1, quota),
                }

                print(f"Finished {name}: {written:,}/{quota:,} tokens")

    finally:
        dedup.close()
        DEDUP_DB.unlink(missing_ok=True)

    # Не оставляем пустой файл val_en.bin (иначе memmap упадёт при обучении).
    if total_val_en == 0:
        VAL_EN_BIN.unlink(missing_ok=True)

    actual_total = total_train + total_val_ru + total_val_en
    step_info = estimate_training_steps(total_train)
    block_size = step_info["block_size"] if step_info else 1024

    report = {
        "model": MODEL_NAME,
        "vocabulary_size": len(tok),
        "eos_token_id": eos_id,
        "binary_dtype": "uint32",
        "target_tokens": total_tokens,
        "actual_tokens": actual_total,
        "train_tokens": total_train,
        "validation_ru_tokens": total_val_ru,
        "validation_en_tokens": total_val_en,
        "validation_ratio": val_ratio,
        "documents_seen": total_seen,
        "documents_kept": total_kept,
        "sources": source_report,
        "rejected": dict(rejection_counts),
        "training_step_estimate": step_info,
        "notes": [
            "train.bin contains Russian data and English replay.",
            "val.bin contains Russian validation only.",
            "val_en.bin contains English validation only (removed if 0 tokens).",
            "All binary files use uint32.",
            "Deduplication is global across sources.",
            "Missing sources are automatically renormalized.",
        ],
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("DATASET READY")
    print("=" * 60)
    print(f"Train tokens:      {total_train:,}")
    print(f"Russian val:       {total_val_ru:,}")
    print(f"English val:       {total_val_en:,}")
    print(f"Total tokens:      {actual_total:,}")
    print(f"Documents kept:    {total_kept:,}")

    if total_val_ru <= block_size:
        print(
            f"\nWARNING: val.bin has {total_val_ru} tokens (<= BLOCK_SIZE={block_size}). "
            "main.py will refuse to train; increase --tokens or --val-ratio."
        )
    if 0 < total_val_en <= block_size:
        print(
            f"\nWARNING: val_en.bin has {total_val_en} tokens (<= BLOCK_SIZE={block_size}). "
            "main.py will skip val_en automatically."
        )

    print("\nActual source shares:")
    for name, stats in source_report.items():
        actual_share = stats["actual_tokens"] / max(1, actual_total)
        print(
            f"  {name:12s} "
            f"target={stats['target_share']:.1%} "
            f"actual={actual_share:.1%} "
            f"quota={stats['quota_fulfillment']:.1%}"
        )

    print("\nRejected:")
    for reason, count in rejection_counts.most_common():
        print(f"  {reason:25s} {count:,}")

    if step_info:
        print("\nTraining step estimate (from config.py):")
        print("  Tokens per optimizer step:", f"{step_info['tokens_per_optimizer_step']:,}")
        print("  Steps per epoch:          ", step_info["steps_per_epoch"])
        print("  Steps for 2 epochs:       ", step_info["steps_for_2_epochs"])
        print("  Steps for 3 epochs:       ", step_info["steps_for_3_epochs"])
        cfg_steps = step_info.get("configured_max_steps")
        if isinstance(cfg_steps, int) and total_train > 0:
            raw_steps_per_epoch = total_train / step_info["tokens_per_optimizer_step"]
            est_epochs = cfg_steps / raw_steps_per_epoch
            print(f"  Current config MAX_STEPS:  {cfg_steps} (~{est_epochs:.2f} epochs)")
            if est_epochs > 4.0:
                print(
                    f"  WARNING: config.py MAX_STEPS={cfg_steps} is too large for {total_train:,} tokens! "
                    f"Recommended for 1–3 epochs: {step_info['steps_for_1_epoch']}..{step_info['steps_for_3_epochs']}."
                )

    print("\nOutput files:")
    print(" ", TRAIN_BIN)
    print(" ", VAL_BIN)
    if VAL_EN_BIN.exists():
        print(" ", VAL_EN_BIN)
    print(" ", REPORT_PATH)


def main():
    args = parse_args()
    total_tokens = args.tokens if args.tokens is not None else PRESET_TOTAL_TOKENS[args.preset]
    prepare_dataset(total_tokens=total_tokens, val_ratio=args.val_ratio)


if __name__ == "__main__":
    main()