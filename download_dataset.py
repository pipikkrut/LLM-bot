"""
Download a balanced Russian + English replay corpus from Hugging Face.

The script DOES NOT download whole datasets. It streams records and stops
when each source reaches its character quota.

deepvk/cultura_ru_edu is read directly from Parquet shards via PyArrow + HfFileSystem
(bypassing datasets(..., streaming=True)).

Output matches prepare_data.py:
    data/raw/web/fineweb2_ru.jsonl
    data/raw/dialogs/taiga_social.jsonl
    data/raw/dialogs/russian_dialogues.jsonl
    data/raw/prose/taiga_proza.jsonl
    data/raw/education/cultura_ru_edu.jsonl
    data/raw/wikipedia/wikipedia_ru.jsonl
    data/raw/english/fineweb_edu_en.jsonl

Run:
    python download_dataset.py --preset test
    python download_dataset.py --preset medium
    python download_dataset.py --preset full
    python download_dataset.py --preset full --only cultura_ru_edu
    python download_dataset.py --preset full --skip-existing

Install:
    python -m pip install -U datasets pyarrow huggingface_hub

Then run:
    python prepare_data.py --preset test
"""

import argparse
import fnmatch
import json
import random
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, HfFileSystem


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
REPORT_PATH = RAW_DIR / "download_report.json"

# Пресеты скачивания с запасом ~1.6–2.0x на отсев при чистке и дедупликации.
# В среднем ~3 символа русского/английского текста ≈ 1 токен Qwen3.
PRESET_TARGET_CHARS = {
    "test": 15_000_000,         # -> ~3M токенов после prepare_data.py (проверка пайплайна)
    "medium": 250_000_000,      # -> ~50M токенов после prepare_data.py
    "full": 2_500_000_000,      # -> ~500M+ токенов после prepare_data.py
}

DEFAULT_PRESET = "test"

# Состав и веса совпадают со смесью в prepare_data.py:
#   45% web, 20% dialogs, 12% prose, 10% education, 5% wikipedia, 8% english.
# Примечание: Den4ikAI/russian_dialogues содержит живые Q&A из Telegram/Mail.ru,
# но не модерировался (встречается сленг и мат). При желании уберите его или
# поставьте "enabled": False и отдайте весь вес 0.20 источнику taiga_social.
SOURCES = [
    {
        "name": "fineweb2_ru",
        "reader": "datasets",
        "dataset_id": "HuggingFaceFW/fineweb-2",
        "config": "rus_Cyrl",
        "split": "train",
        "folder": "web",
        "language": "ru",
        "weight": 0.45,
        "min_chars": 150,
        "min_letters": 60,
        "license": "odc-by",
    },
    {
        "name": "taiga_social",
        "reader": "datasets",
        "dataset_id": "cointegrated/taiga_stripped_rest",
        "config": None,
        "split": "social",
        "folder": "dialogs",
        "language": "ru",
        "weight": 0.15,
        "min_chars": 30,
        "min_letters": 12,
        "license": "cc-by-sa-3.0",
    },
    {
        "name": "russian_dialogues",
        "reader": "datasets",
        "dataset_id": "Den4ikAI/russian_dialogues",
        "config": None,
        "split": "train",
        "folder": "dialogs",
        "language": "ru",
        "weight": 0.05,
        "min_chars": 20,
        "min_letters": 8,
        "required_equals": {"relevance": 1},  # в датасете ~50% строк имеют relevance=0 (случайные пары)
        "license": "mit",
    },
    {
        "name": "taiga_proza",
        "reader": "datasets",
        "dataset_id": "cointegrated/taiga_stripped_proza",
        "config": None,
        "split": "train",
        "folder": "prose",
        "language": "ru",
        "weight": 0.12,
        "min_chars": 120,
        "min_letters": 45,
        "license": "cc-by-sa-3.0",
    },
    {
        "name": "cultura_ru_edu",
        "reader": "pyarrow",  # читаем напрямую из Parquet через PyArrow + HfFileSystem
        "dataset_id": "deepvk/cultura_ru_edu",
        "parquet_glob": "data/train-*.parquet",
        "text_column": "text",
        "config": None,
        "split": "train",
        "folder": "education",
        "language": "ru",
        "weight": 0.10,
        "min_chars": 150,
        "min_letters": 60,
        "license": "apache-2.0",
    },
    {
        "name": "wikipedia_ru",
        "reader": "datasets",
        "dataset_id": "wikimedia/wikipedia",
        "config": "20231101.ru",
        "split": "train",
        "folder": "wikipedia",
        "language": "ru",
        "weight": 0.05,
        "min_chars": 150,
        "min_letters": 60,
        "license": "cc-by-sa-3.0",
    },
    {
        "name": "fineweb_edu_en",
        "reader": "datasets",
        "dataset_id": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "folder": "english",
        "language": "en",
        "weight": 0.08,
        "min_chars": 120,
        "min_letters": 45,
        "license": "odc-by",
    },
    # Опциональный корпус (если всё же нужен технический срез, раскомментируйте — не более 5%):
    # {
    #     "name": "ru_text_corpus",
    #     "reader": "datasets",
    #     "dataset_id": "PotatoHD/ru-text-corpus",  # содержит FineWeb-2, Wiki, Habr, Pikabu, SO; лицензия mixed/other
    #     "config": None,
    #     "split": "train",
    #     "folder": "technical",
    #     "language": "ru",
    #     "weight": 0.05,
    #     "min_chars": 150,
    #     "min_letters": 60,
    #     "license": "other",
    # },
]

# Небольшой буфер перемешивания (1_000 безопасно даже на длинных романах из taiga_proza).
SHUFFLE_BUFFER = 1_000
RANDOM_SEED = 1337

# Настройки прямого чтения Parquet через PyArrow.
PYARROW_BATCH_SIZE = 128
PYARROW_BLOCK_SIZE = 4 * 1024 * 1024  # 4 MiB для fsspec/HfFileSystem
PYARROW_LIST_RETRIES = 5
PYARROW_MAX_RETRIES = 5

# Обрезка документов синхронизирована с prepare_data.py (не режем длинные тексты на 20k).
MAX_DOCUMENT_CHARS = 100_000
MIN_CYRILLIC_RATIO = 0.25
MIN_LATIN_RATIO = 0.55

# Высокий потолок сканирования, чтобы крупная загрузка (миллиарды символов) не упиралась в 100k.
DEFAULT_MAX_SCANNED_PER_SOURCE = 20_000_000

OVERWRITE_EXISTING = True

TEXT_KEYS = ("text", "content", "document", "article", "body")
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
LATIN_RE = re.compile(r"[A-Za-z]")
LETTER_RE = re.compile(r"[A-Za-zА-Яа-яЁё]")


# ============================================================
# HELPERS
# ============================================================

def extract_record_text(row, source):
    if not isinstance(row, dict):
        return None

    required = source.get("required_equals")
    if required:
        for key, expected in required.items():
            if row.get(key) != expected:
                return None

    preferred_col = source.get("text_column")
    keys = ((preferred_col,) + TEXT_KEYS) if preferred_col else TEXT_KEYS

    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list):
            parts = [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
            if parts:
                return "\n".join(parts)

    question = row.get("question")
    answer = row.get("answer")
    if isinstance(question, str) and isinstance(answer, str):
        q = question.strip()
        a = answer.strip()
        if q and a:
            return f"— {q}\n— {a}"

    return None


def looks_like_target_language(text, source):
    letters = LETTER_RE.findall(text)
    if len(letters) < source.get("min_letters", 50):
        return False

    if source["language"] == "en":
        latin = len(LATIN_RE.findall(text))
        return latin / len(letters) >= MIN_LATIN_RATIO

    cyrillic = len(CYRILLIC_RE.findall(text))
    return cyrillic / len(letters) >= MIN_CYRILLIC_RATIO


def buffered_shuffle(records, seed, buffer_size):
    try:
        if not buffer_size or buffer_size <= 1:
            yield from records
            return

        rng = random.Random(seed)
        buf = []
        for item in records:
            if len(buf) < buffer_size:
                buf.append(item)
            else:
                idx = rng.randrange(buffer_size)
                yield buf[idx]
                buf[idx] = item

        rng.shuffle(buf)
        yield from buf
    finally:
        if hasattr(records, "close"):
            records.close()


def list_parquet_files(repo_id, pattern):
    prefix = pattern.split("*", 1)[0]
    if "/" in prefix:
        path_in_repo = prefix.rsplit("/", 1)[0] or None
        remainder = pattern[len(path_in_repo) + 1:] if path_in_repo else pattern
    else:
        path_in_repo = None
        remainder = pattern
    recursive = ("**" in remainder) or ("/" in remainder)

    last_exc = None
    for attempt in range(1, PYARROW_LIST_RETRIES + 1):
        try:
            api = HfApi()
            entries = api.list_repo_tree(
                repo_id=repo_id,
                repo_type="dataset",
                path_in_repo=path_in_repo,
                recursive=recursive,
            )
            paths = []
            for entry in entries:
                if getattr(entry, "size", None) is None and not hasattr(entry, "rfilename"):
                    continue
                rel_path = getattr(entry, "rfilename", None) or getattr(entry, "path", "")
                if rel_path and fnmatch.fnmatch(rel_path, pattern):
                    paths.append(rel_path)
            return sorted(paths)
        except Exception as exc:
            last_exc = exc
            if attempt >= PYARROW_LIST_RETRIES:
                break
            wait_s = min(30, 2 ** attempt)
            print(
                f"Retrying repo listing for {repo_id} "
                f"({attempt}/{PYARROW_LIST_RETRIES}) in {wait_s}s: {exc}"
            )
            time.sleep(wait_s)

    raise last_exc


def iter_pyarrow_parquet_records(source):
    repo_id = source["dataset_id"]
    pattern = source.get("parquet_glob", "*.parquet")

    print(f"Listing Parquet files in {repo_id} [{pattern}] via PyArrow + HfFileSystem...")
    parquet_files = list_parquet_files(repo_id, pattern)

    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files matching '{pattern}' found in dataset '{repo_id}'."
        )

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(parquet_files)
    print(f"Found {len(parquet_files)} Parquet shard(s); streaming batches via PyArrow...")

    preferred_col = source.get("text_column")

    def raw_records():
        for rel_path in parquet_files:
            hub_path = f"datasets/{repo_id}/{rel_path}"
            rg_indices = None
            completed_rgs = set()

            for attempt in range(1, PYARROW_MAX_RETRIES + 1):
                try:
                    # skip_instance_cache=True гарантирует свежую HTTP-сессию при повторе
                    fs = HfFileSystem(skip_instance_cache=True)
                    with fs.open(hub_path, "rb", block_size=PYARROW_BLOCK_SIZE) as fh:
                        pf = pq.ParquetFile(fh)
                        schema_cols = list(pf.schema_arrow.names)

                        if preferred_col and preferred_col in schema_cols:
                            cols = [preferred_col]
                        else:
                            cols = [c for c in TEXT_KEYS if c in schema_cols][:1]
                            if not cols:
                                cols = schema_cols

                        if rg_indices is None:
                            rg_indices = list(range(pf.num_row_groups))
                            rng.shuffle(rg_indices)

                        for rg_idx in rg_indices:
                            if rg_idx in completed_rgs:
                                continue
                            # use_threads=False обязателен для одиночного потока HfFileSystem
                            for batch in pf.iter_batches(
                                batch_size=PYARROW_BATCH_SIZE,
                                row_groups=[rg_idx],
                                columns=cols,
                                use_threads=False,
                            ):
                                for row in batch.to_pylist():
                                    yield row
                            completed_rgs.add(rg_idx)
                    break
                except GeneratorExit:
                    return
                except Exception as exc:
                    if attempt >= PYARROW_MAX_RETRIES:
                        print(f"WARNING: failed shard {rel_path} after {attempt} attempts: {exc}")
                        break
                    wait_s = min(30, 2 ** attempt)
                    print(
                        f"Retrying {rel_path} ({attempt}/{PYARROW_MAX_RETRIES}) "
                        f"in {wait_s}s after error: {exc}"
                    )
                    time.sleep(wait_s)

    return buffered_shuffle(raw_records(), RANDOM_SEED, SHUFFLE_BUFFER)


def create_stream(source):
    reader = source.get("reader", "datasets")
    if reader == "pyarrow":
        return iter_pyarrow_parquet_records(source)

    kwargs = {
        "path": source["dataset_id"],
        "split": source["split"],
        "streaming": True,
    }

    if source.get("config"):
        kwargs["name"] = source["config"]

    print(
        f"Connecting to {source['dataset_id']}"
        + (f" [{source['config']}]" if source.get("config") else "")
        + f" (split={source['split']})"
    )

    dataset = load_dataset(**kwargs)

    if SHUFFLE_BUFFER and SHUFFLE_BUFFER > 1:
        dataset = dataset.shuffle(
            seed=RANDOM_SEED,
            buffer_size=SHUFFLE_BUFFER,
        )

    return dataset


def get_output_file(source):
    return RAW_DIR / source["folder"] / f"{source['name']}.jsonl"


def download_source(source, target_chars, max_scanned):
    output_file = get_output_file(source)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if output_file.exists() and not OVERWRITE_EXISTING:
        raise FileExistsError(
            f"{output_file} already exists. Set OVERWRITE_EXISTING=True "
            "or remove the old file."
        )

    if output_file.exists():
        output_file.unlink()

    min_chars = source.get("min_chars", 150)

    print("\n" + "=" * 68)
    print(f"Source:  {source['name']} -> folder={source['folder']} ({source['language']})")
    print(
        f"Dataset: {source['dataset_id']} "
        f"(reader={source.get('reader', 'datasets')}, license={source.get('license', 'unknown')})"
    )
    print(f"Target:  {target_chars:,} characters")
    print(f"Output:  {output_file}")
    print("=" * 68)

    started = time.time()
    scanned = 0
    saved_docs = 0
    saved_chars = 0
    rejected_short_or_filtered = 0
    rejected_language = 0

    stream = create_stream(source)

    try:
        with open(output_file, "w", encoding="utf-8", newline="\n") as f:
            for row in stream:
                scanned += 1

                text = extract_record_text(row, source)
                if not text:
                    rejected_short_or_filtered += 1
                    continue

                text = text.strip()

                if len(text) < min_chars:
                    rejected_short_or_filtered += 1
                    continue

                if len(text) > MAX_DOCUMENT_CHARS:
                    text = text[:MAX_DOCUMENT_CHARS]

                if not looks_like_target_language(text, source):
                    rejected_language += 1
                    continue

                record = {
                    "text": text,
                    "source_dataset": source["dataset_id"],
                    "language": source["language"],
                }

                original_src = row.get("src") or row.get("file")
                if isinstance(original_src, str) and original_src:
                    record["source_subtype"] = original_src

                f.write(json.dumps(record, ensure_ascii=False) + "\n")

                saved_docs += 1
                saved_chars += len(text)

                if saved_docs % 1_000 == 0:
                    f.flush()
                    elapsed = max(time.time() - started, 0.001)
                    print(
                        f"Saved: {saved_docs:,} docs | "
                        f"{saved_chars:,}/{target_chars:,} chars | "
                        f"{saved_chars / elapsed:,.0f} chars/s"
                    )

                if saved_chars >= target_chars:
                    break

                if max_scanned and scanned >= max_scanned:
                    print("Reached scan safety limit for this source.")
                    break
    finally:
        if hasattr(stream, "close"):
            stream.close()

    elapsed = time.time() - started

    result = {
        "dataset_id": source["dataset_id"],
        "reader": source.get("reader", "datasets"),
        "config": source.get("config"),
        "split": source["split"],
        "folder": source["folder"],
        "language": source["language"],
        "license": source.get("license", "unknown"),
        "output": str(output_file),
        "target_chars": target_chars,
        "saved_chars": saved_chars,
        "saved_documents": saved_docs,
        "scanned_documents": scanned,
        "rejected_short_missing_or_filtered": rejected_short_or_filtered,
        "rejected_language": rejected_language,
        "elapsed_seconds": round(elapsed, 2),
        "target_fulfillment": (
            saved_chars / target_chars if target_chars else 0
        ),
    }

    print(
        f"\nCompleted {source['name']}: "
        f"{saved_docs:,} documents, {saved_chars:,} chars "
        f"in {elapsed:.1f}s"
    )

    if saved_chars < target_chars:
        print(
            "WARNING: source did not reach its character quota. "
            "prepare_data.py will report the actual distribution."
        )

    return result


# ============================================================
# MAIN
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Stream-download balanced Russian + English replay corpus from Hugging Face."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_TARGET_CHARS.keys()),
        default=DEFAULT_PRESET,
        help="Target scale preset (default: test).",
    )
    parser.add_argument(
        "--chars",
        type=int,
        default=None,
        help="Custom total target characters (overrides --preset).",
    )
    parser.add_argument(
        "--max-scan",
        type=int,
        default=DEFAULT_MAX_SCANNED_PER_SOURCE,
        help="Safety limit on scanned records per source (0 = unlimited).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Download only specific source name(s), e.g. --only cultura_ru_edu.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip sources whose output .jsonl file already exists and is non-empty.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(RANDOM_SEED)

    total_target_chars = args.chars if args.chars is not None else PRESET_TARGET_CHARS[args.preset]
    if total_target_chars <= 0:
        raise ValueError("Target characters must be positive.")

    active_sources = [s for s in SOURCES if s.get("enabled", True)]
    weight_sum = sum(float(s["weight"]) for s in active_sources)
    if weight_sum <= 0:
        raise ValueError("Source weights must be positive.")

    valid_names = {s["name"] for s in active_sources}
    if args.only:
        unknown = [name for name in args.only if name not in valid_names]
        if unknown:
            raise ValueError(
                f"Unknown source(s): {', '.join(unknown)}. "
                f"Available: {', '.join(sorted(valid_names))}"
            )

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"Target total: {total_target_chars:,} chars "
        f"(preset={args.preset if args.chars is None else 'custom'})"
    )

    # При --only или --skip-existing сохраняем статистику уже скачанных источников из прошлого отчёта.
    results = {}
    errors = {}
    partial_mode = bool(args.only or args.skip_existing)
    if partial_mode and REPORT_PATH.exists():
        try:
            prev_report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            results = dict(prev_report.get("sources", {}))
            errors = dict(prev_report.get("errors", {}))
        except Exception:
            results, errors = {}, {}

    for source in active_sources:
        name = source["name"]
        if args.only and name not in args.only:
            continue

        out_file = get_output_file(source)
        if args.skip_existing and out_file.exists() and out_file.stat().st_size > 0:
            print(f"Skipping existing: {name} ({out_file})")
            continue

        # Квоту считаем от полного weight_sum, чтобы при --only источник получил свою долю, а не 100%.
        target = int(
            total_target_chars *
            float(source["weight"]) /
            weight_sum
        )

        try:
            results[name] = download_source(
                source,
                target,
                args.max_scan,
            )
            errors.pop(name, None)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            print(
                f"\nERROR downloading {name}: "
                f"{type(exc).__name__}: {exc}"
            )
            print("Continuing with the other sources...")

    actual_total = sum(item["saved_chars"] for item in results.values())

    report = {
        "preset": args.preset if args.chars is None else "custom",
        "target_total_characters": total_target_chars,
        "actual_total_characters": actual_total,
        "sources": results,
        "errors": errors,
        "notes": [
            "This is a streamed sample, not a full dataset download.",
            "cultura_ru_edu is streamed directly from Parquet shards via PyArrow + HfFileSystem.",
            "Character proportions are approximate; prepare_data.py enforces source quotas by actual Qwen3 tokens.",
            f"Run: python prepare_data.py --preset {args.preset}",
        ],
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("DOWNLOAD SUMMARY")
    print("=" * 68)

    for name, item in results.items():
        share = item["saved_chars"] / max(1, actual_total)
        print(
            f"{name:18s} "
            f"[{item['folder']:9s}] "
            f"{item['saved_chars']:>12,} chars "
            f"({share:5.1%} actual share)"
        )

    if errors:
        print("\nSources with errors:")
        for name, error in errors.items():
            print(f"  {name}: {error}")

    print(f"\nTotal: {actual_total:,} characters")
    print(f"Report: {REPORT_PATH}")

    if actual_total == 0:
        raise RuntimeError(
            "No data downloaded. Check your internet connection, "
            "dataset availability, and the error messages above."
        )

    print("\nNext command:")
    if args.chars is None:
        print(f"python prepare_data.py --preset {args.preset}")
    else:
        print("python prepare_data.py --tokens <TARGET_TOKENS>")


if __name__ == "__main__":
    main()