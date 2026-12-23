# Конфиг LoRA-дообучения (main_lora.py). Данные готовит prepare_sft.py (те же, что для main_sft.py).
# База заморожена (fp16 на T4 / bf16 на Ampere+), обучаются только маленькие адаптеры: влезает модель 1.7B-4B на 2xT4.
CONFIG = {
    # ---------- модель и данные ----------
    # БАЗОВАЯ модель (не результат SFT): токенизатор Qwen3 тот же, что у 0.6B, поэтому val loss сопоставим с полным SFT.
    # Для пилота: "Qwen/Qwen3-1.7B-Base" (нужен интернет в Kaggle) или путь к папке/датасету с этой моделью.
    "MODEL_NAME": "Qwen/Qwen3-1.7B-Base",
    "DATA_DIR": "data/sft_blend",         # ждёт {train,val}_ids.bin, _mask.bin, _index.npy из prepare_sft.py
    "CKPT_DIR": "checkpoints_lora",       # отдельная папка: best/ = адаптер, ckpt_last.pt = адаптер + оптимизатор + шаг
    "BLOCK_SIZE": 1024,                   # макс. длина примера = --max-tokens в prepare_sft.py; более длинные пропускаются
    "GRAD_CHECKPOINT": False,             # True экономит память ценой скорости (~+30% времени); для 4B нужен True
    "BASE_DTYPE": "auto",                 # "auto": fp16 на T4, bf16 на Ampere+, fp32 на CPU; можно "fp16" / "bf16" / "fp32"

    # ---------- LoRA ----------
    "LORA_R": 32,                         # ранг; больше = больше ёмкость и память (16-64 разумно; данных мало, 32 хватает)
    "LORA_ALPHA": 64,                     # вклад адаптера масштабируется на ALPHA / R (здесь 2.0)
    "LORA_DROPOUT": 0.05,
    "LORA_TARGETS": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "LORA_RSLORA": False,                 # True: масштаб ALPHA / sqrt(R), стабильнее при больших R

    # ---------- батч ----------
    "BATCH_SIZE": 2,                      # примеров в микробатче на одну GPU (OOM: 1 и GRAD_CHECKPOINT = True)
    "GRAD_ACCUM": 32,                     # микробатчей на шаг (на все GPU вместе, делится на число GPU): 2 * 32 = 64 примера на шаг
    "EPOCHS": 3,                          # best/ выбирается по val loss, поэтому лишняя эпоха не испортит результат
    "MAX_STEPS": None,                    # None = посчитать из EPOCHS; число = принудительный предел шагов

    # ---------- оптимизация ----------
    "LEARNING_RATE": 1e-4,                # для LoRA на порядок выше, чем для полного дообучения (там 5e-6 .. 2e-5); диапазон 5e-5 .. 2e-4
    "MIN_LR_RATIO": 0.1,
    "WARMUP_STEPS": 20,
    "WEIGHT_DECAY": 0.0,                  # у адаптеров затухание весов обычно не нужно
    "LOSS_CHUNK_TOKENS": 1024,            # lm_head считается только на целевых токенах и кусками по стольку токенов (OOM на 4B: 512)
    "SEED": 1337,

    # ---------- оценка и лимиты ----------
    "EVALS_PER_EPOCH": 4,
    "EVAL_MAX_EXAMPLES": 2000,            # val считается на фиксированных примерах: числа между оценками сопоставимы
    "EVAL_BATCH_SIZE": 8,
    # Контроль забывания: loss на обычном тексте (окна фиксированы). Файлы из prepare_data.py; нет файла = набор пропускается
    "GENERAL_VAL": {"ru": "data/val.bin", "en": "data/val_en.bin"},
    "GENERAL_EVAL_WINDOWS": 64,
    "GENERAL_EVAL_BLOCK": 512,
    "SAMPLES_PER_EVAL": 3,                # сколько ответов модели показывать при каждой оценке
    "MAX_HOURS": 10,                      # лимит одной сессии Kaggle (0 = без лимита), с автосохранением
    "LOG_INTERVAL": 5,
}