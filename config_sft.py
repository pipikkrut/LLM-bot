# Конфиг SFT-дообучения всех весов (main_sft.py). Данные готовит prepare_sft.py.
CONFIG = {
    # ---------- модель и данные ----------
    "MODEL_NAME": "checkpoints/best",     # результат CPT: папка Hugging Face (там же токенизатор); можно "Qwen/Qwen3-0.6B-Base"
    "DATA_DIR": "data/sft",               # ждёт {train,val}_ids.bin, _mask.bin, _index.npy из prepare_sft.py
    "CKPT_DIR": "checkpoints_sft",        # отдельная папка, чтобы не затереть чекпоинты CPT
    "BLOCK_SIZE": 1024,                   # макс. длина примера = --max-tokens в prepare_sft.py; более длинные пропускаются
    "GRAD_CHECKPOINT": True,             # True экономит память ценой скорости (если упёрлись в OOM)

    # ---------- батч ----------
    "BATCH_SIZE": 2,                      # примеров в микробатче на одну GPU (OOM: оставьте 1-2, GRAD_CHECKPOINT = True)
    "GRAD_ACCUM": 32,                     # микробатчей на шаг (на все GPU вместе, делится на число GPU): 2 * 32 = 64 примера на шаг
    "EPOCHS": 2,                          # проходов по данным; для небольших датасетов 2-3 достаточно
    "MAX_STEPS": None,                    # None = посчитать из EPOCHS; число = принудительный предел шагов

    # ---------- оптимизация ----------
    "LEARNING_RATE": 8e-6,                # полное дообучение 0.6B: 5e-6 .. 2e-5
    "MIN_LR_RATIO": 0.1,
    "WARMUP_STEPS": 20,
    "WEIGHT_DECAY": 0.01,
    "USE_8BIT_ADAM": True,
    "LOSS_CHUNK_TOKENS": 1024,            # lm_head считается только на целевых токенах и кусками по стольку токенов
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