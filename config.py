CONFIG = {
    # ---------- модель ----------
    "MODEL_NAME": "Qwen/Qwen3-0.6B-Base",  # в Kaggle-скрипте можно заменить на локальный /kaggle/input/...
    "BLOCK_SIZE": 512,
    "GRAD_CHECKPOINT": False,

    # ---------- обучение ----------
    # 4 * 512 * 64 = 131 072 токенов за шаг (совпадает с прошлой сессией)
    "BATCH_SIZE": 2,
    "GRAD_ACCUM": 128,
    "MAX_STEPS": 3800,
    "WARMUP_STEPS": 200,
    "LEARNING_RATE": 3e-5,
    "MIN_LR_RATIO": 0.1,
    "WEIGHT_DECAY": 0.1,
    "COMPILE": False,

    # ---------- память и время ----------
    "USE_8BIT_ADAM": True,                 # должен совпадать с прошлой сессией (AdamW8bit)
    "USE_CHUNKED_LOSS": True,
    "LOSS_CHUNK_TOKENS": 1024,             # режем на 2 куска без перегруза VRAM на BATCH_SIZE=4
    "MAX_HOURS": 10,                     # безопасный лимит под 12ч сессию Kaggle

    # ---------- оценка и логи ----------
    "EVAL_INTERVAL": 500,
    "EVAL_ITERS": 50,
    "LOG_INTERVAL": 5,
    "CKPT_DIR": "checkpoints",

    "EXTRA_VAL": {"en": "data/val_en.bin"},
}