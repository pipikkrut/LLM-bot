CONFIG = {
    # ---------- модель ----------
    # Размеры слоёв, словарь и т.д. берутся из самой предобученной модели,
    # поэтому VOCAB_SIZE / EMBEDDING_DIM / N_HEAD / N_LAYERS / DROPOUT больше не нужны.
    "MODEL_NAME": "Qwen/Qwen3-0.6B-Base",  # имя на Hugging Face или путь к локальной папке
    "BLOCK_SIZE": 512,                    # длина окна в токенах (модель умеет и больше, но дороже по памяти)
    "GRAD_CHECKPOINT": False,              # True = меньше VRAM, но примерно на 30% медленнее

    # ---------- обучение ----------
    # Токенов за шаг = BATCH_SIZE * BLOCK_SIZE * GRAD_ACCUM = 4 * 1024 * 32 = 131 072.
    # BATCH_SIZE — микро-батч на одну GPU. У Qwen словарь ~152k, поэтому логиты
    # занимают много памяти: при OOM уменьшайте BATCH_SIZE и во столько же раз
    # увеличивайте GRAD_ACCUM (или включайте GRAD_CHECKPOINT=True).
    "BATCH_SIZE": 2,
    "GRAD_ACCUM": 128,                      # при нескольких GPU должен делиться на их число

    # Ориентиры по объёму данных (эпох желательно не больше 2–3):
    #   1) Проверка пайплайна (--preset test, ~3M токенов -> ~23 шага/эпоха):
    #        MAX_STEPS = 20, WARMUP_STEPS = 3, EVAL_INTERVAL = 5, LOG_INTERVAL = 2
    #   2) Средний прогон (--preset medium, ~50M токенов -> ~375 шагов/эпоха, 2 эпохи):
    #        MAX_STEPS = 750, WARMUP_STEPS = 40, EVAL_INTERVAL = 150, LOG_INTERVAL = 25
    #      (30-50M токенов дают лишь слабую русификацию; заметный эффект — от сотен млн)
    #   3) Полноценное дообучение (--preset full, ~500M токенов -> ~3800 шагов/эпоха, 2 эпохи):
    #        MAX_STEPS = 7600, WARMUP_STEPS = 200, EVAL_INTERVAL = 500, LOG_INTERVAL = 50
    "MAX_STEPS": 3800,
    "WARMUP_STEPS": 200,
    "LEARNING_RATE": 3e-5,                 # для дообучения готовой модели LR в 10-20 раз меньше, чем с нуля
    "MIN_LR_RATIO": 0.1,
    "WEIGHT_DECAY": 0.1,
    "COMPILE": False,

    # ---------- оценка и логи ----------
    "EVAL_INTERVAL": 500,                    # при основном обучении ставьте 250-500 (чекпоинт ~7 ГБ)
    "EVAL_ITERS": 50,                      # для основного обучения можно увеличить до 50
    "LOG_INTERVAL": 1,
    "CKPT_DIR": "checkpoints",

    # Необязательные наборы для контроля забывания: если файл существует и содержит
    # больше BLOCK_SIZE токенов, на нём считается loss. data/val_en.bin создаётся
    # автоматически скриптом prepare_data.py при наличии данных в data/raw/english.
    "EXTRA_VAL": {"en": "data/val_en.bin"},

    "MAX_HOURS": 11,
}