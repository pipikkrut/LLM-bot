
import re
import matplotlib.pyplot as plt

LOG_FILE = "t.txt"

train_loss = {}
val_loss = {}
val_ru = {}
val_en = {}
ppl = {}
learning_rate = {}
tokens_per_sec = {}
remaining_time = {}

best_steps = []
generations = []

# Удаление префиксов Kaggle/Jupyter
def clean_line(line):
    return re.sub(
        r"^\s*[\d.]+s\s+\d+\s*",
        "",
        line
    ).strip()


def save(data, step, value):
    data[int(step)] = float(value)


with open(LOG_FILE, "r", encoding="utf-8") as f:
    lines = [clean_line(line) for line in f]


# =====================================
# ОБРАБОТКА МЕТРИК
# =====================================

for line in lines:

    # Шаг обучения
    step_match = re.search(r"шаг\s+(\d+)(?:/\d+)?", line)
    step = int(step_match.group(1)) if step_match else None

    if step is not None:

        # Train loss
        if "loss" in line and "val" not in line:
            m = re.search(r"\bloss\s+([\d.]+)", line)
            if m:
                save(train_loss, step, m.group(1))

        # Learning rate
        m = re.search(r"\blr\s+([\d.eE+-]+)", line)
        if m:
            save(learning_rate, step, m.group(1))

        # Tokens/sec
        m = re.search(r"([\d,]+)\s*ток/с", line)
        if m:
            tokens_per_sec[step] = float(
                m.group(1).replace(",", "")
            )

        # Remaining time
        m = re.search(r"осталось\s+~([\d.]+)\s*мин", line)
        if m:
            save(remaining_time, step, m.group(1))

    # Валидация, включая шаг 0
    if "val" in line or "ppl(val)" in line:

        # Определяем номер шага
        if "до обучения" in line:
            step = 0
        else:
            m = re.search(r"шаг\s+(\d+)", line)
            if not m:
                continue
            step = int(m.group(1))

        patterns = {
            "val": r"(?<![\w])val\s+([\d.]+)",
            "val_ru": r"(?<![\w])val_ru\s+([\d.]+)",
            "val_en": r"(?<![\w])val_en\s+([\d.]+)",
            "ppl": r"ppl\(val\)\s+([\d.]+)"
        }

        for name, pattern in patterns.items():
            m = re.search(pattern, line)

            if m:
                value = float(m.group(1))

                if name == "val":
                    val_loss[step] = value
                elif name == "val_ru":
                    val_ru[step] = value
                elif name == "val_en":
                    val_en[step] = value
                elif name == "ppl":
                    ppl[step] = value

        if "новый лучший" in line:
            best_steps.append(step)


# =====================================
# ОБРАБОТКА ПРИМЕРОВ ГЕНЕРАЦИИ
# =====================================

current = {}

labels = {
    "контекст:": "context",
    "модель:": "model",
    "эталон:": "target"
}

for line in lines:

    for prefix, key in labels.items():

        if line.startswith(prefix):

            value = line[len(prefix):].strip()
            current[key] = value

            # Когда собраны все три поля
            if len(current) == 3:
                example = (
                    current["context"],
                    current["model"],
                    current["target"]
                )

                generations.append(example)
                current = {}

            break

# Удаляем дубликаты, сохраняя порядок
unique_generations = []
seen = set()

for item in generations:
    if item not in seen:
        seen.add(item)
        unique_generations.append(item)

generations = unique_generations


# =====================================
# СТАТИСТИКА
# =====================================

datasets = {
    "Train Loss": train_loss,
    "Validation Loss": val_loss,
    "Validation RU": val_ru,
    "Validation EN": val_en,
    "Perplexity": ppl,
    "Learning Rate": learning_rate,
    "Tokens/sec": tokens_per_sec,
    "Remaining Time": remaining_time
}

print("\n========== LOG STATISTICS ==========")

for name, data in datasets.items():
    print(f"{name}: {len(data)} points")

print("\nBest steps:", sorted(set(best_steps)))

for name, data in [
    ("Validation", val_loss),
    ("Validation RU", val_ru),
    ("Validation EN", val_en),
    ("PPL", ppl)
]:
    if data:
        best_step = min(data, key=data.get)
        print(
            f"Best {name}: {data[best_step]:.4f} "
            f"at step {best_step}"
        )


# =====================================
# ВСЕ ШАГИ ВАЛИДАЦИИ
# =====================================

all_steps = sorted(
    set(val_loss) | set(val_ru) | set(val_en) | set(ppl)
)

print("\n========== VALIDATION ==========")

for step in all_steps:
    print(
        f"Step {step:4} | "
        f"val={val_loss.get(step, '-')}"
        f" | RU={val_ru.get(step, '-')}"
        f" | EN={val_en.get(step, '-')}"
        f" | PPL={ppl.get(step, '-')}"
    )


# =====================================
# ГРАФИКИ
# =====================================

def plot_graph(title, ylabel, series):
    plt.figure(figsize=(14, 6))

    for data, label, style in series:
        if data:
            steps = sorted(data)
            values = [data[s] for s in steps]

            plt.plot(
                steps,
                values,
                label=label,
                **style
            )

    plt.xlabel("Training step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


plot_graph("SFT — Training Loss", "Loss", [
    (train_loss, "Train Loss", {}),
    (val_loss, "Validation Loss", {"marker": "o"})
])

plot_graph("SFT — Validation RU / EN", "Loss", [
    (val_ru, "Validation RU", {"marker": "o"}),
    (val_en, "Validation EN", {"marker": "o"})
])

plot_graph("SFT — Perplexity", "PPL", [
    (ppl, "PPL", {"marker": "o"})
])

plot_graph("SFT — Learning Rate", "Learning Rate", [
    (learning_rate, "Learning Rate", {})
])

plot_graph("SFT — Training Speed", "Tokens/sec", [
    (tokens_per_sec, "Tokens/sec", {})
])

plot_graph("SFT — Remaining Time", "Minutes", [
    (remaining_time, "Remaining Time", {})
])


# =====================================
# ПРИМЕРЫ ГЕНЕРАЦИИ
# =====================================

print("\n========== GENERATION EXAMPLES ==========")

for i, (context, model, target) in enumerate(generations, 1):
    print(f"\n--- Example {i} ---")
    print("Context:", context)
    print("Model:  ", model)
    print("Target: ", target)

print("\nUnique generation examples:", len(generations))
