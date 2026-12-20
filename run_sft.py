import re
import time
import torch
import torch_directml
from transformers import AutoTokenizer, AutoModelForCausalLM

# Путь к скачанной папке checkpoints_sft/best
MODEL_PATH = "checkpoints"

DEFAULT_PERSONA = "-"   # "-" = общий стиль компании (режим blend)
DEFAULT_USER = "Аллах Великий"         # от чьего имени вы пишете по умолчанию
MAX_HISTORY_TURNS = 10        # сколько последних сообщений помнить в диалоге
MAX_CONTEXT_TOKENS = 850      # лимит промпта, чтобы вмещался в окно 1024

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

SYS_NAMED = (
    "Ты — {p}, участник дружеского чата. Пиши так, как написал бы {p}: его лексика, манера, "
    "длина сообщений, пунктуация и эмодзи. Если нужно несколько сообщений подряд, пиши каждое с новой строки. "
    "Остальные участники: {others}."
)
SYS_BLEND = (
    "Ты — участник дружеского чата. Пиши в манере этой компании: так, как обычно переписываются друзья. "
    "Если нужно несколько сообщений подряд, пиши каждое с новой строки. Участники чата: {others}."
)

SPEAKER_RE = re.compile(r"^([А-Яа-яЁёA-Za-z_][А-Яа-яЁёA-Za-z0-9_ ]{0,20})(?:\s*→\s*[^:]+)?:\s+(.+)$")

device = torch_directml.device()

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    local_files_only=True,
)
model.to(device)
model.eval()

im_end_id = tokenizer.convert_tokens_to_ids(IM_END)
eos_ids = [im_end_id] if (im_end_id is not None and im_end_id != tokenizer.unk_token_id) else []
if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos_ids:
    eos_ids.append(tokenizer.eos_token_id)
pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_ids[-1] if eos_ids else 0)

print("Model loaded on:", device)
print("Доступные персоны: Тимофей, Матя, Витсей, Саня, Аллах Великий, Шап, Сливки, - (общий стиль)")
print("Команды: /persona <имя или -> | /user <имя> | /reset | /exit\n")

persona = DEFAULT_PERSONA
user_name = DEFAULT_USER
history = []  # список (role, content)


def format_user_lines(raw_text: str, default_speaker: str) -> str:
    out_lines = []
    for part in raw_text.split("|"):
        ln = part.strip()
        if not ln:
            continue
        if SPEAKER_RE.match(ln):
            out_lines.append(ln)
        else:
            out_lines.append(f"{default_speaker}: {ln}")
    return "\n".join(out_lines)


def build_prompt(curr_persona: str, turns: list) -> str:
    names = []
    for role, content in turns:
        if role == "user":
            for ln in content.splitlines():
                m = SPEAKER_RE.match(ln)
                if m:
                    who = m.group(1).strip()
                    if who != curr_persona and who not in names:
                        names.append(who)
    others = ", ".join(names[:8]) or "—"
    if curr_persona == "-":
        system = SYS_BLEND.format(others=others)
    else:
        system = SYS_NAMED.format(p=curr_persona, others=others)

    parts = [f"{IM_START}system\n{system}{IM_END}"]
    for role, content in turns:
        parts.append(f"{IM_START}{role}\n{content}{IM_END}")
    parts.append(f"{IM_START}assistant\n")
    return "\n".join(parts)


while True:
    raw = input(f"[{user_name} -> {persona}]: ").strip()
    if not raw:
        continue

    if raw in ("/exit", "/quit"):
        break
    if raw == "/reset":
        history.clear()
        print("[История очищена]")
        continue
    if raw.startswith("/persona "):
        persona = raw.split(" ", 1)[1].strip() or "-"
        history.clear()
        print(f"[Персона: {persona}, история очищена]")
        continue
    if raw.startswith("/user "):
        user_name = raw.split(" ", 1)[1].strip() or DEFAULT_USER
        print(f"[Вы пишете от имени: {user_name}]")
        continue

    user_msg = format_user_lines(raw, user_name)
    if history and history[-1][0] == "user":
        history[-1] = ("user", history[-1][1] + "\n" + user_msg)
    else:
        history.append(("user", user_msg))

    if len(history) > MAX_HISTORY_TURNS:
        history = history[-MAX_HISTORY_TURNS:]

    # Если диалог стал длиннее MAX_CONTEXT_TOKENS — подрезаем самые старые реплики
    while len(history) > 1:
        prompt = build_prompt(persona, history)
        tok_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if tok_len <= MAX_CONTEXT_TOKENS:
            break
        history.pop(0)

    prompt = build_prompt(persona, history)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_len = inputs["input_ids"].shape[1]
    inputs = {k: v.to(device) for k, v in inputs.items()}

    start = time.time()

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.45,
            top_k=20,
            top_p=0.85,
            repetition_penalty=1.15,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
        )

    elapsed = max(time.time() - start, 1e-6)
    generated_ids = output[0, input_len:]
    reply = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    if reply:
        if history and history[-1][0] == "assistant":
            history[-1] = ("assistant", history[-1][1] + "\n" + reply)
        else:
            history.append(("assistant", reply))

    label = "Бот" if persona == "-" else persona
    print(f"{label}: {reply}")
    print(f"Скорость: {len(generated_ids) / elapsed:.2f} токенов/сек\n")