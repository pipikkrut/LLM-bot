#!/usr/bin/env python3
"""
Подготовка SFT-датасета для бота из переписок друзей.

Форматы входа (определяются автоматически по содержимому .json):
  * Telegram Desktop: result.json (один чат или весь аккаунт)
  * DiscordChatExporter: .json
  * вывод clean_chats.py (tg_output.json, discord_output.json): список записей с chat_id и timestamp.
    Для такого входа в clean_chats.py лучше поставить KEEP_MEDIA_MESSAGES = True: фото и стикеры останутся в контексте.

Шаги:
  1) python prepare_sft.py --scan --input data/sft_raw
       счётчики по авторам и гистограмма пауз (для выбора --merge-gap), без текстов
  2) python prepare_sft.py --init-people data/sft_people.json --input data/sft_raw
       шаблон файла согласий; заполните alias и train (true = человек разрешил учить бота на его сообщениях)
  3) python prepare_sft.py --people data/sft_people.json --input data/sft_raw --tokenizer checkpoints/best

Без файла согласий скрипт не соберёт ни одного обучающего примера. Автор, которого нет в файле или у которого
train = false, попадает только в КОНТЕКСТ под обезличенным именем «Участник N», его реплики никогда не бывают целью.

Формат примера (роли стандартные, шаблон Qwen, без <think>):
  <|im_start|>system   Ты — Вася, участник дружеского чата... Остальные участники: ...<|im_end|>
  <|im_start|>user     Петя: привет\nМаша → Петя: ку\nПетя → тебе: го в катку?<|im_end|>   # реплики остальных, по строке на сообщение
  <|im_start|>assistant  ответ Васи, каждое сообщение с новой строки<|im_end|>
Loss считается только на последнем ответе ассистента (и на <|im_end|>), всё остальное замаскировано.
Режимы: named (в промпте имя друга), blend (без имени, усреднённый голос), both (смесь, доля named задаётся).

Пометки ответов: «Маша → Петя» значит, что Маша ответила (reply) на сообщение Пети; «→ тебе» значит ответ на сообщение
самого друга, для которого собран пример (в обоих режимах, имя в blend не раскрывается). Свои прошлые реплики друга идут
ролью assistant без пометок. Бот на инференсе должен собирать контекст в том же формате (отключить пометки: --no-reply-marks).

Склейка: сообщения одного автора подряд (между ними никто не писал) с паузой не больше --merge-gap секунд (по умолчанию 90)
образуют одну реплику. Если тот же автор пишет снова после большей паузы, это отдельная реплика: в контексте она
склеивается с предыдущей, но целью не бывает, чтобы промпт всегда заканчивался чужой репликой.

Выход (--out, по умолчанию data/sft):
  train.jsonl / val.jsonl           читаемые примеры (messages), для просмотра и для TRL/Axolotl
  {train,val}_ids.bin  uint32       токены всех примеров подряд
  {train,val}_mask.bin uint8        1 = считать loss на этом токене
  {train,val}_index.npy int64       границы примеров: пример i = [index[i], index[i+1])
  report.json                       статистика и предупреждения

Чтение в обучающем цикле:
  ids = np.memmap("data/sft/train_ids.bin", dtype=np.uint32, mode="r")
  mask = np.memmap("data/sft/train_mask.bin", dtype=np.uint8, mode="r")
  idx = np.load("data/sft/train_index.npy");  x = ids[idx[i]:idx[i+1]];  m = mask[idx[i]:idx[i+1]]

Файлы в --out содержат личные переписки (в обезличенном виде, но тексты остаются): не публикуйте их и не коммитьте.

Что вычищается из текста: ссылки, почты, телефоны, номера карт, IP, длинные токены/ключи, «пароль: ...», @упоминания и
<@id> Discord (друзья из файла согласий заменяются на алиас, остальные на [упоминание]). Имена и ники всех, кто идёт как
«Участник N» (нет в файле согласий или пустой alias), автоматически вычёркиваются из чужих сообщений по всем чатам
(отключается --no-auto-redact; окончания покрываются префиксом, например «Николая» -> […]). Прочие слова
(фамилии, адреса, названия мест и работы, клички) задаются через --redact-terms. Полной гарантии анонимности это не даёт:
просмотрите --preview и report.json перед обучением.
"""
import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

# ============================================================
# ПАРАМЕТРЫ ПО УМОЛЧАНИЮ (все переопределяются флагами)
# ============================================================
SESSION_GAP_MIN = 30        # пауза в чате, после которой начинается новая сессия
MERGE_GAP_SEC = 90          # сообщения одного автора подряд склеиваются в одну реплику, если пауза не больше
MAX_CONTEXT_TURNS = 12      # сколько реплик (смен автора) берём в контекст
MAX_TOKENS = 1024           # максимум токенов в примере вместе с системным промптом
MAX_TARGET_TOKENS = 256     # максимум токенов в целевом ответе
MAX_BURST_MSGS = 8          # максимум сообщений подряд в одном ответе
MAX_MSG_CHARS = 1500        # длиннее: считаем вставкой текста и выбрасываем
MIN_TARGETS_PER_AUTHOR = 300
WARN_TARGET_TOKENS = 1_000_000
NEWLINE_JOIN = " "          # перенос строки внутри одного сообщения заменяется на это (новая строка = новое сообщение)

IM_START, IM_END = "<|im_start|>", "<|im_end|>"

PH = {"link": "[ссылка]", "mail": "[почта]", "phone": "[телефон]", "num": "[номер]", "secret": "[секрет]",
      "ip": "[ip]", "mention": "[упоминание]", "redact": "[…]", "hidden": "[скрыто]"}
MEDIA = {"photo": "[фото]", "voice": "[голосовое]", "video": "[видео]", "note": "[кружок]", "gif": "[гиф]",
         "audio": "[аудио]", "file": "[файл]", "sticker": "[стикер]", "poll": "[опрос]", "place": "[место]",
         "contact": "[контакт]"}
PH_RE = re.compile("|".join([r"\[стикер [^\]]*\]"] +   # «[стикер 😂]» из clean_chats.py
                            [re.escape(p) for p in sorted(set(PH.values()) | set(MEDIA.values()), key=len, reverse=True)]))

SYS_NAMED = [
    "Ты — {p}, участник дружеского чата. Пиши так, как написал бы {p}: его лексика, манера, длина сообщений, "
    "пунктуация и эмодзи. Если нужно несколько сообщений подряд, пиши каждое с новой строки. Остальные участники: {others}.",
    "Это чат друзей. Ты отвечаешь от лица {p} и копируешь его стиль общения. Каждое отдельное сообщение — с новой строки. "
    "В чате также: {others}.",
    "Ты {p} в дружеском чате. Отвечай в его стиле. Остальные: {others}.",
]
SYS_BLEND = [
    "Ты — участник дружеского чата. Пиши в манере этой компании: так, как обычно переписываются друзья. "
    "Если нужно несколько сообщений подряд, пиши каждое с новой строки. Участники чата: {others}.",
    "Это чат друзей. Отвечай живо и неформально, как свой человек в компании. Каждое отдельное сообщение — с новой строки. "
    "В чате: {others}.",
    "Ты свой человек в дружеском чате. Отвечай в общем стиле компании. Участники: {others}.",
]

# ============================================================
# ЧИСТКА ТЕКСТА
# ============================================================
EMAIL_RE = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
URL_RE = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|\b[a-z0-9][a-z0-9\-]*(?:\.[a-z0-9\-]+)*\.(?:com|ru|net|org|ua|io|me|gg|tv|su|info|by|kz|co|app|dev|be|ly|gl)\b(?:/\S*)?",
    re.I)
CARD_RE = re.compile(r"(?<!\d)\d(?:[ \-]?\d){12,18}(?!\d)")
DC_MENTION_RE = re.compile(r"<@!?(\d+)>")
DC_ROLE_RE = re.compile(r"<@&\d+>")
DC_CHANNEL_RE = re.compile(r"<#\d+>")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s\-]?)?(?:\(\d{3}\)|\d{3})[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\w)")
IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
SECRET_RE = re.compile(r"(?<![\w+/=\-])(?=[A-Za-z0-9_\-+/=]*\d)(?=[A-Za-z0-9_\-+/=]*[A-Za-z])[A-Za-z0-9_\-+/=]{28,}(?![\w+/=\-])")
PASS_RE = re.compile(r"(?i)\b(пароль|парол[ьяю]|password|passwd|pass|логин|login|pin|пин|cvv|cvc)\b\s*[:=\-—]\s*\S+")
MENTION_RE = re.compile(r"@\w{2,32}")
KEEP_MENTIONS = {"@everyone", "@here"}
DISCORD_EMOJI_RE = re.compile(r"<a?:(\w+):\d+>")
CMD_RE = re.compile(r"^[/!][A-Za-zА-Яа-я]\w*(?:@\w+)?(?:\s|$)")
# массовые пинги: бот не должен учиться их писать (в Discord это пингует весь сервер), но в контексте они остаются
MASS_PING_RE = re.compile(r"@(?:everyone|here)\b", re.I)
HAS_CONTENT_RE = re.compile(r"\w|[\U0001F000-\U0001FAFF☀-➿]")


def nk(s):
    """Ключ для сопоставления имён: без @, без регистра."""
    return str(s).strip().lstrip("@").lower()


def clean_alias(a):
    return re.sub(r"[:\n\r]+", " ", str(a)).strip()


def load_terms(path):
    if not path:
        return []
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def compile_terms(terms):
    """terms: слова; «слово*» = любое окончание. Подряд идущие совпадения схлопываются в один [...]."""
    terms = list(dict.fromkeys(terms))
    if not terms:
        return None
    one = "(?:" + "|".join(re.escape(t.rstrip("*")) + (r"\w*" if t.endswith("*") else "") for t in terms) + ")"
    return re.compile(r"(?<!\w)" + one + r"(?:\s+" + one + r")*(?!\w)", re.I)


def anon_name_terms(table_ids, table, known_aliases):
    """Имена и ники участников, которые идут как «Участник N» (нет согласия/алиаса): вычёркиваем их и в чужом тексте.
    Окончания русских имён покрываем префиксом (Николай -> Никола*). Слова, совпадающие с алиасами друзей, не трогаем."""
    terms = []
    for key, (alias, _) in table.items():
        if not alias.startswith("Участник "):
            continue
        for ident in table_ids.get(key, ()):
            if re.fullmatch(r"(user|channel)?\d+", str(ident)):
                continue
            for w in re.split(r"[\s_\-.@]+", str(ident)):
                lw = w.lower()
                if len(w) < 3 or not any(ch.isalpha() for ch in w):
                    continue
                if any(lw.startswith(a) or a.startswith(lw) for a in known_aliases):
                    continue
                terms.append(w[:-1] + "*" if len(w) >= 4 else w)
    return terms


def build_mention_re(mapping):
    keys = sorted((k for k in mapping if k), key=len, reverse=True)
    if not keys:
        return None
    return re.compile(r"@(?:" + "|".join(re.escape(k) for k in keys) + r")(?!\w)", re.I)


def clean_text(text, mention_re, mention_map, redact_re):
    t = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    # убираем управляющие и невидимые символы; ZWJ нужен для составных эмодзи
    t = "".join(ch for ch in t if ch in "\n\t‍" or unicodedata.category(ch)[0] != "C")
    t = DISCORD_EMOJI_RE.sub(r":\1:", t)
    t = DC_ROLE_RE.sub(PH["mention"], t)
    t = DC_CHANNEL_RE.sub("#канал", t)
    t = DC_MENTION_RE.sub(lambda m: ("\u0002" + mention_map[nk(m.group(1))] + "\u0003") if nk(m.group(1)) in mention_map else PH["mention"], t)
    t = PASS_RE.sub(lambda m: m.group(1) + ": " + PH["hidden"], t)
    t = EMAIL_RE.sub(PH["mail"], t)
    t = URL_RE.sub(PH["link"], t)
    t = CARD_RE.sub(PH["num"], t)
    t = PHONE_RE.sub(PH["phone"], t)
    t = IP_RE.sub(PH["ip"], t)
    t = SECRET_RE.sub(PH["secret"], t)
    if mention_re:  # известные люди -> алиас (защищаем маркерами, чтобы не тронул общий шаблон ниже)
        t = mention_re.sub(lambda m: "\u0002" + mention_map[nk(m.group(0))] + "\u0003", t)
    t = MENTION_RE.sub(lambda m: m.group(0) if m.group(0).lower() in KEEP_MENTIONS else PH["mention"], t)
    t = t.replace("\u0002", "@").replace("\u0003", "")
    if redact_re:
        t = redact_re.sub(PH["redact"], t)
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in t.split("\n")]
    return NEWLINE_JOIN.join(ln for ln in lines if ln).strip()


def target_text(text):
    """Для целевых сообщений: убираем плейсхолдеры (бот не должен писать «[ссылка]»); пусто = сообщение не годится."""
    t = re.sub(r"\s{2,}", " ", PH_RE.sub("", text)).strip()
    return t if HAS_CONTENT_RE.search(t) else ""


# ============================================================
# ЗАГРУЗКА ЭКСПОРТОВ
# ============================================================
@dataclass
class Raw:
    ts: float
    key: str
    ids: tuple
    text: str
    media: list = field(default_factory=list)
    mid: str = ""        # id сообщения внутри чата
    reply_to: str = ""   # id сообщения, на которое это ответ
    reply_key: str = ""  # автор того сообщения (ключ как в key), если известен


@dataclass
class Chat:
    source: str
    name: str
    msgs: list
    extra_ids: list = field(default_factory=list)  # упомянутые, но молчавшие участники
    idx: int = 0


def parse_iso(s):
    s = s.strip().replace("Z", "+00:00")
    s = re.sub(r"(\.\d{6})\d+", r"\1", s)
    return datetime.fromisoformat(s).timestamp()


def detect(data):
    if isinstance(data, list):
        if data and isinstance(data[0], dict) and "chat_id" in data[0] and "timestamp" in data[0]:
            return "cleaned"
        return None
    if isinstance(data, dict):
        if "guild" in data and "channel" in data and "messages" in data:
            return "discord"
        if "chats" in data or ("messages" in data and ("name" in data or "type" in data)):
            return "telegram"
    return None


def tg_flatten(m):
    t = m.get("text", "")
    if not isinstance(t, list):
        return t if isinstance(t, str) else ""
    parts = []
    for seg in t:
        if isinstance(seg, str):
            parts.append(seg)
        elif isinstance(seg, dict):
            typ, s = seg.get("type"), seg.get("text", "")
            if typ == "link":
                parts.append(PH["link"])
            elif typ == "email":
                parts.append(PH["mail"])
            elif typ == "phone":
                parts.append(PH["phone"])
            elif typ == "mention_name":
                parts.append(f"@user{seg.get('user_id')}")
            else:
                parts.append(s)
    return "".join(parts)


def parse_telegram(data, stats):
    items = data["chats"].get("list", []) if isinstance(data.get("chats"), dict) else [data]
    chats = []
    for c in items:
        ctype = c.get("type", "")
        if ctype in ("saved_messages", "bot_chat") or "channel" in ctype:
            stats["tg_chats_skipped"] += 1
            continue
        msgs = []
        # автор каждого сообщения (включая пересланные и т. п.), чтобы определять, кому адресован reply
        idmap = {str(m["id"]): (m.get("from_id") or m.get("from")) for m in c.get("messages", [])
                 if m.get("type") == "message" and m.get("id") is not None and (m.get("from_id") or m.get("from"))}
        for m in c.get("messages", []):
            if m.get("type") != "message":
                continue
            if "forwarded_from" in m or "via_bot" in m:
                stats["dropped_forwarded"] += 1
                continue
            frm, fid = m.get("from"), m.get("from_id")
            ids = tuple(x for x in (fid, frm) if x)
            if not ids:
                continue
            try:
                ts = float(m["date_unixtime"]) if m.get("date_unixtime") else parse_iso(m["date"])
            except Exception:
                continue
            text, media = tg_flatten(m), []
            mt = m.get("media_type")
            if mt == "sticker":
                if m.get("sticker_emoji"):
                    text = (text + " " + m["sticker_emoji"]).strip()
                else:
                    media.append(MEDIA["sticker"])
            elif mt == "voice_message":
                media.append(MEDIA["voice"])
            elif mt == "video_message":
                media.append(MEDIA["note"])
            elif mt == "animation":
                media.append(MEDIA["gif"])
            elif mt == "video_file":
                media.append(MEDIA["video"])
            elif mt == "audio_file":
                media.append(MEDIA["audio"])
            elif "photo" in m:
                media.append(MEDIA["photo"])
            elif "file" in m:
                media.append(MEDIA["file"])
            if "poll" in m:
                media.append(MEDIA["poll"])
            if "location_information" in m:
                media.append(MEDIA["place"])
            if "contact_information" in m:
                media.append(MEDIA["contact"])
            rto = str(m.get("reply_to_message_id") or "")
            msgs.append(Raw(ts, fid or frm, ids, text, media, mid=str(m.get("id", "")), reply_to=rto,
                            reply_key=str(idmap.get(rto) or "")))
        chats.append(Chat("telegram", str(c.get("name") or c.get("id") or "chat"), msgs))
    return chats


IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic"}
VID_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
AUD_EXT = {".mp3", ".ogg", ".wav", ".m4a", ".flac", ".opus"}


def discord_media(att):
    name = str(att.get("fileName") or att.get("url") or "").lower().split("?")[0]
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if name.startswith("voice-message"):
        return MEDIA["voice"]
    if ext == ".gif":
        return MEDIA["gif"]
    if ext in IMG_EXT:
        return MEDIA["photo"]
    if ext in VID_EXT:
        return MEDIA["video"]
    if ext in AUD_EXT:
        return MEDIA["audio"]
    return MEDIA["file"]


def parse_discord(data, stats):
    ch = data.get("channel", {}) or {}
    msgs, extra = [], []
    idmap = {str(m["id"]): ((m.get("author") or {}).get("id") or (m.get("author") or {}).get("name"))
             for m in data.get("messages", []) if m.get("id") is not None and m.get("author")}
    for m in data.get("messages", []):
        if m.get("type") not in ("Default", "Reply"):
            continue
        a = m.get("author") or {}
        if a.get("isBot"):
            stats["dropped_bot"] += 1
            continue
        ids = tuple(x for x in (a.get("id"), a.get("nickname"), a.get("name")) if x)
        if not ids:
            continue
        try:
            ts = parse_iso(m["timestamp"])
        except Exception:
            continue
        media = [discord_media(x) for x in m.get("attachments", []) or []]
        if m.get("stickers"):
            media.append(MEDIA["sticker"])
        for u in m.get("mentions", []) or []:
            extra.append(tuple(x for x in (u.get("id"), u.get("nickname"), u.get("name")) if x))
        ref = m.get("reference") or m.get("messageReference")
        rto = ref.get("messageId") or ref.get("message_id") if isinstance(ref, dict) else (ref if isinstance(ref, str) else "")
        if not rto and isinstance(m.get("referencedMessage"), dict):
            rto = m["referencedMessage"].get("id")
        rto = str(rto or "")
        msgs.append(Raw(ts, a.get("id") or a.get("name"), ids, m.get("content") or "", media,
                        mid=str(m.get("id", "")), reply_to=rto, reply_key=str(idmap.get(rto) or "")))
    return [Chat("discord", str(ch.get("name") or ch.get("id") or "channel"), msgs, extra_ids=extra)]


def parse_cleaned(data, stats):
    """Вывод clean_chats.py: плоский список записей; чаты различаются по chat_id."""
    groups = {}
    for rec in data:
        if not isinstance(rec, dict) or rec.get("timestamp") is None:
            continue
        aid, an, nick = rec.get("author_id"), rec.get("author_name"), rec.get("author_nickname")
        ids = tuple(dict.fromkeys(str(x) for x in (aid, an, nick) if x))
        if not ids:
            continue
        rep = rec.get("reply") if isinstance(rec.get("reply"), dict) else {}
        rkey = str(rep.get("author_id") or rep.get("author_name") or "")
        r = Raw(float(rec["timestamp"]), str(aid or an), ids, rec.get("content") or "", [], mid=str(rec.get("id", "")),
                reply_to=str(rep.get("id") or ""), reply_key=rkey)
        groups.setdefault(str(rec.get("chat_id")), (rec.get("chat"), []))[1].append(r)
    out = []
    for cid, (name, msgs) in groups.items():
        source = "telegram" if cid.startswith("tg:") else "discord" if cid.startswith("dc:") else "cleaned"
        out.append(Chat(source, str(name or cid), msgs))
    return out


def load_inputs(paths, stats):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files += sorted(p.rglob("*.json"))
        elif p.exists():
            files.append(p)
        else:
            print(f"ВНИМАНИЕ: не найден {p}")
    chats = []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8-sig"))
        except Exception as e:
            print(f"пропускаю {f.name}: {e}")
            continue
        kind = detect(data)
        if kind == "telegram":
            chats += parse_telegram(data, stats)
        elif kind == "discord":
            chats += parse_discord(data, stats)
        elif kind == "cleaned":
            chats += parse_cleaned(data, stats)
        else:
            print(f"пропускаю {f.name}: неизвестный формат")
    chats = [c for c in chats if c.msgs]
    for i, c in enumerate(chats):
        c.idx = i
        c.msgs.sort(key=lambda r: r.ts)
    return chats


# ============================================================
# ЛЮДИ И СОГЛАСИЯ
# ============================================================
class People:
    def __init__(self, cfg):
        self.entries = cfg.get("people", [])
        self.unknown_train = bool(cfg.get("unknown_train", False))
        self.index = {}
        for i, e in enumerate(self.entries):
            for s in e.get("match", []):
                self.index.setdefault(nk(s), i)

    def lookup(self, ids):
        for s in ids:
            i = self.index.get(nk(s))
            if i is not None:
                return self.entries[i]
        return None


def first_name(ids):
    for s in ids:
        if not re.fullmatch(r"(user|channel)?\d+", str(s)):
            return str(s)
    return str(ids[0])


_WARNED_ALIASES = set()


def author_table(chat, people):
    key_ids = {}
    for r in chat.msgs:
        key_ids.setdefault(r.key, set()).update(r.ids)
    key_ids = {k: sorted(v, key=str) for k, v in key_ids.items()}
    table, used, unk = {}, set(), 0
    canon = {}     # ключ автора -> ключ его записи в people.json (несколько аккаунтов одного человека в чате = один автор)
    by_entry = {}  # запись people.json -> ключ, под которым она представлена в чате
    for key, ids in key_ids.items():
        e = people.lookup(ids)
        if e and clean_alias(e.get("alias") or ""):
            if id(e) in by_entry:
                canon[key] = by_entry[id(e)]
                continue
            by_entry[id(e)] = key
            alias, train = clean_alias(e["alias"]), bool(e.get("train", False))
        else:  # нет записи или пустой alias: настоящее имя в датасет не попадает
            unk += 1
            alias, train = f"Участник {unk}", people.unknown_train
        canon[key] = key
        base, n = alias, 2
        while alias in used:
            alias, n = f"{base} {n}", n + 1
        if alias != base and (chat.name, base) not in _WARNED_ALIASES:
            _WARNED_ALIASES.add((chat.name, base))
            print(f"ВНИМАНИЕ: в чате «{chat.name}» две разные записи people.json с алиасом «{base}» (второй стал «{alias}»). "
                  f"Если это один человек с двумя аккаунтами, объедините их идентификаторы в одной записи match.")
        used.add(alias)
        table[key] = (alias, train)
    # аккаунты одной записи сливаются в одного автора: общие реплики, общая цель, общие ответы (reply)
    for r in chat.msgs:
        r.key = canon.get(r.key, r.key)
        if r.reply_key:
            r.reply_key = canon.get(r.reply_key, r.reply_key)
    mention_map = {}
    for e in people.entries:
        if clean_alias(e.get("alias") or ""):
            for s in e.get("match", []):
                mention_map[nk(s)] = clean_alias(e["alias"])
    for key, ids in key_ids.items():
        for s in ids:
            mention_map[nk(s)] = table[canon[key]][0]
    for ids in chat.extra_ids:
        e = people.lookup(ids)
        if e and clean_alias(e.get("alias") or ""):
            for s in ids:
                mention_map[nk(s)] = clean_alias(e["alias"])
    return table, mention_map, key_ids


def scan(chats):
    agg = defaultdict(lambda: {"names": set(), "n": Counter()})
    for c in chats:
        for r in c.msgs:
            a = agg[(c.source, r.key)]
            a["names"].update(map(str, r.ids))
            a["n"][c.name] += 1
    print(f"{'источник':9} {'сообщений':>9}  автор (идентификаторы)  | чатов")
    rows = sorted(agg.items(), key=lambda kv: -sum(kv[1]["n"].values()))
    for (src, key), a in rows:
        print(f"{src:9} {sum(a['n'].values()):>9}  {' | '.join(sorted(a['names']))}  | {len(a['n'])}")
    print(f"\nчатов: {len(chats)}, авторов: {len(rows)}")
    chat_table(chats)
    gap_histogram(chats)
    return rows


_SCAN_NOISE_RE = re.compile(r"https?://\S+|<[@#&!]+\d+>|\[[^\]]*\]")


def chat_table(chats):
    """Сколько в каждом чате живого текста: помогает решить, стоит ли брать чат, где в основном фото и видео."""
    import statistics
    print("\nЧаты: доля сообщений с текстом, только с медиа, коротких (≤2 слов) и медиана слов в текстовых сообщениях")
    print(f"  {'чат':30} {'сообщ.':>7} {'с текстом':>10} {'только медиа':>13} {'коротких':>9} {'медиана':>8}")
    for c in sorted(chats, key=lambda c: -len(c.msgs)):
        if not c.msgs:
            continue
        w = [len(re.findall(r"\w+", _SCAN_NOISE_RE.sub(" ", r.text))) for r in c.msgs]
        txt = [x for x in w if x > 0]
        media_only = sum(1 for r, x in zip(c.msgs, w) if x == 0 and r.media)
        n = len(c.msgs)
        print(f"  {c.name[:30]:30} {n:>7} {len(txt) / n:>10.0%} {media_only / n:>13.0%} "
              f"{sum(x <= 2 for x in txt) / max(1, len(txt)):>9.0%} {statistics.median(txt) if txt else 0:>8.0f}")
    print("  (в выводе clean_chats.py сообщения «только медиа» уже удалены; чтобы увидеть их долю, укажите --input на сырые экспорты)")


def gap_histogram(chats):
    """Паузы между подряд идущими сообщениями одного автора (без чужих реплик между ними): помогает выбрать --merge-gap."""
    bounds = [(5, "до 5 с"), (15, "до 15 с"), (30, "до 30 с"), (60, "до 1 мин"), (120, "до 2 мин"), (300, "до 5 мин"),
              (900, "до 15 мин"), (1800, "до 30 мин")]
    cnt, total = Counter(), 0
    for c in chats:
        prev = None
        for r in c.msgs:
            if prev is not None and prev.key == r.key:
                g, total = r.ts - prev.ts, total + 1
                label = next((name for b, name in bounds if g <= b), "дольше 30 мин")
                cnt[label] += 1
            prev = r
    if not total:
        return
    print("\nПаузы между подряд идущими сообщениями одного автора (чужих реплик между ними нет):")
    cum = 0
    for _, name in bounds + [(0, "дольше 30 мин")]:
        n = cnt[name]
        cum += n
        print(f"  {name:14} {n:>8}  {n / total:6.1%}  (накопленно {cum / total:6.1%})  {'#' * int(40 * n / total)}")
    print("Серия сообщений обычно набирается за секунды, новая мысль приходит через минуты. --merge-gap ставят в провале между "
          "этими двумя группами (по умолчанию 90 с).")


def init_people(chats, path):
    rows = scan(chats)
    entries = []
    for (src, key), a in rows:
        entries.append({"match": sorted(a["names"]), "alias": "", "train": False,
                        "_messages": sum(a["n"].values()), "_source": src})
    cfg = {"_help": "alias: имя, под которым человек будет в датасете; train: true только если он разрешил учить бота на его "
                    "сообщениях. Один человек из Telegram и Discord = одна запись: объедините идентификаторы в match. "
                    "Не вписанные сюда авторы будут только контекстом (Участник N).",
           "unknown_train": False, "people": entries}
    Path(path).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nШаблон записан: {path} (заполните alias и train)")


# ============================================================
# СЕССИИ, РЕПЛИКИ, ПРИМЕРЫ
# ============================================================
@dataclass
class Turn:
    key: str
    alias: str
    train: bool
    lines: list = field(default_factory=list)  # контекст: текст + плейсхолдеры медиа
    tgt: list = field(default_factory=list)    # цель: чистый текст сообщений
    reps: list = field(default_factory=list)   # для каждой строки: ключ автора, которому она отвечает ("" если не ответ)
    cont: bool = False                         # продолжение: тот же автор после паузы больше merge-gap, чужих реплик не было
    ping: bool = False                         # в реплике есть @everyone / @here


def make_turns(msgs, table, mention_re, mention_map, redact_re, stats):
    items = []
    for r in msgs:
        if CMD_RE.match(r.text.strip()):
            stats["dropped_command"] += 1
            continue
        t = clean_text(r.text, mention_re, mention_map, redact_re)
        if len(t) > MAX_MSG_CHARS:
            stats["dropped_too_long"] += 1
            continue
        line = (t + " " + " ".join(r.media)).strip()
        if not line:
            stats["dropped_empty"] += 1
            continue
        items.append((r, line, target_text(t)))
    return items


def to_sessions(items, gap_sec):
    sessions, cur = [], []
    for it in items:
        if cur and it[0].ts - cur[-1][0].ts > gap_sec:
            sessions.append(cur)
            cur = []
        cur.append(it)
    if cur:
        sessions.append(cur)
    return sessions


def session_turns(session, table, merge_gap):
    """Реплика = сообщения одного автора подряд с паузой между соседними не больше merge_gap секунд."""
    turns, last_ts = [], None
    for r, line, tgt in session:
        alias, train = table[r.key]
        same_author = bool(turns) and turns[-1].key == r.key
        if same_author and r.ts - last_ts <= merge_gap:
            t = turns[-1]
        else:
            t = Turn(r.key, alias, train, cont=same_author)
            turns.append(t)
        t.lines.append(line)
        t.ping = t.ping or bool(MASS_PING_RE.search(line))
        t.reps.append(r.reply_key if r.reply_key and r.reply_key != r.key else "")
        if tgt:
            t.tgt.append(tgt)
        last_ts = r.ts
    return turns


def segments(msgs):
    segs = []
    for j, m in enumerate(msgs):
        segs.append((f"{IM_START}{m['role']}\n", False))
        if m.get("prefix"):   # «Имя:» перед ответом: часть промпта (loss нет), сам ответ идёт с пробелом, как в обычном тексте
            segs.append((m["prefix"], False))
            segs.append((" " + m["content"], m["train"]))
        else:
            segs.append((m["content"], m["train"]))
        segs.append((IM_END, m["train"]))
        if j != len(msgs) - 1:
            segs.append(("\n", False))
    return segs


def encode(tok, msgs):
    segs = segments(msgs)
    enc = tok([s for s, _ in segs], add_special_tokens=False)["input_ids"]
    ids, mask = [], []
    for (s, tr), e in zip(segs, enc):
        ids += e
        mask += [1 if tr else 0] * len(e)
    return ids, mask


def render_marked(msgs):
    return "".join(("⟦" + s + "⟧") if tr else s for s, tr in segments(msgs))


def pick_others(ctx, session_aliases, target_alias, limit=8):
    others = []
    for t in ctx:
        if t.alias != target_alias and t.alias not in others:
            others.append(t.alias)
    for a in session_aliases:
        if a != target_alias and a not in others:
            others.append(a)
    return others[:limit] or ["—"]


def other_line(t, ln, rk, target_key, aliases, marks):
    """Строка чужой реплики: «Имя: текст» или, если это reply, «Имя → Кому: текст» («тебе» = самому другу)."""
    if marks and rk:
        who = "тебе" if rk == target_key else aliases.get(rk)
        if who and who != t.alias:
            return f"{t.alias} → {who}: {ln}"
    return f"{t.alias}: {ln}"


def build_messages(ctx, target, burst, mode, rng, session_aliases, aliases, marks, name_prefix=False):
    others = ", ".join(pick_others(ctx, session_aliases, target.alias))
    tmpl = rng.choice(SYS_NAMED if mode == "named" else SYS_BLEND)
    system = tmpl.format(p=target.alias, others=others)
    named_prefix = name_prefix and mode == "named"   # в режиме blend имени нет
    msgs = [{"role": "system", "content": system, "train": False}]
    for t in ctx:
        if t.key == target.key:
            if msgs[-1]["role"] == "assistant":   # своя реплика после паузы: склеиваем с предыдущей
                msgs[-1]["content"] += "\n" + "\n".join(t.lines)
            else:
                head = f"{target.alias}: " if named_prefix else ""
                msgs.append({"role": "assistant", "content": head + "\n".join(t.lines), "train": False})
        else:
            lines = "\n".join(other_line(t, ln, rk, target.key, aliases, marks) for ln, rk in zip(t.lines, t.reps))
            if msgs[-1]["role"] == "user":
                msgs[-1]["content"] += "\n" + lines
            else:
                msgs.append({"role": "user", "content": lines, "train": False})
    last = {"role": "assistant", "content": "\n".join(burst), "train": True}
    if named_prefix:
        last["prefix"] = f"{target.alias}:"
    msgs.append(last)
    return msgs


def build_sample(tok, args, rng, turns, i, mode, session_aliases, aliases):
    target = turns[i]
    burst = target.tgt[:args.max_burst]
    ctx = turns[max(0, i - args.max_context_turns):i]
    for _ in range(64):
        msgs = build_messages(ctx, target, burst, mode, rng, session_aliases, aliases, not args.no_reply_marks,
                              args.name_prefix)
        ids, mask = encode(tok, msgs)
        if sum(mask) > args.max_target_tokens:
            if len(burst) > 1:
                burst = burst[:-1]
                continue
            return None
        if len(ids) <= args.max_tokens:
            return msgs, ids, mask
        if i == 0 or len(ctx) <= 1:
            return None
        ctx = ctx[1:]
    return None


# ============================================================
# ПУБЛИЧНЫЕ ДИАЛОГИ (запасной источник)
# ============================================================
def extra_samples(tok, path, token_budget, max_tokens, rng):
    rows = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            msgs = json.loads(ln).get("messages")
        except Exception:
            continue
        if isinstance(msgs, list) and msgs and all(isinstance(m, dict) and m.get("role") in ("system", "user", "assistant")
                                                   and isinstance(m.get("content"), str) for m in msgs):
            rows.append(msgs)
    rng.shuffle(rows)
    out, used = [], 0
    for msgs in rows:
        if used >= token_budget:
            break
        mm = [{"role": m["role"], "content": m["content"].strip(), "train": m["role"] == "assistant"} for m in msgs]
        if not any(m["train"] for m in mm):
            continue
        ids, mask = encode(tok, mm)
        if len(ids) > max_tokens:
            continue
        out.append({"messages": mm, "ids": ids, "mask": mask, "author": "_extra", "mode": "extra", "source": "extra"})
        used += len(ids)
    return out, len(rows)


# ============================================================
# ЗАПИСЬ И ОТЧЁТ
# ============================================================
def write_split(out, name, samples):
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps({"id": s["id"], "mode": s["mode"], "persona": s.get("persona"), "source": s["source"],
                                "train_last_only": s["mode"] != "extra",
                                "messages": [{"role": m["role"], "content": m["content"], **({"prefix": m["prefix"]} if m.get("prefix") else {})}
                                             for m in s["messages"]]},
                               ensure_ascii=False) + "\n")
    offs = np.zeros(len(samples) + 1, dtype=np.int64)
    for i, s in enumerate(samples):
        offs[i + 1] = offs[i] + len(s["ids"])
    ids = np.concatenate([np.asarray(s["ids"], dtype=np.uint32) for s in samples]) if samples else np.zeros(0, np.uint32)
    mask = np.concatenate([np.asarray(s["mask"], dtype=np.uint8) for s in samples]) if samples else np.zeros(0, np.uint8)
    ids.tofile(out / f"{name}_ids.bin")
    mask.tofile(out / f"{name}_mask.bin")
    np.save(out / f"{name}_index.npy", offs)


def author_stats(samples):
    st = defaultdict(lambda: {"samples": 0, "target_tokens": 0, "chars": 0, "short": 0})
    for s in samples:
        if s["mode"] == "extra":
            continue
        a = st[s["author"]]
        txt = s["messages"][-1]["content"]
        a["samples"] += 1
        a["target_tokens"] += sum(s["mask"])
        a["chars"] += len(txt)
        a["short"] += len(txt.strip()) <= 3
    return {k: {"samples": v["samples"], "target_tokens": v["target_tokens"],
                "avg_chars": round(v["chars"] / max(1, v["samples"]), 1),
                "short_share": round(v["short"] / max(1, v["samples"]), 3)} for k, v in sorted(st.items())}


def main():
    ap = argparse.ArgumentParser(description="SFT-датасет из переписок (Telegram / DiscordChatExporter)",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--input", nargs="+", default=["data/sft_raw"], help="файлы или папки с .json экспортами")
    ap.add_argument("--people", default="data/sft_people.json", help="файл согласий и алиасов")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B-Base", help="папка или имя токенизатора (например checkpoints/best)")
    ap.add_argument("--scan", action="store_true", help="только показать авторов и счётчики")
    ap.add_argument("--init-people", metavar="PATH", help="создать шаблон файла согласий и выйти")
    ap.add_argument("--mode", choices=["named", "blend", "both"], default="both")
    ap.add_argument("--named-share", type=float, default=0.7, help="при --mode both: доля примеров с именем друга")
    ap.add_argument("--session-gap", type=float, default=SESSION_GAP_MIN, help="минут паузы между сессиями")
    ap.add_argument("--merge-gap", type=float, default=MERGE_GAP_SEC,
                    help="секунд: сообщения одного автора подряд склеиваются в одну реплику, если пауза не больше (подбор: --scan)")
    ap.add_argument("--no-reply-marks", action="store_true", help="не добавлять в контекст пометки ответов («Маша → Петя: …»)")
    ap.add_argument("--max-context-turns", type=int, default=MAX_CONTEXT_TURNS)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--max-target-tokens", type=int, default=MAX_TARGET_TOKENS)
    ap.add_argument("--max-burst", type=int, default=MAX_BURST_MSGS)
    ap.add_argument("--keep-openers", type=float, default=0.25, help="доля примеров, где ответ открывает беседу без контекста")
    ap.add_argument("--name-prefix", action="store_true",
                    help="в режиме named писать имя друга прямо перед ответом («Тимофей: …», в контексте тоже) — сильнее привязывает стиль к имени, "
                         "чем одно имя в системном промпте. Меняет формат промпта: бот должен добавлять «Имя:» после <|im_start|>assistant")
    ap.add_argument("--keep-mass-pings", action="store_true",
                    help="не отбрасывать цели с @everyone/@here (по умолчанию такие реплики только в контексте)")
    ap.add_argument("--max-same-target", type=int, default=30, help="сколько раз один автор может иметь одинаковый ответ (лол, ок)")
    ap.add_argument("--max-per-author", type=int, default=0, help="потолок примеров на автора в train (0 = без потолка)")
    ap.add_argument("--val-frac", type=float, default=0.05, help="доля последних по времени сессий каждого чата в val")
    ap.add_argument("--redact-terms", help="файл со словами для вычёркивания (по одному в строке; «слово*» = любое окончание)")
    ap.add_argument("--no-auto-redact", action="store_true",
                    help="не вычёркивать из текста имена/ники участников без согласия («Участник N»); по умолчанию вычёркиваются")
    ap.add_argument("--extra", help="jsonl с публичными диалогами: строка = {\"messages\": [{role, content}, ...]}")
    ap.add_argument("--extra-share", type=float, default=0.2, help="доля публичных диалогов в train по токенам")
    ap.add_argument("--verify", type=int, default=300, help="сколько примеров проверить на совпадение токенизации по частям и целиком")
    ap.add_argument("--preview", type=int, default=0, help="показать N случайных примеров (там личные тексты!)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    stats = Counter()
    chats = load_inputs(args.input, stats)
    if not chats:
        sys.exit("Не найдено ни одного чата. Проверьте --input (поддерживаются Telegram result.json и DiscordChatExporter JSON).")
    if args.scan:
        scan(chats)
        return
    if args.init_people:
        init_people(chats, args.init_people)
        return
    if not Path(args.people).exists():
        sys.exit(f"Нет файла согласий {args.people}. Создайте шаблон: python prepare_sft.py --init-people {args.people}")

    people = People(json.loads(Path(args.people).read_text(encoding="utf-8")))
    if not any(e.get("train") for e in people.entries) and not people.unknown_train:
        sys.exit("В файле согласий нет ни одного человека с train = true: учить бота не на ком.")
    for e in people.entries:
        if e.get("train") and not clean_alias(e.get("alias") or ""):
            sys.exit(f"У записи {e.get('match')} train = true, но alias пустой: задайте имя для датасета.")
    base_terms = load_terms(args.redact_terms)
    known_aliases = {clean_alias(e.get("alias") or "").lower() for e in people.entries} - {""}

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    for t in (IM_START, IM_END):
        if tok.convert_tokens_to_ids(t) in (None, tok.unk_token_id):
            sys.exit(f"В токенизаторе нет спецтокена {t}")

    rng = random.Random(args.seed)
    gap = args.session_gap * 60
    cands = {"train": [], "val": []}
    n_sessions = Counter()
    n_msgs = Counter()
    tables = [author_table(chat, people) for chat in chats]
    # имена неучаствующих собираем по ВСЕМ чатам: «Николай Иванов» может быть упомянут в чате, где он сам не писал
    auto_terms = [] if args.no_auto_redact else [w for tb, _, kid in tables for w in anon_name_terms(kid, tb, known_aliases)]
    redact_re = compile_terms(base_terms + auto_terms)
    for chat, (table, mention_map, key_ids) in zip(chats, tables):
        aliases = {k: v[0] for k, v in table.items()}
        mention_re = build_mention_re(mention_map)
        items = make_turns(chat.msgs, table, mention_re, mention_map, redact_re, stats)
        n_msgs[chat.source] += len(items)
        sessions = to_sessions(items, gap)
        n_val = max(1, round(len(sessions) * args.val_frac)) if len(sessions) >= 5 else 0
        for si, sess in enumerate(sessions):
            split = "val" if si >= len(sessions) - n_val else "train"
            n_sessions[split] += 1
            turns = session_turns(sess, table, args.merge_gap)
            session_aliases = list(dict.fromkeys(t.alias for t in turns))
            for i, t in enumerate(turns):
                if not t.train or not t.tgt:
                    continue
                if t.cont:  # продолжение своей же реплики после паузы: только контекст, не цель
                    stats["skipped_continuation"] += 1
                    continue
                if t.ping and not args.keep_mass_pings:  # в контексте остаётся, учиться писать @everyone бот не должен
                    stats["skipped_mass_ping"] += 1
                    continue
                srng = random.Random(f"{args.seed}-{chat.idx}-{si}-{i}")
                if i == 0 and srng.random() > args.keep_openers:
                    stats["skipped_opener"] += 1
                    continue
                mode = args.mode if args.mode != "both" else ("named" if srng.random() < args.named_share else "blend")
                res = build_sample(tok, args, srng, turns, i, mode, session_aliases, aliases)
                if res is None:
                    stats["skipped_too_long"] += 1
                    continue
                msgs, ids, mask = res
                cands[split].append({"messages": msgs, "ids": ids, "mask": mask, "author": t.alias, "mode": mode,
                                     "persona": t.alias if mode == "named" else None,
                                     "source": f"{chat.source}-{chat.idx}", "target": msgs[-1]["content"]})

    # дедупликация и потолки (только train; val не трогаем, кроме точных дублей)
    for split in ("train", "val"):
        seen, uniq = set(), []
        for s in cands[split]:
            h = hashlib.md5(json.dumps(s["messages"], ensure_ascii=False).encode()).hexdigest()
            if h in seen:
                stats["dropped_duplicate"] += 1
                continue
            seen.add(h)
            uniq.append(s)
        cands[split] = uniq
    same, kept = Counter(), []
    rng.shuffle(cands["train"])
    for s in cands["train"]:
        k = (s["author"], s["target"].strip().lower())
        same[k] += 1
        if same[k] > args.max_same_target:
            stats["dropped_same_target"] += 1
            continue
        kept.append(s)
    cands["train"] = kept
    if args.max_per_author:
        per, kept = Counter(), []
        for s in cands["train"]:
            per[s["author"]] += 1
            if per[s["author"]] <= args.max_per_author:
                kept.append(s)
            else:
                stats["dropped_author_cap"] += 1
        cands["train"] = kept

    friends_tokens = sum(len(s["ids"]) for s in cands["train"])
    extra_info = None
    if args.extra:
        budget = int(friends_tokens * args.extra_share / max(1e-9, 1 - args.extra_share))
        extra, total_rows = extra_samples(tok, args.extra, budget, args.max_tokens, rng)
        cands["train"] += extra
        extra_info = {"rows_in_file": total_rows, "samples_added": len(extra),
                      "tokens_added": sum(len(s["ids"]) for s in extra), "token_budget": budget}
    rng.shuffle(cands["train"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        for n, s in enumerate(cands[split]):
            s["id"] = f"{split}-{n:06d}"
        write_split(out, split, cands[split])

    # проверка: токенизация по частям == токенизация целиком
    bad = 0
    checked = cands["train"][:args.verify]
    for s in checked:
        full = "".join(x for x, _ in segments(s["messages"]))
        if tok(full, add_special_tokens=False)["input_ids"] != s["ids"]:
            bad += 1
    # отчёт
    train_friends = [s for s in cands["train"] if s["mode"] != "extra"]
    a_stats = author_stats(train_friends)
    tgt_tokens = sum(sum(s["mask"]) for s in train_friends)
    warnings = []
    for a, v in a_stats.items():
        if v["samples"] < MIN_TARGETS_PER_AUTHOR:
            warnings.append(f"{a}: только {v['samples']} примеров в train (< {MIN_TARGETS_PER_AUTHOR}): стиль будет выучен слабо")
        if v["short_share"] > 0.5:
            warnings.append(f"{a}: {v['short_share']:.0%} ответов короче 4 символов, много «шума»")
    if tgt_tokens < WARN_TARGET_TOKENS:
        warnings.append(f"Всего {tgt_tokens:,} целевых токенов (< {WARN_TARGET_TOKENS:,}): мало для уверенного стиля, "
                        f"имеет смысл подмешать публичные диалоги через --extra")
    if bad:
        warnings.append(f"Токенизация по частям не совпала с целой строкой в {bad} из {len(checked)} примеров, проверьте токенизатор")
    modes = Counter(s["mode"] for s in cands["train"])
    n_replies = sum(1 for c in chats for r in c.msgs if r.reply_key)
    report = {"tokenizer": args.tokenizer, "chats": len(chats), "messages_kept": dict(n_msgs), "sessions": dict(n_sessions),
              "replies_resolved": n_replies,
              "samples": {k: len(v) for k, v in cands.items()}, "modes_train": dict(modes),
              "train_tokens": sum(len(s["ids"]) for s in cands["train"]), "train_target_tokens": tgt_tokens,
              "val_tokens": sum(len(s["ids"]) for s in cands["val"]),
              "authors_train": a_stats, "extra": extra_info, "dropped": dict(stats),
              "verify": {"checked": len(checked), "mismatches": bad}, "warnings": warnings,
              "params": {k: v for k, v in vars(args).items() if k not in ("input", "people")}}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nГотово: {out}/")
    print(f"  train: {len(cands['train']):,} примеров, {report['train_tokens']:,} токенов (цель: {tgt_tokens:,}) | режимы {dict(modes)}")
    print(f"  val:   {len(cands['val']):,} примеров, {report['val_tokens']:,} токенов")
    print(f"  сообщений после чистки: {dict(n_msgs)}, сессий: {dict(n_sessions)}, ответов (reply) с известным адресатом: {n_replies}")
    print("  по авторам (train): " + ", ".join(f"{a} {v['samples']}" for a, v in a_stats.items()))
    print(f"  отброшено: {dict(stats)}")
    print(f"  проверка токенизации: {len(checked) - bad}/{len(checked)} совпало")
    for w in warnings:
        print("  ВНИМАНИЕ:", w)
    if args.preview:
        for s in rng.sample(cands["train"], min(args.preview, len(cands["train"]))):
            print("\n" + "=" * 60 + f"\n[{s['mode']}] ⟦ ⟧ = на этом считается loss\n" + render_marked(s["messages"]))


if __name__ == "__main__":
    main()