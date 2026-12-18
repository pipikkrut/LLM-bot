"""
Чистка экспортов Telegram Desktop (result.json) и DiscordChatExporter (.json) в плоский список сообщений.

Запуск:
  python clean_chats.py                                    # как раньше: dataset/tg.json и dataset/discord.json
  python clean_chats.py --tg dataset/tg_raw --discord dataset/dc_raw
        # папки (рекурсивно *.json) или файлы; для Telegram подходит и экспорт всего аккаунта (chats.list)
  python clean_chats.py --tg a.json b.json --tg-out dataset/tg_output.json

Поля записи:
  id, chat, chat_id, timestamp (unix, UTC), date (ISO UTC), author_id, author_name, author_nickname, content,
  isReplied и, если ответ найден, reply {id, author_id, author_name, author_nickname, content}.
  id уникален только внутри чата: для связи используйте пару (chat_id, id).

Что делается с сообщениями:
  * не берутся: служебные, от ботов, пересланные (Telegram: forwarded_from, via_bot, от каналов),
    сообщения без текста (если KEEP_MEDIA_MESSAGES = False), дубли (одно сообщение в двух экспортах);
  * ссылки заменяются на [ссылка] (URL_MODE = "replace") или сообщение со ссылкой выбрасывается (URL_MODE = "drop");
  * ответ на фото, стикер, голосовое и т. п. остаётся, в reply.content стоит заглушка ([фото], [стикер 😂] ...);
    если сообщение, на которое ответили, не найдено в экспорте, запись сохраняется как обычное сообщение (isReplied = false).
"""
import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


DISCORD_FILE = "data/sft_raw/discord/discord.json"
DISCORD_OUTPUT_FILE = "data/sft_raw/discord_output.json"

TG_GROUP_FILE = "data/sft_raw/tg/tg.json"
TG_GROUP_OUTPUT_FILE = "data/sft_raw/tg_output.json"

# "replace": ссылку заменить на URL_PLACEHOLDER и оставить сообщение (контекст беседы не рвётся)
# "drop":    выбросить сообщение со ссылкой целиком (как было раньше; на ссылку в reply не действует)
URL_MODE = "replace"
URL_PLACEHOLDER = "[ссылка]"

# True: сообщения без текста (фото, стикер, голосовое) сохранять с заглушкой вместо текста
KEEP_MEDIA_MESSAGES = True

# Авторы, которых нужно исключить: имя, ник или id, без учёта регистра.
# Telegram не помечает ботов, поэтому названия вроде "GroupHelp" впишите сюда (имена с "Bot" на конце ловятся сами).
SKIP_AUTHORS = []


# -------------------------
# URL FILTER
# -------------------------

# Зоны, которые считаются ссылкой в любом виде: example.com
_STRONG_TLDS = (
    "com|org|net|edu|gov|mil|int|info|biz|pro|"
    "app|dev|ai|io|co|me|tv|cc|gg|xyz|online|site|"
    "store|tech|cloud|blog|shop|website|"
    "ua|ru|su|uk|de|fr|pl|cz|eu|by|kz|uz|kg|ge|md|az|lv|lt|ee|jp|cn|ca|au|"
    "br|es|nl|se|fi|ch|dk|ie|il|kr|"
    "link|click|top|wiki|news|page|space|fun|club|art"
)
# Зоны, совпадающие с английскими словами (ok.no, lol.it, v1.in), и сервисы коротких ссылок (bit.ly, goo.gl):
# считаются ссылкой, только если дальше идёт /путь или :порт
_WEAK_TLDS = "in|it|no|at|be|us|name|world|live|ly|gl|gd|to|sh|fm|so|ws|is|am|im|ms|st|vc"

_NOT_AFTER = r"(?<![\w@])"                      # не продолжение слова и не домен почты (user@mail.ru)
_LABELS = r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
_PORT = r"(?::\d{2,5})"
_PATH = r"(?:[/?#]\S*?)"                         # ленивый путь: не захватывает точку в конце предложения
# ссылка кончается там, где дальше только знаки препинания и пробел/конец текста
_TAIL = r"""(?=[.,;:!?)\]}>»"'…]*(?:\s|$))"""
_BODY = r"""[^\s<>"'`]+?"""

URL_PATTERN = re.compile(
    "|".join([
        # с протоколом
        r"\b(?:https?|ftp)://" + _BODY + _TAIL,
        # www.example.com
        _NOT_AFTER + r"www\d*\." + _BODY + _TAIL,
        # приглашения и короткие ссылки мессенджеров
        _NOT_AFTER + r"(?:t\.me|telegram\.me|discord\.gg|discord(?:app)?\.com/invite)/" + _BODY + _TAIL,
        # обычные домены
        _NOT_AFTER + _LABELS + "(?:" + _STRONG_TLDS + ")" + _PORT + "?" + _PATH + "??" + _TAIL,
        # домены с «словесными» зонами и сокращатели: нужен путь или порт
        _NOT_AFTER + _LABELS + "(?:" + _WEAK_TLDS + ")(?:" + _PORT + "|" + _PATH + ")" + _TAIL,
        # кириллическая зона .рф
        _NOT_AFTER + r"(?:[a-zа-яё0-9-]+\.)+рф" + _PORT + "?" + _PATH + "??" + _TAIL,
    ]),
    re.IGNORECASE
)
_PLACEHOLDER_RUN = re.compile(r"(?:" + re.escape(URL_PLACEHOLDER) + r"[ \t]*){2,}")


def contains_url(text):
    if not text:
        return False

    return bool(URL_PATTERN.search(str(text)))


def prepare_content(text):
    """Чистит текст и заменяет ссылки на заглушку. Возвращает (текст, была_ли_ссылка)."""
    text = clean_text(text)
    text = URL_PATTERN.sub(URL_PLACEHOLDER, text)
    text = _PLACEHOLDER_RUN.sub(URL_PLACEHOLDER + " ", text)
    text = clean_text(text)

    return text, URL_PLACEHOLDER in text


# -------------------------
# COMMON FUNCTIONS
# -------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def clean_text(text):
    if text is None:
        return ""

    return str(text).strip()


def has_reply_id(reply_id):
    return reply_id is not None and str(reply_id).strip() != ""


def parse_iso(value):
    """ISO-время (в том числе с Z и любой дробной частью) в unix-секунды UTC; без пояса считается UTC."""
    if not value:
        return None

    s = str(value).strip().replace("Z", "+00:00")
    s = re.sub(r"\.(\d+)", lambda m: "." + m.group(1)[:6].ljust(6, "0"), s)

    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return int(dt.timestamp())


def iso_utc(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_SKIP = {str(x).strip().lower() for x in SKIP_AUTHORS}


def is_skipped_author(*values):
    return any(v is not None and str(v).strip().lower() in _SKIP for v in values)


def create_record(
    message_id,
    chat,
    chat_id,
    timestamp,
    author_id,
    author_name,
    author_nickname,
    content,
    reply=None
):
    item = {
        "id": str(message_id),
        "chat": chat,
        "chat_id": chat_id,
        "timestamp": timestamp,
        "date": iso_utc(timestamp),
        "author_id": author_id,
        "author_name": author_name,
        "author_nickname": author_nickname,
        "content": clean_text(content),
        "isReplied": reply is not None
    }

    if reply is not None:
        item["reply"] = reply

    return item


def create_reply(reply_id, author_id, author_name, author_nickname, content):
    return {
        "id": str(reply_id),
        "author_id": author_id,
        "author_name": author_name,
        "author_nickname": author_nickname,
        "content": clean_text(content)
    }


def iter_json_files(paths, skip=()):
    for raw in paths:
        p = Path(raw)

        if p.is_dir():
            candidates = sorted(p.rglob("*.json"))
        elif p.is_file():
            candidates = [p]
        else:
            print(f"не найден: {p}")
            continue

        for f in candidates:
            if f.resolve() not in skip:
                yield f


def process_source(label, paths, out_path, handler):
    """Читает все файлы источника, склеивает чаты в один список и сохраняет в out_path."""
    stats = Counter()
    result = []
    seen = set()
    files = chats = 0

    skip = {Path(out_path).resolve()}  # чтобы повторный запуск не читал собственный вывод

    for path in iter_json_files(paths, skip):
        try:
            data = load_json(path)
        except (OSError, ValueError) as e:
            print(f"{label}: не удалось прочитать {path}: {e}")
            continue

        parsed = handler(data, stats)

        if parsed is None:
            print(f"{label}: неизвестный формат, пропускаю {path}")
            continue

        files += 1

        for records in parsed:
            chats += 1

            for rec in records:
                key = (rec["chat_id"], rec["id"])

                if key in seen:
                    stats["дубли (то же сообщение в двух экспортах)"] += 1
                    continue

                seen.add(key)
                result.append(rec)

    if files == 0:
        print(f"{label}: файлы не найдены или не распознаны — {', '.join(map(str, paths))}")
        return

    save_json(result, out_path)
    print(f"{label}: файлов {files}, чатов {chats}, сообщений в выводе {len(result)} -> {out_path}")

    for reason, n in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f"    {reason}: {n}")


# -------------------------
# TELEGRAM
# -------------------------

# Telegram не помечает ботов: ловим названия вида "Some Bot", "some_bot", "GroupHelpBot"
BOT_NAME_RE = re.compile(r"(?:^|[\s_\-])bot$|[a-z0-9]Bot$", re.IGNORECASE | re.ASCII)
BOT_NAME_RE = re.compile(r"(?:^|[\s_\-])[Bb][Oo][Tt]$|[a-z0-9]Bot$")


def telegram_text(message):
    """Текст сообщения; обычные ссылки (link) сразу заменяются на заглушку, у скрытых (text_link) остаётся подпись."""
    if not message:
        return ""

    text = message.get("text", "")

    if isinstance(text, str):
        return text

    if isinstance(text, list):
        parts = []

        for part in text:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                kind = part.get("type")
                label = part.get("text", "")

                if kind in ("link", "url"):
                    parts.append(URL_PLACEHOLDER)
                elif kind == "text_link":
                    parts.append(f"{label} {URL_PLACEHOLDER}")
                else:
                    parts.append(label)

        return "".join(parts)

    return ""


def telegram_media(message):
    """Заглушка для сообщения без текста: [фото], [стикер 😂], [голосовое] ... или пустая строка."""
    if not message:
        return ""

    kind = message.get("media_type")

    if kind == "sticker":
        emoji = message.get("sticker_emoji")
        return f"[стикер {emoji}]" if emoji else "[стикер]"

    by_type = {
        "voice_message": "[голосовое]",
        "video_message": "[кружок]",
        "animation": "[гиф]",
        "video_file": "[видео]",
        "audio_file": "[аудио]",
    }

    if kind in by_type:
        return by_type[kind]

    if "photo" in message:
        return "[фото]"

    if "poll" in message:
        return "[опрос]"

    if "location_information" in message:
        return "[место]"

    if "contact_information" in message:
        return "[контакт]"

    if "file" in message:
        return "[файл]"

    return ""


def telegram_timestamp(message):
    raw = message.get("date_unixtime")

    if raw not in (None, ""):
        try:
            return int(float(raw))
        except ValueError:
            pass

    return parse_iso(message.get("date"))


def telegram_skip_reason(message):
    if "forwarded_from" in message or "forwarded_from_id" in message:
        return "пересланные"

    if message.get("via_bot"):
        return "сообщения через бота (via_bot)"

    from_id = str(message.get("from_id") or "")
    name = message.get("from") or ""

    if from_id.startswith("channel"):
        return "от канала / анонимного администратора"

    if BOT_NAME_RE.search(name) or is_skipped_author(from_id, name):
        return "боты и исключённые авторы"

    return None


def telegram_reply(message, message_map, stats):
    """Возвращает reply-словарь или None (ответа нет либо сообщение, на которое ответили, не найдено)."""
    reply_id = message.get("reply_to_message_id")

    if not has_reply_id(reply_id):
        return None

    target = message_map.get(str(reply_id))

    if target is None:
        stats["ответ на отсутствующее или служебное сообщение (оставлено без reply)"] += 1
        return None

    content = prepare_content(telegram_text(target))[0] or telegram_media(target)

    if not content:
        stats["ответ на сообщение без текста и медиа (оставлено без reply)"] += 1
        return None

    return create_reply(
        reply_id,
        target.get("from_id"),
        target.get("from"),
        target.get("from"),
        content
    )


def process_telegram_chat(chat, chat_index, stats):
    name = chat.get("name") or f"chat{chat_index}"
    chat_id = "tg:" + str(chat.get("id", name))
    messages = chat.get("messages", [])

    # Индекс сообщений по ID (нужен, чтобы находить сообщения, на которые ответили)
    message_map = {
        str(m["id"]): m
        for m in messages
        if m.get("type") == "message" and m.get("id") is not None
    }

    records = []

    for msg in messages:
        if msg.get("type") != "message" or msg.get("id") is None:
            continue

        reason = telegram_skip_reason(msg)

        if reason:
            stats[reason] += 1
            continue

        timestamp = telegram_timestamp(msg)

        if timestamp is None:
            stats["без даты"] += 1
            continue

        content, has_url = prepare_content(telegram_text(msg))

        if has_url and URL_MODE == "drop":
            stats["со ссылкой (URL_MODE = drop)"] += 1
            continue

        if not content:
            media = telegram_media(msg)

            if KEEP_MEDIA_MESSAGES and media:
                content = media
            else:
                stats["пустые и медиа без текста"] += 1
                continue

        records.append(
            create_record(
                message_id=msg["id"],
                chat=name,
                chat_id=chat_id,
                timestamp=timestamp,
                author_id=msg.get("from_id"),
                author_name=msg.get("from"),
                author_nickname=msg.get("from"),
                content=content,
                reply=telegram_reply(msg, message_map, stats)
            )
        )

    records.sort(key=lambda r: r["timestamp"])
    return records


def handle_telegram(data, stats):
    """Один чат (result.json группы или диалога) либо экспорт всего аккаунта (chats.list)."""
    if not isinstance(data, dict):
        return None

    if isinstance(data.get("chats"), dict):
        chats = data["chats"].get("list", [])
    elif isinstance(data.get("messages"), list):
        chats = [data]
    else:
        return None

    parsed = []

    for i, chat in enumerate(chats):
        kind = chat.get("type") or ""

        if kind in ("saved_messages", "bot_chat") or "channel" in kind:
            stats["чатов пропущено (избранное, боты, каналы)"] += 1
            continue

        parsed.append(process_telegram_chat(chat, i, stats))

    return parsed


def process_telegram(paths=None, out_path=TG_GROUP_OUTPUT_FILE):
    process_source("Telegram", paths or [TG_GROUP_FILE], out_path, handle_telegram)


# -------------------------
# DISCORD
# -------------------------

DISCORD_MESSAGE_TYPES = ("Default", "Reply")

_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic"}
_VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
_AUDIO_EXT = {".mp3", ".ogg", ".wav", ".m4a", ".flac", ".opus"}


def get_discord_reply_id(msg):
    reference = msg.get("reference") or msg.get("messageReference")

    if isinstance(reference, dict):
        return (
            reference.get("messageId")
            or reference.get("message_id")
            or reference.get("id")
        )

    if isinstance(reference, str):
        return reference

    referenced = msg.get("referencedMessage")

    if isinstance(referenced, dict):
        return referenced.get("id")

    return None


def discord_media(msg):
    """Заглушка для сообщения без текста: [фото], [гиф], [голосовое] ... или пустая строка."""
    attachments = msg.get("attachments") or []

    if attachments:
        first = attachments[0] if isinstance(attachments[0], dict) else {}
        name = str(first.get("fileName") or first.get("url") or "").lower().split("?")[0]
        ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""

        if name.startswith("voice-message"):
            return "[голосовое]"
        if ext == ".gif":
            return "[гиф]"
        if ext in _IMAGE_EXT:
            return "[фото]"
        if ext in _VIDEO_EXT:
            return "[видео]"
        if ext in _AUDIO_EXT:
            return "[аудио]"

        return "[файл]"

    if msg.get("stickers"):
        return "[стикер]"

    return ""


def discord_skip_reason(msg, author):
    if msg.get("type", "Default") not in DISCORD_MESSAGE_TYPES:
        return "служебные сообщения (вход, закреп, команды ...)"

    if author.get("isBot"):
        return "боты"

    if is_skipped_author(author.get("id"), author.get("name"), author.get("nickname")):
        return "исключённые авторы"

    return None


def discord_reply(msg, message_map, stats):
    reply_id = get_discord_reply_id(msg)

    if not has_reply_id(reply_id):
        return None

    # Ищем исходное сообщение в экспорте, иначе берём встроенный объект referencedMessage
    target = message_map.get(str(reply_id))

    if target is None and isinstance(msg.get("referencedMessage"), dict):
        target = msg["referencedMessage"]

    if target is None:
        stats["ответ на отсутствующее сообщение (оставлено без reply)"] += 1
        return None

    content = prepare_content(target.get("content"))[0] or discord_media(target)

    if not content:
        stats["ответ на сообщение без текста и медиа (оставлено без reply)"] += 1
        return None

    author = target.get("author") or {}

    return create_reply(
        reply_id,
        author.get("id"),
        author.get("name"),
        author.get("nickname") or author.get("name"),
        content
    )


def handle_discord(data, stats):
    """Один канал в формате DiscordChatExporter."""
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        return None

    messages = data["messages"]
    guild = data.get("guild") or {}
    channel = data.get("channel") or {}

    name = " / ".join(x for x in (guild.get("name"), channel.get("name")) if x) or "channel"
    chat_id = "dc:" + str(channel.get("id") or name)

    # Индекс сообщений по ID (нужен, чтобы находить сообщения, на которые ответили)
    message_map = {
        str(m["id"]): m
        for m in messages
        if m.get("author") and m.get("id") is not None
    }

    records = []

    for msg in messages:
        author = msg.get("author")

        if not author or msg.get("id") is None:
            continue

        reason = discord_skip_reason(msg, author)

        if reason:
            stats[reason] += 1
            continue

        timestamp = parse_iso(msg.get("timestamp"))

        if timestamp is None:
            stats["без даты"] += 1
            continue

        content, has_url = prepare_content(msg.get("content"))

        if has_url and URL_MODE == "drop":
            stats["со ссылкой (URL_MODE = drop)"] += 1
            continue

        if not content:
            media = discord_media(msg)

            if KEEP_MEDIA_MESSAGES and media:
                content = media
            else:
                stats["пустые и медиа без текста"] += 1
                continue

        author_name = author.get("name")
        author_nickname = author.get("nickname") or author_name

        records.append(
            create_record(
                message_id=msg["id"],
                chat=name,
                chat_id=chat_id,
                timestamp=timestamp,
                author_id=author.get("id"),
                author_name=author_name,
                author_nickname=author_nickname,
                content=content,
                reply=discord_reply(msg, message_map, stats)
            )
        )

    records.sort(key=lambda r: r["timestamp"])
    return [records]


def process_discord(paths=None, out_path=DISCORD_OUTPUT_FILE):
    process_source("Discord", paths or [DISCORD_FILE], out_path, handle_discord)


# -------------------------
# MAIN
# -------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Чистка экспортов Telegram и DiscordChatExporter (подробности в начале файла)"
    )
    parser.add_argument("--tg", nargs="*", metavar="PATH",
                        help="файлы или папки с экспортами Telegram (без аргументов: только Discord/Telegram, что указан)")
    parser.add_argument("--discord", nargs="*", metavar="PATH",
                        help="файлы или папки с экспортами DiscordChatExporter")
    parser.add_argument("--tg-out", default=TG_GROUP_OUTPUT_FILE)
    parser.add_argument("--discord-out", default=DISCORD_OUTPUT_FILE)
    args = parser.parse_args()

    if args.tg is None and args.discord is None:
        process_telegram(out_path=args.tg_out)
        process_discord(out_path=args.discord_out)
    else:
        if args.tg:
            process_telegram(args.tg, args.tg_out)
        if args.discord:
            process_discord(args.discord, args.discord_out)