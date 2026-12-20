"""
Экспорт истории Discord-каналов в JSON формата DiscordChatExporter.
Файлы подходят и для clean_chats.py (clean_data_sft.py), и для prepare_sft.py: кладите их в data/sft_raw/discord.

Нужно в .env:
  DISCORD_TOKEN=...               токен бота
  DISCORD_GUILD_ID=123            id сервера
  DISCORD_CHANNEL_IDS=111,222     id каналов через запятую (только они и будут выгружены)
  DISCORD_OUT_DIR=data/sft_raw/discord   (необязательно)

В Developer Portal (Bot -> Privileged Gateway Intents) включить Message Content Intent и Server Members Intent;
у бота на сервере должны быть права View Channel и Read Message History в этих каналах.

В файле сообщения ВСЕХ участников канала (в том числе тех, кто не давал согласия): они фильтруются позже через
people.json в prepare_sft.py, но сам экспорт храните приватно и не публикуйте.
"""
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import discord
from discord.ext import commands
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("DISCORD_TOKEN")
TARGET_GUILD = int(os.getenv("DISCORD_GUILD_ID") or 0)  # id в API числа, а в .env строки: сравнивать надо как числа
TARGET_CHANNELS = {int(x) for x in re.split(r"[,\s]+", os.getenv("DISCORD_CHANNEL_IDS") or "") if x.isdigit()}
OUT_DIR = Path(os.getenv("DISCORD_OUT_DIR") or "data/sft_raw/discord")

intents = discord.Intents.default()
intents.message_content = True  # без него content всех сообщений пустой
intents.members = True          # чтобы у авторов были серверные ники
bot = commands.Bot(command_prefix="!", intents=intents)

TYPE_NAMES = {"default": "Default", "reply": "Reply"}  # остальные (закрепы, входы, команды) парсеры пропускают


# ---------------------------------------------------------------------------
# сообщение -> словарь в формате DiscordChatExporter
# ---------------------------------------------------------------------------
def user_dict(u):
    return {"id": str(u.id), "name": u.name, "nickname": getattr(u, "display_name", None) or u.name, "isBot": bool(u.bot)}


def attachments_list(msg):
    return [{"id": str(a.id), "url": a.url, "fileName": a.filename, "fileSizeBytes": a.size} for a in msg.attachments]


def stickers_list(msg):
    return [{"id": str(s.id), "name": s.name} for s in msg.stickers]


def message_to_dict(msg):
    d = {
        "id": str(msg.id),
        "type": TYPE_NAMES.get(msg.type.name, msg.type.name),
        "timestamp": msg.created_at.astimezone(timezone.utc).isoformat(timespec="milliseconds"),
        "content": msg.content or "",  # сырой текст: упоминания остаются как <@id>, prepare_sft.py заменяет их на алиасы
        "author": user_dict(msg.author),
        "attachments": attachments_list(msg),
        "stickers": stickers_list(msg),
        "mentions": [user_dict(u) for u in msg.mentions],
    }
    ref = msg.reference
    # пересылки (forward) — не ответы: у них reference указывает на чужое исходное сообщение
    if ref is not None and ref.message_id and getattr(getattr(ref, "type", None), "name", "default") == "default":
        d["reference"] = {"messageId": str(ref.message_id),
                          "channelId": str(ref.channel_id) if ref.channel_id else None,
                          "guildId": str(ref.guild_id) if ref.guild_id else None}
        res = ref.resolved  # Message, DeletedReferencedMessage или None; нужен, если исходного сообщения нет в выгрузке
        if res is not None and hasattr(res, "author") and hasattr(res, "content"):
            d["referencedMessage"] = {"id": str(res.id), "content": res.content or "", "author": user_dict(res.author),
                                      "attachments": attachments_list(res), "stickers": stickers_list(res)}
    return d


async def write_message(msg, out):
    out.append(message_to_dict(msg))


# ---------------------------------------------------------------------------
# канал -> файл
# ---------------------------------------------------------------------------
def safe(s):
    return re.sub(r'[\\/:*?"<>|\s]+', "_", str(s)).strip("_")[:60] or "x"


def save_channel(guild, channel, messages):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{safe(guild.name)} - {safe(channel.name)} [{channel.id}].json"
    data = {"guild": {"id": str(guild.id), "name": guild.name},
            "channel": {"id": str(channel.id), "name": channel.name},
            "exportedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "messageCount": len(messages),
            "messages": messages}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # файл появляется целиком или не появляется
    return path


async def export_channel(guild, channel):
    perms = channel.permissions_for(guild.me)
    if not (perms.view_channel and perms.read_message_history):
        print(f"#{channel.name}: у бота нет прав View Channel / Read Message History, пропускаю")
        return
    messages = []
    try:
        async for msg in channel.history(limit=None, oldest_first=True):  # от старых к новым, как в DiscordChatExporter
            await write_message(msg, messages)
            if len(messages) % 1000 == 0:
                print(f"#{channel.name}: {len(messages)} сообщений...", flush=True)
    except discord.Forbidden:
        print(f"#{channel.name}: доступ запрещён, файл не сохранён")
        return
    if messages and not any(m["content"] for m in messages):
        print(f"#{channel.name}: у всех сообщений пустой текст. Включён ли Message Content Intent в Developer Portal?")
    path = save_channel(guild, channel, messages)
    print(f"#{channel.name}: {len(messages)} сообщений -> {path}")


_started = False


@bot.event
async def on_ready():
    global _started
    if _started:
        return
    _started = True
    print("Ready")
    try:
        guild = bot.get_guild(TARGET_GUILD)
        if guild is None:
            print(f"Сервер {TARGET_GUILD} не найден: бот на нём не состоит или неверный DISCORD_GUILD_ID")
            return
        channels = {c.id: c for c in guild.text_channels}
        for cid in sorted(TARGET_CHANNELS - set(channels)):
            print(f"Канал {cid} не найден на сервере (или бот его не видит)")
        for cid in TARGET_CHANNELS & set(channels):
            await export_channel(guild, channels[cid])
    finally:
        await bot.close()


if __name__ == "__main__":
    if not TOKEN or not TARGET_GUILD or not TARGET_CHANNELS:
        sys.exit("Заполните в .env DISCORD_TOKEN, DISCORD_GUILD_ID и DISCORD_CHANNEL_IDS (id каналов через запятую).")
    bot.run(TOKEN)