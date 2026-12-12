"""Upload the generated pack via the Telegram Bot API (stdlib only).

1. Create a bot with @BotFather and export TELEGRAM_BOT_TOKEN=...
2. Find your numeric user id (e.g. @userinfobot) and press /start in your bot.
3. python -m stickerforge --work WORK upload --name family_by_<botname> --title "Our family" --user-id 123
"""
from __future__ import annotations

import json
import os
import urllib.request
import uuid
from pathlib import Path

from .config import PACK_MAX_ANIMATED, PACK_MAX_STATIC

API = "https://api.telegram.org/bot{token}/{method}"
CHUNK = 50  # createNewStickerSet accepts up to 50 stickers at once


def _call(token: str, method: str, fields: dict, files: dict[str, Path]) -> dict:
    boundary = uuid.uuid4().hex
    body = bytearray()
    for k, v in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    for k, p in files.items():
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; "
                 f"filename=\"{p.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode()
        body += p.read_bytes() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(API.format(token=token, method=method), data=bytes(body),
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read())
    if not res.get("ok"):
        raise RuntimeError(f"{method}: {res}")
    return res


def upload(work: Path, name: str, title: str, user_id: int, kind: str = "static") -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("set TELEGRAM_BOT_TOKEN (from @BotFather)")
    manifest = json.loads((work / "out" / ("pack.json" if kind == "static" else "pack_animated.json")).read_text())
    manifest = manifest[: PACK_MAX_STATIC if kind == "static" else PACK_MAX_ANIMATED]
    fmt = "static" if kind == "static" else "animated"

    def sticker(i: int, m: dict) -> tuple[dict, Path]:
        path = work / "out" / m["file"]
        return {"sticker": f"attach://f{i}", "format": fmt, "emoji_list": [m.get("emoji") or "🙂"],
                "keywords": [w for w in (m.get("caption") or "").split()][:20]}, path

    first = manifest[:CHUNK]
    stickers, files = [], {}
    for i, m in enumerate(first):
        s, p = sticker(i, m)
        stickers.append(s)
        files[f"f{i}"] = p
    _call(token, "createNewStickerSet", {"user_id": user_id, "name": name, "title": title,
                                         "stickers": json.dumps(stickers, ensure_ascii=False)}, files)
    for i, m in enumerate(manifest[CHUNK:], start=CHUNK):
        s, p = sticker(0, m)
        _call(token, "addStickerToSet", {"user_id": user_id, "name": name,
                                          "sticker": json.dumps(s, ensure_ascii=False)}, {"f0": p})
    print(f"done: https://t.me/addstickers/{name}")
