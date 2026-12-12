"""Configuration: family members, source hints and Telegram limits."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# --- Telegram sticker requirements (https://core.telegram.org/stickers) -------
STATIC_SIZE = 512             # one side exactly 512 px; we render 512x512
STATIC_MAX_BYTES = 256 * 1024  # Telegram allows 512 KB; we keep the stricter 256 KB
TGS_MAX_BYTES = 64 * 1024      # gzipped Lottie
TGS_FPS = 60
TGS_MAX_SECONDS = 3.0
PACK_MAX_STATIC = 120
PACK_MAX_ANIMATED = 50

IMAGE_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}
VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".avi", ".3gp", ".webm", ".mkv"}

CATEGORIES = ("tender", "funny", "info")
CATEGORY_UK = {"tender": "ніжні", "funny": "смішні", "info": "інформаційні"}


@dataclass
class Member:
    key: str
    name: str
    kind: str          # person | cat | dog | ...
    description: str = ""
    palette: str = ""  # optional colour hints for the minimalist vector ("toon") style


@dataclass
class Family:
    members: dict[str, Member] = field(default_factory=dict)
    # substring of a source folder/zip name -> list of member keys expected in it
    source_hints: dict[str, list[str]] = field(default_factory=dict)
    caption_language: str = "uk"

    def hints_for(self, source_name: str) -> list[str]:
        s = source_name.lower()
        for needle, keys in self.source_hints.items():
            if needle.lower() in s:
                return list(keys)
        return []

    def group_for(self, source_name: str) -> str:
        hints = self.hints_for(source_name)
        return hints[0] if hints else "other"


def load_family(path: Path | None) -> Family:
    if path is None or not Path(path).exists():
        return Family()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    members = {
        k: Member(key=k, name=v.get("name", k), kind=v.get("kind", "person"),
                  description=v.get("description", ""), palette=v.get("palette", ""))
        for k, v in data.get("members", {}).items()
    }
    return Family(members=members, source_hints=data.get("source_hints", {}),
                  caption_language=data.get("caption_language", "uk"))


def load_excluded(work: Path) -> set[str]:
    """Photo ids listed in <work>/exclude.txt (one per line, '#' comments) are never used."""
    f = Path(work) / "exclude.txt"
    if not f.exists():
        return set()
    return {l.split("#")[0].strip() for l in f.read_text().splitlines() if l.split("#")[0].strip()}
