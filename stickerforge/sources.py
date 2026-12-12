"""Enumerate media in folders and .zip archives, skipping videos and odd files."""
from __future__ import annotations

import hashlib
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .config import IMAGE_EXTS, VIDEO_EXTS


@dataclass
class MediaItem:
    id: str            # stable id: sha1(source + member)[:12]
    source: str        # top-level folder or zip name (used for subject hints)
    container: str     # absolute path of folder root or zip file
    member: str        # relative path inside the container
    ext: str
    in_zip: bool

    @property
    def name(self) -> str:
        return Path(self.member).name


def _mk_id(container: str, member: str) -> str:
    return hashlib.sha1(f"{Path(container).name}::{member}".encode()).hexdigest()[:12]


def _skip_name(name: str) -> bool:
    base = Path(name).name
    return (base.startswith(".") or base.startswith("._") or "__MACOSX" in name
            or base.lower() == "thumbs.db")


def iter_media(inputs: list[Path]) -> Iterator[tuple[str, MediaItem | None, str]]:
    """Yields (kind, item, member) where kind is image|video|other."""
    for root in inputs:
        root = Path(root).expanduser().resolve()
        candidates: list[Path]
        if root.is_file():
            candidates = [root]
        else:
            candidates = sorted(p for p in root.iterdir() if not p.name.startswith("."))
        for c in candidates:
            if c.is_file() and c.suffix.lower() == ".zip":
                yield from _iter_zip(c)
            elif c.is_dir():
                if (c / ".stickerforge-work").exists():
                    continue  # never scan our own working dir
                yield from _iter_dir(c)
            elif c.is_file():
                yield from _iter_files(c.parent, [c], source=root.name)


def _classify(ext: str) -> str:
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    return "other"


def _iter_zip(zpath: Path):
    source = zpath.stem
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            if info.is_dir() or _skip_name(info.filename):
                continue
            ext = Path(info.filename).suffix.lower()
            kind = _classify(ext)
            item = MediaItem(_mk_id(str(zpath), info.filename), source, str(zpath),
                             info.filename, ext, True) if kind == "image" else None
            yield kind, item, info.filename


def _iter_dir(d: Path):
    files = sorted(p for p in d.rglob("*") if p.is_file())
    yield from _iter_files(d, files, source=d.name)


def _iter_files(root: Path, files, source: str):
    for p in files:
        rel = str(p.relative_to(root))
        if _skip_name(rel):
            continue
        ext = p.suffix.lower()
        kind = _classify(ext)
        item = MediaItem(_mk_id(str(root), rel), source, str(root), rel, ext, False) \
            if kind == "image" else None
        yield kind, item, rel


class Materializer:
    """Gives a real file path for an item, extracting zip members to a temp dir."""

    def __init__(self, tmp_dir: Path):
        self.tmp = Path(tmp_dir)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self._zips: dict[str, zipfile.ZipFile] = {}

    def path_for(self, item: MediaItem) -> Path:
        if not item.in_zip:
            return Path(item.container) / item.member
        zf = self._zips.get(item.container)
        if zf is None:
            zf = self._zips[item.container] = zipfile.ZipFile(item.container)
        out = self.tmp / f"{item.id}{item.ext}"
        with zf.open(item.member) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        return out

    def release(self, item: MediaItem, path: Path) -> None:
        if item.in_zip:
            path.unlink(missing_ok=True)

    def close(self):
        for zf in self._zips.values():
            zf.close()
        shutil.rmtree(self.tmp, ignore_errors=True)
