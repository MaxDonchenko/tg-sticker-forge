"""Phase 1 orchestration: enumerate → probe (Vision) → score → dedupe → shortlist."""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import Family, load_excluded
from .metrics import load, score_record, subject_mask
from .probe import VisionProbe
from .sources import Materializer, MediaItem, iter_media


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def scan(inputs: list[Path], work: Path, family: Family, workers: int = 3,
         limit: int | None = None) -> None:
    cache = work / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    probe_path = work / "probe.jsonl"
    scores_path = work / "scores.jsonl"
    done = {r["id"] for r in _read_jsonl(probe_path)}

    stats = Counter()
    items: list[MediaItem] = []
    for kind, item, member in iter_media(inputs):
        stats[kind] += 1
        if kind == "image" and item and item.id not in done:
            items.append(item)
    if limit:
        items = items[:limit]
    print(f"[scan] found: {dict(stats)}; skipping videos/other; "
          f"{len(done)} already probed, {len(items)} to probe")
    (work / "inventory.json").write_text(json.dumps(dict(stats), indent=2))
    if not items:
        return

    q: queue.Queue = queue.Queue()
    for it in items:
        q.put(it)
    lock = threading.Lock()
    t0 = time.time()
    counter = [0]

    def worker(wi: int):
        vp = VisionProbe(cache)
        mat = Materializer(work / f"tmp_{wi}")
        with open(probe_path, "a", encoding="utf-8") as pf, \
                open(scores_path, "a", encoding="utf-8") as sf:
            while True:
                try:
                    it: MediaItem = q.get_nowait()
                except queue.Empty:
                    break
                try:
                    p = mat.path_for(it)
                    rec = vp.probe(it.id, p)
                    mat.release(it, p)
                except Exception as e:  # noqa: BLE001 - keep scanning on bad files
                    rec = {"id": it.id, "ok": False, "error": str(e)}
                rec.update({"source": it.source, "member": it.member, "container": it.container})
                sc = score_record(rec, family.group_for(it.source))
                sc.update({"source": it.source, "member": it.member})
                with lock:
                    pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    sf.write(json.dumps(sc, ensure_ascii=False) + "\n")
                    pf.flush(); sf.flush()
                    counter[0] += 1
                    n = counter[0]
                    if n % 50 == 0 or n == len(items):
                        el = time.time() - t0
                        print(f"[scan] {n}/{len(items)}  {el / n:.2f}s/img  "
                              f"eta {el / n * (len(items) - n) / 60:.1f} min", flush=True)
        vp.close()
        mat.close()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def rescore(work: Path, family: Family) -> None:
    """Recompute scores from cached probe results (for tuning weights)."""
    recs = _read_jsonl(work / "probe.jsonl")
    with open(work / "scores.jsonl", "w", encoding="utf-8") as sf:
        for rec in recs:
            sc = score_record(rec, family.group_for(rec.get("source", "")))
            sc.update({"source": rec.get("source"), "member": rec.get("member")})
            sf.write(json.dumps(sc, ensure_ascii=False) + "\n")
    print(f"[rescore] {len(recs)} records")


def _ts(s: str) -> float | None:
    try:
        return datetime.strptime(s, "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:  # noqa: BLE001
        return None


def select(work: Path, family: Family, n: int = 120, min_score: float = 45.0) -> list[dict]:
    """Dedupe bursts / near-duplicates and pick a balanced shortlist."""
    scores = {s["id"]: s for s in _read_jsonl(work / "scores.jsonl")}  # last wins
    excluded = load_excluded(work)
    rows = [s for s in scores.values() if s["id"] not in excluded]
    rejects = Counter(s["reject"].split(":")[0] for s in rows if s.get("reject"))
    ok = sorted((s for s in rows if not s.get("reject")), key=lambda s: -s["score"])
    print(f"[select] {len(rows)} scored, {len(ok)} usable; rejected: {dict(rejects)}")

    # greedy dedupe: best first; drop anything visually similar to an already kept shot
    kept: list[dict] = []
    for s in ok:
        t = _ts(s.get("date", ""))
        dup = False
        for k in kept:
            ham = bin(s["dhash"] ^ k["dhash"]).count("1")
            kt = _ts(k.get("date", ""))
            close_in_time = t is not None and kt is not None and abs(t - kt) < 90
            if ham <= 6 or (close_in_time and ham <= 16):
                dup = True
                break
        if not dup:
            kept.append(s)
    print(f"[select] after dedupe: {len(kept)}")

    good = [s for s in kept if s["score"] >= min_score]
    by_group: dict[str, list[dict]] = defaultdict(list)
    for s in good:
        by_group[s["group"]].append(s)
    groups = sorted(by_group)
    quota = max(1, n // max(1, len(groups)))
    short: list[dict] = []
    for g in groups:
        short += by_group[g][:quota]
    rest = sorted((s for s in good if s not in short), key=lambda s: -s["score"])
    short += rest[: max(0, n - len(short))]
    short.sort(key=lambda s: -s["score"])
    print("[select] shortlist per group: " +
          ", ".join(f"{g}={sum(1 for s in short if s['group'] == g)}" for g in groups))
    (work / "shortlist.json").write_text(json.dumps(short, indent=1, ensure_ascii=False))
    contact_sheets(work, short, work / "sheets")
    return short


def cutout_preview(rec: dict, size: int = 256, keep: str = "significant") -> np.ndarray | None:
    ld = load(rec)
    if ld is None:
        return None
    m, _ = subject_mask(ld, keep)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = ld.bgr[y0:y1, x0:x1]
    a = (ld.mask * m)[y0:y1, x0:x1]
    h, w = a.shape
    sc = (size - 8) / max(h, w)
    crop = cv2.resize(crop, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    a = cv2.resize(a, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_AREA)[..., None]
    tile = np.full((size, size, 3), 200, np.uint8)
    tile[(np.indices((size, size)).sum(0) // 16) % 2 == 0] = 230   # checkerboard
    oy, ox = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    reg = tile[oy:oy + crop.shape[0], ox:ox + crop.shape[1]].astype(np.float32)
    tile[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = (crop * a + reg * (1 - a)).astype(np.uint8)
    return tile


def contact_sheets(work: Path, short: list[dict], out: Path, cols: int = 6, rows: int = 5,
                   tile: int = 256) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("sheet_*.jpg"):
        old.unlink()
    probes = {r["id"]: r for r in _read_jsonl(work / "probe.jsonl")}
    per = cols * rows
    for si in range(0, len(short), per):
        chunk = short[si:si + per]
        sheet = np.full((rows * (tile + 22), cols * tile, 3), 255, np.uint8)
        for i, s in enumerate(chunk):
            t = cutout_preview(probes[s["id"]], tile)
            if t is None:
                continue
            r_, c_ = divmod(i, cols)
            y, x = r_ * (tile + 22), c_ * tile
            sheet[y:y + tile, x:x + tile] = t
            cv2.putText(sheet, f"{si + i:03d} {s['group']} {s['score']:.0f}", (x + 4, y + tile + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"sheet_{si // per:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
