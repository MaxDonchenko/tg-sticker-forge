"""Phase 3 — animated Telegram stickers (.tgs) from photos.

TGS is gzipped Lottie JSON and must be pure vector (no embedded bitmaps):
512x512, 60 fps, <= 3 s, <= 64 KB. So each rendered sticker is posterized and
traced into vector shapes (a "stacked" posterization: nested lightness layers,
which avoids gaps between colour regions), then the whole artwork gets a looped
transform animation chosen by the AI in phase 2 (bounce, wiggle, pulse, …).
A GIF preview is rasterized from the same vector data.
"""
from __future__ import annotations

import gzip
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import STATIC_SIZE, TGS_FPS, TGS_MAX_BYTES

FRAMES = 120            # 2 s loop at 60 fps
BUDGET = TGS_MAX_BYTES - 4 * 1024
# (colours, simplification epsilon px, min region area px), tried in order until it fits
LEVELS = [(16, 0.9, 10), (14, 1.0, 12), (12, 1.0, 12), (10, 1.0, 14), (9, 1.3, 20), (8, 1.6, 28), (7, 2.0, 40), (6, 2.4, 60), (5, 3.0, 90),
          (4, 3.6, 130)]


def _r(x: float):
    v = round(float(x), 1)
    return int(v) if v == int(v) else v


# ------------------------------------------------------------------ tracing

def _smooth_path(pts: np.ndarray) -> dict:
    """Closed polygon -> Lottie bezier path with Catmull-Rom tangents (sharp corners kept)."""
    n = len(pts)
    v, ti, to = [], [], []
    for k in range(n):
        p_prev, p, p_next = pts[k - 1], pts[k], pts[(k + 1) % n]
        a, b = p - p_prev, p_next - p
        cosang = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
        t = (p_next - p_prev) / 6.0 if cosang > 0.2 else np.zeros(2)
        v.append([_r(p[0]), _r(p[1])])
        ti.append([_r(-t[0]), _r(-t[1])])
        to.append([_r(t[0]), _r(t[1])])
    return {"i": ti, "o": to, "v": v, "c": True}


def trace(img: Image.Image, n_colors: int, eps: float, min_area: float) -> list[dict]:
    """Returns layers bottom->top: {'color': (r,g,b), 'polys': [np.ndarray...]}"""
    rgba = np.array(img.convert("RGBA"))
    alpha = rgba[..., 3] > 140      # drops the soft shadow
    rgb = np.ascontiguousarray(rgba[..., :3])
    rgb = cv2.pyrMeanShiftFiltering(rgb, 6, 20)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    px = lab[alpha]
    if len(px) < 50:
        return []
    k = min(n_colors, len(px))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    sample = px[np.random.default_rng(0).choice(len(px), min(len(px), 20000), replace=False)]
    _, _, centers = cv2.kmeans(sample, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    d = ((lab[..., None, :] - centers[None, None]) ** 2).sum(-1)
    labels = d.argmin(-1).astype(np.uint8)
    labels = cv2.medianBlur(labels, 5)
    order = np.argsort(centers[:, 0])             # dark -> light
    rank = np.empty_like(order)
    rank[order] = np.arange(k)
    rmap = rank[labels]
    # colour of each layer = mean original colour of the pixels it finally shows
    # (more faithful than converting k-means centres back from Lab)
    centers_rgb = np.zeros((k, 3), np.float32)
    src = rgba[..., :3].astype(np.float32)
    for j in range(k):
        sel = alpha & (labels == j)
        centers_rgb[j] = src[sel].mean(0) if sel.any() else cv2.cvtColor(
            centers[None, j:j + 1].astype(np.uint8), cv2.COLOR_LAB2RGB)[0, 0]

    layers = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for i in range(k):
        m = (alpha & (rmap >= i)).astype(np.uint8) if i else alpha.astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        polys = []
        for c in cnts:
            if abs(cv2.contourArea(c)) < min_area:
                continue
            ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float32)
            if len(ap) >= 3:
                polys.append(ap)
        if polys:
            layers.append({"color": tuple(int(x) for x in centers_rgb[order[i]]), "polys": polys})
    return layers


# ------------------------------------------------------------------ animation

def _kf(times_vals: list[tuple[int, list[float]]]) -> dict:
    ks = []
    for t, val in times_vals:
        dims = len(val)
        ks.append({"t": t, "s": [_r(x) for x in val],
                   "i": {"x": [0.45] * dims, "y": [1] * dims},
                   "o": {"x": [0.55] * dims, "y": [0] * dims}})
    return {"a": 1, "k": ks}


def transform(kind: str, ax: float, ay: float, cx: float, cy: float) -> dict:
    """Layer transform with a seamless loop. (ax, ay) = bottom-centre anchor."""
    P = lambda dx=0, dy=0: [ax + dx, ay + dy, 0]  # noqa: E731
    S = lambda sx=100, sy=100: [sx, sy, 100]       # noqa: E731
    stat = lambda v: {"a": 0, "k": v}              # noqa: E731
    pos, scale, rot = stat(P()), stat(S()), stat(0)
    anchor = [ax, ay, 0]
    if kind == "bounce":
        pos = _kf([(0, P()), (14, P(0, -34)), (28, P()), (32, P()), (46, P(0, -20)), (60, P()),
                   (FRAMES, P())])
        scale = _kf([(0, S(108, 92)), (8, S(96, 104)), (28, S(100, 100)), (30, S(106, 94)),
                     (38, S(98, 102)), (60, S(104, 96)), (70, S(100, 100)), (FRAMES, S(108, 92))])
    elif kind == "wiggle":
        rot = _kf([(0, [0]), (15, [-7]), (45, [7]), (75, [-7]), (105, [7]), (FRAMES, [0])])
    elif kind == "pulse":
        anchor, pos = [cx, cy, 0], stat([cx, cy, 0])
        scale = _kf([(0, S()), (10, S(110, 110)), (20, S(100, 100)), (30, S(107, 107)),
                     (42, S()), (FRAMES, S())])
    elif kind == "shake":
        pos = _kf([(0, P())] + [(4 * j, P(9 if j % 2 else -9, 0)) for j in range(1, 10)]
                  + [(40, P()), (FRAMES, P())])
        rot = _kf([(0, [0]), (8, [-3]), (16, [3]), (24, [-3]), (32, [3]), (40, [0]), (FRAMES, [0])])
    elif kind == "float":
        pos = _kf([(0, P()), (60, P(0, -16)), (FRAMES, P())])
        rot = _kf([(0, [-2]), (60, [2]), (FRAMES, [-2])])
    elif kind == "peek":
        rot = _kf([(0, [0]), (20, [12]), (60, [12]), (80, [0]), (FRAMES, [0])])
        pos = _kf([(0, P()), (20, P(0, -8)), (60, P(0, -8)), (80, P()), (FRAMES, P())])
    elif kind == "spin":
        anchor, pos = [cx, cy, 0], stat([cx, cy, 0])
        rot = _kf([(0, [0]), (70, [360]), (FRAMES, [360])])
        scale = _kf([(0, S()), (35, S(85, 85)), (70, S()), (FRAMES, S())])
    return {"o": stat(100), "r": rot, "p": pos, "a": stat(anchor), "s": scale}


def lottie(layers: list[dict], kind: str, name: str) -> dict:
    allpts = np.concatenate([p for L in layers for p in L["polys"]])
    x0, y0 = allpts.min(0)
    x1, y1 = allpts.max(0)
    x0, y0, x1, y1 = (_r(v) for v in (x0, y0, x1, y1))
    ax, ay = _r((x0 + x1) / 2), y1
    cx, cy = _r((x0 + x1) / 2), _r((y0 + y1) / 2)

    def group(L, nm, color=None, opacity=100):
        r, g, b = color or L["color"]
        items = [{"ty": "sh", "ks": {"a": 0, "k": _smooth_path(p)}} for p in L["polys"]]
        items.append({"ty": "fl", "c": {"a": 0, "k": [_r(r / 255), _r(g / 255), _r(b / 255), 1]},
                      "o": {"a": 0, "k": opacity}, "r": 2})
        items.append({"ty": "tr", "p": {"a": 0, "k": [0, 0]}, "a": {"a": 0, "k": [0, 0]},
                      "s": {"a": 0, "k": [100, 100]}, "r": {"a": 0, "k": 0},
                      "o": {"a": 0, "k": 100}})
        return {"ty": "gr", "nm": nm, "it": items}

    # Lottie draws the first shape on top -> reverse (top layer first)
    shapes = [group(L, f"c{i}") for i, L in reversed(list(enumerate(layers)))]
    art = {"ddd": 0, "ind": 1, "ty": 4, "nm": "art", "sr": 1,
           "ks": transform(kind, ax, ay, cx, cy), "ao": 0, "shapes": shapes,
           "ip": 0, "op": FRAMES, "st": 0, "bm": 0}
    # soft ground shadow under the silhouette (static, scaled with bounce)
    shadow = {"ddd": 0, "ind": 2, "ty": 4, "nm": "shadow", "sr": 1,
              "ks": {"o": {"a": 0, "k": 22}, "r": {"a": 0, "k": 0},
                     "p": {"a": 0, "k": [_r(ax), _r(min(STATIC_SIZE - 12, ay + 2)), 0]},
                     "a": {"a": 0, "k": [0, 0, 0]}, "s": {"a": 0, "k": [100, 100, 100]}},
              "ao": 0, "shapes": [{"ty": "gr", "it": [
                  {"ty": "el", "p": {"a": 0, "k": [0, 0]},
                   "s": {"a": 0, "k": [_r((x1 - x0) * 0.7), 18]}},
                  {"ty": "fl", "c": {"a": 0, "k": [0, 0, 0, 1]}, "o": {"a": 0, "k": 100}, "r": 1},
                  {"ty": "tr", "p": {"a": 0, "k": [0, 0]}, "a": {"a": 0, "k": [0, 0]},
                   "s": {"a": 0, "k": [100, 100]}, "r": {"a": 0, "k": 0}, "o": {"a": 0, "k": 100}}]}],
              "ip": 0, "op": FRAMES, "st": 0, "bm": 0}
    layers_out = [art, shadow] if kind in ("bounce", "float") else [art]
    return {"tgs": 1, "v": "5.5.2", "fr": TGS_FPS, "ip": 0, "op": FRAMES, "w": STATIC_SIZE,
            "h": STATIC_SIZE, "nm": name, "ddd": 0, "assets": [], "layers": layers_out}


def encode(anim: dict) -> bytes:
    raw = json.dumps(anim, separators=(",", ":"), ensure_ascii=True).encode()
    return gzip.compress(raw, compresslevel=9, mtime=0)


def validate(anim: dict, data: bytes) -> list[str]:
    errs = []
    if len(data) > TGS_MAX_BYTES:
        errs.append(f"size {len(data)} > {TGS_MAX_BYTES}")
    if anim["w"] != 512 or anim["h"] != 512:
        errs.append("canvas must be 512x512")
    if anim["fr"] not in (30, 60):
        errs.append("fps must be 30 or 60")
    if (anim["op"] - anim["ip"]) / anim["fr"] > 3:
        errs.append("longer than 3 s")
    if anim.get("assets"):
        errs.append("no assets/images allowed")
    if any(L.get("ty") == 2 for L in anim["layers"]):
        errs.append("image layers not allowed")
    return errs


# ------------------------------------------------------------------ preview

def _value_at(prop: dict, t: float) -> list[float]:
    if not prop.get("a"):
        k = prop["k"]
        return k if isinstance(k, list) else [k]
    ks = prop["k"]
    if t <= ks[0]["t"]:
        return ks[0]["s"]
    for a, b in zip(ks, ks[1:]):
        if a["t"] <= t <= b["t"]:
            u = (t - a["t"]) / max(1e-6, b["t"] - a["t"])
            u = u * u * (3 - 2 * u)  # ease approximation
            return [x + (y - x) * u for x, y in zip(a["s"], b["s"])]
    return ks[-1]["s"]


def _bezier_points(path: dict, steps: int = 4) -> np.ndarray:
    v, i, o = (np.array(path[k], np.float32) for k in ("v", "i", "o"))
    pts = []
    n = len(v)
    for k in range(n):
        p0, p3 = v[k], v[(k + 1) % n]
        p1, p2 = p0 + o[k], p3 + i[(k + 1) % n]
        for s in range(steps):
            u = s / steps
            pts.append((1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3 * p3)
    return np.array(pts)


def render_frame(anim: dict, t: float, size: int = 256) -> Image.Image:
    sc = size / anim["w"]
    canvas = np.zeros((size, size, 4), np.uint8)
    for layer in reversed(anim["layers"]):     # bottom layer first
        ks = layer["ks"]
        a = np.array(_value_at(ks["a"], t)[:2])
        p = np.array(_value_at(ks["p"], t)[:2])
        s = np.array(_value_at(ks["s"], t)[:2]) / 100
        r = math.radians(_value_at(ks["r"], t)[0])
        op = _value_at(ks["o"], t)[0] / 100
        R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
        for g in reversed(layer["shapes"]):
            polys, color, gop = [], None, 1.0
            for it in g["it"]:
                if it["ty"] == "sh":
                    polys.append(_bezier_points(it["ks"]["k"]))
                elif it["ty"] == "el":
                    w, h = it["s"]["k"]
                    ang = np.linspace(0, 2 * math.pi, 40)
                    polys.append(np.stack([np.cos(ang) * w / 2, np.sin(ang) * h / 2], 1))
                elif it["ty"] == "fl":
                    color = it["c"]["k"]
                    gop = it["o"]["k"] / 100
            if color is None:
                continue
            tp = [(((pp - a) * s) @ R.T + p) * sc for pp in polys]
            m = np.zeros((size, size), np.uint8)
            cv2.fillPoly(m, [np.round(q * 16).astype(np.int32) for q in tp], 255, cv2.LINE_AA, shift=4)
            al = (m.astype(np.float32) / 255) * op * gop
            col = np.array(color[:3], np.float32) * 255
            base_a = canvas[..., 3:].astype(np.float32) / 255
            canvas[..., :3] = (col * al[..., None] + canvas[..., :3] * (1 - al[..., None])).astype(np.uint8)
            canvas[..., 3] = ((al + base_a[..., 0] * (1 - al)) * 255).astype(np.uint8)
    return Image.fromarray(canvas, "RGBA")


def preview_gif(anim: dict, dest: Path, size: int = 256, fps: int = 20) -> None:
    frames = []
    step = anim["fr"] / fps
    t = 0.0
    while t < anim["op"]:
        fr = render_frame(anim, t, size)
        bg = Image.new("RGBA", fr.size, (174, 200, 219, 255))
        frames.append(Image.alpha_composite(bg, fr).convert("RGB"))
        t += step
    frames[0].save(dest, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)


# ------------------------------------------------------------------ driver

def make_tgs(img: Image.Image, kind: str, name: str) -> tuple[dict, bytes, tuple]:
    last = None
    for level in LEVELS:
        layers = trace(img, *level)
        if not layers:
            break
        anim = lottie(layers, kind, name)
        data = encode(anim)
        last = (anim, data, level)
        if len(data) <= BUDGET:
            return last
    if last is None:
        raise ValueError("nothing to trace")
    return last


def animate_all(work: Path, max_n: int = 20) -> list[dict]:
    manifest = json.loads((work / "out" / "pack.json").read_text())
    out = work / "out" / "animated"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    result = []
    for m in manifest[:max_n]:
        src = work / "out" / m["file"]
        nocap = src.with_name(src.stem + "_nocap.png")
        img = Image.open(nocap if nocap.exists() else src)
        kind = m.get("animation") or "bounce"
        anim, data, level = make_tgs(img, kind, m["id"])
        errs = validate(anim, data)
        base = src.stem
        (out / f"{base}.tgs").write_bytes(data)
        preview_gif(anim, out / f"{base}_preview.gif")
        result.append({**m, "file": f"animated/{base}.tgs", "bytes": len(data),
                       "trace_level": list(level), "errors": errs})
        print(f"[tgs] {base}: {kind:6s} {len(data) / 1024:5.1f} KB colours={level[0]} "
              f"{'OK' if not errs else errs}")
    (work / "out" / "pack_animated.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    # still preview of frame 0 of every animation, to judge vector quality
    tiles = [render_frame(json.loads(gzip.decompress((work / "out" / r["file"]).read_bytes())), 0, 220)
             for r in result]
    if tiles:
        cols = 6
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 220, rows * 220), (174, 200, 219))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 220, (i // cols) * 220), t)
        sheet.save(work / "out" / "preview_animated.jpg", quality=88)
    return result
