"""Phase 3 — animated Telegram stickers (.tgs) from photos.

TGS is gzipped Lottie JSON and must be pure vector (no embedded bitmaps):
512x512, 60 fps, <= 3 s, <= 64 KB. So each rendered sticker is posterized and
traced into vector shapes (a "stacked" posterization: nested lightness layers,
which avoids gaps between colour regions), then the whole artwork gets a looped
transform animation chosen by the AI in phase 2 (bounce, wiggle, pulse, …).
Captions are real vector text: glyph outlines taken from the font with fontTools
(TGS forbids text layers), white stroke under a coloured fill, kept still so they
stay readable while the artwork moves.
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
from .render import CAPTION_COLORS, FONT_CANDIDATES, MARGIN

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


# ------------------------------------------------------------------ vector captions

_GLYPHS = None


def _glyph_source():
    """(cmap, glyphset, unitsPerEm) of the first caption font that has Cyrillic outlines."""
    global _GLYPHS
    if _GLYPHS is None:
        from fontTools.ttLib import TTFont
        for path, style in FONT_CANDIDATES:
            if not Path(path).exists():
                continue
            f = TTFont(path)
            cmap = f.getBestCmap()
            if not all(ord(c) in cmap for c in "ЖїЄ"):
                continue
            loc = None
            if style and "fvar" in f:
                inst = [i for i in f["fvar"].instances if f["name"].getDebugName(i.subfamilyNameID) == style]
                loc = dict(inst[0].coordinates) if inst else None
            _GLYPHS = (cmap, f.getGlyphSet(location=loc), f["head"].unitsPerEm)
            break
        else:
            raise RuntimeError("no font with Cyrillic glyphs for captions")
    return _GLYPHS


def _text_contours(text: str) -> tuple[list[list[tuple]], float, float, float]:
    """Glyph outlines in font units, y up: contours of cubic segments, plus ink bbox."""
    from fontTools.pens.basePen import BasePen
    cmap, gs, upm = _glyph_source()

    class Pen(BasePen):
        def __init__(self, glyphset, dx):
            super().__init__(glyphset)
            self.dx, self.contours, self.cur = dx, [], None

        def _p(self, pt):
            return (pt[0] + self.dx, pt[1])

        def _moveTo(self, pt):
            self.cur = {"start": self._p(pt), "segs": []}

        def _lineTo(self, pt):
            a = self.cur["segs"][-1][3] if self.cur["segs"] else self.cur["start"]
            b = self._p(pt)
            self.cur["segs"].append((a, a, b, b))

        def _curveToOne(self, p1, p2, p3):
            a = self.cur["segs"][-1][3] if self.cur["segs"] else self.cur["start"]
            self.cur["segs"].append((a, self._p(p1), self._p(p2), self._p(p3)))

        def _qCurveToOne(self, p1, p2):
            a = self.cur["segs"][-1][3] if self.cur["segs"] else self.cur["start"]
            q, b = self._p(p1), self._p(p2)
            c1 = (a[0] + 2 / 3 * (q[0] - a[0]), a[1] + 2 / 3 * (q[1] - a[1]))
            c2 = (b[0] + 2 / 3 * (q[0] - b[0]), b[1] + 2 / 3 * (q[1] - b[1]))
            self.cur["segs"].append((a, c1, c2, b))

        def _closePath(self):
            segs = self.cur["segs"]
            if segs and segs[-1][3] != self.cur["start"]:
                a, b = segs[-1][3], self.cur["start"]
                segs.append((a, a, b, b))
            if segs:
                self.contours.append(segs)
            self.cur = None

        _endPath = _closePath

    contours, x = [], 0.0
    space = 1.35 * (gs[cmap[ord(" ")]].width if ord(" ") in cmap else upm * 0.3)
    track = upm * 0.015          # a touch of letter-spacing: the white stroke eats into gaps
    for ch in text:
        name = cmap.get(ord(ch))
        if name is None or ch == " ":
            x += space
            continue
        pen = Pen(gs, x)
        gs[name].draw(pen)
        contours += pen.contours
        x += gs[name].width + track
    pts = [p for c in contours for seg in c for p in (seg[0], seg[3])]
    if not pts:
        return [], 0, 0, upm
    ys = [p[1] for p in pts]
    xs = [p[0] for p in pts]
    return contours, min(xs), max(xs), (min(ys), max(ys), upm)


def caption_layer(text: str, position: str, category: str, ind: int = 10) -> tuple[dict, float]:
    """Static shape layer with the caption; returns (layer, height reserved at 512 px)."""
    contours, x0, x1, (y0, y1, upm) = _text_contours(text)
    if not contours:
        return None, 0
    max_w = STATIC_SIZE - 2 * MARGIN
    size = 78.0
    while size > 30:
        stroke = max(4.0, size / 9)
        if (x1 - x0) * size / upm + 2 * stroke <= max_w:
            break
        size -= 4
    k = size / upm
    stroke = max(4.0, size / 9)
    ink_w, ink_h = (x1 - x0) * k, (y1 - y0) * k
    ox = (STATIC_SIZE - ink_w) / 2 - x0 * k
    top = MARGIN + stroke - 2 if position == "top" else STATIC_SIZE - MARGIN - stroke - ink_h
    oy = top + y1 * k                         # baseline-up font units -> y-down canvas

    def P(pt):
        return (pt[0] * k + ox, oy - pt[1] * k)

    shapes = []
    for c in contours:
        v, ti, to = [], [], []
        n = len(c)
        for j, (a, c1, c2, b) in enumerate(c):
            A, C1 = P(a), P(c1)
            C2_prev = P(c[j - 1][2])
            v.append([_r(A[0]), _r(A[1])])
            ti.append([_r(C2_prev[0] - A[0]), _r(C2_prev[1] - A[1])])
            to.append([_r(C1[0] - A[0]), _r(C1[1] - A[1])])
        shapes.append({"ty": "sh", "ks": {"a": 0, "k": {"i": ti, "o": to, "v": v, "c": True}}})
    r, g, b = CAPTION_COLORS.get(category, CAPTION_COLORS["funny"])
    items = shapes + [
        {"ty": "fl", "c": {"a": 0, "k": [_r(r / 255), _r(g / 255), _r(b / 255), 1]},
         "o": {"a": 0, "k": 100}, "r": 1},
        {"ty": "st", "c": {"a": 0, "k": [1, 1, 1, 1]}, "o": {"a": 0, "k": 100},
         "w": {"a": 0, "k": _r(2 * stroke)}, "lc": 2, "lj": 2},
        {"ty": "tr", "p": {"a": 0, "k": [0, 0]}, "a": {"a": 0, "k": [0, 0]},
         "s": {"a": 0, "k": [100, 100]}, "r": {"a": 0, "k": 0}, "o": {"a": 0, "k": 100}}]
    st = lambda v: {"a": 0, "k": v}  # noqa: E731
    layer = {"ddd": 0, "ind": ind, "ty": 4, "nm": "caption", "sr": 1,
             "ks": {"o": st(100), "r": st(0), "p": st([0, 0, 0]), "a": st([0, 0, 0]), "s": st([100, 100, 100])},
             "ao": 0, "shapes": [{"ty": "gr", "nm": "text", "it": items}],
             "ip": 0, "op": FRAMES, "st": 0, "bm": 0}
    return layer, ink_h + 2 * stroke + 6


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
    if any(L.get("ty") == 5 for L in anim["layers"]):
        errs.append("text layers not allowed (use glyph outlines)")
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
            polys, color, gop, stroke = [], None, 1.0, None
            for it in g["it"]:
                if it["ty"] == "sh":
                    polys.append(_bezier_points(it["ks"]["k"], 8))
                elif it["ty"] == "el":
                    w, h = it["s"]["k"]
                    ang = np.linspace(0, 2 * math.pi, 40)
                    polys.append(np.stack([np.cos(ang) * w / 2, np.sin(ang) * h / 2], 1))
                elif it["ty"] == "fl":
                    color = it["c"]["k"]
                    gop = it["o"]["k"] / 100
                elif it["ty"] == "st":
                    stroke = (it["c"]["k"], it["w"]["k"])
            if color is None:
                continue
            tp = [np.round((((pp - a) * s) @ R.T + p) * sc * 16).astype(np.int32) for pp in polys]
            passes = []
            if stroke:
                m = np.zeros((size, size), np.uint8)
                th = max(1, round(stroke[1] * sc * float(s[0])))
                cv2.polylines(m, tp, True, 255, th, cv2.LINE_AA, shift=4)
                passes.append((m, stroke[0]))
            m = np.zeros((size, size), np.uint8)
            cv2.fillPoly(m, tp, 255, cv2.LINE_AA, shift=4)
            passes.append((m, color))
            for m, col in passes:
                al = (m.astype(np.float32) / 255) * op * gop
                col = np.array(col[:3], np.float32) * 255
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

def _make_room(img: Image.Image, reserve: float, position: str) -> Image.Image:
    """Shrink the artwork so the caption band stays free."""
    if reserve <= 0:
        return img
    s = (STATIC_SIZE - reserve * 0.85) / STATIC_SIZE
    small = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    y = img.height - small.height if position == "top" else 0
    out.paste(small, ((img.width - small.width) // 2, y))
    return out


def make_tgs(img: Image.Image, kind: str, name: str, caption: str = "", position: str = "bottom",
             category: str = "funny") -> tuple[dict, bytes, tuple]:
    cap_layer, reserve = caption_layer(caption, position, category) if caption else (None, 0)
    img = _make_room(img, reserve, position)
    last = None
    for level in LEVELS:
        layers = trace(img, *level)
        if not layers:
            break
        anim = lottie(layers, kind, name)
        if cap_layer:
            anim["layers"].insert(0, cap_layer)   # first layer = drawn on top
        data = encode(anim)
        last = (anim, data, level)
        if len(data) <= BUDGET:
            return last
    if last is None:
        raise ValueError("nothing to trace")
    return last


def animate_all(work: Path, max_n: int = 20, captions: bool = True) -> list[dict]:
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
        cap = (m.get("caption") or "").strip() if captions else ""
        anim, data, level = make_tgs(img, kind, m["id"], cap, m.get("caption_position") or "bottom",
                                     m.get("category") or "funny")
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
