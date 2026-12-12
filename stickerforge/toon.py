"""Phase 3b — minimalist animated stickers ("toon" style).

Instead of tracing the photo (lots of detail and artefacts), an AI illustrator looks
at each sticker and redraws it as a minimalist flat vector illustration: a rigged
SVG whose movable parts (body, head, ears, eyes, tail, arms, effect props) are
separate groups with joint pivots. The SVG is converted into Lottie shape layers
with parenting, and a procedural rig animates it as a 3-second, 60 fps, seamless
loop following classic animation principles:

  * pose-to-pose primary action with easing, anticipation and overshoot
    (hop, sway, tilt, nod, shake, wave, sleep, love, surprise, judge, chomp);
  * overlapping action / follow-through: ears, tail and head are driven by a
    damped spring simulated against the root's acceleration, run to steady state
    so the loop is seamless;
  * idle life: blinks, breathing, a lazy tail swish;
  * effect props (hearts, Zs, "!", sparkles) pop in, float and fade.

Telegram rules respected: 512x512, 60 fps, <= 3 s, <= 64 KB, no images, text,
masks, mattes, effects, expressions, gradients-on-strokes, repeaters or stars.
Previews are rendered with rlottie (the same renderer Telegram uses).
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import io
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from .config import STATIC_SIZE, TGS_FPS, TGS_MAX_BYTES, Family

FRAMES = 180                     # 3 s at 60 fps (Telegram maximum)
OUTLINE_W = 18                   # white sticker border (stroke width, px)
ACTIONS = ("hop", "sway", "tilt", "nod", "shake", "wave", "sleep", "love", "surprise",
           "judge", "chomp")
ROLES = ("body", "head", "ear_l", "ear_r", "eye_l", "eye_r", "mouth", "tail", "arm_l",
         "arm_r", "leg_l", "leg_r", "extra")
PARENT = {"head": "body", "tail": "body", "arm_l": "body", "arm_r": "body", "leg_l": "body",
          "leg_r": "body", "extra": "body", "ear_l": "head", "ear_r": "head",
          "eye_l": "head", "eye_r": "head", "mouth": "head", "body": "root"}
SILHOUETTE = {"body", "head", "ear_l", "ear_r", "tail", "arm_l", "arm_r", "leg_l", "leg_r",
              "extra"}


# =================================================================== AI illustrator

class ToonPlan(BaseModel):
    svg: str = Field(description="the complete rigged SVG document")
    action: Literal[ACTIONS]  # type: ignore[valid-type]
    notes: str = Field(description="one short sentence: what you drew and why this action")


TOON_PROMPT = """You are a character illustrator and animator making an ANIMATED Telegram sticker
pack. Read the image file {image} with the Read tool. It is a cut-out photo sticker
({description}). Redraw it as a MINIMALIST FLAT VECTOR ILLUSTRATION and rig it for animation.

STYLE (keep the whole pack consistent):
- Modern flat mascot / vector-emoji look: chunky simple shapes, smooth cubic curves, cute
  proportions (head a bit bigger), an expressive simple face. No photo detail, no texture,
  no fur strands except 2-4 stylised tufts, no shading gradients (at most one flat shade
  colour per part). About 6-10 flat colours per character, 25-70 shapes total.
- Every filled shape of a character gets the same outline: stroke="#2E2A2B"
  stroke-width="7" stroke-linejoin="round" stroke-linecap="round". Small face details
  (pupils, highlights, nose, whiskers) may use no stroke or stroke-width 4-5.
- Keep the photo's pose, emotion and the identifying features below. Exaggerate the
  emotion a little so it reads at small size. No text or letters (except a stylised Z or
  ?/! drawn as paths inside an fx prop).
{family}

SVG FORMAT (strict; it is converted to Lottie automatically):
- <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"> ... </svg>
- Allowed elements: g, path, circle, ellipse, rect, polygon, polyline, line. Attributes: id,
  data-pivot, fill, stroke, stroke-width, stroke-linecap, stroke-linejoin, fill-rule,
  opacity, transform. NO gradients, filters, masks, clipPath, text, image, use, style/CSS.
- Only TOP-LEVEL <g> groups (no nested groups), each one movable part, id from:
  body, head, ear_l, ear_r, eye_l, eye_r, mouth, tail, arm_l, arm_r, leg_l, leg_r, extra,
  fx_1, fx_2, fx_3. Skip parts that are not visible. For a second character in the
  picture add the suffix _2 to all its ids (body_2, head_2, ...); at most 2 characters.
  "extra" = anything else attached to the body (a blanket, a paw, a toy, clothes).
- Paint order = document order (later on top). Typical: tail, leg_*, body, arm_l, ear_l,
  ear_r, head, eye_l, eye_r, mouth, arm_r, fx_*. Ears drawn before the head sit behind it.
- Every group needs data-pivot="x y": the joint it rotates around — head: the neck;
  ear: its base; tail: where it joins the body; arm: the shoulder; leg: the hip;
  eye: its centre; mouth: its centre; body: bottom centre (on the ground); fx: its centre.
- eye_l / eye_r contain ONLY the eye shapes (they blink by squashing vertically). If the
  eyes are closed in the picture, draw closed eyes (curved lines) in those groups.
- Composition: the character(s) fill the box x 60..452, y 96..466 (feet / bottom on
  y = 462, nothing below 470 except the outline). fx props go in free space near the
  top or sides, inside 28..484, size 40-90 px. Leave ~40 px headroom above the head for
  jumping actions.

ANIMATION — choose ONE action that best fits the emotion:
  hop (happy, excited), sway (playful, dancing, cheeky), tilt (curious, question, cute),
  nod (yes, agree, listening), shake (no, annoyed, refusing), wave (hello/bye — needs arm_r),
  sleep (sleepy, calm, loaf — eyes closed), love (tender, cuddly, hugs), surprise (shock,
  wow), judge (suspicious, squinting, sassy), chomp (eating, hungry, licking).
fx props that suit the action: sleep → 2-3 "Z" shapes; love → 2-3 small hearts; surprise →
"!" or sparkles; tilt → "?"; judge/shake → an anger vein or sweat drop; hop → sparkles;
chomp → a crumb or a fish bone. fx are optional, max 3, simple bold shapes with the same outline.

Answer with JSON: svg (the full SVG document), action, notes."""


def family_block(family: Family, subjects: list[str]) -> str:
    lines = ["Characters (identifying features and colours to use):"]
    for k in subjects:
        m = family.members.get(k)
        if m:
            lines.append(f"- {m.name} ({m.kind}): {m.description}. Palette: {m.palette or 'from photo'}")
    return "\n".join(lines) if len(lines) > 1 else ""


def draw(image: Path, description: str, family_txt: str, model: str, effort: str) -> ToonPlan:
    prompt = TOON_PROMPT.format(image=image.name, description=description, family=family_txt)
    schema = json.dumps(ToonPlan.model_json_schema())
    cmd = ["claude", "-p", prompt, "--output-format", "json", "--json-schema", schema,
           "--allowedTools", "Read", "--model", model, "--effort", effort]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=image.parent, timeout=1500)
    if r.returncode != 0:
        raise RuntimeError(f"claude failed: {r.stderr[-300:] or r.stdout[-300:]}")
    out = json.loads(r.stdout)
    payload = out.get("structured_output")
    if payload is None:
        txt = out.get("result", "")
        payload = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
    return ToonPlan.model_validate(payload)


# =================================================================== SVG -> parts

def _r(x: float, nd: int = 1):
    v = round(float(x), nd)
    return int(v) if v == int(v) else v


def _color(c) -> list[float] | None:
    if c is None or c.value is None:
        return None
    try:
        if c.alpha == 0:
            return None
    except Exception:  # noqa: BLE001
        pass
    return [_r(c.red / 255, 3), _r(c.green / 255, 3), _r(c.blue / 255, 3), 1]


def _lottie_paths(path) -> list[dict]:
    """svgelements Path -> list of Lottie bezier shapes (one per subpath)."""
    from svgelements import Arc, Close, CubicBezier, Line, Move, QuadraticBezier

    out, cur = [], None

    def flush(closed: bool):
        nonlocal cur
        if cur and len(cur["v"]) >= 2:
            v, i, o = cur["v"], cur["i"], cur["o"]
            if closed and len(v) > 1 and np.hypot(v[-1][0] - v[0][0], v[-1][1] - v[0][1]) < 0.05:
                i[0] = i[-1]
                v.pop(), i.pop(), o.pop()
            out.append({"v": [[_r(a), _r(b)] for a, b in v], "i": [[_r(a), _r(b)] for a, b in i],
                        "o": [[_r(a), _r(b)] for a, b in o], "c": closed})
        cur = None

    def add_cubic(p0, c1, c2, p3):
        if cur is None:
            return
        cur["o"][-1] = [c1[0] - p0[0], c1[1] - p0[1]]
        cur["v"].append([p3[0], p3[1]])
        cur["i"].append([c2[0] - p3[0], c2[1] - p3[1]])
        cur["o"].append([0, 0])

    for seg in path:
        if isinstance(seg, Move):
            flush(False)
            cur = {"v": [[seg.end.x, seg.end.y]], "i": [[0, 0]], "o": [[0, 0]]}
        elif isinstance(seg, Close):
            if cur is not None:
                s, e = seg.start, seg.end
                if s is not None and e is not None and (abs(s.x - e.x) > 0.05 or abs(s.y - e.y) > 0.05):
                    add_cubic((s.x, s.y), (s.x, s.y), (e.x, e.y), (e.x, e.y))
            flush(True)
        elif isinstance(seg, Line):
            add_cubic((seg.start.x, seg.start.y), (seg.start.x, seg.start.y),
                      (seg.end.x, seg.end.y), (seg.end.x, seg.end.y))
        elif isinstance(seg, CubicBezier):
            add_cubic((seg.start.x, seg.start.y), (seg.control1.x, seg.control1.y),
                      (seg.control2.x, seg.control2.y), (seg.end.x, seg.end.y))
        elif isinstance(seg, QuadraticBezier):
            p0, q, p3 = seg.start, seg.control, seg.end
            c1 = (p0.x + 2 / 3 * (q.x - p0.x), p0.y + 2 / 3 * (q.y - p0.y))
            c2 = (p3.x + 2 / 3 * (q.x - p3.x), p3.y + 2 / 3 * (q.y - p3.y))
            add_cubic((p0.x, p0.y), c1, c2, (p3.x, p3.y))
        elif isinstance(seg, Arc):
            for cb in seg.as_cubic_curves():
                add_cubic((cb.start.x, cb.start.y), (cb.control1.x, cb.control1.y),
                          (cb.control2.x, cb.control2.y), (cb.end.x, cb.end.y))
    flush(False)
    return out


def parse_svg(text: str) -> list[dict]:
    """-> parts in paint order: {id, role, char, pivot, shapes:[{paths, fill, stroke, width,
    rule, opacity}], bbox}"""
    from svgelements import SVG, Group, Path, Shape

    text = re.sub(r"<\?xml[^>]*>", "", text)
    svg = SVG.parse(io.StringIO(text), reify=True, width=512, height=512)
    parts = []
    loose = []

    def shapes_of(node) -> list[dict]:
        res = []
        for el in node.select():
            if not isinstance(el, Shape):
                continue
            p = Path(el)
            p.reify()
            paths = _lottie_paths(p)
            if not paths:
                continue
            fill, stroke = _color(el.fill), _color(el.stroke)
            if fill is None and stroke is None:
                continue
            width = float(el.stroke_width or 0) if stroke else 0
            try:
                width *= math.sqrt(abs(el.transform.determinant)) if el.transform else 1
            except Exception:  # noqa: BLE001
                pass
            op = 1.0
            for key in ("opacity", "fill-opacity"):
                try:
                    op *= float(el.values.get(key, 1))
                except (TypeError, ValueError):
                    pass
            rule = 2 if str(el.values.get("fill-rule", "")).lower() == "evenodd" else 1
            pts = np.array([v for pa in paths for v in pa["v"]], np.float32)
            res.append({"paths": paths, "fill": fill, "stroke": stroke if width > 0 else None,
                        "width": width, "rule": rule, "opacity": op, "pts": pts})
        return res

    for node in svg:
        if isinstance(node, Group):
            gid = (node.id or "").strip()
            sh = shapes_of(node)
            if not sh:
                continue
            m = re.fullmatch(r"([a-z_]+?)(?:_(\d))?", gid)
            role, char = (m.group(1), int(m.group(2) or 1)) if m else ("extra", 1)
            if role.startswith("fx"):
                role, char = ("fx", 0)
                fxn = gid
            else:
                fxn = None
            if role not in ROLES and role != "fx":
                role = "extra"
            pts = np.concatenate([s["pts"] for s in sh])
            bbox = (*pts.min(0), *pts.max(0))
            piv = node.values.get("data-pivot")
            pivot = None
            if piv:
                try:
                    pivot = [float(x) for x in re.split(r"[ ,]+", piv.strip())[:2]]
                except ValueError:
                    pivot = None
            parts.append({"id": fxn or gid, "role": role, "char": char, "pivot": pivot,
                          "shapes": sh, "bbox": bbox})
        elif isinstance(node, Shape):
            loose.extend(shapes_of(node))
    if loose:   # shapes outside any group: treat as part of the body
        pts = np.concatenate([s["pts"] for s in loose])
        parts.insert(0, {"id": "extra_loose", "role": "extra", "char": 1, "pivot": None,
                         "shapes": loose, "bbox": (*pts.min(0), *pts.max(0))})
    for p in parts:
        if p["pivot"] is None:
            x0, y0, x1, y1 = p["bbox"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            p["pivot"] = {"head": [cx, y1 - 0.1 * (y1 - y0)], "body": [cx, y1],
                          "ear_l": [cx, y1], "ear_r": [cx, y1]}.get(p["role"], [cx, cy])
    return parts


# =================================================================== motion helpers

T = np.arange(FRAMES + 1, dtype=np.float64)


def _ease(u: np.ndarray, kind: str) -> np.ndarray:
    u = np.clip(u, 0, 1)
    if kind == "lin":
        return u
    if kind == "out":       # decelerate
        return 1 - (1 - u) ** 3
    if kind == "in":        # accelerate
        return u ** 3
    if kind == "back":      # overshoot then settle
        c = 1.9
        return 1 + (c + 1) * (u - 1) ** 3 + c * (u - 1) ** 2
    return u * u * (3 - 2 * u) if kind == "smooth" else np.where(u < .5, 4 * u ** 3, 1 - (-2 * u + 2) ** 3 / 2)


def keys(pts: list[tuple], shift: float = 0) -> np.ndarray:
    """Pose-to-pose curve over the loop. pts = [(frame, value, ease_into_this_key), ...];
    values hold before the first and after the last key (keep first == last for loops)."""
    t = (T - shift) % FRAMES
    out = np.full_like(t, float(pts[0][1]))
    for (f0, v0, *_), (f1, v1, *e) in zip(pts, pts[1:]):
        kind = e[0] if e else "io"
        sel = (t >= f0) & (t <= f1)
        out[sel] = v0 + (v1 - v0) * _ease((t[sel] - f0) / max(1e-6, f1 - f0), kind)
    out[t > pts[-1][0]] = pts[-1][1]
    return out


def wave_(period: float, amp: float, phase: float = 0) -> np.ndarray:
    """Seamless sine; period must divide FRAMES."""
    return amp * np.sin(2 * math.pi * (T / period) + phase)


def spring_follow(drive: np.ndarray, freq: float = 1 / 26, damping: float = 0.22) -> np.ndarray:
    """Overlapping action: damped spring x'' = -w^2 x - 2zw x' - drive, run for several
    loops so the periodic steady state is reached (seamless loop)."""
    w = 2 * math.pi * freq
    x = v = 0.0
    d = np.concatenate([drive[:-1]] * 6)
    res = np.empty_like(d)
    for k, a in enumerate(d):
        v += (-w * w * x - 2 * damping * w * v - a)
        x += v
        res[k] = x
    last = res[-FRAMES:]
    return np.append(last, last[0])


def accel(x: np.ndarray) -> np.ndarray:
    xp = np.concatenate([x[-2:-1], x, x[1:2]])
    return xp[2:] - 2 * xp[1:-1] + xp[:-2]


def zero() -> np.ndarray:
    return np.zeros_like(T)


class Motion:
    """Per-layer additive transform tracks (frames 0..FRAMES)."""

    def __init__(self):
        self.dx, self.dy, self.rot = zero(), zero(), zero()
        self.sx, self.sy = np.full_like(T, 100.0), np.full_like(T, 100.0)
        self.op = np.full_like(T, 100.0)


def blink(frames: list[int], shift: float = 0) -> np.ndarray:
    sy = np.full_like(T, 100.0)
    for f in frames:
        sy = np.minimum(sy, keys([(0, 100), (f, 100), (f + 4, 8, "in"), (f + 6, 8), (f + 11, 100, "out"),
                                  (FRAMES, 100)], shift))
    return sy


# =================================================================== actions

def choreograph(parts: list[dict], action: str) -> dict[str, Motion]:
    """Motion for every layer id ('root', 'root_2', part ids)."""
    chars = sorted({p["char"] for p in parts if p["char"] > 0}) or [1]
    roles = {(p["char"], p["role"]) for p in parts}
    mo: dict[str, Motion] = {}
    sleepy = action == "sleep"

    for ci, ch in enumerate(chars):
        sfx = "" if ch == 1 else f"_{ch}"
        sh = 9.0 * ci                      # second character slightly later (overlap)
        R, B, H = Motion(), Motion(), Motion()
        A_r, A_l, Tl, M = Motion(), Motion(), Motion(), Motion()
        El, Er, Yl, Yr = Motion(), Motion(), Motion(), Motion()

        # ---- idle life (all actions)
        B.sy = 100 + wave_(90 if not sleepy else 180, 1.2 if not sleepy else 3.2, -sh / 14)
        B.sx = 100 - (B.sy - 100) * 0.4
        Tl.rot = wave_(90, 7 if not sleepy else 3, 0.6 - sh / 14)
        if not sleepy:
            Yl.sy = Yr.sy = blink([62, 150] if action != "judge" else [160], sh)
        El.rot = keys([(0, 0), (112, 0), (116, -9, "out"), (124, 2), (132, 0), (FRAMES, 0)], sh)

        # ---- primary action
        if action == "hop":
            R.dy = keys([(0, 0), (14, 0), (30, -78, "out"), (48, 0, "in"), (96, 0), (108, 0),
                         (122, -44, "out"), (136, 0, "in"), (FRAMES, 0)], sh)
            R.sy = keys([(0, 100), (12, 86), (20, 110, "out"), (30, 102), (44, 106), (50, 84, "out"),
                         (60, 105), (68, 98), (76, 100), (104, 92), (112, 106), (130, 102), (138, 90, "out"),
                         (148, 103), (156, 100), (FRAMES, 100)], sh)
            R.sx = 100 - (R.sy - 100) * 0.8
            A_r.rot = A_l.rot = keys([(0, 0), (20, -18, "out"), (40, 0), (FRAMES, 0)], sh)
        elif action == "sway":
            R.rot = wave_(90, 7, -sh / 14)
            R.dx = wave_(90, 10, -sh / 14)
            R.dy = -np.abs(wave_(90, 12, -sh / 14))
            H.rot = -wave_(90, 5, -sh / 14 - 0.9)
        elif action == "tilt":
            H.rot = keys([(0, 0), (14, 3), (34, -17, "back"), (96, -17), (104, -15), (124, 10, "back"),
                          (160, 10), (FRAMES, 0)], sh)
            R.rot = keys([(0, 0), (34, -3), (96, -3), (124, 2), (160, 2), (FRAMES, 0)], sh)
            El.rot = keys([(0, 0), (36, 0), (40, -12, "out"), (50, 3), (58, 0), (FRAMES, 0)], sh)
        elif action == "nod":
            for f0 in (20, 50, 110):
                H.dy += keys([(0, 0), (f0, 0), (f0 + 9, 11, "out"), (f0 + 22, -2), (f0 + 28, 0), (FRAMES, 0)], sh)
            H.sy = 100 - H.dy * 0.35
            R.dy = H.dy * 0.25
        elif action == "shake":
            osc = np.sin(2 * math.pi * ((T - sh) % FRAMES - 22) / 16)
            env = keys([(0, 0), (22, 0), (30, 1, "out"), (70, 0.15), (78, 0), (FRAMES, 0)], sh)
            H.rot = 13 * osc * env
            R.dx = -4 * osc * env
            R.sy = keys([(0, 100), (14, 95), (24, 103, "out"), (40, 100), (FRAMES, 100)], sh)
            R.sx = 100 - (R.sy - 100) * 0.7
        elif action == "wave":
            arm = "arm_r" if (ch, "arm_r") in roles else "arm_l"
            Aw = A_r if arm == "arm_r" else A_l
            sgn = 1 if arm == "arm_r" else -1
            Aw.rot = sgn * keys([(0, 0), (16, 12), (30, -38, "back"), (46, -14), (62, -38), (78, -14),
                                 (94, -38), (110, -14), (126, -38), (150, 0, "smooth"), (FRAMES, 0)], sh)
            H.rot = keys([(0, 0), (30, sgn * 6, "back"), (126, sgn * 6), (150, 0), (FRAMES, 0)], sh)
            R.rot = keys([(0, 0), (30, sgn * 2), (126, sgn * 2), (150, 0), (FRAMES, 0)], sh)
        elif action == "sleep":
            H.dy = wave_(180, 4, -sh / 28)
            H.rot = wave_(180, 2.5, 1 - sh / 28)
        elif action == "love":
            beat = zero()
            for f0 in (8, 26, 98, 116):
                beat += keys([(0, 0), (f0, 0), (f0 + 6, 1, "out"), (f0 + 16, 0), (FRAMES, 0)], sh)
            R.sx = 100 + 7 * beat
            R.sy = 100 - 5 * beat
            H.rot = keys([(0, 0), (40, 8, "back"), (150, 8), (FRAMES, 0)], sh)
            R.rot = keys([(0, 0), (40, 2), (150, 2), (FRAMES, 0)], sh)
        elif action == "surprise":
            R.sy = keys([(0, 100), (16, 88, "smooth"), (24, 116, "out"), (36, 96), (46, 103), (56, 100),
                         (140, 100), (160, 100), (FRAMES, 100)], sh)
            R.sx = 100 - (R.sy - 100) * 0.8
            R.dy = keys([(0, 0), (16, 0), (26, -36, "out"), (42, 0, "in"), (FRAMES, 0)], sh)
            jit = np.sin(2 * math.pi * T / 6) * keys([(0, 0), (40, 0), (44, 1), (80, 1), (90, 0), (FRAMES, 0)], sh)
            R.dx = 3 * jit
            Yl.sy = Yr.sy = keys([(0, 100), (18, 100), (24, 128, "out"), (120, 128), (140, 100), (FRAMES, 100)], sh)
            Yl.sx = Yr.sx = Yl.sy
        elif action == "judge":
            Yl.sy = Yr.sy = keys([(0, 100), (20, 100), (34, 45, "out"), (130, 45), (144, 100),
                                  (FRAMES, 100)], sh)
            H.rot = keys([(0, 0), (34, -6, "smooth"), (130, -6), (150, 0), (FRAMES, 0)], sh)
            Tl.rot = Tl.rot + keys([(0, 0), (60, 0), (68, 22, "out"), (80, -6), (92, 0), (FRAMES, 0)], sh)
            H.dx = keys([(0, 0), (34, -5), (130, -5), (150, 0), (FRAMES, 0)], sh)
        elif action == "chomp":
            for f0 in (10, 40, 70, 110, 140):
                c = keys([(0, 0), (f0, 0), (f0 + 7, 1, "out"), (f0 + 16, 0), (FRAMES, 0)], sh)
                H.dy += 7 * c
                M.sy -= 45 * c
            H.sy = 100 - H.dy * 0.5

        # ---- overlapping action / follow-through, driven by the root's acceleration
        ay = accel(R.dy - (R.sy - 100) * 1.6)
        ax = accel(R.dx) + accel(R.rot) * 2.5
        hr = accel(H.rot)
        H.dy += np.clip(spring_follow(ay * 0.35, 1 / 18, 0.32), -7, 7)
        ears = spring_follow(ay * 3.2 + hr * 1.2, 1 / 18, 0.2)
        El.rot += np.clip(ears, -25, 25) + spring_follow(ax * 2.0, 1 / 18, 0.2)
        Er.rot = -El.rot.copy() + spring_follow(ax * 2.0, 1 / 18, 0.2) * 2
        Tl.rot += np.clip(spring_follow(ay * 2.6 + ax * 3.0, 1 / 30, 0.2), -24, 24)
        if action != "wave":
            arms = np.clip(spring_follow(ay * 3.0 + ax * 2.0, 1 / 20, 0.22), -20, 20)
            A_r.rot += -arms
            A_l.rot += arms

        mo["root" + sfx] = R
        for role, m in (("body", B), ("head", H), ("arm_r", A_r), ("arm_l", A_l), ("tail", Tl),
                        ("mouth", M), ("ear_l", El), ("ear_r", Er), ("eye_l", Yl), ("eye_r", Yr)):
            mo[role + sfx] = m

    # ---- effect props
    fx = [p for p in parts if p["role"] == "fx"]
    for k, p in enumerate(fx):
        m = Motion()
        if action in ("sleep", "love"):
            per = 90
            off = k * per / max(1, len(fx))
            u = ((T - off) % per) / per
            m.dy = -70 * _ease(u, "lin") + 20
            m.dx = 9 * np.sin(2 * math.pi * u + k)
            # pop in, drift up, shrink away (a fading outline would look like a grey ghost)
            grow = _ease(np.clip(u / 0.18, 0, 1), "back")
            shrink = 1 - _ease(np.clip((u - 0.72) / 0.22, 0, 1), "in")
            m.sx = m.sy = 100 * np.clip(grow * shrink, 0, 1.2)
            m.op = 100 * np.clip(np.minimum(u / 0.04, (0.97 - u) / 0.04), 0, 1)
            if action == "love":
                m.rot = 10 * np.sin(2 * math.pi * u * 2 + k)
        else:
            f0 = {"surprise": 22, "hop": 26, "tilt": 34}.get(action, 30) + 8 * k
            m.sx = m.sy = keys([(0, 0), (f0, 0), (f0 + 10, 120, "out"), (f0 + 18, 92), (f0 + 26, 100),
                                (150, 100), (164, 0, "in"), (FRAMES, 0)])
            m.rot = wave_(60, 6, k)
            m.dy = wave_(90, 5, k * 1.3)
        mo[p["id"]] = m
    return mo


# =================================================================== Lottie

def _rdp(times: np.ndarray, vals: np.ndarray, tol: float) -> list[int]:
    """Indices of keyframes needed so that linear interpolation stays within tol."""
    keep = {0, len(times) - 1}
    stack = [(0, len(times) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = vals[a + 1:b]
        ta = (times[a + 1:b] - times[a]) / (times[b] - times[a])
        lin = vals[a][None] + (vals[b] - vals[a])[None] * ta[:, None]
        err = np.abs(seg - lin).max(1)
        j = int(err.argmax())
        if err[j] > tol:
            m = a + 1 + j
            keep.add(m)
            stack += [(a, m), (m, b)]
    return sorted(keep)


def _prop(vals: np.ndarray, tol: float, static_tol: float | None = None) -> dict:
    """vals: (FRAMES+1, dims). Static if it never moves, else linear keyframes."""
    vals = np.asarray(vals, np.float64)
    if vals.ndim == 1:
        vals = vals[:, None]
    if np.abs(vals - vals[0]).max() <= (static_tol if static_tol is not None else tol):
        v = [_r(x, 2) for x in vals[0]]
        return {"a": 0, "k": v if len(v) > 1 else v[0]}
    idx = _rdp(T, vals, tol)
    ks = []
    for n, i in enumerate(idx):
        k = {"t": int(T[i]), "s": [_r(x, 2) for x in vals[i]]}
        if n < len(idx) - 1:
            d = vals.shape[1]
            k["i"] = {"x": [1] * d, "y": [1] * d}
            k["o"] = {"x": [0] * d, "y": [0] * d}
        ks.append(k)
    return {"a": 1, "k": ks}


def _ks(anchor, base_pos, m: Motion | None, tol: float = 0.25) -> dict:
    m = m or Motion()
    pos = np.stack([base_pos[0] + m.dx, base_pos[1] + m.dy, zero()], 1)
    scale = np.stack([m.sx, m.sy, np.full_like(T, 100.0)], 1)
    return {"o": _prop(m.op, 0.8), "r": _prop(m.rot, tol), "p": _prop(pos, tol),
            "a": {"a": 0, "k": [_r(anchor[0]), _r(anchor[1]), 0]}, "s": _prop(scale, 0.35)}


def _opacity_only(m: Motion | None) -> Motion | None:
    """Parenting passes transforms but not opacity: outline layers copy the fade."""
    if m is None:
        return None
    o = Motion()
    o.op = m.op
    return o


def _tr() -> dict:
    return {"ty": "tr", "p": {"a": 0, "k": [0, 0]}, "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]}, "r": {"a": 0, "k": 0}, "o": {"a": 0, "k": 100}}


def _shape_groups(part: dict, outline: bool = False) -> list[dict]:
    groups = []
    for s in reversed(part["shapes"]):         # Lottie: first item drawn on top
        items = [{"ty": "sh", "ks": {"a": 0, "k": p}} for p in s["paths"]]
        if outline:
            w = OUTLINE_W + (s["width"] or 0)
            items.append({"ty": "st", "c": {"a": 0, "k": [1, 1, 1, 1]}, "o": {"a": 0, "k": 100},
                          "w": {"a": 0, "k": _r(w)}, "lc": 2, "lj": 2})
            if s["fill"] is not None:
                items.append({"ty": "fl", "c": {"a": 0, "k": [1, 1, 1, 1]}, "o": {"a": 0, "k": 100},
                              "r": s["rule"]})
        else:
            if s["stroke"] is not None:
                items.append({"ty": "st", "c": {"a": 0, "k": s["stroke"]}, "o": {"a": 0, "k": 100},
                              "w": {"a": 0, "k": _r(s["width"])}, "lc": 2, "lj": 2})
            if s["fill"] is not None:
                items.append({"ty": "fl", "c": {"a": 0, "k": s["fill"]}, "o": {"a": 0, "k": 100},
                              "r": s["rule"]})
        tr = _tr()
        tr["o"]["k"] = _r(s["opacity"] * 100)
        items.append(tr)
        groups.append({"ty": "gr", "it": items})
    return groups


def build_lottie(parts: list[dict], action: str, name: str) -> dict:
    mo = choreograph(parts, action)
    layers: list[dict] = []
    ind = {}
    n = [0]

    def new_ind(key):
        n[0] += 1
        ind[key] = n[0]
        return n[0]

    chars = sorted({p["char"] for p in parts if p["char"] > 0}) or [1]
    roots = {}
    for ch in chars:
        sfx = "" if ch == 1 else f"_{ch}"
        own = [p for p in parts if p["char"] == ch]
        body = next((p for p in own if p["role"] == "body"), None)
        if body:
            piv = body["pivot"]
        else:
            pts = np.concatenate([s["pts"] for p in own for s in p["shapes"]])
            piv = [(pts[:, 0].min() + pts[:, 0].max()) / 2, pts[:, 1].max()]
        roots[ch] = (new_ind("root" + sfx), piv)
        layers.append({"ddd": 0, "ind": ind["root" + sfx], "ty": 3, "nm": "root" + sfx, "sr": 1,
                       "ks": _ks(piv, piv, mo.get("root" + sfx)), "ao": 0,
                       "ip": 0, "op": FRAMES, "st": 0, "bm": 0})

    by_key = {}
    for p in parts:
        key = p["id"]
        by_key[(p["char"], p["role"])] = by_key.get((p["char"], p["role"]), key)
        new_ind(key)

    def parent_of(p):
        if p["role"] == "fx":
            return None
        want = PARENT.get(p["role"], "body")
        seen = set()
        while want != "root" and want not in seen:
            seen.add(want)
            k = by_key.get((p["char"], want))
            if k is not None and k != p["id"]:
                return ind[k]
            want = PARENT.get(want, "root")
        return roots.get(p["char"], roots[chars[0]])[0]

    art, outlines = [], []
    for p in parts:
        sfx = "" if p["char"] <= 1 else f"_{p['char']}"
        m = mo.get(p["id"]) or mo.get(p["role"] + sfx)
        base = {"ddd": 0, "ty": 4, "sr": 1, "ao": 0, "ip": 0, "op": FRAMES, "st": 0, "bm": 0}
        lay = {**base, "ind": ind[p["id"]], "nm": p["id"], "ks": _ks(p["pivot"], p["pivot"], m),
               "shapes": _shape_groups(p)}
        par = parent_of(p)
        if par:
            lay["parent"] = par
        art.append(lay)
        if p["role"] in SILHOUETTE or p["role"] == "fx":
            # white sticker border: a stroked copy that follows the part, painted under all art
            ol = {**base, "ind": new_ind(p["id"] + "#ol"), "nm": p["id"] + "_outline",
                  "ks": _ks(p["pivot"], p["pivot"], _opacity_only(m)), "parent": ind[p["id"]],
                  "shapes": _shape_groups(p, outline=True)}
            if ol["shapes"]:
                outlines.append(ol)
    # paint order: Lottie draws the first layer on top
    layers = list(reversed(art)) + list(reversed(outlines)) + layers
    return {"tgs": 1, "v": "5.5.2", "fr": TGS_FPS, "ip": 0, "op": FRAMES, "w": STATIC_SIZE,
            "h": STATIC_SIZE, "nm": name, "ddd": 0, "assets": [], "layers": layers}


def encode(anim: dict) -> bytes:
    raw = json.dumps(anim, separators=(",", ":"), ensure_ascii=True).encode()
    return gzip.compress(raw, compresslevel=9, mtime=0)


FORBIDDEN_SHAPES = {"sr": "star shapes", "rp": "repeaters", "mm": "merge paths",
                    "gs": "gradient strokes"}


def validate(anim: dict, data: bytes) -> list[str]:
    errs = []
    if len(data) > TGS_MAX_BYTES:
        errs.append(f"size {len(data)} > {TGS_MAX_BYTES}")
    if anim["w"] != 512 or anim["h"] != 512 or anim["fr"] != 60:
        errs.append("must be 512x512 @ 60 fps")
    if (anim["op"] - anim["ip"]) / anim["fr"] > 3:
        errs.append("longer than 3 s")
    if anim.get("assets"):
        errs.append("no assets allowed")
    blob = json.dumps(anim)
    for L in anim["layers"]:
        if L.get("ty") not in (3, 4):
            errs.append(f"layer type {L.get('ty')} not allowed")
        if L.get("masksProperties") or L.get("tt") or L.get("ef") or L.get("ddd") or L.get("tm"):
            errs.append("masks/mattes/effects/3D/time remap not allowed")
    for ty, what in FORBIDDEN_SHAPES.items():
        if f'"ty": "{ty}"' in blob:
            errs.append(f"{what} not allowed")
    return errs


# =================================================================== rendering

def render_frames(data_or_anim, frames: list[int], size: int = 256) -> list[Image.Image]:
    from rlottie_python import LottieAnimation

    anim = data_or_anim if isinstance(data_or_anim, dict) else json.loads(gzip.decompress(data_or_anim))
    la = LottieAnimation.from_data(json.dumps(anim))
    return [la.render_pillow_frame(frame_num=f, width=size, height=size) for f in frames]


def bounds_ok(anim: dict, step: int = 6) -> tuple[bool, tuple]:
    """Objects must not leave the canvas: check every few frames at full size."""
    imgs = render_frames(anim, list(range(0, FRAMES, step)), 512)
    a = np.max([np.array(im)[..., 3] for im in imgs], axis=0)
    ys, xs = np.nonzero(a > 8)
    if not len(xs):
        return False, (0, 0, 0, 0)
    box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return box[0] > 1 and box[1] > 1 and box[2] < 510 and box[3] < 510, box


def fit_canvas(parts: list[dict], action: str, name: str) -> dict:
    """Builds the animation and shrinks the drawing until every frame stays in the canvas."""
    scale = 1.0
    anim = build_lottie(parts, action, name)
    for _ in range(6):
        ok, box = bounds_ok(anim)
        if ok:
            break
        scale *= 0.93
        anim = build_lottie(_scaled(parts, scale), action, name)
    return anim


def _scaled(parts: list[dict], s: float, c=(256, 266)) -> list[dict]:
    def sp(xy):
        return [_r(c[0] + (xy[0] - c[0]) * s), _r(c[1] + (xy[1] - c[1]) * s)]

    out = []
    for p in parts:
        q = {**p, "pivot": sp(p["pivot"]), "shapes": []}
        for sh in p["shapes"]:
            paths = [{"v": [sp(v) for v in pa["v"]], "i": [[_r(a * s), _r(b * s)] for a, b in pa["i"]],
                      "o": [[_r(a * s), _r(b * s)] for a, b in pa["o"]], "c": pa["c"]} for pa in sh["paths"]]
            q["shapes"].append({**sh, "paths": paths, "width": sh["width"] * s,
                                "pts": (sh["pts"] - np.array(c)) * s + np.array(c)})
        out.append(q)
    return out


def preview_gif(data: bytes, dest: Path, size: int = 256, step: int = 3) -> None:
    frames = render_frames(data, list(range(0, FRAMES, step)), size)
    bg = Image.new("RGBA", (size, size), (174, 200, 219, 255))
    rgb = [Image.alpha_composite(bg, f).convert("RGB") for f in frames]
    rgb[0].save(dest, save_all=True, append_images=rgb[1:], duration=int(1000 * step / TGS_FPS), loop=0)


# =================================================================== driver

def toon_one(m: dict, work: Path, family: Family, model: str, effort: str, redraw: bool) -> dict:
    out = work / "out" / "toon"
    src = work / "out" / m["file"]
    nocap = src.with_name(src.stem + "_nocap.png")
    img = nocap if nocap.exists() else src
    base = src.stem
    svg_path = out / "svg" / f"{base}.svg"
    plan_path = out / "svg" / f"{base}.json"
    if redraw or not svg_path.exists():
        plan = draw(img, m.get("description", ""), family_block(family, m.get("subjects", [])),
                    model, effort)
        svg_path.write_text(plan.svg)
        plan_path.write_text(json.dumps({"action": plan.action, "notes": plan.notes}, ensure_ascii=False))
    meta = json.loads(plan_path.read_text())
    parts = parse_svg(svg_path.read_text())
    anim = fit_canvas(parts, meta["action"], m["id"])
    data = encode(anim)
    errs = validate(anim, data)
    (out / f"{base}.tgs").write_bytes(data)
    preview_gif(data, out / "preview" / f"{base}.gif")
    return {**m, "file": f"toon/{base}.tgs", "bytes": len(data), "action": meta["action"],
            "notes": meta["notes"], "parts": [p["id"] for p in parts], "errors": errs}


def toon_all(work: Path, family: Family, max_n: int = 50, only: list[str] | None = None,
             model: str = "claude-opus-5-5", effort: str = "high", workers: int = 4,
             redraw: bool = False) -> list[dict]:
    manifest = json.loads((work / "out" / "pack.json").read_text())[:max_n]
    if only:
        manifest = [m for m in manifest if any(o in m["file"] or o == m["id"] for o in only)]
    out = work / "out" / "toon"
    for d in (out / "svg", out / "preview"):
        d.mkdir(parents=True, exist_ok=True)
    results = []
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(toon_one, m, work, family, model, effort, redraw): m for m in manifest}
        for fu in cf.as_completed(futs):
            m = futs[fu]
            try:
                r = fu.result()
                results.append(r)
                print(f"[toon] {Path(r['file']).stem}: {r['action']:8s} {r['bytes'] / 1024:5.1f} KB "
                      f"{'OK' if not r['errors'] else r['errors']}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[toon] {Path(m['file']).stem}: FAILED {e}", flush=True)
    results.sort(key=lambda r: r["file"].split("/")[-1])
    man = out / "pack_toon.json"
    old = {r["id"]: r for r in json.loads(man.read_text())} if man.exists() and only else {}
    old.update({r["id"]: r for r in results})
    allr = sorted(old.values(), key=lambda r: r["file"].split("/")[-1])
    man.write_text(json.dumps(allr, indent=1, ensure_ascii=False))
    contact_sheet(work, allr)
    return results


def contact_sheet(work: Path, results: list[dict], tile: int = 200) -> None:
    tiles = []
    for r in results:
        data = (work / "out" / r["file"]).read_bytes()
        tiles.append(render_frames(data, [0, 45, 100], tile))
    if not tiles:
        return
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), (174, 200, 219))
    for i, fr in enumerate(tiles):
        sheet.paste(fr[0], ((i % cols) * tile, (i // cols) * tile), fr[0])
    sheet.save(work / "out" / "toon" / "preview_toon.jpg", quality=88)
