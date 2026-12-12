"""Static sticker rendering, following Telegram's guidelines:
512x512 PNG with transparency, a white stroke and a soft drop shadow, content
kept inside a safe margin, file size under 256 KB (also exports WEBP).
"""
from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import CATEGORY_UK, STATIC_MAX_BYTES, STATIC_SIZE, Family, load_excluded
from .metrics import load, subject_mask
from .scan import _read_jsonl

STROKE = 11           # white outline width at 512 px
SHADOW_BLUR = 5
SHADOW_OFFSET = (0, 4)
SHADOW_OPACITY = 0.33
MARGIN = STROKE + SHADOW_BLUR + 6
CAPTION_COLORS = {"tender": (255, 79, 139), "funny": (255, 128, 0), "info": (47, 128, 237)}
# (path, variable-font style) — the first font that really has Cyrillic glyphs wins
FONT_CANDIDATES = [
    ("/System/Library/Fonts/SFNSRounded.ttf", "Heavy"),
    ("/System/Library/Fonts/Supplemental/Arial Black.ttf", None),
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", None),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", None),
    ("C:/Windows/Fonts/arialbd.ttf", None),
]
_FONT_CHOICE: tuple[str, str | None] | None = None


def _has_glyphs(font: ImageFont.FreeTypeFont, sample: str = "ЖїЄ") -> bool:
    missing = font.getmask("\U000F0000").getbbox()
    return all(font.getmask(ch).getbbox() != missing for ch in sample)


def _font(size: int) -> ImageFont.FreeTypeFont:
    global _FONT_CHOICE
    if _FONT_CHOICE is None:
        for path, style in FONT_CANDIDATES:
            if not Path(path).exists():
                continue
            f = ImageFont.truetype(path, 60)
            if style:
                try:
                    f.set_variation_by_name(style)
                except Exception:  # noqa: BLE001
                    pass
            if _has_glyphs(f):
                _FONT_CHOICE = (path, style)
                break
        else:
            _FONT_CHOICE = ("", None)
    path, style = _FONT_CHOICE
    if not path:
        return ImageFont.load_default(size)
    f = ImageFont.truetype(path, size)
    if style:
        try:
            f.set_variation_by_name(style)
        except Exception:  # noqa: BLE001
            pass
    return f


# ------------------------------------------------------------------ mask work

def clean_alpha(alpha: np.ndarray) -> np.ndarray:
    """Remove specks, fill small holes, keep soft anti-aliased edges."""
    b = (alpha > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, 8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.zeros(n, bool)
        keep[1:] = areas >= max(50, 0.04 * areas.max())
        b = keep[lab].astype(np.uint8)
    # fill small holes (gaps between whiskers, noise) but keep real ones (arm loops)
    inv = 1 - b
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, 4)
    total = b.sum()
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        touches = x == 0 or y == 0 or x + w == b.shape[1] or y + h == b.shape[0]
        if not touches and a < 0.01 * total:
            b[lab == i] = 1
    region = cv2.dilate(b, np.ones((5, 5), np.uint8))
    out = np.where(b > 0, np.maximum(alpha, 0.0), alpha * region)
    out[b > 0] = np.maximum(out[b > 0], 0.98)  # solid interior
    # pull the edge in by ~1px to drop the background colour fringe (halo)
    out = cv2.erode(out.astype(np.float32), np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(out, (0, 0), 0.7)


def _box_px(box: dict, w: int, h: int) -> tuple[int, int, int, int]:
    return (int(box["x"] * w), int(box["y"] * h), int((box["x"] + box["w"]) * w),
            int((box["y"] + box["h"]) * h))


def crop_box(rec: dict, alpha: np.ndarray, mode: str) -> tuple[int, int, int, int]:
    h, w = alpha.shape
    ys, xs = np.nonzero(alpha > 0.05)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    if mode == "full":
        return x0, y0, x1, y1
    faces = [f for f in rec.get("faces", []) if f.get("quality", 0) > 0.1]
    faces = [_box_px(f["box"], w, h) for f in faces]
    faces = [f for f in faces if alpha[min(h - 1, (f[1] + f[3]) // 2), min(w - 1, (f[0] + f[2]) // 2)] > 0.5]
    bw, bh = x1 - x0, y1 - y0
    if faces:
        fx0, fy0, fx1, fy1 = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
        fw, fh = fx1 - fx0, fy1 - fy0
        cx = (fx0 + fx1) / 2
        if mode == "face":
            nx0, nx1 = cx - fw * 1.1, cx + fw * 1.1
            ny0, ny1 = fy0 - fh * 0.9, fy1 + fh * 0.6
        else:  # upper_body
            nx0, nx1 = cx - fw * 2.2, cx + fw * 2.2
            ny0, ny1 = fy0 - fh * 0.9, fy1 + fh * 2.8
    else:
        # No human face to anchor on (pets, faces turned away). Guessing "the top part"
        # cuts heads off in top-down shots, so keep the whole silhouette instead.
        return x0, y0, x1, y1
    nx0, ny0 = max(x0, int(nx0)), max(y0, int(ny0))
    nx1, ny1 = min(x1, int(nx1)), min(y1, int(ny1))
    if nx1 - nx0 < 40 or ny1 - ny0 < 40:
        return x0, y0, x1, y1
    return nx0, ny0, nx1, ny1


def enhance(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Gentle sticker-style punch: auto levels on the subject, vibrance."""
    out = rgb.astype(np.float32)
    m = alpha > 0.5
    if m.sum() > 100:
        lo = np.percentile(out[m], 1, axis=0)
        hi = np.percentile(out[m], 99, axis=0)
        stretched = (out - lo) / np.maximum(hi - lo, 1) * 255
        out = 0.6 * out + 0.4 * stretched
    hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    s = hsv[..., 1] / 255.0
    hsv[..., 1] = np.clip((s + 0.12 * (1 - s) * s * 2) * 255, 0, 255)  # vibrance
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


# ------------------------------------------------------------------ layout

def add_outline(rgba: np.ndarray, stroke: int = STROKE, color=(255, 255, 255)) -> np.ndarray:
    """Round white stroke + soft shadow around the alpha shape (canvas already padded)."""
    a = rgba[..., 3].astype(np.float32) / 255.0
    solid = (a > 0.5).astype(np.uint8)
    # smooth the silhouette so the outline doesn't follow every hair/whisker
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (stroke + 1, stroke + 1))
    smooth = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, k)
    dist = cv2.distanceTransform(1 - smooth, cv2.DIST_L2, 5)
    stroke_a = np.clip(stroke + 0.5 - dist, 0, 1)
    stroke_a = np.maximum(stroke_a, a)
    shadow = cv2.GaussianBlur(stroke_a, (0, 0), SHADOW_BLUR)
    shadow = np.roll(shadow, SHADOW_OFFSET, axis=(1, 0)) * SHADOW_OPACITY

    h, w = a.shape
    out = np.zeros((h, w, 4), np.float32)
    # layer 1: shadow (black)
    out[..., 3] = shadow
    # layer 2: stroke
    sa = stroke_a
    out[..., :3] = np.array(color, np.float32) * sa[..., None]
    out[..., 3] = sa + out[..., 3] * (1 - sa)
    # layer 3: subject
    rgb = rgba[..., :3].astype(np.float32)
    col = rgb * a[..., None] + out[..., :3] * (1 - a[..., None])
    alpha = a + out[..., 3] * (1 - a)
    out[..., :3] = col / np.maximum(alpha[..., None], 1e-6)
    out[..., 3] = alpha
    out[..., :3] = np.where(alpha[..., None] > 0, out[..., :3], 0)
    return np.clip(np.dstack([out[..., :3], out[..., 3:] * 255]), 0, 255).astype(np.uint8)


def draw_caption(img: Image.Image, text: str, position: str, color) -> Image.Image:
    W = img.width
    size = 78
    while size > 30:
        font = _font(size)
        bbox = font.getbbox(text, stroke_width=size // 9)
        if bbox[2] - bbox[0] <= W - 2 * MARGIN:
            break
        size -= 4
    stroke_w = max(4, size // 9)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    bbox = d.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (W - tw) // 2 - bbox[0]
    y = (MARGIN - bbox[1] - 4) if position == "top" else (img.height - MARGIN - th - bbox[1] + 2)
    d.text((x, y), text, font=font, fill=(*color, 255), stroke_width=stroke_w,
           stroke_fill=(255, 255, 255, 255))
    shadow = layer.split()[3].filter(ImageFilter.GaussianBlur(4)).point(lambda v: int(v * 0.35))
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sh.putalpha(shadow)
    sh = sh.transform(sh.size, Image.AFFINE, (1, 0, -SHADOW_OFFSET[0], 0, 1, -SHADOW_OFFSET[1]))
    out = Image.alpha_composite(img, sh)
    return Image.alpha_composite(out, layer)


def render_sticker(rec: dict, plan: dict | None, captions: bool = True,
                   with_caption: bool = True) -> Image.Image:
    ld = load(rec)
    _, chosen = subject_mask(ld)
    keep_nums = (plan or {}).get("keep_instances") or []
    ids = [chosen[n - 1] for n in keep_nums if 0 < n <= len(chosen)] or chosen
    alpha = ld.mask * np.isin(ld.inst, ids)
    alpha = clean_alpha(alpha)
    x0, y0, x1, y1 = crop_box(rec, alpha, (plan or {}).get("crop", "full"))
    rgb = cv2.cvtColor(ld.bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    a = alpha[y0:y1, x0:x1]
    rgb = enhance(rgb, a)

    caption = ((plan or {}).get("caption") or "").strip() if captions and with_caption else ""
    pos = (plan or {}).get("caption_position", "bottom")
    cap_h = 92 if caption else 0
    box_w, box_h = STATIC_SIZE - 2 * MARGIN, STATIC_SIZE - 2 * MARGIN - int(cap_h * 0.8)
    h, w = a.shape
    s = min(box_w / w, box_h / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4
    rgb = cv2.resize(rgb, (nw, nh), interpolation=interp)
    a = np.clip(cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR), 0, 1)
    if s > 1.2:  # restore some crispness after upscaling
        blur = cv2.GaussianBlur(rgb, (0, 0), 1.2)
        rgb = cv2.addWeighted(rgb, 1.5, blur, -0.5, 0)

    canvas = np.zeros((STATIC_SIZE, STATIC_SIZE, 4), np.uint8)
    ox = (STATIC_SIZE - nw) // 2
    if caption and pos == "top":
        oy = STATIC_SIZE - MARGIN - nh
    elif caption:
        oy = MARGIN
    else:
        oy = (STATIC_SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw, :3] = rgb
    canvas[oy:oy + nh, ox:ox + nw, 3] = (a * 255).astype(np.uint8)
    out = Image.fromarray(add_outline(canvas), "RGBA")
    if caption:
        out = draw_caption(out, caption, pos, CAPTION_COLORS.get(plan.get("category", "info"),
                                                                 (47, 128, 237)))
    return out


def save_png_under_limit(img: Image.Image, path: Path, limit: int = STATIC_MAX_BYTES) -> int:
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    if buf.tell() > limit:
        for colors in (256, 192, 128, 96, 64):
            buf = io.BytesIO()
            img.quantize(colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG) \
               .save(buf, "PNG", optimize=True)
            if buf.tell() <= limit:
                break
    path.write_bytes(buf.getvalue())
    return buf.tell()


# ------------------------------------------------------------------ driver

def pick_final(work: Path, max_n: int, min_ai: int,
               captioned_only: bool = False) -> list[tuple[dict, dict]]:
    analysis = json.loads((work / "analysis.json").read_text())
    short = {s["id"]: s for s in json.loads((work / "shortlist.json").read_text())}
    excluded = load_excluded(work)
    rows = []
    for pid, plan in analysis.items():
        if not plan.get("keep") or plan.get("sticker_score", 0) < min_ai or pid not in short:
            continue
        if pid in excluded:
            continue
        if captioned_only and not (plan.get("caption") or "").strip():
            continue
        combined = 0.7 * plan["sticker_score"] * 10 + 0.3 * short[pid]["score"]
        rows.append((combined, short[pid], plan))
    rows.sort(key=lambda r: -r[0])
    return [(s, p) for _, s, p in rows[:max_n]]


def render_all(work: Path, family: Family, max_n: int = 60, min_ai: int = 6,
               captions: bool = True, captioned_only: bool = False) -> list[dict]:
    probes = {r["id"]: r for r in _read_jsonl(work / "probe.jsonl")}
    final = pick_final(work, 10_000 if captioned_only else max_n, min_ai, captioned_only)
    if captioned_only:  # one sticker per caption: repeated phrases make a pack feel samey
        uniq, seen = [], set()
        for s, plan in final:
            key = plan["caption"].strip().lower().rstrip("!?.… ")
            if key not in seen:
                seen.add(key)
                uniq.append((s, plan))
        final = uniq[:max_n]
    out = work / "out" / "static"
    if out.exists():
        shutil.rmtree(out)
    seen_captions: set[str] = set()
    manifest = []
    for i, (s, plan) in enumerate(final, start=1):
        cap = (plan.get("caption") or "").strip()
        use_cap = bool(cap) and cap.lower() not in seen_captions
        if use_cap:
            seen_captions.add(cap.lower())
        img = render_sticker(probes[s["id"]], plan, captions, with_caption=use_cap)
        cat = plan.get("category", "funny")
        folder = out / f"{cat}-{CATEGORY_UK.get(cat, cat)}" / plan.get("composition", "solo")
        folder.mkdir(parents=True, exist_ok=True)
        base = f"{i:03d}_{s['id']}"
        png = folder / f"{base}.png"
        size = save_png_under_limit(img, png)
        img.save(folder / f"{base}.webp", "WEBP", quality=90, method=6)
        # caption-free variant for the animated (vector) version
        if use_cap:
            render_sticker(probes[s["id"]], plan, captions=False).save(folder / f"{base}_nocap.png")
        manifest.append({"file": str(png.relative_to(work / "out")), "id": s["id"],
                         "emoji": plan.get("emoji", "🙂"), "category": cat,
                         "composition": plan.get("composition"), "caption": cap if use_cap else "",
                         "caption_position": plan.get("caption_position", "bottom"),
                         "description": plan.get("description"), "subjects": plan.get("subjects"),
                         "animation": plan.get("animation", "bounce"),
                         "ai_score": plan.get("sticker_score"), "phase1_score": s["score"],
                         "bytes": size})
        print(f"[render] {i:3d}/{len(final)} {cat:6s} {plan.get('composition'):5s} "
              f"{plan.get('emoji')} {size // 1024:3d} KB  {plan.get('description', '')[:60]}")
    (work / "out").mkdir(exist_ok=True)
    (work / "out" / "pack.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    preview_grid([work / "out" / m["file"] for m in manifest], work / "out" / "preview_static.jpg")
    return manifest


def preview_grid(files: list[Path], dest: Path, cols: int = 6, tile: int = 220) -> None:
    if not files:
        return
    rows = (len(files) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), (174, 200, 219))  # chat-like background
    for i, f in enumerate(files):
        im = Image.open(f).convert("RGBA").resize((tile - 10, tile - 10), Image.LANCZOS)
        r, c = divmod(i, cols)
        sheet.paste(im, (c * tile + 5, r * tile + 5), im)
    sheet.save(dest, quality=88)
