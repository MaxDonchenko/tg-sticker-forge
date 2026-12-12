"""Phase 1 — purely algorithmic photo scoring for sticker suitability.

Inputs come from vision_probe (preview JPEG, soft subject mask, instance map,
faces/animals/aesthetics). Everything here is classic image processing:
no network, no AI calls.

The score answers two questions:
  * "is this an interesting shot?"  -> aesthetics, faces/animals, sharpness, exposure
  * "can the subject be cut out cleanly?" -> subject/background contrast along the
    mask boundary, mask crispness, solidity, subject not cut off by the frame,
    reasonable subject size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

MIN_SIDE = 640           # reject tiny images
MAX_ASPECT = 2.3         # reject panoramas / long screenshots
MIN_INSTANCE_AREA = 0.015
WORK_SIDE = 900          # resolution for geometric/colour metrics

WEIGHTS = {
    "aesthetics": 0.18,
    "contrast": 0.18,
    "sharpness": 0.14,
    "border": 0.12,
    "area": 0.08,
    "solidity": 0.07,
    "crisp": 0.05,
    "exposure": 0.07,
    "subject": 0.11,
}


def _ramp(x: float, lo: float, hi: float) -> float:
    if hi == lo:
        return 1.0
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


def _trapezoid(x, a, b, c, d) -> float:
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    return (x - a) / (b - a) if x < b else (d - x) / (d - c)


def _box_center_in(mask: np.ndarray, box: dict) -> bool:
    h, w = mask.shape
    cx = int((box["x"] + box["w"] / 2) * w)
    cy = int((box["y"] + box["h"] / 2) * h)
    return 0 <= cx < w and 0 <= cy < h and bool(mask[cy, cx])


def dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


@dataclass
class Loaded:
    bgr: np.ndarray        # preview, full preview resolution
    mask: np.ndarray       # float32 0..1, same size
    inst: np.ndarray       # uint8 instance labels, same size


def load(rec: dict) -> Loaded | None:
    bgr = cv2.imread(rec["preview"], cv2.IMREAD_COLOR)
    if bgr is None or "mask" not in rec:
        return None
    m = cv2.imread(rec["mask"], cv2.IMREAD_GRAYSCALE)
    inst = cv2.imread(rec.get("inst", ""), cv2.IMREAD_GRAYSCALE) if rec.get("inst") else None
    h, w = bgr.shape[:2]
    if m is None:
        return None
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    if inst is None:
        inst = (m > 127).astype(np.uint8)
    elif inst.shape != (h, w):
        inst = cv2.resize(inst, (w, h), interpolation=cv2.INTER_NEAREST)
    return Loaded(bgr, m.astype(np.float32) / 255.0, inst)


def subject_mask(ld: Loaded, keep: str = "significant") -> tuple[np.ndarray, list[int]]:
    """Returns (binary mask of chosen instances, list of chosen instance ids)."""
    fg = ld.mask > 0.5
    ids = [int(i) for i in np.unique(ld.inst) if i != 0]
    areas = {i: float(((ld.inst == i) & fg).mean()) for i in ids}
    if keep == "largest" and areas:
        chosen = [max(areas, key=areas.get)]
    else:
        chosen = [i for i, a in areas.items() if a >= MIN_INSTANCE_AREA] or \
                 ([max(areas, key=areas.get)] if areas else [])
    m = np.isin(ld.inst, chosen) & fg if chosen else fg
    return m, chosen


def score_record(rec: dict, source_group: str) -> dict:
    """Returns {'score':0..100, 'reject': reason|None, 'metrics': {...}}."""
    out: dict = {"id": rec["id"], "group": source_group, "reject": None, "score": 0.0,
                 "metrics": {}}
    meta = rec.get("meta", {}) or {}
    uti = rec.get("uti", "")
    sw, sh = rec.get("src_width", 0), rec.get("src_height", 0)

    # ---- hard filters: "non-standard" photos ---------------------------------
    if not rec.get("ok"):
        out["reject"] = f"unreadable: {rec.get('error')}"
        return out
    if min(sw, sh) < MIN_SIDE:
        out["reject"] = "too small"
        return out
    if max(sw, sh) / max(1, min(sw, sh)) > MAX_ASPECT:
        out["reject"] = "panorama/odd aspect"
        return out
    no_camera = not meta.get("make")
    if "screenshot" in (meta.get("user_comment", "") or "").lower() or (uti == "public.png" and no_camera):
        out["reject"] = "screenshot / not a camera photo"
        return out
    if rec.get("utility"):
        out["reject"] = "utility shot (document, receipt, screen)"
        return out
    if rec.get("instances", 0) == 0 or "mask" not in rec:
        out["reject"] = "no liftable subject"
        return out

    ld = load(rec)
    if ld is None:
        out["reject"] = "cannot load preview/mask"
        return out
    full_mask, chosen = subject_mask(ld)
    n_sig = len(chosen)

    # work at reduced resolution for colour/geometry metrics
    h0, w0 = full_mask.shape
    s = WORK_SIDE / max(h0, w0)
    size = (max(1, int(w0 * s)), max(1, int(h0 * s)))
    bgr = cv2.resize(ld.bgr, size, interpolation=cv2.INTER_AREA)
    soft = cv2.resize(ld.mask, size, interpolation=cv2.INTER_LINEAR)
    M = cv2.resize(full_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    H, W = M.shape
    area = float(M.mean())
    if area < 0.03:
        out["reject"] = "subject too small"
        return out
    if area > 0.92:
        out["reject"] = "subject fills the frame (nothing to cut)"
        return out

    # ---- subject not cut off by frame edges ----------------------------------
    top, bottom = float(M[0, :].mean()), float(M[-1, :].mean())
    left, right = float(M[:, 0].mean()), float(M[:, -1].mean())
    # a person cut at the waist is a normal "bust" sticker; a cat cut in half is not
    has_face = any(_box_center_in(full_mask, f["box"]) for f in rec.get("faces", []))
    cut = max(top, left, right) + (0.45 if has_face else 0.9) * bottom
    border = _ramp(1.0 - cut * 2.5, 0.0, 1.0)

    # ---- subject / background contrast along the boundary ---------------------
    r = max(3, int(0.015 * math.hypot(H, W)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    Mu = M.astype(np.uint8)
    inner = (Mu - cv2.erode(Mu, k)).astype(bool)
    outer = (cv2.dilate(Mu, k) - Mu).astype(bool)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    ys, xs = np.nonzero(M)
    cy, cx = ys.mean(), xs.mean()
    yy, xx = np.mgrid[0:H, 0:W]
    sector = ((np.arctan2(yy - cy, xx - cx) + math.pi) / (2 * math.pi) * 16).astype(int) % 16
    # ignore the frame border so a cut-off edge doesn't count as "contrast"
    valid = np.ones_like(M)
    valid[:2, :] = valid[-2:, :] = valid[:, :2] = valid[:, -2:] = False
    deltas = []
    for sct in range(16):
        a = inner & (sector == sct) & valid
        b = outer & (sector == sct) & valid
        if a.sum() > 15 and b.sum() > 15:
            deltas.append(float(np.linalg.norm(lab[a].mean(0) - lab[b].mean(0))))
    delta_e = float(np.median(deltas)) if deltas else 0.0
    # also local texture difference (subject edges vs background clutter)
    contrast = _ramp(delta_e, 8.0, 35.0)

    # ---- mask crispness: how decisive the soft mask is near the edge ---------
    band = inner | outer
    unsure = float(((soft > 0.12) & (soft < 0.88) & band).sum()) / max(1, band.sum())
    crisp = _ramp(1.0 - unsure, 0.55, 0.95)

    # ---- shape: solidity and fragmentation -----------------------------------
    cnts, _ = cv2.findContours(Mu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = [c for c in cnts if cv2.contourArea(c) > 0.002 * H * W]
    hull_area = sum(cv2.contourArea(cv2.convexHull(c)) for c in big) or 1
    solidity = float(sum(cv2.contourArea(c) for c in big) / hull_area)
    frag_pen = max(0, len(big) - max(1, n_sig)) * 0.15
    solidity_s = max(0.0, _ramp(solidity, 0.45, 0.85) - frag_pen)

    # ---- sharpness of the subject (full preview res) vs background -----------
    gray_full = cv2.cvtColor(ld.bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray_full, cv2.CV_32F)
    Mf = cv2.erode(full_mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    bgm = ~cv2.dilate(full_mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    sharp_fg = float(lap[Mf].var()) if Mf.sum() > 200 else 0.0
    sharp_bg = float(lap[bgm].var()) if bgm.sum() > 200 else 0.0
    sharpness = _ramp(math.log10(sharp_fg + 1), 1.3, 2.6)
    bokeh = sharp_fg / (sharp_bg + 1e-3)

    # ---- exposure of the subject ----------------------------------------------
    L = lab[..., 0][M]
    lmean = float(L.mean())
    clipped = float(((L > 97) | (L < 3)).mean())
    exposure = max(0.0, _trapezoid(lmean, 12, 35, 75, 95) - clipped * 2)

    # ---- interesting content: faces / pets / aesthetics -----------------------
    faces = [f for f in rec.get("faces", []) if _box_center_in(full_mask, f["box"])]
    animals = [a for a in rec.get("animals", []) if a.get("conf", 0) > 0.5]
    face_q = max((f.get("quality", 0) for f in faces), default=0.0)
    animal_c = max((a.get("conf", 0) for a in animals), default=0.0)
    subject = max(_ramp(face_q, 0.2, 0.7), animal_c)
    aest_raw = rec.get("aesthetics")
    aesthetics = _ramp(aest_raw, -0.3, 0.7) if aest_raw is not None else 0.5

    area_s = _trapezoid(area, 0.04, 0.14, 0.55, 0.9)

    parts = {"aesthetics": aesthetics, "contrast": contrast, "sharpness": sharpness,
             "border": border, "area": area_s, "solidity": solidity_s, "crisp": crisp,
             "exposure": exposure, "subject": subject}
    score = 100.0 * sum(WEIGHTS[k] * v for k, v in parts.items())
    if no_camera:
        score *= 0.9          # forwarded/messenger images: allowed, slightly penalised
    if bokeh > 3:
        score += 3            # subject sharper than background -> natural separation

    out["score"] = round(min(100.0, score), 2)
    out["metrics"] = {
        **{k: round(v, 3) for k, v in parts.items()},
        "area_frac": round(area, 3), "delta_e": round(delta_e, 1), "unsure": round(unsure, 3),
        "solidity_raw": round(solidity, 3), "sharp_fg": round(sharp_fg, 1),
        "bokeh": round(bokeh, 2), "lum": round(lmean, 1), "n_subjects": n_sig,
        "faces": len(faces), "animals": [a["label"] for a in animals],
        "aesthetics_raw": aest_raw, "cut": round(cut, 3),
    }
    out["dhash"] = dhash(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    out["date"] = meta.get("date", "")
    return out
