"""Phase 2 — an AI (Claude) looks at every shortlisted photo and decides how to
turn it into a sticker: what's on it, who's on it, category (tender / funny /
info), solo or group, which cut-out instances to keep, crop, emoji, caption and
animation style.

Providers:
  anthropic    Claude API via the official SDK (needs `ant auth login` or ANTHROPIC_API_KEY)
  claude-code  the local Claude Code CLI in headless mode (`claude -p`), uses your
               existing Claude login, no API key needed
  manual       writes the review bundle (images + prompt) to work/ai/ and reads
               your answers from work/ai/manual_plans.json
"""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from .config import Family
from .metrics import load, subject_mask
from .scan import _read_jsonl, cutout_preview

INSTANCE_COLORS = [(0, 200, 255), (255, 80, 80), (80, 220, 80), (255, 0, 255), (255, 200, 0),
                   (0, 128, 255), (180, 105, 255)]


class StickerPlan(BaseModel):
    id: str = Field(description="the photo id exactly as given")
    description: str = Field(description="what is on the photo, 1 short sentence, Ukrainian")
    subjects: list[str] = Field(description="member keys present (from the family list); "
                                            "'person' / 'animal' for anyone else")
    keep: bool = Field(description="true if this makes a good sticker")
    sticker_score: int = Field(description="1..10, how good / expressive / reusable as a sticker")
    category: Literal["tender", "funny", "info"]
    composition: Literal["solo", "group"]
    keep_instances: list[int] = Field(description="numbers of the outlined cut-out regions to keep; "
                                                  "empty list = keep all outlined regions")
    crop: Literal["full", "upper_body", "face"]
    emoji: str = Field(description="exactly one emoji that matches the sticker's emotion")
    caption: str = Field(description="short caption in the caption language (<= 16 chars) or ''")
    caption_position: Literal["top", "bottom"]
    animation: Literal["bounce", "wiggle", "pulse", "shake", "float", "peek", "spin"]
    reason: str = Field(description="one short sentence: why keep / reject")


class PlanBatch(BaseModel):
    plans: list[StickerPlan]


SYSTEM_PROMPT = """You are an art director making a Telegram sticker pack from a family's photos.
For every photo you get a composite image: LEFT = the original photo with each automatically
cut-out subject region outlined in colour and numbered; RIGHT = the current cut-out on a
checkerboard (what the sticker would contain before effects).

Decide for each photo:
- keep: is it a good sticker? Reject when the cut-out is broken (merged with furniture,
  missing heads/ears, big chunks of background), blurry, unflattering, boring/ordinary,
  contains strangers as the main subject, or anything private/inappropriate.
- sticker_score 1..10: expressiveness, emotion, reusability in chats, clean silhouette.
- category — pick by the EMOTION the picture carries on its own:
  "tender": hugs, cuddles, kisses, sleepy or calm cuteness, warm smiles, cat loaf, soft looks.
  "funny": silly faces, weird poses, yawns, derp, surprise, sassy/judging looks, odd situations.
  "info": ONLY when the subject shows a clear readable reaction or gesture (waving, thumbs up,
  pointing, eating, sleeping, shocked, begging, "go away" look) that works as a chat reply
  and a caption adds meaning. A neutral portrait or a cat just sitting is NOT info.
  Across a set aim for a mix: roughly 35% tender, 35% funny, at most 30% info.
- composition: "solo" if one subject in the final sticker, "group" if several.
- keep_instances: which numbered regions to keep (drop furniture/objects/strangers);
  [] means keep all.
- crop: "full" whole subject, "upper_body" waist up, "face" head close-up — choose what is
  most expressive and avoids awkward cut-off parts.
- emoji: one emoji for the emotion (Telegram links stickers to emoji).
- caption: required for "info"; for "funny" a short punchline is welcome; usually '' for
  "tender". Very short, natural, in the caption language, no quotes, no trailing period.
  Vary captions across photos.
- animation for an animated version: bounce (happy/energetic), wiggle (playful), pulse
  (love/tender), shake (angry/surprised), float (sleepy/calm), peek (curious), spin (crazy).
Identify family members by appearance using the descriptions and the folder hint.
Return one plan per photo, ids exactly as given."""


def family_context(family: Family) -> str:
    if not family.members:
        return "No family description provided."
    lines = ["Family members (keys to use in `subjects`):"]
    for m in family.members.values():
        lines.append(f"- {m.key}: {m.name}, {m.kind}. {m.description}")
    lines.append(f"Caption language: {family.caption_language}")
    return "\n".join(lines)


def photo_context(rec: dict, family: Family) -> str:
    hints = family.hints_for(rec.get("source", ""))
    faces = len(rec.get("faces", []))
    animals = [a["label"] for a in rec.get("animals", []) if a.get("conf", 0) > 0.5]
    parts = [f"id={rec['id']}",
             f"folder hint: {', '.join(hints) if hints else 'unknown'} (usually but not always on it)",
             f"detected: {faces} face(s), animals: {', '.join(animals) or 'none'}"]
    return "; ".join(parts)


def composite(rec: dict, side: int = 640) -> np.ndarray | None:
    """Left: photo with numbered instance outlines. Right: cut-out preview."""
    ld = load(rec)
    if ld is None:
        return None
    _, chosen = subject_mask(ld)
    img = ld.bgr.copy()
    h, w = img.shape[:2]
    s = side / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    inst = cv2.resize(ld.inst, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    fg = cv2.resize(ld.mask, (img.shape[1], img.shape[0])) > 0.5
    for n, iid in enumerate(chosen, start=1):
        m = ((inst == iid) & fg).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = INSTANCE_COLORS[(n - 1) % len(INSTANCE_COLORS)]
        cv2.drawContours(img, cnts, -1, col, 3)
        ys, xs = np.nonzero(m)
        if len(xs):
            org = (int(xs.mean()) - 10, int(ys.mean()) + 10)
            cv2.putText(img, str(n), org, cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(img, str(n), org, cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3, cv2.LINE_AA)
    cut = cutout_preview(rec, side)
    canvas = np.full((side, side * 2, 3), 255, np.uint8)
    oy, ox = (side - img.shape[0]) // 2, (side - img.shape[1]) // 2
    canvas[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
    if cut is not None:
        canvas[:, side:] = cut
    return canvas


def instance_ids(rec: dict) -> list[int]:
    """Maps the 1-based numbers shown to the AI back to Vision instance ids."""
    ld = load(rec)
    if ld is None:
        return []
    return subject_mask(ld)[1]


# --------------------------------------------------------------------- providers

def _anthropic_batch(items: list[tuple[dict, Path]], family: Family, model: str,
                     effort: str) -> list[StickerPlan]:
    import anthropic

    client = anthropic.Anthropic()
    content: list[dict] = [{"type": "text", "text": family_context(family)}]
    for rec, img_path in items:
        data = base64.standard_b64encode(img_path.read_bytes()).decode()
        content.append({"type": "text", "text": photo_context(rec, family)})
        content.append({"type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
    content.append({"type": "text", "text": f"Return {len(items)} plans."})
    # Server-side fallback: if a request is declined by a safety classifier the API
    # re-runs it on a fallback model inside the same call.
    resp = client.beta.messages.parse(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
        output_config={"effort": effort},
        output_format=PlanBatch,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        print(f"[ai] request declined/unparsed (stop_reason={resp.stop_reason}); skipping batch")
        return []
    return resp.parsed_output.plans


def _claude_code_batch(items: list[tuple[dict, Path]], family: Family, model: str,
                       effort: str) -> list[StickerPlan]:
    lines = [SYSTEM_PROMPT, "", family_context(family), "",
             "Read each image file below with the Read tool, then answer with the JSON plans.", ""]
    for rec, img_path in items:
        lines.append(f"- file: {img_path.name} | {photo_context(rec, family)}")
    schema = json.dumps(PlanBatch.model_json_schema())
    cmd = ["claude", "-p", "\n".join(lines), "--output-format", "json",
           "--json-schema", schema, "--allowedTools", "Read", "--model", model]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=items[0][1].parent, timeout=900)
    if r.returncode != 0:
        print(f"[ai] claude-code failed: {r.stderr[-400:]}")
        return []
    out = json.loads(r.stdout)
    payload = out.get("structured_output")
    if payload is None:  # older CLI: JSON inside the text result
        txt = out.get("result", "")
        payload = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
    return PlanBatch.model_validate(payload).plans


def _manual(items: list[tuple[dict, Path]], family: Family, ai_dir: Path) -> list[StickerPlan]:
    answers = ai_dir / "manual_plans.json"
    req = ai_dir / "REQUEST.md"
    lines = ["# Manual / agent review", "", SYSTEM_PROMPT, "", family_context(family), "",
             f"Write `{answers.name}` as {{\"plans\": [...]}} following this JSON schema:", "",
             "```json", json.dumps(PlanBatch.model_json_schema(), indent=1, ensure_ascii=False),
             "```", "", "## Photos", ""]
    for rec, img_path in items:
        lines.append(f"- `{img_path.name}` — {photo_context(rec, family)}")
    req.write_text("\n".join(lines), encoding="utf-8")
    if not answers.exists():
        print(f"[ai] manual mode: review {req} and write {answers}, then re-run analyze")
        return []
    return PlanBatch.model_validate_json(answers.read_text(encoding="utf-8")).plans


def analyze(work: Path, family: Family, provider: str = "anthropic", model: str = "claude-opus-5-5",
            effort: str = "medium", batch: int = 6, limit: int | None = None) -> dict:
    short = json.loads((work / "shortlist.json").read_text())
    probes = {r["id"]: r for r in _read_jsonl(work / "probe.jsonl")}
    out_path = work / "analysis.json"
    done: dict = json.loads(out_path.read_text()) if out_path.exists() else {}
    ai_dir = work / "ai"
    ai_dir.mkdir(exist_ok=True)

    todo = [s for s in short if s["id"] not in done]
    if limit:
        todo = todo[:limit]
    items: list[tuple[dict, Path]] = []
    for s in todo:
        rec = probes[s["id"]]
        p = ai_dir / f"{s['id']}.jpg"
        if not p.exists():
            c = composite(rec)
            if c is None:
                continue
            cv2.imwrite(str(p), c, [cv2.IMWRITE_JPEG_QUALITY, 85])
        items.append((rec, p))
    print(f"[ai] {len(done)} analyzed earlier, {len(items)} to analyze via {provider}")

    def save():
        out_path.write_text(json.dumps(done, indent=1, ensure_ascii=False))

    if provider == "manual":
        for p in _manual(items, family, ai_dir):
            done[p.id] = p.model_dump()
        save()
        return done

    fn = _anthropic_batch if provider == "anthropic" else _claude_code_batch
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        try:
            plans = fn(chunk, family, model, effort)
        except Exception as e:  # noqa: BLE001 - one bad batch shouldn't kill the run
            print(f"[ai] batch {i // batch} failed: {e}")
            continue
        valid = {r["id"] for r, _ in chunk}
        for p in plans:
            if p.id in valid:
                done[p.id] = p.model_dump()
        save()
        print(f"[ai] {min(i + batch, len(items))}/{len(items)} done", flush=True)
    return done
