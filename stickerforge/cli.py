"""Command line entry point: python -m stickerforge <command> ..."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_family


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="stickerforge",
                                 description="Family photos → Telegram stickers")
    ap.add_argument("--work", type=Path, default=Path("work"),
                    help="working dir for cache, reports and output (default ./work)")
    ap.add_argument("--family", type=Path, default=Path("family.json"),
                    help="family config (see family.example.json)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scan", help="phase 1a: probe all photos with Apple Vision and score them")
    p.add_argument("inputs", nargs="+", type=Path, help="folders and/or .zip archives")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int, default=None)

    sub.add_parser("rescore", help="recompute phase 1 scores from cached probe results")

    p = sub.add_parser("select", help="phase 1b: dedupe and pick the shortlist")
    p.add_argument("-n", type=int, default=120, help="shortlist size")
    p.add_argument("--min-score", type=float, default=45.0)

    p = sub.add_parser("analyze", help="phase 2: AI looks at each shortlisted photo")
    p.add_argument("--provider", choices=["anthropic", "claude-code", "manual"], default="anthropic")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--batch", type=int, default=6, help="images per request (claude-code)")
    p.add_argument("--limit", type=int, default=None)

    p = sub.add_parser("render", help="phase 2b: build static 512x512 PNG/WEBP stickers")
    p.add_argument("--max", type=int, default=60, help="max stickers in the pack")
    p.add_argument("--min-ai-score", type=int, default=6)
    p.add_argument("--no-captions", action="store_true")
    p.add_argument("--captioned-only", action="store_true",
                   help="only stickers that carry a caption (reaction stickers)")

    p = sub.add_parser("animate", help="phase 3: vectorize stickers into animated .tgs")
    p.add_argument("--max", type=int, default=20)
    p.add_argument("--no-captions", action="store_true", help="artwork only, no vector caption")

    p = sub.add_parser("toon", help="phase 3b: AI redraws stickers as minimalist rigged vectors -> .tgs")
    p.add_argument("--max", type=int, default=50)
    p.add_argument("--only", nargs="*", help="sticker ids or file-name fragments")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--redraw", action="store_true", help="ask the AI again even if an SVG exists")

    p = sub.add_parser("upload", help="create/extend a Telegram sticker set via Bot API")
    p.add_argument("--name", required=True, help="set short name, must end with _by_<botname>")
    p.add_argument("--title", required=True)
    p.add_argument("--user-id", type=int, required=True, help="your Telegram numeric user id")
    p.add_argument("--kind", choices=["static", "animated"], default="static")

    a = ap.parse_args(argv)
    work: Path = a.work.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / ".stickerforge-work").touch()
    family = load_family(a.family)

    if a.cmd == "scan":
        from .scan import scan
        scan(a.inputs, work, family, workers=a.workers, limit=a.limit)
    elif a.cmd == "rescore":
        from .scan import rescore
        rescore(work, family)
    elif a.cmd == "select":
        from .scan import select
        select(work, family, n=a.n, min_score=a.min_score)
    elif a.cmd == "analyze":
        from .ai import analyze
        analyze(work, family, provider=a.provider, model=a.model, effort=a.effort,
                batch=a.batch, limit=a.limit)
    elif a.cmd == "render":
        from .render import render_all
        render_all(work, family, max_n=a.max, min_ai=a.min_ai_score, captions=not a.no_captions,
                   captioned_only=a.captioned_only)
    elif a.cmd == "animate":
        from .tgs import animate_all
        animate_all(work, max_n=a.max, captions=not a.no_captions)
    elif a.cmd == "toon":
        from .toon import toon_all
        toon_all(work, family, max_n=a.max, only=a.only, model=a.model, effort=a.effort,
                 workers=a.workers, redraw=a.redraw)
    elif a.cmd == "upload":
        from .telegram import upload
        upload(work, a.name, a.title, a.user_id, a.kind)


if __name__ == "__main__":
    main()
