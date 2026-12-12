"""Python side of the Swift `vision_probe` helper (Apple Vision, on-device)."""
from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SWIFT_SRC = REPO / "native" / "vision_probe.swift"
BINARY = REPO / "bin" / "vision_probe"


def ensure_binary() -> Path:
    if not BINARY.exists() or BINARY.stat().st_mtime < SWIFT_SRC.stat().st_mtime:
        BINARY.parent.mkdir(parents=True, exist_ok=True)
        print("[probe] compiling Swift helper (one-time)…")
        subprocess.run(["swiftc", "-O", str(SWIFT_SRC), "-o", str(BINARY)], check=True)
    return BINARY


class VisionProbe:
    """One long-running helper process; call probe() from a single thread."""

    def __init__(self, out_dir: Path, max_dim: int = 1600):
        self.proc = subprocess.Popen(
            [str(ensure_binary()), str(out_dir), str(max_dim)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.lock = threading.Lock()

    def probe(self, item_id: str, path: Path) -> dict:
        with self.lock:
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(f"{item_id}\t{path}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            return {"id": item_id, "ok": False, "error": "probe died"}
        return json.loads(line)

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=30)
