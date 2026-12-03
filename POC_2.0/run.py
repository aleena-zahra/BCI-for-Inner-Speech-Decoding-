"""Cross-platform one-command launcher for V.O.I.C.E. POC 2.0 (Windows/macOS/Linux).

Usage:
    python POC_2.0/run.py
"""

from __future__ import annotations

import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ML_DIR = ROOT / "ml_service"
SERVER_DIR = ROOT / "server"


def wait_for_url(url: str, timeout: int = 30) -> bool:
    for _ in range(timeout):
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def main() -> int:
    node_bin = shutil.which("node")
    if not node_bin:
        print("ERROR: Node.js 18+ is required on PATH. Install from https://nodejs.org/", file=sys.stderr)
        return 1

    print("[1/2] Starting FastAPI ML Microservice on http://127.0.0.1:8000 ...")
    ml_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ML_DIR),
    )

    print("[2/2] Starting Node.js Gateway & Dashboard on http://localhost:5000 ...")
    node_proc = subprocess.Popen([node_bin, "standalone_server.mjs"], cwd=str(SERVER_DIR))

    def shutdown(*_args):
        for p in (node_proc, ml_proc):
            if p.poll() is None:
                p.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    if wait_for_url("http://127.0.0.1:8000/ml/health", timeout=30):
        print("\nV.O.I.C.E. POC 2.0 is READY:")
        print("  Web Dashboard : http://localhost:5000")
        print("  FastAPI Docs  : http://127.0.0.1:8000/docs")
        print("Press Ctrl+C to stop both services.\n")
    else:
        print("\nWARNING: FastAPI took >30s to boot. Check logs above for missing packages.", file=sys.stderr)

    try:
        while ml_proc.poll() is None and node_proc.poll() is None:
            time.sleep(0.5)
    finally:
        shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
