"""Cross-platform real `streamlit run app.py` HTTP smoke check (stdlib only)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _fetch(url: str, timeout: float = 5.0) -> int:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (localhost smoke test)
            resp.read(256)
            return int(resp.status)
    except (urllib.error.URLError, OSError):
        return -1


def _terminate_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


def main(argv: list[str] | None = None) -> int:
    """Start streamlit run app.py on a chosen port and verify HTTP 200 on root and health endpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "app.py"),
        "--server.headless",
        "true",
        "--server.port",
        str(args.port),
        "--server.address",
        "127.0.0.1",
    ]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    health_url = f"http://127.0.0.1:{args.port}/_stcore/health"
    root_url = f"http://127.0.0.1:{args.port}/"
    deadline = time.time() + args.timeout
    t0 = time.time()
    health_ok, root_ok = False, False
    try:
        while time.time() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                print(out[-3000:])
                print("[FAIL] streamlit 进程提前退出")
                return 1
            if not health_ok:
                health_ok = _fetch(health_url) == 200
            if not root_ok:
                root_ok = _fetch(root_url) == 200
            if health_ok and root_ok:
                # Give WebSocket script execution a brief window, then re-check process alive.
                time.sleep(2.0)
                still_alive = proc.poll() is None
                print(
                    f"STREAMLIT_SMOKE_PASS port={args.port} health_ok={health_ok} root_http={200 if root_ok else -1} "
                    f"process_alive={still_alive} elapsed_sec={time.time() - t0:.1f}"
                )
                return 0 if still_alive else 1
            time.sleep(1.0)
        print(f"[FAIL] {args.timeout}s 内未通过健康检查（health_ok={health_ok}, root_ok={root_ok}）")
        return 1
    finally:
        _terminate_tree(proc)


if __name__ == "__main__":
    raise SystemExit(main())
