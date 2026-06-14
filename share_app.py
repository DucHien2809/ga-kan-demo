from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
TOOLS_DIR = APP_DIR / "tools"
CLOUDFLARED_EXE = TOOLS_DIR / "cloudflared.exe"
CLOUDFLARED_DOWNLOAD_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/"
    "cloudflared-windows-amd64.exe"
)
PUBLIC_URL_PATTERN = re.compile(r"https://[-a-zA-Z0-9.]+\.trycloudflare\.com")


def ensure_cloudflared(download: bool = True) -> Path:
    existing = shutil.which("cloudflared")
    if existing:
        return Path(existing)

    if CLOUDFLARED_EXE.exists():
        return CLOUDFLARED_EXE

    if not download:
        raise FileNotFoundError(
            "cloudflared was not found. Re-run without --no-download, "
            "or install cloudflared manually."
        )

    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading cloudflared portable binary...")
    urllib.request.urlretrieve(CLOUDFLARED_DOWNLOAD_URL, CLOUDFLARED_EXE)
    return CLOUDFLARED_EXE


def wait_for_server(port: int, timeout_seconds: int = 60) -> None:
    deadline = time.time() + timeout_seconds
    url = f"http://127.0.0.1:{port}"
    while time.time() < deadline:
        if server_is_ready(port):
            return
        time.sleep(0.5)
    raise TimeoutError(f"Web app did not start at {url}")


def server_is_ready(port: int) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def start_web_app(port: int) -> subprocess.Popen:
    script = APP_DIR / "web_app.py"
    return subprocess.Popen(
        [
            sys.executable,
            "-B",
            str(script),
            "--no-open",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )


def start_tunnel(cloudflared: Path, port: int) -> subprocess.Popen:
    return subprocess.Popen(
        [
            str(cloudflared),
            "tunnel",
            "--url",
            f"http://127.0.0.1:{port}",
            "--no-autoupdate",
        ],
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )


def terminate(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=5)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Share the GA Network Search app publicly.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    web_process = None
    tunnel_process = None

    try:
        cloudflared = ensure_cloudflared(download=not args.no_download)
        if server_is_ready(args.port):
            print(f"Using existing local web app at http://127.0.0.1:{args.port}")
        else:
            web_process = start_web_app(args.port)
            wait_for_server(args.port)

        tunnel_process = start_tunnel(cloudflared, args.port)
        print(f"Local URL:  http://127.0.0.1:{args.port}")
        print("Creating public tunnel...")

        public_url = None
        assert tunnel_process.stdout is not None
        for line in tunnel_process.stdout:
            print(line.rstrip())
            match = PUBLIC_URL_PATTERN.search(line)
            if match and public_url is None:
                public_url = match.group(0)
                print()
                print("Public URL:")
                print(public_url)
                print()
                print("Send that URL to others. Keep this terminal open while sharing.")

        if tunnel_process.poll() not in (None, 0):
            raise RuntimeError("cloudflared tunnel exited unexpectedly.")
    except KeyboardInterrupt:
        print("\nStopping shared app...")
    except (URLError, OSError, RuntimeError, TimeoutError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    finally:
        terminate(tunnel_process)
        terminate(web_process)


if __name__ == "__main__":
    if os.name == "nt":
        signal.signal(signal.SIGINT, signal.default_int_handler)
    main()
