#!/usr/bin/env python3
"""Clip-tool launcher.

Runs the dependency check first so a missing tool produces a friendly message
instead of a stack trace, then starts the local web server and opens a browser.

    python run.py                 # normal start
    python run.py --check         # dependency check only
    python run.py --port 8080     # custom port
    python run.py --no-browser    # do not open a browser
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _find_port(host: str, port: int, attempts: int = 20) -> int:
    for candidate in range(port, port + attempts):
        if _port_is_free(host, candidate):
            return candidate
    raise SystemExit(f"No free port found in range {port}-{port + attempts}.")


def main() -> int:
    # Unbuffered-ish output so the startup banner appears immediately even when
    # stdout is redirected to a file or captured by a launcher script.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(description="Clip-tool — local YouTube clipping pipeline")
    parser.add_argument("--host", default=None, help="Bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Port (default 8000)")
    parser.add_argument("--check", action="store_true", help="Run the dependency check and exit")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes (development)")
    args = parser.parse_args()

    try:
        from app import config
        from app.services import dependencies
    except ImportError as exc:
        print("\n  Clip-tool could not import its own package.")
        print(f"  {exc}\n")
        print("  Most likely the virtual environment is not active or dependencies are missing:")
        print("    python -m venv .venv")
        print("    .venv\\Scripts\\activate     (Windows)   |   source .venv/bin/activate   (macOS/Linux)")
        print("    pip install -r requirements.txt\n")
        return 1

    report = dependencies.run_all_checks()
    print(dependencies.format_report(report))

    if args.check:
        return 0 if report["ok"] else 1

    if not report["ok"]:
        print("  Starting anyway so you can read the instructions in the web UI.")
        print("  Clip jobs will be blocked until the required tools are installed.\n")

    host = args.host or config.HOST
    port = args.port or config.PORT
    if not _port_is_free(host, port):
        new_port = _find_port(host, port + 1)
        print(f"  Port {port} is in use; using {new_port} instead.\n")
        port = new_port

    url = f"http://{host}:{port}"
    print(f"  Clip-tool is running at:  {url}")
    print("  Press Ctrl+C to stop.\n")

    if not args.no_browser:
        threading.Thread(
            target=lambda: (time.sleep(1.4), webbrowser.open(url)), daemon=True
        ).start()

    try:
        import uvicorn
    except ImportError:
        print("  Uvicorn is not installed. Run: pip install -r requirements.txt")
        return 1

    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=args.reload,
        log_level="warning",
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n  Stopped.")
        sys.exit(0)
