"""The browser app: `revoice ui` starts it and opens it in the default browser."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path

from .. import engines, keys

PORT = 8765


def _running(info: dict) -> bool:
    """Is the app from the last `revoice ui` still up?"""
    try:
        port = int(info["port"])
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/ping", headers={
            "Cookie": f"revoice_{port}={info['token']}"})
        # No proxy: a company proxy setting must not catch requests to this computer.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=2) as r:
            return json.load(r).get("app") == "revoice"
    except (OSError, ValueError, KeyError):
        return False


def _open(url: str, show: bool) -> None:
    print(f"ReVoice is open at {url}", flush=True)
    if show:
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()


def main(argv: list[str]) -> int:
    from .server import App, serve

    p = argparse.ArgumentParser(prog="revoice ui", description="Open ReVoice in your browser.")
    p.add_argument("--port", type=int, help=f"port to use (default: {PORT}, or the next free one)")
    p.add_argument("--no-browser", action="store_true", help="only print the address")
    p.add_argument("--engine", action="append", default=[], metavar="STAGE=NAME",
                   help="force an engine for every dub started in the app")
    args = p.parse_args(argv)
    defaults = {}
    for spec in args.engine:
        stage, _, name = spec.partition("=")
        if stage not in engines.STAGES or name not in {c.name for c in engines.STAGES[stage]}:
            p.error(f"bad --engine {spec!r}; stages: {', '.join(engines.STAGES)}")
        defaults[stage] = name

    info_path: Path = keys.home() / "ui.json"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    show = not args.no_browser
    if _running(info):
        _open(f"http://127.0.0.1:{info['port']}/?key={info['token']}", show)
        print("It was already running, so this window is not needed.")
        return 0

    app = App(info.get("token") or secrets.token_urlsafe(24), defaults)
    server = None
    for port in [args.port] if args.port else range(PORT, PORT + 20):
        try:
            server = serve(app, port)
            break
        except OSError:
            continue
    if server is None:
        print("revoice: the port is in use; choose another with --port", file=sys.stderr)
        return 1
    port = server.server_address[1]
    keys.write_private(info_path, json.dumps({"port": port, "token": app.token}))
    _open(f"http://127.0.0.1:{port}/?key={app.token}", show)
    print("Keep this window open while you dub. Ctrl+C stops ReVoice; a running dub is paused.",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    print("\nStopping ...", flush=True)
    if app.jobs.close():
        print("The dub is paused. Run `revoice ui` and press Continue to go on.")
    server.server_close()
    return 0
