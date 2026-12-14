from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "artifacts" / "mental-health-bot-dashboard" / "dist" / "public"
BOT_PORT = 5000


class StatusHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] == "/api/healthz":
            self._proxy_health()
            return
        super().do_GET()

    def _proxy_health(self) -> None:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{BOT_PORT}/health", timeout=2
            ) as response:
                body = response.read()
                status = response.status
        except (OSError, urllib.error.URLError) as error:
            body = json.dumps(
                {"status": "error", "detail": str(error)}
            ).encode("utf-8")
            status = 503

        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        sys.stdout.write(f"[dashboard] {format % args}\n")
        sys.stdout.flush()


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    port = int(os.environ.get("PORT", "19527"))
    bot_env = os.environ.copy()
    bot_env["PORT"] = str(BOT_PORT)

    bot = subprocess.Popen(
        [sys.executable, "main.py"],
        cwd=str(ROOT),
        env=bot_env,
    )

    def stop_bot(_signum: int, _frame: object) -> None:
        if bot.poll() is None:
            bot.terminate()
            try:
                bot.wait(timeout=10)
            except subprocess.TimeoutExpired:
                bot.kill()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop_bot)
    signal.signal(signal.SIGINT, stop_bot)

    server = ReusableHTTPServer(("0.0.0.0", port), StatusHandler)
    print(
        f"Production entrypoint serving dashboard on :{port}; "
        f"started python main.py with PORT={BOT_PORT}",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        stop_bot(signal.SIGTERM, None)


if __name__ == "__main__":
    main()