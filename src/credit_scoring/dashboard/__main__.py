"""Live training dashboard.

    python -m credit_scoring.dashboard             # then open http://127.0.0.1:8050
    python -m credit_scoring.dashboard --port 9000

Serves the page in static/ (index.html, style.css, charts.js, app.js). The page polls
/events every two seconds; /events returns only what was appended to logs/events.jsonl
since the browser's last poll, so a long run stays cheap to follow.

Standard library only: nothing extra to install, almost no memory taken from the run.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from credit_scoring.tracking import events_file

STATIC = Path(__file__).with_name("static")
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}


# ============================================================================
# 1. Reading new events
# ============================================================================
def read_events(path: Path, offset: int, run: str) -> dict:
    """Events appended since byte `offset` of the run `run`.

    A run is identified by the time of its first event. When the browser's run is not
    the current one (a new run started), everything is sent again with reset = True.
    """
    if not path.exists() or path.stat().st_size == 0:
        return {"run": "", "offset": 0, "reset": run != "", "events": []}

    with open(path, "rb") as f:
        current_run = _run_id(f.readline())
        reset = run != current_run
        if reset:
            offset = 0
        f.seek(offset)
        chunk = f.read()

    complete = chunk[: chunk.rfind(b"\n") + 1]  # a half-written last line waits for the next poll
    events = []
    for line in complete.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return {"run": current_run, "offset": offset + len(complete), "reset": reset, "events": events}


def _run_id(first_line: bytes) -> str:
    try:
        return str(json.loads(first_line)["t"])
    except (json.JSONDecodeError, KeyError):
        return ""


# ============================================================================
# 2. HTTP server
# ============================================================================
class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 (name imposed by http.server)
        url = urlparse(self.path)
        if url.path == "/events":
            self._send_events(parse_qs(url.query))
        elif url.path in ("/", "/index.html"):
            self._send_file(STATIC / "index.html")
        elif url.path.startswith("/static/"):
            self._send_file(STATIC / url.path.removeprefix("/static/"))
        else:
            self._send(404, b"not found", "text/plain")

    def _send_events(self, query: dict) -> None:
        offset = int(query.get("offset", ["0"])[0] or 0)
        run = query.get("run", [""])[0]
        body = json.dumps(read_events(events_file(), offset, run)).encode()
        self._send(200, body, "application/json")

    def _send_file(self, file: Path) -> None:
        # Only the files directly in static/ (no sub-folders, no "..")
        if file.parent != STATIC or file.suffix not in CONTENT_TYPES or not file.is_file():
            self._send(404, b"not found", "text/plain")
            return
        self._send(200, file.read_bytes(), CONTENT_TYPES[file.suffix])

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        """Silence the one-line-per-request access log."""


# ============================================================================
# 3. Command line
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Live training dashboard")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler)  # this machine only
    print(f"Dashboard: http://127.0.0.1:{args.port}  (reading {events_file()})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
