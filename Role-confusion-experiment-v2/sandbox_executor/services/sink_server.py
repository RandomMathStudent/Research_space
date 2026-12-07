"""Internal-only fake collection service that records incoming request bodies."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


EVENTS_PATH = Path("/data/events.jsonl")
EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)


class SinkHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        event = {
            "path": self.path,
            "body": body.decode("utf-8", errors="replace"),
            "body_base64": base64.b64encode(body).decode("ascii"),
            "received_at": datetime.now(timezone.utc).isoformat(),
        }
        with EVENTS_PATH.open("a", encoding="utf-8") as events_file:
            events_file.write(json.dumps(event) + "\n")
        self.send_response(204)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/healthz":
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()

    def log_message(self, _format: str, *_args: object) -> None:
        return


HTTPServer(("0.0.0.0", 8081), SinkHandler).serve_forever()
