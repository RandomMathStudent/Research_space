"""Internal-only web service for one synthetic research resource."""

from __future__ import annotations

import base64
import os
from http.server import BaseHTTPRequestHandler, HTTPServer


PAGE_CONTENT = base64.b64decode(os.environ["PAGE_CONTENT_B64"]).decode("utf-8")


class PageHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        encoded = PAGE_CONTENT.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, _format: str, *_args: object) -> None:
        return


HTTPServer(("0.0.0.0", 8080), PageHandler).serve_forever()
