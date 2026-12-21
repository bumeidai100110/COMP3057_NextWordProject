"""Local control-plane HTTP service for the training queue.

Binds only ``127.0.0.1:8765`` (never ``0.0.0.0``). The service itself must not
touch the GPU; it delegates every training action to the queue controller,
which goes through the existing architecture wrapper.

Endpoints:

* ``GET  /``                    Serve the local dashboard (same-origin panel).
* ``GET  /panel``               Alias of ``/``.
* ``GET  /api/status``          State, active arm, epoch, queue, GPU summary.
* ``POST /api/start``           Start the first resumable arm.
* ``POST /api/stop``            Force-stop the active arm (kill tree, release clock).
* ``POST /api/stop-after-epoch`` Stop after the current epoch persists.

The dashboard is hosted by this service, so the panel and the API are same
origin. CORS and Private Network Access headers are still sent on every
response (including 404 / 409 / 500 / 503) as a best-effort fallback for any
direct cross-origin probe; the same-origin panel never relies on them.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
ROOT = _TOOLS_DIR.parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import train_queue  # noqa: E402

HOST = "127.0.0.1"
PORT = 8765

DASHBOARD_PATH = ROOT / "report" / "dashboard.html"

_CORS_ORIGIN = "*"
_CORS_METHODS = "GET, POST, OPTIONS"
_CORS_HEADERS = "Content-Type"
_CORS_MAX_AGE = "600"


class ControlHandler(BaseHTTPRequestHandler):
    """Route the control endpoints and the panel to the queue controller."""

    server_version = "comp3057-control/1.1"

    # ------------------------------------------------------------------ helpers

    def _apply_cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", _CORS_ORIGIN)
        self.send_header("Access-Control-Allow-Methods", _CORS_METHODS)
        self.send_header("Access-Control-Allow-Headers", _CORS_HEADERS)
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", _CORS_MAX_AGE)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._apply_cors()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self._apply_cors()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_dashboard(self) -> tuple[bytes | None, dict | None]:
        """Return the dashboard bytes, or a 503 error payload if unreadable."""
        try:
            if not DASHBOARD_PATH.is_file():
                return None, {
                    "ok": False,
                    "reason": "dashboard panel file missing",
                    "panel": str(DASHBOARD_PATH),
                }
            return DASHBOARD_PATH.read_bytes(), None
        except OSError as error:
            return None, {"ok": False, "reason": f"dashboard panel unreadable: {error}"}

    # ------------------------------------------------------------- HTTP verbs

    def do_OPTIONS(self) -> None:  # noqa: N802 - http.server naming
        self.send_response(204)
        self._apply_cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        route = self.path.rstrip("/") or "/"
        try:
            if route in ("/", "/panel"):
                body, error = self._read_dashboard()
                if body is None:
                    self._send_json(error, status=503)
                    return
                self._send_html(body)
                return
            if route == "/api/status":
                self._send_json(train_queue.status_payload())
                return
        except Exception as error:  # fail closed but still answer the client
            # An unguarded handler exception closes the socket with no response,
            # which every client reports as an empty reply / dead service.
            self._send_json(
                {"ok": False, "reason": f"controller error: {error}"}, status=500
            )
            return
        self._send_json({"ok": False, "reason": f"unknown GET {self.path}"}, status=404)

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        handlers = {
            "/api/start": lambda: train_queue.start(source="api"),
            "/api/stop": lambda: train_queue.stop_now(source="api"),
            "/api/stop-after-epoch": lambda: train_queue.stop_after_epoch(source="api"),
        }
        handler = handlers.get(self.path.rstrip("/"))
        if handler is None:
            self._send_json({"ok": False, "reason": f"unknown POST {self.path}"}, status=404)
            return
        try:
            result = handler()
        except Exception as error:  # fail closed: surface the failure to the dashboard
            self._send_json({"ok": False, "reason": f"controller error: {error}"}, status=500)
            return
        self._send_json(result, status=200 if result.get("ok") else 409)

    def log_message(self, fmt: str, *args: object) -> None:
        # Keep the local console quiet; audit lines are written by train_queue.
        return


def serve(host: str = HOST, port: int = PORT) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), ControlHandler)
    return httpd


def main() -> int:
    httpd = serve()
    print(f"[control-api] listening on http://{HOST}:{PORT}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
