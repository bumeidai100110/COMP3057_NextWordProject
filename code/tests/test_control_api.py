"""HTTP tests for the control-plane API handler.

The real ``ThreadingHTTPServer`` is started on ``127.0.0.1`` with port 0; the
``train_queue`` module backing the handler is mocked, so no queue file, GPU or
training process is touched.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import control_api  # noqa: E402

_CONSOLE_MARKER = "control-console-marker"


class ControlApiHttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.dashboard = self.tmp / "dashboard.html"
        self.dashboard.write_text(
            f"<!doctype html><section id=\"control\">{_CONSOLE_MARKER}</section>",
            encoding="utf-8",
        )
        self.patches = [
            mock.patch.object(control_api, "DASHBOARD_PATH", self.dashboard),
            mock.patch.object(control_api.train_queue, "status_payload"),
            mock.patch.object(control_api.train_queue, "start"),
        ]
        for patch in self.patches:
            patch.start()

        self.httpd = control_api.serve(host="127.0.0.1", port=0)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.host, self.port = self.httpd.server_address

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)
        for patch in self.patches:
            patch.stop()
        self._tmp.cleanup()

    def _request(self, method: str, path: str, body: dict | None = None):
        conn = HTTPConnection(self.host, self.port, timeout=5)
        payload = json.dumps(body) if body is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp, data

    def test_panel_root_serves_html(self) -> None:
        resp, data = self._request("GET", "/")
        self.assertEqual(resp.status, 200)
        self.assertIn("text/html", resp.getheader("Content-Type"))
        self.assertIn(_CONSOLE_MARKER, data.decode("utf-8"))
        self.assertEqual(resp.getheader("Content-Length"), str(len(data)))

    def test_options_preflight_carries_private_network_header(self) -> None:
        resp, _ = self._request("OPTIONS", "/api/status")
        self.assertEqual(resp.status, 204)
        self.assertEqual(resp.getheader("Access-Control-Allow-Private-Network"), "true")
        self.assertEqual(resp.getheader("Access-Control-Allow-Origin"), "*")
        self.assertEqual(resp.getheader("Access-Control-Allow-Methods"), "GET, POST, OPTIONS")
        self.assertEqual(resp.getheader("Access-Control-Allow-Headers"), "Content-Type")

    def test_start_hold_returns_409_with_holder_identity(self) -> None:
        control_api.train_queue.start.return_value = {
            "ok": False,
            "reason": "refused to start: arm C0 already held by supervisor pid=98765",
            "blockers": [
                "active arm C0 held by supervisor pid=98765 "
                "run_dir=runs/2026-12-02-arch-c0-untied256"
            ],
        }
        resp, data = self._request("POST", "/api/start", body={})
        self.assertEqual(resp.status, 409)
        body = json.loads(data.decode("utf-8"))
        self.assertFalse(body["ok"])
        self.assertIn("C0", body["reason"])
        self.assertIn("98765", body["reason"])

    def test_start_ok_returns_arm_id_and_resumed(self) -> None:
        control_api.train_queue.start.return_value = {
            "ok": True,
            "arm_id": "C0",
            "resumed": True,
            "reason": "resumed arm C0 from ABORTED",
            "pid": 43210,
        }
        resp, data = self._request("POST", "/api/start", body={})
        self.assertEqual(resp.status, 200)
        body = json.loads(data.decode("utf-8"))
        self.assertTrue(body["ok"])
        self.assertEqual(body["arm_id"], "C0")
        self.assertTrue(body["resumed"])

    def test_unknown_path_404_still_carries_cors_headers(self) -> None:
        resp, _ = self._request("GET", "/api/nope")
        self.assertEqual(resp.status, 404)
        self.assertEqual(resp.getheader("Access-Control-Allow-Origin"), "*")
        self.assertEqual(resp.getheader("Access-Control-Allow-Private-Network"), "true")


if __name__ == "__main__":
    unittest.main()
