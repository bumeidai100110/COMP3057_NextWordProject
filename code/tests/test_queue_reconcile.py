"""Regression tests for arm reconciliation and status-endpoint robustness.

Two defects surfaced after the C0 run finished successfully:

  * the supervisor marker said ``wrapper exit 125`` while the thermal wrapper
    wrote ``exit_code: 0``, and the old parser read the marker strictly, so a
    clean 3 h 44 min arm would have been reconciled to FAILED;
  * ``_alive`` decoded the ``tasklist`` answer as strict UTF-8, and the
    localized "no matching task" text broke decoding, leaving ``stdout`` as
    ``None`` and raising ``TypeError`` inside the ``/api/status`` handler.

No process is really probed and no GPU is touched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
for _path in (str(_CODE_DIR), str(_TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import train_queue  # noqa: E402


def _make_run_dir(root: Path) -> Path:
    run_dir = root / "runs" / "arm"
    (run_dir / "thermal").mkdir(parents=True, exist_ok=True)
    return run_dir


class ReadExitCodeTests(unittest.TestCase):
    """The thermal record wins; the marker must tolerate its source suffix."""

    def test_finished_json_wins_over_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_run_dir(Path(tmp))
            (run_dir / "thermal" / "finished.json").write_text(
                json.dumps({"exit_code": 0}), encoding="utf-8"
            )
            (run_dir / "supervisor.exit.txt").write_text(
                "wrapper exit 125\n", encoding="utf-8"
            )
            self.assertEqual(train_queue._read_exit_code(run_dir), 0)

    def test_marker_with_source_suffix_is_parsed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_run_dir(Path(tmp))
            (run_dir / "supervisor.exit.txt").write_text(
                "wrapper exit 0 (source: child)\n", encoding="utf-8"
            )
            self.assertEqual(train_queue._read_exit_code(run_dir), 0)

    def test_timeout_marker_with_source_suffix_is_parsed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_run_dir(Path(tmp))
            (run_dir / "supervisor.exit.txt").write_text(
                "wrapper exit 124 (source: timeout)\n", encoding="utf-8"
            )
            self.assertEqual(train_queue._read_exit_code(run_dir), 124)

    def test_paused_marker_on_thermal_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_run_dir(Path(tmp))
            (run_dir / "thermal" / "finished.json").write_text(
                json.dumps({"exit_code": 10}), encoding="utf-8"
            )
            self.assertEqual(
                train_queue._read_exit_code(run_dir), train_queue.EXIT_PAUSED
            )

    def test_no_records_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_run_dir(Path(tmp))
            self.assertIsNone(train_queue._read_exit_code(run_dir))

    def test_unparsable_marker_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_run_dir(Path(tmp))
            (run_dir / "supervisor.exit.txt").write_text(
                "supervisor crashed\n", encoding="utf-8"
            )
            self.assertIsNone(train_queue._read_exit_code(run_dir))


class AliveTests(unittest.TestCase):
    """A dead holder must read as not alive, never raise."""

    def _completed(self, stdout: str | None) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["tasklist"], returncode=0, stdout=stdout, stderr=None
        )

    def test_undecodable_output_is_not_fatal(self) -> None:
        with mock.patch.object(
            train_queue.subprocess, "run", return_value=self._completed(None)
        ):
            self.assertFalse(train_queue._alive(424242))

    def test_pid_present_in_output_is_alive(self) -> None:
        with mock.patch.object(
            train_queue.subprocess,
            "run",
            return_value=self._completed("python.exe\t4242 Console\t1\t1,000 K\n"),
        ):
            self.assertTrue(train_queue._alive(4242))

    def test_localized_no_match_text_is_not_alive(self) -> None:
        with mock.patch.object(
            train_queue.subprocess,
            "run",
            return_value=self._completed("INFO: No tasks are running.\n"),
        ):
            self.assertFalse(train_queue._alive(4242))

    def test_none_pid_is_not_alive(self) -> None:
        self.assertFalse(train_queue._alive(None))


class RefreshActiveTests(unittest.TestCase):
    """A finished arm is reconciled from evidence, not from a bare 125."""

    def test_exit_zero_marks_arm_done_and_clears_active(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _make_run_dir(root)
            (run_dir / "thermal" / "finished.json").write_text(
                json.dumps({"exit_code": 0}), encoding="utf-8"
            )
            (run_dir / "supervisor.exit.txt").write_text(
                "wrapper exit 125\n", encoding="utf-8"
            )
            queue_file = root / "queue.json"
            active_file = root / "active.json"
            queue_file.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "queue": [
                            {"id": "C0", "status": "running", "run_dir": str(run_dir)}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            active_file.write_text(
                json.dumps(
                    {
                        "arm_id": "C0",
                        "supervisor_pid": 424242,
                        "run_dir": str(run_dir),
                    }
                ),
                encoding="utf-8",
            )
            saved = (train_queue.ROOT, train_queue.QUEUE_FILE, train_queue.ACTIVE_FILE)
            train_queue.ROOT = root
            train_queue.QUEUE_FILE = queue_file
            train_queue.ACTIVE_FILE = active_file
            thermal_patch = mock.patch.object(
                train_queue.thermal_state, "STATE_DIR", root / "thermal"
            )
            thermal_patch.start()
            try:
                with mock.patch.object(train_queue, "_alive", return_value=False):
                    self.assertIsNone(train_queue._refresh_active())
            finally:
                thermal_patch.stop()
                train_queue.ROOT = saved[0]
                train_queue.QUEUE_FILE = saved[1]
                train_queue.ACTIVE_FILE = saved[2]
            reconciled = json.loads(queue_file.read_text(encoding="utf-8"))
            self.assertEqual(reconciled["queue"][0]["status"], "done")
            # save_active(None) removes the record file; that is "active cleared".
            self.assertFalse(active_file.exists())

    def test_missing_records_mark_arm_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _make_run_dir(root)
            queue_file = root / "queue.json"
            active_file = root / "active.json"
            queue_file.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "queue": [
                            {"id": "C0", "status": "running", "run_dir": str(run_dir)}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            active_file.write_text(
                json.dumps(
                    {
                        "arm_id": "C0",
                        "supervisor_pid": 424242,
                        "run_dir": str(run_dir),
                    }
                ),
                encoding="utf-8",
            )
            saved = (train_queue.ROOT, train_queue.QUEUE_FILE, train_queue.ACTIVE_FILE)
            train_queue.ROOT = root
            train_queue.QUEUE_FILE = queue_file
            train_queue.ACTIVE_FILE = active_file
            thermal_patch = mock.patch.object(
                train_queue.thermal_state, "STATE_DIR", root / "thermal"
            )
            thermal_patch.start()
            try:
                with mock.patch.object(train_queue, "_alive", return_value=False):
                    train_queue._refresh_active()
            finally:
                thermal_patch.stop()
                train_queue.ROOT = saved[0]
                train_queue.QUEUE_FILE = saved[1]
                train_queue.ACTIVE_FILE = saved[2]
            reconciled = json.loads(queue_file.read_text(encoding="utf-8"))
            self.assertEqual(reconciled["queue"][0]["status"], "FAILED")

    def _bind_tmp(self, root: Path):
        saved = (train_queue.ROOT, train_queue.QUEUE_FILE, train_queue.ACTIVE_FILE)
        train_queue.ROOT = root
        train_queue.QUEUE_FILE = root / "queue.json"
        train_queue.ACTIVE_FILE = root / "active.json"
        thermal_patch = mock.patch.object(
            train_queue.thermal_state, "STATE_DIR", root / "thermal"
        )
        thermal_patch.start()
        return saved, thermal_patch

    def test_stale_finished_sentinel_with_fresh_log_stays_running(self) -> None:
        """A prior relaunch's exit 2 sentinel must not kill a live arm.

        The finished.json predates the current launch and the training log is
        fresh, so reconcile keeps the active pointer and leaves the arm running.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _make_run_dir(root)
            queue_file = root / "queue.json"
            active_file = root / "active.json"
            queue_file.write_text(
                json.dumps(
                    {"version": 1, "queue": [
                        {"id": "C0", "status": "running", "run_dir": str(run_dir)}
                    ]}
                ),
                encoding="utf-8",
            )
            started = datetime.now().astimezone().isoformat(timespec="seconds")
            active_file.write_text(
                json.dumps(
                    {
                        "arm_id": "C0",
                        "supervisor_pid": 424242,
                        "run_dir": str(run_dir),
                        "started_at": started,
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "thermal" / "finished.json").write_text(
                json.dumps({"exit_code": 2, "finished_at": "2026-12-03T14:57:29+08:00"}),
                encoding="utf-8",
            )
            (run_dir / "training.log").write_text(
                "  epoch 13 | batch  4400/26527 | loss 4.4241\n", encoding="utf-8"
            )
            saved, thermal_patch = self._bind_tmp(root)
            try:
                with mock.patch.object(train_queue, "_alive", return_value=False):
                    result = train_queue._refresh_active()
            finally:
                thermal_patch.stop()
                train_queue.ROOT = saved[0]
                train_queue.QUEUE_FILE = saved[1]
                train_queue.ACTIVE_FILE = saved[2]
            self.assertIsNotNone(result)
            self.assertTrue(active_file.exists())
            reconciled = json.loads(queue_file.read_text(encoding="utf-8"))
            self.assertEqual(reconciled["queue"][0]["status"], "running")

    def test_dead_pid_with_stale_log_and_heartbeat_marks_failed(self) -> None:
        """pid gone and both evidence files old -> reconcile to FAILED."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _make_run_dir(root)
            queue_file = root / "queue.json"
            active_file = root / "active.json"
            queue_file.write_text(
                json.dumps(
                    {"version": 1, "queue": [
                        {"id": "C0", "status": "running", "run_dir": str(run_dir)}
                    ]}
                ),
                encoding="utf-8",
            )
            active_file.write_text(
                json.dumps(
                    {
                        "arm_id": "C0",
                        "supervisor_pid": 424242,
                        "run_dir": str(run_dir),
                        "started_at": "2026-12-03T16:03:39+08:00",
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "thermal" / "finished.json").write_text(
                json.dumps({"exit_code": 10, "finished_at": "2026-12-03T14:57:29+08:00"}),
                encoding="utf-8",
            )
            log = run_dir / "training.log"
            log.write_text("epoch 1 | batch 1/1\n", encoding="utf-8")
            hb = run_dir / "thermal" / "heartbeat.json"
            hb.write_text(json.dumps({"child_pid": 1}), encoding="utf-8")
            old = time.time() - 1800.0
            os.utime(log, (old, old))
            os.utime(hb, (old, old))
            saved, thermal_patch = self._bind_tmp(root)
            try:
                with mock.patch.object(train_queue, "_alive", return_value=False):
                    train_queue._refresh_active()
            finally:
                thermal_patch.stop()
                train_queue.ROOT = saved[0]
                train_queue.QUEUE_FILE = saved[1]
                train_queue.ACTIVE_FILE = saved[2]
            reconciled = json.loads(queue_file.read_text(encoding="utf-8"))
            self.assertEqual(reconciled["queue"][0]["status"], "FAILED")
            self.assertFalse(active_file.exists())


if __name__ == "__main__":
    unittest.main()
