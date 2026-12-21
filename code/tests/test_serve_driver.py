"""Tests for the resident ``serve`` driver.

All state is redirected into a temporary directory; no training process,
GPU call, real preflight or post-gate run is launched. The driver picks
whitelisted arms over the existing ``start`` path, refuses a second live
instance and honours the control-flag, disk, queue and failure stop
conditions.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import train_queue  # noqa: E402


def _fake_arm(arm_id: str, status: str, tmp: Path) -> dict:
    run_dir = tmp / f"run-{arm_id}"
    return {
        "id": arm_id,
        "script": "code/train.py",
        "run_dir": str(run_dir),
        "args": [
            "--variant",
            "basic",
            "--seed",
            "42",
            "--output-dir",
            str(run_dir / "checkpoints"),
            "--results-dir",
            str(run_dir / "results"),
        ],
        "status": status,
    }


class ServeDriverTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        control = self.tmp / "control"
        control.mkdir(parents=True, exist_ok=True)
        self.patches = [
            mock.patch.object(train_queue, "STATE_DIR", self.tmp),
            mock.patch.object(train_queue, "CONTROL_DIR", control),
            mock.patch.object(train_queue, "QUEUE_FILE", self.tmp / "queue.json"),
            mock.patch.object(train_queue, "ACTIVE_FILE", control / "active.json"),
            mock.patch.object(train_queue, "QUEUE_EXIT_FILE", control / "queue_exit.json"),
            mock.patch.object(train_queue, "COOLDOWN_FILE", control / "cooldown.json"),
            mock.patch.object(train_queue, "SENTINEL_FILE", control / "stop.flag"),
            mock.patch.object(train_queue, "AUDIT_DIR", self.tmp / "logs"),
            mock.patch.object(train_queue.thermal_state, "STATE_DIR", self.tmp / "thermal"),
            mock.patch.object(train_queue, "check_startup_blockers", return_value=[]),
            mock.patch.object(train_queue, "gpu_summary", return_value={"available": False}),
            mock.patch.object(train_queue, "_refresh_active", return_value=None),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in self.patches:
            patch.stop()
        self._tmp.cleanup()

    def _write_queue(self, arms: list[dict]) -> None:
        train_queue.QUEUE_FILE.write_text(
            json.dumps({"version": 1, "queue": arms}, indent=2) + "\n",
            encoding="utf-8",
        )

    def _serve_log_lines(self) -> list[str]:
        path = train_queue._serve_log_file()
        if not path.exists():
            return []
        return path.read_text(encoding="utf-8").splitlines()

    def test_whitelist_skips_a12(self) -> None:
        arms = [
            _fake_arm("A12_tied256_copyaux_s42", "pending", self.tmp),
            _fake_arm("A17_tied256_copy_s42", "pending", self.tmp),
        ]
        self._write_queue(arms)

        with mock.patch.object(train_queue, "start") as start_mock:
            result = train_queue.serve(once=True, dry_run=True)

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["arm_id"], "A17_tied256_copy_s42")
        self.assertNotEqual(result["arm_id"], "A12_tied256_copyaux_s42")
        self.assertIn("A12_tied256_copyaux_s42", result["skipped"])
        start_mock.assert_not_called()

        lines = self._serve_log_lines()
        skip_line = next(line for line in lines if "A12_tied256_copyaux_s42" in line)
        self.assertIn("skip", skip_line)
        self.assertIn("skipped_not_whitelisted", skip_line)

    def test_custom_whitelist_overrides_default_prefixes(self) -> None:
        arms = [
            _fake_arm("A12_tied256_copyaux_s42", "pending", self.tmp),
            _fake_arm("A17_tied256_copy_s42", "pending", self.tmp),
        ]
        self._write_queue(arms)

        with mock.patch.object(train_queue, "start") as start_mock:
            result = train_queue.serve(
                once=True, dry_run=True, whitelist=["A12"]
            )

        self.assertEqual(result["arm_id"], "A12_tied256_copyaux_s42")
        start_mock.assert_not_called()

    def test_stop_all_flag_exits_immediately(self) -> None:
        self._write_queue([_fake_arm("A17_tied256_copy_s42", "pending", self.tmp)])
        train_queue._stop_all_flag().write_text("stop\n", encoding="utf-8")

        with mock.patch.object(train_queue, "start") as start_mock:
            result = train_queue.serve(once=True, dry_run=True)

        self.assertEqual(result["reason"], "stop_all.flag")
        start_mock.assert_not_called()
        self.assertTrue(
            any("stop_all.flag" in line for line in self._serve_log_lines())
        )

    def test_preflight_failure_blocks_start_and_records_problems(self) -> None:
        self._write_queue([_fake_arm("A17_tied256_copy_s42", "pending", self.tmp)])
        preflight = {
            "ok": False,
            "exit_code": 2,
            "problems": ["anchor: parameter total 8,000,000 != 8,295,189"],
        }

        with (
            mock.patch.object(train_queue, "_run_preflight", return_value=preflight),
            mock.patch.object(train_queue, "start") as start_mock,
            mock.patch.object(train_queue, "_gpu_idle", return_value=(True, [])),
            mock.patch.object(train_queue, "_pin_clock"),
        ):
            result = train_queue.serve(once=True)

        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "blocked_by_preflight")
        self.assertEqual(result["arm_id"], "A17_tied256_copy_s42")
        start_mock.assert_not_called()

        blocked = [line for line in self._serve_log_lines() if "blocked_by_preflight" in line]
        self.assertTrue(blocked)
        self.assertIn("anchor", blocked[0])

    def test_paused_arm_is_resumed_not_skipped(self) -> None:
        arm = _fake_arm("A17_tied256_copy_s42", "PAUSED", self.tmp)
        self._write_queue([arm])
        preflight = {"ok": True, "exit_code": 0, "problems": []}
        started = {
            "ok": True,
            "run_dir": arm["run_dir"],
            "pid": 4321,
            "arm_id": arm["id"],
        }
        terminal = {"status": "failed", "exit_code": 1}

        with (
            mock.patch.object(train_queue, "_run_preflight", return_value=preflight),
            mock.patch.object(train_queue, "start", return_value=started) as start_mock,
            mock.patch.object(train_queue, "_gpu_idle", return_value=(True, [])),
            mock.patch.object(train_queue, "_pin_clock"),
            mock.patch.object(train_queue, "_wait_terminal", return_value=terminal),
            mock.patch.object(train_queue, "record_outcome"),
            mock.patch.object(train_queue, "_ensure_clock_released"),
            mock.patch.object(train_queue, "_run_post_gate"),
            mock.patch.object(train_queue, "_run_snapshot", return_value={"ok": True}),
        ):
            result = train_queue.serve(once=True)

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["arm_id"], "A17_tied256_copy_s42")
        start_mock.assert_called_once_with(source="serve")
        self.assertTrue(
            any("resume" in line for line in self._serve_log_lines())
        )

    def test_duplicate_driver_refused(self) -> None:
        self._write_queue([_fake_arm("A17_tied256_copy_s42", "pending", self.tmp)])
        record = {"pid": os.getpid(), "started_at": train_queue._now(), "host": "test"}
        train_queue._serve_pid_file().write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )

        with mock.patch.object(train_queue, "start") as start_mock:
            result = train_queue.serve(once=True, dry_run=True)

        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "duplicate driver")
        start_mock.assert_not_called()
        self.assertTrue(
            any("duplicate_driver" in line for line in self._serve_log_lines())
        )


    def test_three_consecutive_start_failures_halt_driver(self) -> None:
        self._write_queue([_fake_arm("A17_tied256_copy_s42", "pending", self.tmp)])
        failed = {"ok": False, "reason": "launcher non-zero"}
        preflight = {"ok": True, "exit_code": 0, "problems": []}

        with (
            mock.patch.object(train_queue, "_run_preflight", return_value=preflight),
            mock.patch.object(train_queue, "start", return_value=failed) as start_mock,
            mock.patch.object(train_queue, "_gpu_idle", return_value=(True, [])),
            mock.patch.object(train_queue, "_pin_clock"),
        ):
            result = train_queue.serve(once=False)

        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "start_failures_3")
        self.assertEqual(start_mock.call_count, train_queue.SERVE_MAX_START_FAILURES)
        self.assertEqual(len(result["failures"]), train_queue.SERVE_MAX_START_FAILURES)
        self.assertTrue(
            any("start_failures_3" in line for line in self._serve_log_lines())
        )


class SupervisorWatchdogTests(unittest.TestCase):
    def test_supervisor_loop_restarts_after_crash(self) -> None:
        calls = {"n": 0}

        def invoke_once() -> int:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom")
            return train_queue.SERVE_EXIT_DRAINED

        logged: list[tuple[str, int, str]] = []
        result = train_queue.supervise_loop(
            invoke_once,
            lambda: False,
            lambda: None,
            lambda action, code, detail="": logged.append((action, code, detail)),
        )

        self.assertEqual(result["rounds"], 2)
        self.assertEqual(result["code"], train_queue.SERVE_EXIT_DRAINED)
        self.assertEqual(len(logged), 2)
        self.assertEqual(logged[0][0], "serve_once_error")
        self.assertEqual(logged[1][1], train_queue.SERVE_EXIT_DRAINED)

    def test_supervisor_stops_on_stop_all_flag(self) -> None:
        invoke = mock.Mock()
        result = train_queue.supervise_loop(
            invoke, lambda: True, lambda: None, lambda *args, **kwargs: None
        )
        self.assertEqual(result["reason"], "stop_all.flag")
        self.assertEqual(result["rounds"], 0)
        invoke.assert_not_called()

    def test_serve_once_exit_codes(self) -> None:
        self.assertEqual(
            train_queue.SERVE_EXIT_BY_REASON["queue_drained"], train_queue.SERVE_EXIT_DRAINED
        )
        self.assertEqual(
            train_queue.SERVE_EXIT_BY_REASON["stop_all.flag"], train_queue.SERVE_EXIT_STOP_ALL
        )
        self.assertEqual(
            train_queue.SERVE_EXIT_BY_REASON["disk_low"], train_queue.SERVE_EXIT_DISK_LOW
        )
        self.assertEqual(
            train_queue.SERVE_EXIT_BY_REASON["start_failures_3"],
            train_queue.SERVE_EXIT_START_FAILURES,
        )
        self.assertEqual(train_queue.SERVE_EXIT_OK, 0)


if __name__ == "__main__":
    unittest.main()
