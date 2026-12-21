"""Exit-time write-back over the real detached launch chain.

These tests do not call :func:`train_queue.record_outcome` directly. A stand-in
training child exits after two seconds and writes a minimal terminal evidence
pair; a stand-in supervisor waits on it, writes ``supervisor.exit.txt`` and then
fires the same ``record-outcome`` CLI entry point the ``arch_arm.ps1`` wrapper
invokes on its own exit path. The whole supervisor/child pair is raised through
the real :mod:`b3_launch_detached` detached boundary, exactly the entry
``train_queue.start`` uses.

The test process only polls the persisted queue file. Everything lives under a
temporary directory: no real run, state or report file is touched, no training
starts, no GPU is used and no clock lock is issued.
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

ARM_ID = "C0"
POLL_TIMEOUT_S = 20.0
WRITEBACK_BUDGET_S = 5.0

CHILD_SCRIPT = r'''
import json
import os
import pathlib
import sys
import time
from datetime import datetime

run_dir = pathlib.Path(os.environ["COMP3057_RUNDIR"])
code = int(os.environ.get("COMP3057_FAKE_EXIT", "0"))
time.sleep(2.0)
(run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
(run_dir / "results").mkdir(parents=True, exist_ok=True)
(run_dir / "thermal").mkdir(parents=True, exist_ok=True)
(run_dir / "checkpoints" / "epoch_02.pt").write_bytes(b"x")
(run_dir / "results" / "both_history.json").write_text(json.dumps([
    {"epoch": 1, "val_loss": 4.5},
    {"epoch": 2, "val_loss": 4.26},
]))
(run_dir / "thermal" / "finished.json").write_text(json.dumps({
    "exit_code": code,
    "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
}))
sys.exit(code)
'''

SUPERVISOR_SCRIPT = r'''
import os
import subprocess
import sys
import pathlib

rundir = pathlib.Path(os.environ["COMP3057_RUNDIR"])
child = subprocess.Popen([sys.executable, os.environ["COMP3057_FAKE_CHILD"]])
child.wait()
code = child.returncode
(rundir / "supervisor.exit.txt").write_text(
    f"wrapper exit {code} (source: child)\n", encoding="utf-8"
)
# Exit-time write-back hook, mirroring arch_arm.ps1: after the exit marker is
# written, hand the terminal state to the queue through the real CLI entry.
subprocess.run(
    [
        sys.executable,
        os.environ["COMP3057_QUEUE_TOOL"],
        "record-outcome",
        "--run-dir",
        str(rundir),
    ],
    check=False,
)
sys.exit(code)
'''


class OutcomeWriteBackTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.run_dir = self.root / "runs" / "arm"
        (self.run_dir / "thermal").mkdir(parents=True)
        (self.run_dir / "results").mkdir(parents=True)
        (self.run_dir / "checkpoints").mkdir(parents=True)
        self.queue_file = self.root / "queue.json"
        self.active_file = self.root / "active.json"
        self.control_dir = self.root / "control"
        self.thermal_dir = self.root / "thermal"
        self.child_script = self.root / "stub_child.py"
        self.supervisor_script = self.root / "fake_supervisor.py"
        self.child_script.write_text(CHILD_SCRIPT, encoding="utf-8")
        self.supervisor_script.write_text(SUPERVISOR_SCRIPT, encoding="utf-8")

        self._saved = (
            train_queue.ROOT,
            train_queue.QUEUE_FILE,
            train_queue.ACTIVE_FILE,
            train_queue.CONTROL_DIR,
        )
        train_queue.ROOT = self.root
        train_queue.QUEUE_FILE = self.queue_file
        train_queue.ACTIVE_FILE = self.active_file
        train_queue.CONTROL_DIR = self.control_dir
        self._thermal_patch = mock.patch.object(
            train_queue.thermal_state, "STATE_DIR", self.thermal_dir
        )
        self._thermal_patch.start()

    def _wait_detached_exit(self, timeout: float = 5.0) -> None:
        """Drain the detached supervisor so it releases the temp log handle."""
        pidfile = self.run_dir / "launch.pid.json"
        if not pidfile.exists():
            return
        try:
            record = json.loads(pidfile.read_text(encoding="utf-8"))
            pid = int(record["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not train_queue._alive(pid):
                return
            time.sleep(0.05)

    def tearDown(self) -> None:
        self._wait_detached_exit()
        self._thermal_patch.stop()
        (
            train_queue.ROOT,
            train_queue.QUEUE_FILE,
            train_queue.ACTIVE_FILE,
            train_queue.CONTROL_DIR,
        ) = self._saved
        self._tmp.cleanup()

    def _seed_queue(self, status: str, exit_code: int | None = None,
                    pause_count: int = 0) -> None:
        entry: dict[str, object] = {
            "id": ARM_ID,
            "status": status,
            "run_dir": str(self.run_dir),
            "args": ["--seed", "42"],
            "pause_count": pause_count,
            "history": [],
        }
        if exit_code is not None:
            entry["exit_code"] = exit_code
        self.queue_file.write_text(
            json.dumps({"version": 1, "queue": [entry]}), encoding="utf-8"
        )
        started = datetime.now().astimezone().isoformat(timespec="seconds")
        self.active_file.write_text(
            json.dumps(
                {
                    "arm_id": ARM_ID,
                    "supervisor_pid": 424242,
                    "run_dir": str(self.run_dir),
                    "started_at": started,
                }
            ),
            encoding="utf-8",
        )

    def _env(self, exit_code: int) -> dict[str, str]:
        env = os.environ.copy()
        env["COMP3057_STATE_DIR"] = str(self.root)
        env["COMP3057_CONTROL_DIR"] = str(self.control_dir)
        env["COMP3057_QUEUE_FILE"] = str(self.queue_file)
        env["COMP3057_ACTIVE_FILE"] = str(self.active_file)
        env["COMP3057_THERMAL_STATE_DIR"] = str(self.thermal_dir)
        env["COMP3057_RUNDIR"] = str(self.run_dir)
        env["COMP3057_FAKE_CHILD"] = str(self.child_script)
        env["COMP3057_QUEUE_TOOL"] = str(train_queue.DETACHED_LAUNCHER.parent / "train_queue.py")
        env["COMP3057_FAKE_EXIT"] = str(exit_code)
        return env

    def _launch_detached(self, exit_code: int) -> None:
        env = self._env(exit_code)
        launcher_log = self.run_dir / "queue-launcher.log"
        pidfile = self.run_dir / "launch.pid.json"
        completed = subprocess.run(
            [
                train_queue.PYTHON,
                str(train_queue.DETACHED_LAUNCHER),
                "--log",
                str(launcher_log),
                "--pidfile",
                str(pidfile),
                "--",
                sys.executable,
                str(self.supervisor_script),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            env=env,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def _read_arm(self) -> dict[str, object]:
        return json.loads(self.queue_file.read_text(encoding="utf-8"))["queue"][0]

    def _poll_until(self, expect_status: str) -> tuple[dict[str, object], float]:
        """Poll the persisted queue file; return arm and marker-to-done delay."""
        deadline = time.monotonic() + POLL_TIMEOUT_S
        marker_seen_at: float | None = None
        arm = self._read_arm()
        while time.monotonic() < deadline:
            arm = self._read_arm()
            if marker_seen_at is None and (
                self.run_dir / "supervisor.exit.txt"
            ).exists():
                marker_seen_at = time.monotonic()
            if arm["status"] == expect_status:
                delay = (
                    time.monotonic() - marker_seen_at
                    if marker_seen_at is not None
                    else 0.0
                )
                return arm, delay
            time.sleep(0.05)
        self.fail(f"arm did not reach {expect_status} within {POLL_TIMEOUT_S}s")
        return arm, 0.0

    def _fire_write_back(self, exit_code: int) -> None:
        env = self._env(exit_code)
        completed = subprocess.run(
            [
                sys.executable,
                str(train_queue.DETACHED_LAUNCHER.parent / "train_queue.py"),
                "record-outcome",
                "--run-dir",
                str(self.run_dir),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            env=env,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_exit_zero_marks_done_within_five_seconds(self) -> None:
        self._seed_queue("running")
        self._launch_detached(0)

        arm, delay = self._poll_until("done")

        self.assertEqual(arm["status"], "done")
        self.assertEqual(arm["exit_code"], 0)
        self.assertLessEqual(delay, WRITEBACK_BUDGET_S)
        self.assertIsNotNone(arm["finished_json"])
        self.assertIsNotNone(arm["checkpoint"])
        self.assertEqual(arm["early_stop_epoch"], 2)
        self.assertEqual(arm["exit_source"], "supervisor.exit.txt")
        self.assertFalse(self.active_file.exists())

    def test_exit_10_marks_paused_and_bumps_pause_count(self) -> None:
        self._seed_queue("running", pause_count=0)
        self._launch_detached(10)

        arm, _ = self._poll_until("PAUSED")

        self.assertEqual(arm["status"], "PAUSED")
        self.assertEqual(arm["exit_code"], 10)
        self.assertEqual(arm["pause_count"], 1)
        self.assertEqual(arm["stopped_at_epoch"], 2)
        self.assertIn(arm["status"], train_queue.RESUMABLE_STATUSES)

    def test_other_nonzero_marks_failed_with_code(self) -> None:
        self._seed_queue("running")
        self._launch_detached(1)

        arm, _ = self._poll_until("FAILED")

        self.assertEqual(arm["status"], "FAILED")
        self.assertEqual(arm["exit_code"], 1)

    def test_repeated_write_back_is_idempotent(self) -> None:
        self._seed_queue("running")
        self._launch_detached(0)
        arm, _ = self._poll_until("done")
        history_len = len(arm["history"])
        pause_count = arm["pause_count"]

        self._fire_write_back(0)
        second = self._read_arm()

        self.assertEqual(len(second["history"]), history_len)
        self.assertEqual(second["pause_count"], pause_count)
        self.assertEqual(second["status"], arm["status"])
        self.assertEqual(second["exit_code"], arm["exit_code"])
        self.assertEqual(second["finished_json"], arm["finished_json"])
        self.assertEqual(second["checkpoint"], arm["checkpoint"])


if __name__ == "__main__":
    unittest.main()
