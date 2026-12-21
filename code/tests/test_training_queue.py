"""Tests for the training queue and control-plane back end.

Covers the six required cases:

  1. idle ``start`` launches the first pending arm (fake detached launcher);
  2. busy ``start`` refuses and reports the holder PID;
  3. ``stop --now`` kills the tree and executes ``nvidia-smi -rgc`` (evidence);
  4. ``stop --after-epoch`` finishes the epoch, keeps checkpoint/log, marks
     PAUSED and leaves the queue position unchanged;
  5. a numeric/non-zero failure halts ``run`` without skipping the arm;
  6. the epoch-boundary sentinel does not cause an early exit inside an epoch;
  7. ``ABORTED`` / ``PAUSED`` arms are picked up and reported as resumed;
  8. a live holder refusal names the holder arm and supervisor pid;
  9. a ``gated`` arm ahead of a pending arm does not block the pending one.

All state is redirected into a temporary directory; no GPU or real corpus is
touched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from nwlm import training  # noqa: E402

import train_queue  # noqa: E402


def _fake_queue(arm_ids: list[tuple[str, str]], tmp: Path) -> dict:
    arms = []
    for arm_id, status in arm_ids:
        arms.append(
            {
                "id": arm_id,
                "script": "code/train.py",
                "run_dir": str(tmp / f"run-{arm_id}"),
                "args": [
                    "--variant",
                    "both",
                    "--seed",
                    "42",
                    "--early-stop-metric",
                    "all",
                    "--epochs",
                    "1",
                    "--extra-train-ids",
                    "82,153",
                    "--extra-data-dir",
                    str(tmp / "cache"),
                    "--output-dir",
                    str(tmp / f"run-{arm_id}" / "checkpoints"),
                    "--results-dir",
                    str(tmp / f"run-{arm_id}" / "results"),
                    "--embed-dim",
                    "256",
                ],
                "expected_snapshot": str(tmp / f"run-{arm_id}" / "code_snapshot" / "manifest.json"),
                "status": status,
            }
        )
    return {"version": 1, "queue": arms}


class QueueStateMixin(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.tmp = tmp
        self.patches = [
            mock.patch.object(train_queue, "QUEUE_FILE", tmp / "queue.json"),
            mock.patch.object(train_queue, "ACTIVE_FILE", tmp / "control" / "active.json"),
            mock.patch.object(
                train_queue, "QUEUE_EXIT_FILE", tmp / "control" / "queue_exit.json"
            ),
            mock.patch.object(
                train_queue, "COOLDOWN_FILE", tmp / "control" / "cooldown.json"
            ),
            mock.patch.object(train_queue, "SENTINEL_FILE", tmp / "control" / "stop.flag"),
            mock.patch.object(train_queue, "AUDIT_DIR", tmp / "logs"),
            mock.patch.object(train_queue, "CONTROL_DIR", tmp / "control"),
            mock.patch.object(
                train_queue.thermal_state, "STATE_DIR", tmp / "thermal"
            ),
            mock.patch.object(train_queue, "check_startup_blockers", return_value=[]),
            mock.patch.object(train_queue, "gpu_summary", return_value={"available": False}),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in self.patches:
            patch.stop()
        self._tmp.cleanup()

    def _write_queue(self, doc: dict) -> None:
        train_queue.QUEUE_FILE.write_text(
            json.dumps(doc, indent=2) + "\n", encoding="utf-8"
        )

    def _load_queue(self) -> dict:
        return json.loads(train_queue.QUEUE_FILE.read_text(encoding="utf-8"))

    def _drop_epoch(self, arm_id: str, epoch: int) -> Path:
        ckpt_dir = self.tmp / f"run-{arm_id}" / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"epoch_{epoch:02d}.pt"
        path.write_bytes(b"")
        return path


class IdleStartTests(QueueStateMixin):
    def test_start_launches_first_pending_arm(self) -> None:
        doc = _fake_queue([("C0", "pending"), ("C1", "pending")], self.tmp)
        self._write_queue(doc)

        def fake_run(cmd, **kwargs):
            if "--pidfile" in cmd:
                pid_idx = cmd.index("--pidfile") + 1
                Path(cmd[pid_idx]).write_text(
                    json.dumps({"pid": 43210, "command": cmd}) + "\n", encoding="utf-8"
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.object(train_queue.subprocess, "run", side_effect=fake_run):
            result = train_queue.start(source="cli")

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["arm_id"], "C0")
        self.assertEqual(result["pid"], 43210)
        self.assertTrue(Path(result["expected_snapshot"]).parent.exists())

        active = json.loads(train_queue.ACTIVE_FILE.read_text(encoding="utf-8"))
        self.assertEqual(active["arm_id"], "C0")
        self.assertEqual(active["supervisor_pid"], 43210)

        queue = self._load_queue()
        self.assertEqual(queue["queue"][0]["status"], "running")
        # The wrapper path is handed to the detached launcher.
        self.assertIn("arch_arm.ps1", " ".join(result["command"]))


class BusyStartTests(QueueStateMixin):
    def test_busy_start_refuses_and_reports_holder(self) -> None:
        doc = _fake_queue([("C0", "running")], self.tmp)
        self._write_queue(doc)
        train_queue.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
        train_queue.ACTIVE_FILE.write_text(
            json.dumps(
                {
                    "arm_id": "C0",
                    "supervisor_pid": 98765,
                    "run_dir": str(self.tmp / "run-C0"),
                    "started_at": "2026-12-02T00:00:00+08:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        with mock.patch.object(train_queue, "_alive", return_value=True):
            result = train_queue.start(source="cli")

        self.assertFalse(result["ok"])
        self.assertTrue(any("98765" in blocker for blocker in result["blockers"]))
        # No second launcher invocation.
        self.assertEqual(self._load_queue()["queue"][0]["status"], "running")


class StopNowTests(QueueStateMixin):
    def test_stop_now_kills_tree_and_releases_clock(self) -> None:
        doc = _fake_queue([("C0", "running")], self.tmp)
        self._write_queue(doc)
        run_dir = self.tmp / "run-C0"
        train_queue.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
        train_queue.ACTIVE_FILE.write_text(
            json.dumps(
                {
                    "arm_id": "C0",
                    "supervisor_pid": 55511,
                    "run_dir": str(run_dir),
                    "started_at": "2026-12-02T00:00:00+08:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        captured: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured.append(list(cmd))
            if cmd[-1:] == ["-rgc"] or "-rgc" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="released", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="killed", stderr="")

        with (
            mock.patch.object(train_queue, "_alive", return_value=True),
            mock.patch.object(train_queue.subprocess, "run", side_effect=fake_run),
            mock.patch.object(train_queue, "_nvidia_smi", return_value="nvidia-smi"),
        ):
            result = train_queue.stop_now(source="cli")

        self.assertTrue(result["ok"], result)
        self.assertTrue(result["clock_released"])
        self.assertTrue(result["checkpoints_kept"])
        # taskkill targeted the recorded supervisor pid; -rgc was executed.
        self.assertTrue(any("55511" in " ".join(c) for c in captured))
        self.assertTrue(any("-rgc" in c for c in captured))

        evidence = json.loads(
            (run_dir / "thermal" / "clock_release_after_kill.json").read_text(encoding="utf-8")
        )
        self.assertTrue(evidence["released"])

        queue = self._load_queue()
        self.assertEqual(queue["queue"][0]["status"], "ABORTED")
        self.assertIsNone(train_queue.load_active())


class StopAfterEpochTests(QueueStateMixin):
    def test_after_epoch_pauses_keeps_checkpoint_and_queue_position(self) -> None:
        doc = _fake_queue([("C0", "running"), ("C1", "pending")], self.tmp)
        self._write_queue(doc)
        run_dir = self.tmp / "run-C0"
        (run_dir / "checkpoints").mkdir(parents=True)
        (run_dir / "results").mkdir(parents=True)
        # Existing epoch checkpoint and training log must survive the pause.
        (run_dir / "checkpoints" / "epoch_01.pt").write_bytes(b"checkpoint-bytes")
        log = run_dir / "training.log"
        log.write_text("epoch 1 | batch 1/1\n", encoding="utf-8")
        # The epoch finished before reconcile; the log is no longer fresh.
        old = time.time() - 1800.0
        os.utime(log, (old, old))
        train_queue.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
        train_queue.ACTIVE_FILE.write_text(
            json.dumps(
                {
                    "arm_id": "C0",
                    "supervisor_pid": 44422,
                    "run_dir": str(run_dir),
                    "started_at": "2026-12-02T00:00:00+08:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = train_queue.stop_after_epoch(source="cli")
        self.assertTrue(result["ok"])
        self.assertTrue(train_queue.SENTINEL_FILE.exists())

        # Supervisor exits with the PAUSED code after the epoch persists.
        (run_dir / "supervisor.exit.txt").write_text("wrapper exit 10\n", encoding="utf-8")
        with mock.patch.object(train_queue, "_alive", return_value=False):
            train_queue._refresh_active()

        queue = self._load_queue()
        self.assertEqual(queue["queue"][0]["status"], "PAUSED")
        # Queue position preserved: the next arm is still pending.
        self.assertEqual(queue["queue"][1]["status"], "pending")
        # Checkpoint and log retained.
        self.assertTrue((run_dir / "checkpoints" / "epoch_01.pt").exists())
        self.assertTrue((run_dir / "training.log").exists())
        self.assertIsNone(train_queue.load_active())


class RunFailureTests(QueueStateMixin):
    def test_run_halts_on_failure_and_does_not_skip(self) -> None:
        doc = _fake_queue([("C0", "pending"), ("C1", "pending")], self.tmp)
        self._write_queue(doc)

        with mock.patch.object(train_queue, "_run_one_foreground", return_value=3) as runner:
            result = train_queue.run(source="cli")

        self.assertFalse(result["ok"])
        self.assertEqual(runner.call_count, 1)
        queue = self._load_queue()
        self.assertEqual(queue["queue"][0]["status"], "FAILED")
        # The second arm was never touched.
        self.assertEqual(queue["queue"][1]["status"], "pending")

    def test_gated_arm_is_never_auto_started(self) -> None:
        doc = _fake_queue([("S3", "gated")], self.tmp)
        self._write_queue(doc)
        with mock.patch.object(train_queue.subprocess, "run") as runner:
            result = train_queue.start(source="cli")
        self.assertFalse(result["ok"])
        runner.assert_not_called()


class SentinelBoundaryTests(QueueStateMixin):
    def test_helper_reflects_flag_presence(self) -> None:
        flag = self.tmp / "control" / "stop.flag"
        with mock.patch.object(training, "_STOP_AFTER_EPOCH_FLAG", flag):
            self.assertFalse(training._stop_after_epoch_requested())
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.write_text("{}", encoding="utf-8")
            self.assertTrue(training._stop_after_epoch_requested())

    def test_sentinel_check_is_after_epoch_checkpoint_save(self) -> None:
        source = (_CODE_DIR / "nwlm" / "training.py").read_text(encoding="utf-8")
        lines = source.splitlines()
        save_idx = next(
            i for i, line in enumerate(lines)
            if "_atomic_torch_save(epoch_payload, epoch_checkpoint)" in line
        )
        sentinel_idx = next(
            i for i, line in enumerate(lines)
            if "_stop_after_epoch_requested()" in line and "def " not in line
        )
        # Boundary-only: the check sits after the epoch checkpoint is persisted,
        # not inside the per-batch training loop.
        self.assertGreater(sentinel_idx, save_idx)
        epoch_loop_idx = next(i for i, line in enumerate(lines) if "for epoch in" in line)
        self.assertGreater(sentinel_idx, epoch_loop_idx)

    def test_no_sentinel_call_inside_batch_loop(self) -> None:
        source = (_CODE_DIR / "nwlm" / "training.py").read_text(encoding="utf-8")
        lines = source.splitlines()
        batch_loop = next(i for i, line in enumerate(lines) if "for batch" in line)
        epoch_loop = next(i for i, line in enumerate(lines) if "for epoch in" in line)
        sentinel_idx = next(
            i for i, line in enumerate(lines)
            if "_stop_after_epoch_requested()" in line and "def " not in line
        )
        # The sentinel call must be below the epoch loop start, outside the
        # batch loop body that precedes the epoch checkpoint save.
        self.assertGreater(sentinel_idx, batch_loop)
        self.assertGreater(sentinel_idx, epoch_loop)


def _fake_detached_launcher(cmd, **kwargs):
    if "--pidfile" in cmd:
        pid_idx = cmd.index("--pidfile") + 1
        Path(cmd[pid_idx]).write_text(
            json.dumps({"pid": 43210, "command": cmd}) + "\n", encoding="utf-8"
        )
    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


class ResumedArmSelectionTests(QueueStateMixin):
    def test_start_picks_aborted_arm_and_marks_resumed(self) -> None:
        doc = _fake_queue([("C0", "ABORTED"), ("C1", "pending")], self.tmp)
        self._write_queue(doc)
        self._drop_epoch("C0", 1)

        with mock.patch.object(
            train_queue.subprocess, "run", side_effect=_fake_detached_launcher
        ):
            result = train_queue.start(source="cli")

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["arm_id"], "C0")
        self.assertTrue(result["resumed"])
        self.assertIn("ABORTED", result["reason"])
        queue = self._load_queue()
        self.assertEqual(queue["queue"][0]["status"], "running")
        # The later pending arm was not touched.
        self.assertEqual(queue["queue"][1]["status"], "pending")

    def test_start_picks_paused_arm_and_marks_resumed(self) -> None:
        doc = _fake_queue([("C0", "PAUSED"), ("C1", "pending")], self.tmp)
        self._write_queue(doc)
        self._drop_epoch("C0", 1)

        with mock.patch.object(
            train_queue.subprocess, "run", side_effect=_fake_detached_launcher
        ):
            result = train_queue.start(source="cli")

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["arm_id"], "C0")
        self.assertTrue(result["resumed"])
        self.assertIn("PAUSED", result["reason"])
        queue = self._load_queue()
        self.assertEqual(queue["queue"][0]["status"], "running")
        self.assertEqual(queue["queue"][1]["status"], "pending")


    def test_resumed_start_writes_active_record_with_resumed_flag(self) -> None:
        doc = _fake_queue([("C0", "PAUSED")], self.tmp)
        self._write_queue(doc)
        self._drop_epoch("C0", 1)

        with mock.patch.object(
            train_queue.subprocess, "run", side_effect=_fake_detached_launcher
        ):
            result = train_queue.start(source="cli")

        self.assertTrue(result["ok"], result)
        active = json.loads(train_queue.ACTIVE_FILE.read_text(encoding="utf-8"))
        self.assertEqual(active["arm_id"], "C0")
        self.assertTrue(active["resumed"])
        self.assertIn("started_at", active)
        queue = self._load_queue()
        self.assertEqual(queue["queue"][0]["status"], "running")


class BusyStartReasonTests(QueueStateMixin):
    def test_refusal_reason_names_holder_arm_and_pid(self) -> None:
        doc = _fake_queue([("C0", "running")], self.tmp)
        self._write_queue(doc)
        train_queue.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
        train_queue.ACTIVE_FILE.write_text(
            json.dumps(
                {
                    "arm_id": "C0",
                    "supervisor_pid": 98765,
                    "run_dir": str(self.tmp / "run-C0"),
                    "started_at": "2026-12-02T00:00:00+08:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        with mock.patch.object(train_queue, "_alive", return_value=True):
            result = train_queue.start(source="cli")

        self.assertFalse(result["ok"])
        self.assertIn("C0", result["reason"])
        self.assertIn("98765", result["reason"])
        self.assertTrue(any("98765" in blocker for blocker in result["blockers"]))


class GatedSelectionTests(QueueStateMixin):
    def test_gated_arm_ahead_does_not_block_pending_arm(self) -> None:
        doc = _fake_queue([("S3", "gated"), ("C1", "pending")], self.tmp)
        self._write_queue(doc)

        with mock.patch.object(
            train_queue.subprocess, "run", side_effect=_fake_detached_launcher
        ) as runner:
            result = train_queue.start(source="cli")

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["arm_id"], "C1")
        queue = self._load_queue()
        self.assertEqual(queue["queue"][0]["status"], "gated")
        self.assertEqual(queue["queue"][1]["status"], "running")
        self.assertGreaterEqual(runner.call_count, 1)


class ResumeInPlaceTests(QueueStateMixin):
    def _seed_checkpoint(self, arm_id: str, epoch: int = 15) -> Path:
        ckpt_dir = self.tmp / f"run-{arm_id}" / "checkpoints"
        ckpt_dir.mkdir(parents=True)
        ckpt = ckpt_dir / f"epoch_{epoch:02d}.pt"
        ckpt.write_bytes(b"checkpoint-bytes")
        return ckpt

    def test_exit10_resumes_same_arm_from_latest_checkpoint(self) -> None:
        doc = _fake_queue([("C0", "pending"), ("C1", "pending")], self.tmp)
        doc["queue"][0]["args"].extend(["--resume", str(self.tmp / "old" / "epoch_01.pt")])
        self._write_queue(doc)
        self._seed_checkpoint("C0")

        with (
            mock.patch.object(
                train_queue, "_run_one_foreground", side_effect=[10, 0, 0]
            ) as runner,
            mock.patch.object(train_queue.time, "sleep"),
        ):
            result = train_queue.run(source="cli")

        self.assertTrue(result["ok"], result)
        queue = self._load_queue()
        c0, c1 = queue["queue"][0], queue["queue"][1]
        self.assertEqual(c0["status"], "done")
        self.assertEqual(c0["pause_count"], 1)
        self.assertEqual(runner.call_count, 3)
        resume_idx = c0["args"].index("--resume")
        self.assertTrue(c0["args"][resume_idx + 1].endswith("epoch_15.pt"))
        self.assertEqual(c1["status"], "done")

    def test_fourth_pause_marks_paused_final_and_advances(self) -> None:
        doc = _fake_queue([("C0", "pending"), ("C1", "pending")], self.tmp)
        self._write_queue(doc)
        self._seed_checkpoint("C0")

        with (
            mock.patch.object(
                train_queue, "_run_one_foreground", side_effect=[10, 10, 10, 10, 0]
            ) as runner,
            mock.patch.object(train_queue.time, "sleep"),
        ):
            result = train_queue.run(source="cli")

        self.assertTrue(result["ok"], result)
        queue = self._load_queue()
        c0, c1 = queue["queue"][0], queue["queue"][1]
        self.assertEqual(c0["status"], "PAUSED_FINAL")
        self.assertEqual(c0["pause_count"], 4)
        self.assertEqual(runner.call_count, 5)
        # The runner did not exit on the exhausted arm; the next arm ran.
        self.assertEqual(c1["status"], "done")


class RunDirClaimGuardTests(QueueStateMixin):
    def _run_dir(self, arm_id: str = "C0") -> Path:
        return self.tmp / f"run-{arm_id}"

    def test_second_concurrent_start_same_run_dir_refused(self) -> None:
        doc = _fake_queue([("C0", "pending")], self.tmp)
        self._write_queue(doc)

        # The first launch already holds the claim; it stays held through the
        # wrapper's pre-launch cooldown window.
        claim1 = train_queue._claim_run_dir(self._run_dir(), "C0", "test")
        self.assertTrue(claim1["ok"], claim1)

        # A second concurrent runner reaching the guarded launch must be refused
        # and must not spawn a child process.
        with (
            mock.patch.object(train_queue.subprocess, "run") as spawn,
            mock.patch.object(train_queue, "_alive", return_value=True),
        ):
            result = train_queue._run_one_foreground(doc["queue"][0])

        self.assertEqual(result, train_queue.CLAIM_REFUSED)
        spawn.assert_not_called()
        status = train_queue.status_payload()
        self.assertIsNotNone(status["last_refusal"])
        self.assertIn("already claimed", status["last_refusal"]["reason"])

    def test_run_loop_refuses_when_run_dir_already_claimed(self) -> None:
        doc = _fake_queue([("C0", "pending")], self.tmp)
        self._write_queue(doc)
        train_queue._claim_run_dir(self._run_dir(), "C0", "other")

        with (
            mock.patch.object(train_queue.subprocess, "run") as spawn,
            mock.patch.object(train_queue, "_alive", return_value=True),
        ):
            result = train_queue.run(source="cli")

        self.assertFalse(result["ok"])
        self.assertEqual(result["arms"][0]["result"], "refused")
        spawn.assert_not_called()
        self.assertIn(
            "already claimed",
            train_queue.status_payload()["last_refusal"]["reason"],
        )

    def test_stale_claim_dead_pid_and_old_log_can_be_taken_over(self) -> None:
        doc = _fake_queue([("C0", "pending")], self.tmp)
        self._write_queue(doc)
        run_dir = self._run_dir()
        run_dir.mkdir(parents=True)
        log = run_dir / "training.log"
        log.write_text("old log\n", encoding="utf-8")
        # Age the evidence beyond the 120 s freshness window.
        old = time.time() - 300.0
        os.utime(log, (old, old))

        # Seed a claim held by a holder pid that does not answer.
        seed = train_queue._claim_path(run_dir)
        seed.parent.mkdir(parents=True, exist_ok=True)
        seed.write_text(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "arm_id": "C0",
                    "holder_pid": 999999,
                    "claimed_at": "2026-12-02T00:00:00+08:00",
                    "source": "stale",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        with mock.patch.object(train_queue, "_alive", return_value=False):
            takeover = train_queue._claim_run_dir(run_dir, "C0", "test")

        self.assertTrue(takeover["ok"], takeover)
        audit_files = list((self.tmp / "logs").glob("*"))
        audit_lines = "\n".join(
            path.read_text(encoding="utf-8") for path in audit_files
        )
        self.assertIn("claim-takeover", audit_lines)


class ForegroundStatusPublishTests(QueueStateMixin):
    """The foreground launcher must publish running state before it waits."""

    class _FakeProc:
        def __init__(self, pid: int, returncode: int) -> None:
            self.pid = pid
            self._returncode = returncode

        def wait(self) -> int:
            return self._returncode

    def test_foreground_launch_publishes_running_and_active_record(self) -> None:
        doc = _fake_queue([("C0", "pending")], self.tmp)
        self._write_queue(doc)

        with (
            mock.patch.object(train_queue, "_write_launch_contract"),
            mock.patch.object(
                train_queue.subprocess,
                "Popen",
                return_value=self._FakeProc(pid=4242, returncode=0),
            ),
        ):
            exit_code = train_queue._run_one_foreground(doc["queue"][0])

        self.assertEqual(exit_code, 0)
        arm = self._load_queue()["queue"][0]
        self.assertEqual(arm["status"], "running")
        active = train_queue.load_active()
        self.assertIsNotNone(active)
        self.assertEqual(active["arm_id"], "C0")
        self.assertEqual(active["supervisor_pid"], 4242)


class BlockedArmTests(QueueStateMixin):
    """Arms whose mechanism is not implemented must never be launched."""

    def test_blocked_arm_is_refused_before_spawn(self) -> None:
        doc = _fake_queue([("S1a", "blocked")], self.tmp)
        doc["queue"][0]["blocked_reason"] = "mechanism not implemented; no distinguishing flags"
        self._write_queue(doc)

        with mock.patch.object(train_queue.subprocess, "Popen") as spawn:
            code = train_queue._run_one_foreground(doc["queue"][0])

        self.assertEqual(code, train_queue.CLAIM_REFUSED)
        spawn.assert_not_called()
        refusal = train_queue.status_payload()["last_refusal"]
        self.assertIn("mechanism not implemented", refusal["reason"])

    def test_run_loop_skips_blocked_arms(self) -> None:
        doc = _fake_queue([("S1a", "blocked"), ("T128", "pending")], self.tmp)
        self._write_queue(doc)

        with (
            mock.patch.object(train_queue, "_run_one_foreground", return_value=0) as runner,
            mock.patch.object(train_queue.time, "sleep"),
        ):
            result = train_queue.run(source="cli")

        self.assertTrue(result["ok"], result)
        self.assertEqual(runner.call_count, 1)
        queue = self._load_queue()
        self.assertEqual(queue["queue"][0]["status"], "blocked")
        self.assertEqual(queue["queue"][1]["status"], "done")


class ResumeLockPassthroughTests(QueueStateMixin):
    """The launch contract must record the same clock the wrapper applies.

    Regression: the runner relaunched T128 from ``epoch_12.pt``, the wrapper
    locked the device to 1900 MHz, but ``launch_contract.json`` recorded
    ``COMP3057_LOCK_MHZ=0`` because the arm-level lock was never forwarded.
    """

    def _arm(self, lock_mhz: int | None) -> dict:
        arm = _fake_queue([("T128", "PAUSED")], self.tmp)["queue"][0]
        arm["args"].extend(["--resume", str(self.tmp / "run-T128" / "checkpoints" / "epoch_12.pt")])
        arm["pause_count"] = 1
        if lock_mhz is not None:
            arm["lock_mhz"] = lock_mhz
        return arm

    def test_resume_env_carries_arm_lock(self) -> None:
        env = train_queue._wrapper_env(self._arm(1900), resumed=True)

        self.assertEqual(env["COMP3057_LOCK_MHZ"], "1900")
        self.assertEqual(env["COMP3057_ARCHIVE_ATTEMPT01"], "1")

    def test_resume_contract_records_arm_lock(self) -> None:
        arm = self._arm(1900)
        env = train_queue._wrapper_env(arm, resumed=True)

        with mock.patch.object(train_queue, "ROOT", self.tmp):
            path = train_queue._write_launch_contract(arm, env, ["python", "code/train.py"])

        contract = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(contract["env"]["COMP3057_LOCK_MHZ"], "1900")
        self.assertEqual(contract["arm_id"], "T128")
        self.assertIn("--resume", contract["train_args"])

    def test_explicit_zero_lock_is_honoured(self) -> None:
        env = train_queue._wrapper_env(self._arm(0), resumed=True)

        self.assertEqual(env["COMP3057_LOCK_MHZ"], "0")

    def test_undeclared_lock_falls_back_to_retired_resolver(self) -> None:
        arm = self._arm(None)
        ladder = {"retired": True, "fixed_mhz": None, "current_mhz": None}
        incidents = {"escalation": {"halted": False}}

        with mock.patch.object(train_queue.thermal_state, "load_ladder", return_value=ladder), \
             mock.patch.object(train_queue.thermal_state, "load_incidents", return_value=incidents):
            env = train_queue._wrapper_env(arm, resumed=True)

        self.assertEqual(env["COMP3057_LOCK_MHZ"], str(train_queue.thermal_state.UNLOCKED_MHZ))


class QueueProgressTests(QueueStateMixin):
    """A finished arm must hand over to the next pending arm in the same loop."""

    def test_clean_exit_launches_next_pending_arm(self) -> None:
        doc = _fake_queue([("T128", "done"), ("seed43", "pending")], self.tmp)
        self._write_queue(doc)
        seen: list[str] = []

        def fake_foreground(arm: dict) -> int:
            seen.append(arm["id"])
            return 0

        with (
            mock.patch.object(
                train_queue, "_run_one_foreground", side_effect=fake_foreground
            ),
            mock.patch.object(train_queue.time, "sleep"),
        ):
            result = train_queue.run(source="cli")

        self.assertTrue(result["ok"], result)
        self.assertEqual(seen, ["seed43"])
        queue = self._load_queue()
        self.assertEqual(queue["queue"][1]["status"], "done")
        self.assertIsNone(train_queue._read_queue_exit())

    def test_inter_arm_cooldown_is_visible_to_status(self) -> None:
        doc = _fake_queue([("T128", "pending"), ("seed43", "pending")], self.tmp)
        self._write_queue(doc)
        observed: list[dict] = []

        def fake_sleep(seconds: float) -> None:
            observed.append(train_queue._read_cooldown() or {})
            self.assertEqual(train_queue.status_payload()["state"], "cooldown")

        with (
            mock.patch.object(train_queue, "_run_one_foreground", return_value=0),
            mock.patch.object(train_queue.time, "sleep", side_effect=fake_sleep),
        ):
            result = train_queue.run(source="cli")

        self.assertTrue(result["ok"], result)
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0]["next_arm"], "seed43")
        self.assertIsNone(train_queue._read_cooldown())

    def test_pending_arm_under_halted_ledger_exits_loudly(self) -> None:
        doc = _fake_queue([("T128", "done"), ("seed43", "pending")], self.tmp)
        self._write_queue(doc)
        halted = {"escalation": {"halted": True, "halt_reason": "operator hold"}}

        with (
            mock.patch.object(
                train_queue.thermal_state, "load_incidents", return_value=halted
            ),
            mock.patch.object(train_queue, "_run_one_foreground") as runner,
        ):
            result = train_queue.run(source="cli")

        self.assertFalse(result["ok"], result)
        self.assertIn("thermal ledger halted", result["reason"])
        self.assertEqual(result["pending"], ["seed43"])
        self.assertEqual(runner.call_count, 0)
        recorded = train_queue._read_queue_exit()
        self.assertIsNotNone(recorded)
        self.assertEqual(recorded["pending"], ["seed43"])


class StaleHolderReconcileTests(QueueStateMixin):
    """A dead attempt must never hold the queue on log freshness alone.

    Regression for the 2026-12-04 stall: C1_copy_embed had exited, the next arm
    was refused by the supervisor's own preflight replay, and the dead attempt's
    training.log (still inside the freshness window) kept ``active_run`` alive
    for 35 minutes.
    """

    def _seed(self, arm_id: str = "C1_inter") -> Path:
        doc = _fake_queue([("C1_prev", "done"), (arm_id, "running")], self.tmp)
        self._write_queue(doc)
        run_dir = self.tmp / f"run-{arm_id}"
        (run_dir / "thermal").mkdir(parents=True)
        log = run_dir / "training.log"
        log.write_text("[Thermal] child exit 2\n", encoding="utf-8")
        train_queue.save_active(
            {
                "arm_id": arm_id,
                "supervisor_pid": 999_999,
                "run_dir": str(run_dir),
                "started_at": "2026-12-04T19:33:11+08:00",
            }
        )
        return run_dir

    def test_exit_marker_beats_fresh_log(self) -> None:
        run_dir = self._seed()
        (run_dir / "supervisor.exit.txt").write_text(
            "wrapper exit 2 (source: child)\n", encoding="utf-8"
        )

        with mock.patch.object(train_queue, "_alive", return_value=False):
            active = train_queue._refresh_active()

        self.assertIsNone(active)
        self.assertIsNone(train_queue.load_active())
        arm = next(a for a in self._load_queue()["queue"] if a["id"] == "C1_inter")
        self.assertEqual(arm["status"], "FAILED")

    def test_fresh_log_without_terminal_record_still_holds(self) -> None:
        self._seed()

        with mock.patch.object(train_queue, "_alive", return_value=False):
            active = train_queue._refresh_active()

        self.assertIsNotNone(active)
        self.assertEqual(active["arm_id"], "C1_inter")

    def test_dry_run_preflight_is_not_a_run_holder(self) -> None:
        from nwlm import runtime_lock

        replay = (
            "D:\\Anything\\python\\python.exe D:\\repo\\code\\train.py --variant both "
            "--output-dir D:\\repo\\runs\\arm\\checkpoints --interlayer-attn --dry-run"
        )
        real = replay.replace(" --dry-run", "")
        self.assertFalse(runtime_lock._is_train_holder(replay))
        self.assertTrue(runtime_lock._is_train_holder(real))


class DryRunHolderSelfHealTests(QueueStateMixin):
    """A leaked preflight replay blocks startup once, then is healed and retried."""

    _DRY_RUN_STDERR = (
        "[Error] refusing to start: an existing run holder was detected:\n"
        "  - live training process pid=18852 command=D:\\repo\\code\\train.py "
        "--variant both --output-dir runs\\x\\checkpoints --dry-run"
    )
    _REAL_STDERR = (
        "[Error] refusing to start: an existing run holder was detected:\n"
        "  - live training process pid=18852 command=D:\\repo\\code\\train.py "
        "--variant both --output-dir runs\\x\\checkpoints"
    )

    def _audit_lines(self) -> str:
        return "\n".join(
            path.read_text(encoding="utf-8")
            for path in (self.tmp / "logs").glob("*")
        )

    def test_stale_dry_run_holder_is_cleaned_and_retried_once(self) -> None:
        doc = _fake_queue([("C0", "pending")], self.tmp)
        self._write_queue(doc)
        cleanup_calls: list[object] = []
        launcher_calls = {"n": 0}

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            if "b3_launch_detached.py" not in cmd[1]:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            launcher_calls["n"] += 1
            if launcher_calls["n"] == 1:
                return subprocess.CompletedProcess(
                    cmd, 2, stdout="", stderr=self._DRY_RUN_STDERR
                )
            pid_idx = cmd.index("--pidfile") + 1
            Path(cmd[pid_idx]).write_text(
                json.dumps({"pid": 43210, "command": cmd}) + "\n", encoding="utf-8"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with (
            mock.patch.object(
                train_queue,
                "cleanup_dry_run_processes",
                side_effect=lambda target=None: cleanup_calls.append(target)
                or {"killed": [], "remaining": [], "clean": True},
            ),
            mock.patch.object(train_queue.subprocess, "run", side_effect=fake_run) as runner,
        ):
            result = train_queue.start(source="cli")

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["arm_id"], "C0")
        detached = [
            call
            for call in runner.call_args_list
            if "b3_launch_detached.py" in call.args[0][1]
        ]
        self.assertEqual(len(detached), 2)
        self.assertEqual(len(cleanup_calls), 1)
        self.assertIn("start-retry-after-dry-run", self._audit_lines())

    def test_real_holder_gate_refusal_is_not_retried(self) -> None:
        doc = _fake_queue([("C0", "pending")], self.tmp)
        self._write_queue(doc)
        with (
            mock.patch.object(
                train_queue,
                "check_startup_blockers",
                return_value=[
                    "live training process pid=18852 command=D:\\repo\\code\\train.py "
                    "--variant both --output-dir runs\\x\\checkpoints"
                ],
            ),
            mock.patch.object(train_queue.subprocess, "run") as runner,
            mock.patch.object(train_queue, "cleanup_dry_run_processes") as cleanup,
        ):
            result = train_queue.start(source="cli")

        self.assertFalse(result["ok"])
        runner.assert_not_called()
        cleanup.assert_not_called()
        self.assertNotIn("start-retry-after-dry-run", self._audit_lines())

    def test_real_holder_launcher_refusal_is_not_retried(self) -> None:
        doc = _fake_queue([("C0", "pending")], self.tmp)
        self._write_queue(doc)

        def fail(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            return subprocess.CompletedProcess(cmd, 2, stdout="", stderr=self._REAL_STDERR)

        with (
            mock.patch.object(train_queue, "cleanup_dry_run_processes") as cleanup,
            mock.patch.object(train_queue.subprocess, "run", side_effect=fail) as runner,
        ):
            result = train_queue.start(source="cli")

        self.assertFalse(result["ok"])
        self.assertEqual(runner.call_count, 1)
        cleanup.assert_not_called()
        self.assertNotIn("start-retry-after-dry-run", self._audit_lines())


class ResumeInjectionTests(QueueStateMixin):
    """``start`` attaches ``--resume`` to the in-memory args of resumed arms."""

    def setUp(self) -> None:
        super().setUp()
        self._state_patch = mock.patch.object(
            train_queue, "STATE_DIR", self.tmp / "state"
        )
        self._state_patch.start()

    def tearDown(self) -> None:
        self._state_patch.stop()
        super().tearDown()

    def _start_captured(self, doc: dict) -> tuple[dict, dict, mock.MagicMock]:
        self._write_queue(doc)
        captured: dict[str, object] = {}

        def fake_launch(
            source: str,
            queue_doc: dict,
            arm: dict,
            resumed: bool,
            reason: str,
        ) -> dict[str, object]:
            captured["args"] = list(arm["args"])
            captured["arm_id"] = arm["id"]
            captured["resumed"] = resumed
            return {
                "ok": True,
                "arm_id": arm["id"],
                "resumed": resumed,
                "pid": 777,
                "run_dir": arm["run_dir"],
            }

        with (
            mock.patch.object(train_queue, "_refresh_active", return_value=None),
            mock.patch.object(
                train_queue, "_launch_arm", side_effect=fake_launch
            ) as launcher,
        ):
            result = train_queue.start(source="cli")
        return result, captured, launcher

    def test_paused_arm_injects_resume_from_latest_epoch(self) -> None:
        doc = _fake_queue([("A17", "PAUSED")], self.tmp)
        self._drop_epoch("A17", 1)
        self._drop_epoch("A17", 4)

        result, captured, launcher = self._start_captured(doc)

        self.assertTrue(result["ok"], result)
        launcher.assert_called_once()
        args = captured["args"]
        self.assertIn("--resume", args)
        resume_idx = args.index("--resume")
        self.assertTrue(args[resume_idx + 1].endswith("epoch_04.pt"))

    def test_resume_not_injected_for_pending_arm(self) -> None:
        doc = _fake_queue([("A15", "pending")], self.tmp)

        result, captured, launcher = self._start_captured(doc)

        self.assertTrue(result["ok"], result)
        launcher.assert_called_once()
        self.assertNotIn("--resume", captured["args"])

    def test_resume_injection_does_not_mutate_queue_json(self) -> None:
        doc = _fake_queue([("A17", "PAUSED")], self.tmp)
        self._write_queue(doc)
        self._drop_epoch("A17", 1)
        before = train_queue.QUEUE_FILE.read_bytes()

        with (
            mock.patch.object(train_queue, "_refresh_active", return_value=None),
            mock.patch.object(train_queue, "_launch_arm", side_effect=lambda *a, **k: {
                "ok": True,
                "arm_id": a[2]["id"],
                "resumed": True,
                "pid": 777,
                "run_dir": a[2]["run_dir"],
            }),
        ):
            result = train_queue.start(source="cli")

        self.assertTrue(result["ok"], result)
        after = train_queue.QUEUE_FILE.read_bytes()
        self.assertEqual(before, after)

    def test_paused_arm_without_checkpoint_refuses_start(self) -> None:
        doc = _fake_queue([("A17", "PAUSED")], self.tmp)

        result, captured, launcher = self._start_captured(doc)

        self.assertFalse(result["ok"], result)
        self.assertIn("no epoch checkpoint", result["reason"])
        launcher.assert_not_called()


class ComputeAppsFilterTests(unittest.TestCase):
    def test_only_python_entries_are_kept(self) -> None:
        # On a WDDM host compute-apps counts graphical processes as compute;
        # only python.exe/pythonw.exe rows may count toward the holder signal.
        csv = (
            "1001, python.exe\n"
            "1002, chrome.exe\n"
            "1003, pythonw.exe\n"
            "1004, dwm.exe\n"
        )
        completed = subprocess.CompletedProcess([], 0, stdout=csv, stderr="")
        with (
            mock.patch.object(train_queue, "_nvidia_smi", return_value="smi.exe"),
            mock.patch.object(train_queue.subprocess, "run", return_value=completed),
        ):
            apps = train_queue._gpu_compute_apps()
        self.assertEqual(apps, ["1001, python.exe", "1003, pythonw.exe"])


if __name__ == "__main__":
    unittest.main()
