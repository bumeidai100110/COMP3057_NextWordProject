"""Tests for the validated atomic ``enqueue`` queue subcommand.

All state is redirected into a temporary directory; no GPU, corpus, process or
real ledger is touched.
"""

from __future__ import annotations

import json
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


def _arm(arm_id: str, run_dir: str) -> dict:
    return {
        "id": arm_id,
        "script": "code/train.py",
        "run_dir": run_dir,
        "args": ["--variant", "both"],
        "status": "pending",
        "lock_mhz": 1900,
        "attempt": 0,
        "history": [],
    }


class EnqueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.queue_file = tmp / "queue.json"
        self.active_file = tmp / "control" / "active.json"
        self._patches = [
            mock.patch.object(train_queue, "QUEUE_FILE", self.queue_file),
            mock.patch.object(train_queue, "ACTIVE_FILE", self.active_file),
        ]
        for patch in self._patches:
            patch.start()
        self.queue_file.write_text(json.dumps({"queue": []}), encoding="utf-8")

    def tearDown(self) -> None:
        for patch in self._patches:
            patch.stop()
        self._tmp.cleanup()

    def _read_queue(self) -> dict:
        return json.loads(self.queue_file.read_text(encoding="utf-8"))

    def test_new_arm_enqueued_as_pending(self) -> None:
        result = train_queue.enqueue(
            arm_id="A15_tied256_basic_s42",
            script="code/train.py",
            run_dir="runs/2026-12-03-corpus-v2/a15-tied256-basic-s42",
            args=["--variant", "basic", "--seed", "42"],
            lock_mhz=1900,
            expected_params=9_479_190,
        )
        self.assertTrue(result["ok"], result)

        doc = self._read_queue()
        self.assertEqual(len(doc["queue"]), 1)
        arm = doc["queue"][0]
        self.assertEqual(arm["id"], "A15_tied256_basic_s42")
        self.assertEqual(arm["status"], "pending")
        self.assertEqual(arm["args"], ["--variant", "basic", "--seed", "42"])
        self.assertEqual(arm["lock_mhz"], 1900)
        self.assertEqual(arm["attempt"], 0)
        self.assertEqual(arm["history"], [])

    def test_duplicate_arm_id_rejected_without_overwrite(self) -> None:
        first = train_queue.enqueue(
            arm_id="A15_tied256_basic_s42",
            script="code/train.py",
            run_dir="runs/run-a15",
            args=["--variant", "basic"],
        )
        self.assertTrue(first["ok"])

        second = train_queue.enqueue(
            arm_id="A15_tied256_basic_s42",
            script="code/train.py",
            run_dir="runs/run-other",
            args=["--variant", "attn"],
        )
        self.assertFalse(second["ok"])
        self.assertIn("already queued", second["reason"])

        doc = self._read_queue()
        self.assertEqual(len(doc["queue"]), 1)
        self.assertEqual(doc["queue"][0]["run_dir"], "runs/run-a15")

    def test_atomic_write_failure_leaves_backup_and_no_half_file(self) -> None:
        existing = {
            "id": "A12_tied256_copyaux_s42",
            "script": "code/train.py",
            "run_dir": "runs/run-a12",
            "args": ["--variant", "both"],
            "status": "pending",
            "lock_mhz": 1900,
            "attempt": 3,
            "history": [],
        }
        self.queue_file.write_text(
            json.dumps({"queue": [existing]}), encoding="utf-8"
        )

        def fail_replace(_src: Path, _dst: Path) -> None:
            raise OSError("simulated atomic replace failure")

        with mock.patch.object(train_queue.os, "replace", fail_replace):
            with self.assertRaises(OSError):
                train_queue.enqueue(
                    arm_id="A16_tied256_attn_s42",
                    script="code/train.py",
                    run_dir="runs/run-a16",
                    args=["--variant", "attn"],
                )

        # The original ledger is untouched and no half-written tmp remains.
        doc = self._read_queue()
        self.assertEqual(len(doc["queue"]), 1)
        self.assertEqual(doc["queue"][0]["id"], "A12_tied256_copyaux_s42")
        self.assertFalse(list(self.queue_file.parent.glob("*.tmp")))

        # The pre-write backup was still taken.
        backup = self.queue_file.with_name(self.queue_file.name + ".enqueue-bak.json")
        self.assertTrue(backup.exists())
        backed_up = json.loads(backup.read_text(encoding="utf-8"))
        self.assertEqual(backed_up["queue"][0]["id"], "A12_tied256_copyaux_s42")

    def _seed_a12(self) -> None:
        self.queue_file.write_text(
            json.dumps({"queue": [_arm("A12_tied256_copyaux_s42", "runs/run-a12")]}),
            encoding="utf-8",
        )

    def _ids(self) -> list[str]:
        return [arm["id"] for arm in self._read_queue()["queue"]]

    def test_before_inserts_directly_ahead(self) -> None:
        self._seed_a12()
        result = train_queue.enqueue(
            arm_id="A15_tied256_basic_s42",
            script="code/train.py",
            run_dir="runs/run-a15",
            args=["--variant", "basic"],
            before="A12_tied256_copyaux_s42",
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(
            self._ids(),
            ["A15_tied256_basic_s42", "A12_tied256_copyaux_s42"],
        )

    def test_after_inserts_directly_behind(self) -> None:
        self._seed_a12()
        result = train_queue.enqueue(
            arm_id="A17_tied256_copy_s42",
            script="code/train.py",
            run_dir="runs/run-a17",
            args=["--variant", "copy"],
            after="A12_tied256_copyaux_s42",
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(
            self._ids(),
            ["A12_tied256_copyaux_s42", "A17_tied256_copy_s42"],
        )

    def test_missing_anchor_rejected_without_write(self) -> None:
        self._seed_a12()
        result = train_queue.enqueue(
            arm_id="A16_tied256_attn_s42",
            script="code/train.py",
            run_dir="runs/run-a16",
            args=["--variant", "attn"],
            before="NO_SUCH_ARM",
        )
        self.assertFalse(result["ok"])
        self.assertIn("not queued", result["reason"])
        self.assertEqual(self._ids(), ["A12_tied256_copyaux_s42"])

    def test_repeated_before_keeps_enqueue_order(self) -> None:
        self._seed_a12()
        for arm_id, run_dir in [
            ("A15_tied256_basic_s42", "runs/run-a15"),
            ("A16_tied256_attn_s42", "runs/run-a16"),
            ("A17_tied256_copy_s42", "runs/run-a17"),
        ]:
            result = train_queue.enqueue(
                arm_id=arm_id,
                script="code/train.py",
                run_dir=run_dir,
                args=["--variant", "basic"],
                before="A12_tied256_copyaux_s42",
            )
            self.assertTrue(result["ok"], result)
        self.assertEqual(
            self._ids(),
            [
                "A15_tied256_basic_s42",
                "A16_tied256_attn_s42",
                "A17_tied256_copy_s42",
                "A12_tied256_copyaux_s42",
            ],
        )


if __name__ == "__main__":
    unittest.main()
