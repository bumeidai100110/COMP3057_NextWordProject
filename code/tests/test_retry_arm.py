"""``retry`` reset path: FAILED -> pending after an infra misjudgment.

Only a FAILED arm with no on-disk metrics or checkpoint may be reset; other
statuses and already-run arms are refused. The write is backed up and atomic.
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
for _path in (str(_CODE_DIR), str(_TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import train_queue  # noqa: E402

ARM_ID = "A16_tied256_attn_s42"
RUN_DIR = "runs/arm"


class RetryArmTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.run_dir = self.tmp / RUN_DIR

        self.patches = [
            mock.patch.object(train_queue, "ROOT", self.tmp),
            mock.patch.object(train_queue, "QUEUE_FILE", self.tmp / "queue.json"),
            mock.patch.object(train_queue, "ACTIVE_FILE", self.tmp / "control" / "active.json"),
            mock.patch.object(train_queue, "CONTROL_DIR", self.tmp / "control"),
            mock.patch.object(
                train_queue.thermal_state, "STATE_DIR", self.tmp / "thermal"
            ),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in self.patches:
            patch.stop()
        self._tmp.cleanup()

    def _seed(self, status: str, attempt: int = 0) -> None:
        entry = {
            "id": ARM_ID,
            "status": status,
            "run_dir": RUN_DIR,
            "args": ["--variant", "attn", "--seed", "42"],
            "attempt": attempt,
            "exit_code": 2,
            "exit_source": "supervisor.exit.txt",
            "checkpoint": "runs/arm/checkpoints/epoch_17.pt",
            "history": [],
        }
        train_queue.QUEUE_FILE.write_text(
            json.dumps({"version": 1, "queue": [entry]}, indent=2) + "\n",
            encoding="utf-8",
        )

    def _read_arm(self) -> dict:
        return json.loads(train_queue.QUEUE_FILE.read_text(encoding="utf-8"))["queue"][0]

    def _write_metrics(self) -> None:
        results = self.run_dir / "results"
        results.mkdir(parents=True, exist_ok=True)
        (results / "basic_metrics.json").write_text("{}", encoding="utf-8")

    def _write_checkpoint(self) -> None:
        ckpt = self.run_dir / "checkpoints"
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / "epoch_17.pt").write_bytes(b"x")

    def test_failed_arm_without_artifacts_resets_to_pending(self) -> None:
        self._seed("FAILED", attempt=0)

        result = train_queue.retry_arm(ARM_ID)

        self.assertTrue(result["ok"], result)
        arm = self._read_arm()
        self.assertEqual(arm["status"], "pending")
        self.assertEqual(arm["attempt"], 1)
        self.assertIsNone(arm.get("exit_code"))
        self.assertIsNone(arm.get("checkpoint"))
        self.assertIsNone(arm.get("early_stop_epoch"))
        self.assertIsNotNone(result["backup"])
        row = arm["history"][-1]
        self.assertEqual(row["status"], "pending")
        self.assertIn("infra misjudgment", row["note"])

    def test_non_failed_arm_is_rejected(self) -> None:
        self._seed("pending", attempt=0)

        result = train_queue.retry_arm(ARM_ID)

        self.assertFalse(result["ok"])
        self.assertEqual(self._read_arm()["status"], "pending")

    def test_failed_arm_with_metrics_is_rejected(self) -> None:
        self._seed("FAILED")
        self._write_metrics()

        result = train_queue.retry_arm(ARM_ID)

        self.assertFalse(result["ok"])
        self.assertIn("metrics", result["reason"])
        self.assertEqual(self._read_arm()["status"], "FAILED")

    def test_failed_arm_with_checkpoint_is_rejected(self) -> None:
        self._seed("FAILED")
        self._write_checkpoint()

        result = train_queue.retry_arm(ARM_ID)

        self.assertFalse(result["ok"])
        self.assertIn("checkpoint", result["reason"])
        self.assertEqual(self._read_arm()["status"], "FAILED")

    def test_unknown_arm_is_rejected(self) -> None:
        self._seed("FAILED")

        result = train_queue.retry_arm("NO_SUCH_ARM")

        self.assertFalse(result["ok"])


if __name__ == "__main__":
    unittest.main()
