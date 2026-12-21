"""Variant-aware metrics/history resolution for the gate and write-back.

Isolated arms write ``<variant>_metrics.json`` / ``<variant>_history.json``
instead of the legacy ``both_`` names. These tests cover:

1. the hard gate reads the variant metrics file and clears instead of holding;
2. the exit-time write-back derives best epoch, early-stop epoch and checkpoint
   from the variant history, pointing the checkpoint at the best epoch;
3. a legacy ``both`` arm keeps the old behavior (regression);
4. when the best epoch checkpoint is missing, the write-back falls back to the
   latest checkpoint and records the reason instead of inventing a name.

Everything lives under a temporary directory; no training, GPU or real state
file is touched.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
for _path in (str(_CODE_DIR), str(_TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import post_arm_gate as gate  # noqa: E402
import train_queue  # noqa: E402

PREV = "A15_tied256_basic_s42"
NEXT = "A16_tied256_attn_s42"
PARAMS = 9479190


def _proc(ok: bool, code: int = 0) -> dict:
    return {
        "ok": ok,
        "exit_code": code,
        "command": None,
        "stdout_tail": [],
        "stderr_tail": [],
        "duration_s": 0.0,
    }


class VariantGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "repo"
        (self.root / "state" / "gates").mkdir(parents=True)
        self.queue_file = self.tmp / "queue.json"

        self._spec_patch = mock.patch.object(
            gate, "_parse_arm_spec",
            return_value=(mock.Mock(expected_params=PARAMS), None),
        )
        self._spec_patch.start()
        self._start_patch = mock.patch.object(train_queue, "start")
        self.start_mock = self._start_patch.start()
        self._sub_patch = mock.patch.object(gate, "_run_subprocess", return_value=_proc(True))
        self.sub_mock = self._sub_patch.start()

    def tearDown(self) -> None:
        self._sub_patch.stop()
        self._start_patch.stop()
        self._spec_patch.stop()
        self._tmp.cleanup()

    def _write_queue(self, prev_args: list[str]) -> None:
        doc = {
            "version": 1,
            "queue": [
                {"id": PREV, "run_dir": "runs/prev", "args": prev_args, "status": "done"},
                {"id": NEXT, "run_dir": "runs/next", "args": ["--variant", "attn"], "status": "pending"},
            ],
        }
        self.queue_file.write_text(json.dumps(doc), encoding="utf-8")

    def _write_basic_metrics(self) -> None:
        run_path = self.root / "runs" / "prev"
        (run_path / "results").mkdir(parents=True, exist_ok=True)
        metrics = {
            "parameters": PARAMS,
            "best_val_loss": 4.2602,
            "variant": "basic",
            "test_id": {"subsets": {"word_target": {"perplexity": 89.7}}},
            "test_ood": {"subsets": {"word_target": {"perplexity": 98.6}}},
        }
        (run_path / "results" / "basic_metrics.json").write_text(
            json.dumps(metrics), encoding="utf-8"
        )

    def test_gate_reads_variant_metrics_and_clears(self) -> None:
        self._write_queue(["--variant", "basic", "--seed", "42"])
        self._write_basic_metrics()

        result = gate.run_gate(PREV, NEXT, queue_file=str(self.queue_file), root=self.root)

        self.assertNotEqual(result["verdict"], gate.VERDICT_HOLD)
        self.assertTrue(result["hard_gate"]["ok"], result["hard_gate"]["problems"])
        self.assertTrue(
            result["hard_gate"]["metrics_path"].endswith("basic_metrics.json"),
            result["hard_gate"]["metrics_path"],
        )


class WriteBackFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.tmp = tmp
        self.run_dir = tmp / "runs" / "arm"
        (self.run_dir / "results").mkdir(parents=True)
        (self.run_dir / "checkpoints").mkdir(parents=True)
        (self.run_dir / "thermal").mkdir(parents=True)
        self.queue_file = tmp / "queue.json"
        self.active_file = tmp / "control" / "active.json"
        self.control_dir = tmp / "control"

        self.patches = [
            mock.patch.object(train_queue, "QUEUE_FILE", self.queue_file),
            mock.patch.object(train_queue, "ACTIVE_FILE", self.active_file),
            mock.patch.object(train_queue, "CONTROL_DIR", self.control_dir),
            mock.patch.object(
                train_queue.thermal_state, "STATE_DIR", tmp / "thermal"
            ),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in self.patches:
            patch.stop()
        self._tmp.cleanup()

    def _seed(self, arm_id: str, args: list[str], history: list[dict],
              history_name: str, metrics_name: str, checkpoints: list[str],
              metrics_variant: str | None) -> None:
        metrics: dict = {
            "parameters": PARAMS,
            "best_val_loss": 4.3363,
            "test_id": {"subsets": {"word_target": {"perplexity": 89.7}}},
            "test_ood": {"subsets": {"word_target": {"perplexity": 98.6}}},
        }
        if metrics_variant is not None:
            metrics["variant"] = metrics_variant
        (self.run_dir / "results" / history_name).write_text(
            json.dumps(history), encoding="utf-8"
        )
        (self.run_dir / "results" / metrics_name).write_text(
            json.dumps(metrics), encoding="utf-8"
        )
        for name in checkpoints:
            (self.run_dir / "checkpoints" / name).write_bytes(b"x")

        entry = {
            "id": arm_id,
            "status": "running",
            "run_dir": str(self.run_dir),
            "args": args,
            "pause_count": 0,
            "history": [],
        }
        self.queue_file.write_text(
            json.dumps({"version": 1, "queue": [entry]}), encoding="utf-8"
        )
        self.control_dir.mkdir(parents=True, exist_ok=True)
        started = datetime.now().astimezone().isoformat(timespec="seconds")
        self.active_file.write_text(
            json.dumps(
                {
                    "arm_id": arm_id,
                    "supervisor_pid": 424242,
                    "run_dir": str(self.run_dir),
                    "started_at": started,
                }
            ),
            encoding="utf-8",
        )
        (self.run_dir / "supervisor.exit.txt").write_text(
            "wrapper exit 0 (source: child)\n", encoding="utf-8"
        )
        (self.run_dir / "thermal" / "finished.json").write_text(
            json.dumps(
                {
                    "exit_code": 0,
                    "finished_at": started,
                }
            ),
            encoding="utf-8",
        )

    def _read_arm(self) -> dict:
        return json.loads(self.queue_file.read_text(encoding="utf-8"))["queue"][0]

    @staticmethod
    def _history() -> list[dict]:
        return [
            {"epoch": 1, "val_loss": 4.80},
            {"epoch": 2, "val_loss": 4.55},
            {"epoch": 3, "val_loss": 4.3363},
            {"epoch": 4, "val_loss": 4.50},
        ]


class VariantWriteBackTests(WriteBackFixture):
    def test_basic_arm_points_checkpoint_at_best_epoch(self) -> None:
        self._seed(
            PREV,
            ["--variant", "basic", "--seed", "42"],
            self._history(),
            "basic_history.json",
            "basic_metrics.json",
            ["epoch_03.pt", "epoch_04.pt"],
            "basic",
        )

        result = train_queue.record_outcome(run_dir=str(self.run_dir))

        self.assertTrue(result["ok"], result)
        arm = self._read_arm()
        self.assertEqual(arm["status"], "done")
        self.assertEqual(arm["best_epoch"], 3)
        self.assertEqual(arm["early_stop_epoch"], 4)
        self.assertTrue(arm["checkpoint"].endswith("epoch_03.pt"), arm["checkpoint"])
        self.assertNotIn("checkpoint_note", arm)

    def test_both_arm_keeps_legacy_paths(self) -> None:
        history = [
            {"epoch": 1, "val_loss": 4.50},
            {"epoch": 2, "val_loss": 4.2602},
        ]
        self._seed(
            "C0",
            ["--seed", "42"],
            history,
            "both_history.json",
            "both_metrics.json",
            ["epoch_02.pt"],
            "both",
        )

        result = train_queue.record_outcome(run_dir=str(self.run_dir))

        self.assertTrue(result["ok"], result)
        arm = self._read_arm()
        self.assertEqual(arm["status"], "done")
        self.assertEqual(arm["best_epoch"], 2)
        self.assertEqual(arm["early_stop_epoch"], 2)
        self.assertTrue(arm["checkpoint"].endswith("epoch_02.pt"), arm["checkpoint"])

    def test_missing_best_checkpoint_falls_back_with_note(self) -> None:
        self._seed(
            PREV,
            ["--variant", "basic", "--seed", "42"],
            self._history(),
            "basic_history.json",
            "basic_metrics.json",
            ["epoch_04.pt"],
            "basic",
        )

        result = train_queue.record_outcome(run_dir=str(self.run_dir))

        self.assertTrue(result["ok"], result)
        arm = self._read_arm()
        self.assertEqual(arm["best_epoch"], 3)
        self.assertEqual(arm["early_stop_epoch"], 4)
        self.assertTrue(arm["checkpoint"].endswith("epoch_04.pt"), arm["checkpoint"])
        self.assertIn("best epoch 3 checkpoint missing", arm["checkpoint_note"])


def _rows(count: int, best_at: int) -> list[dict]:
    rows: list[dict] = []
    for epoch in range(1, count + 1):
        loss = 4.80 if epoch != best_at else 4.3363
        rows.append({"epoch": epoch, "val_loss": loss})
    return rows


class EarlyStopEpochTests(WriteBackFixture):
    def test_early_stop_epoch_comes_from_history_length(self) -> None:
        self._seed(
            PREV,
            ["--variant", "basic", "--seed", "42"],
            _rows(16, 12),
            "basic_history.json",
            "basic_metrics.json",
            ["epoch_12.pt"],
            "basic",
        )

        result = train_queue.record_outcome(run_dir=str(self.run_dir))

        self.assertTrue(result["ok"], result)
        arm = self._read_arm()
        self.assertEqual(arm["status"], "done")
        self.assertEqual(arm["best_epoch"], 12)
        self.assertEqual(arm["early_stop_epoch"], 16)

    def test_paused_arm_has_no_early_stop_epoch(self) -> None:
        self._seed(
            PREV,
            ["--variant", "basic", "--seed", "42"],
            _rows(4, 2),
            "basic_history.json",
            "basic_metrics.json",
            ["epoch_02.pt"],
            "basic",
        )
        (self.run_dir / "supervisor.exit.txt").write_text(
            "wrapper exit 10 (source: child)\n", encoding="utf-8"
        )
        finished_path = self.run_dir / "thermal" / "finished.json"
        finished = json.loads(finished_path.read_text(encoding="utf-8"))
        finished["exit_code"] = 10
        finished_path.write_text(
            json.dumps(finished), encoding="utf-8"
        )

        result = train_queue.record_outcome(run_dir=str(self.run_dir))

        self.assertTrue(result["ok"], result)
        arm = self._read_arm()
        self.assertEqual(arm["status"], "PAUSED")
        self.assertIsNone(arm["early_stop_epoch"])
        self.assertEqual(arm["stopped_at_epoch"], 4)


if __name__ == "__main__":
    unittest.main()
