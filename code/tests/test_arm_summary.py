"""Tests for the arm summary tool.

No training runs and no GPU are touched; fixtures live in a temporary root.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import arm_summary  # noqa: E402


class ArmSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "state").mkdir(parents=True)
        (self.root / "runs" / "2026-12-03-corpus-v2").mkdir(parents=True)

        queue = {
            "queue": [
                {"id": "A01_tied256_base_s42", "run_dir": "runs/2026-12-03-corpus-v2/c1"},
                {"id": "M1", "run_dir": "runs/2026-12-03-corpus-v2/m1"},
                {"id": "X", "run_dir": "runs/2026-12-03-corpus-v2/x"},
            ]
        }
        (self.root / "state" / "training_queue.json").write_text(
            json.dumps(queue), encoding="utf-8"
        )

        self._write_metrics(
            "c1",
            {
                "parameters": 9479190,
                "best_val_ppl": 70.8240,
                "best_val_metric": "all",
                "test_id": {
                    "perplexity": 89.7428,
                    "top1": 0.2426,
                    "subsets": {"word_target": {"perplexity": 151.7408}},
                },
                "test_ood": {
                    "perplexity": 98.6212,
                    "top1": 0.2345,
                    "subsets": {"word_target": {"perplexity": 163.2843}},
                },
                "copy_diagnostics": {"mean_p_generate": 0.8587},
            },
        )
        self._write_history("c1", [{"epoch": 8, "val_loss": 4.26, "val_word_loss": 4.8}])

        self._write_metrics(
            "m1",
            {
                "parameters": 9413398,
                "best_val_ppl": 75.7689,
                "best_val_metric": "all",
                "test_id": {
                    "perplexity": 95.6737,
                    "top1": 0.2442,
                    "subsets": {"word_target": {"perplexity": 164.4579}},
                },
                "test_ood": {
                    "perplexity": 105.2286,
                    "top1": 0.2349,
                    "subsets": {"word_target": {"perplexity": 176.4232}},
                },
                "copy_diagnostics": {"mean_p_generate": 0.8513},
            },
        )
        self._write_history("m1", [{"epoch": 20, "val_loss": 4.33, "val_word_loss": 4.9}])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_metrics(self, run_name: str, metrics: dict) -> None:
        run_dir = self.root / "runs" / "2026-12-03-corpus-v2" / run_name
        (run_dir / "results").mkdir(parents=True, exist_ok=True)
        (run_dir / "results" / "both_metrics.json").write_text(
            json.dumps(metrics), encoding="utf-8"
        )

    def _write_history(self, run_name: str, history: list) -> None:
        run_dir = self.root / "runs" / "2026-12-03-corpus-v2" / run_name
        (run_dir / "results").mkdir(parents=True, exist_ok=True)
        (run_dir / "results" / "both_history.json").write_text(
            json.dumps(history), encoding="utf-8"
        )

    def _row(self, rows: list[dict], arm: str) -> dict:
        return next(row for row in rows if row["arm"] == arm)

    def test_columns_complete_and_missing_fields_are_null(self) -> None:
        rows = arm_summary.collect(None, root=self.root)
        self.assertEqual([row["arm"] for row in rows], ["A01_tied256_base_s42", "M1", "X"])
        for row in rows:
            self.assertEqual(list(arm_summary.COLUMNS), list(row.keys()))

        missing = self._row(rows, "X")
        for column in arm_summary.COLUMNS:
            if column == "arm":
                continue
            self.assertIsNone(missing[column])

        c1 = self._row(rows, "A01_tied256_base_s42")
        self.assertEqual(c1["params"], 9479190)
        self.assertEqual(c1["best_epoch"], 8)
        self.assertEqual(c1["mean_p_generate"], 0.8587)
        self.assertIsNotNone(c1["control_variable"])

    def test_delta_vs_baseline_and_alpha_extraction(self) -> None:
        rows = arm_summary.collect(None, root=self.root)
        m1 = self._row(rows, "M1")
        c1 = self._row(rows, "A01_tied256_base_s42")

        self.assertEqual(m1["delta_vs_A01"], 4.9449)
        self.assertIsNone(c1["delta_vs_A01"])

        self.assertEqual(arm_summary._extract_alpha({"interlayer.alpha": 0.3}), 0.3)
        self.assertIsNone(arm_summary._extract_alpha({}))
        self.assertIsNone(arm_summary._extract_alpha({"other.weight": [1.0]}))

    def test_render_markdown_has_header_and_rows(self) -> None:
        rows = arm_summary.collect(None, root=self.root)
        markdown = arm_summary.render_markdown(rows)
        self.assertIn("控制变量", markdown)
        for column in arm_summary.COLUMNS:
            if column == "control_variable":
                continue
            self.assertIn(column, markdown)
        self.assertIn("| A01_tied256_base_s42 |", markdown)
        self.assertIn("| M1 |", markdown)
        self.assertIn("null", markdown)


    def test_done_registry_arms_have_control_variable_rows(self) -> None:
        registry = {
            "arms": [
                {"id": "A01_tied256_base_s42", "status": "done"},
                {"id": "A11_tied256_copyctx_s42", "status": "done"},
                {"id": "A14_tied256_copyctx_s43", "status": "done"},
                {"id": "A13_tied256_lemmaform_s42", "status": "pending"},
                {"id": "A12_tied256_copyaux_s42", "status": "pending"},
            ]
        }
        registry_path = self.root / "state" / "arm_registry.json"
        registry_path.write_text(json.dumps(registry), encoding="utf-8")
        loaded = arm_summary._load_json(registry_path)

        done_ids = arm_summary.done_registry_arms(loaded)
        self.assertEqual(
            done_ids,
            ["A01_tied256_base_s42", "A11_tied256_copyctx_s42", "A14_tied256_copyctx_s43"],
        )
        for arm_id in done_ids:
            self.assertIn(arm_id, arm_summary.CONTROL_VARIABLES)


if __name__ == "__main__":
    unittest.main()
