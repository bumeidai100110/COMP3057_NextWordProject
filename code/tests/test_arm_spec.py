"""Contract tests for the arm specification parser and parameter anchors.

These cases parse synthetic queue arm dicts; they never launch training, touch
the GPU or write under ``runs/``. Model-backed anchor checks build on CPU in
fp32 with the frozen v2 vocabulary size.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.arm_spec import ANCHORS, ArmSpecError, describe, parse_arm  # noqa: E402
from nwlm.config import Config, PROJECT_ROOT  # noqa: E402
from nwlm.models import build_model  # noqa: E402

VOCAB = PROJECT_ROOT / "data" / "corpus" / "vocab_mf4.json"
MANIFEST = PROJECT_ROOT / "data" / "corpus" / "manifest_v2.json"
SUBSET = PROJECT_ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"
EXPECTED_V = 28_181


def _arm(args: list[str], arm_id: str = "seed43", lock_mhz: int = 1900) -> dict:
    return {"id": arm_id, "args": list(args), "lock_mhz": lock_mhz}


def _v2_paths() -> list[str]:
    return [
        "--subset-file",
        str(SUBSET),
        "--corpus-manifest",
        str(MANIFEST),
        "--vocab-file",
        str(VOCAB),
        "--min-freq",
        "4",
    ]


def _seed43_args() -> list[str]:
    return [
        "--variant",
        "both",
        "--seed",
        "43",
        "--early-stop-metric",
        "all",
        "--epochs",
        "30",
        "--num-workers",
        "0",
        "--hidden-dim",
        "256",
        "--tie-weights",
        "--tied-output-init",
        "uniform_01",
        *_v2_paths(),
        "--output-dir",
        r"runs\2026-12-03-corpus-v2\seed43\checkpoints",
        "--results-dir",
        r"runs\2026-12-03-corpus-v2\seed43\results",
    ]


class Seed43ParseTests(unittest.TestCase):
    def test_seed43_resolves_to_tied_256_anchor(self) -> None:
        spec = parse_arm(_arm(_seed43_args()))
        self.assertEqual(spec.arm_id, "seed43")
        self.assertTrue(spec.tied)
        self.assertEqual(spec.variant, "both")
        self.assertEqual(spec.seed, 43)
        self.assertIsNone(spec.resume_from)
        self.assertEqual(spec.lock_mhz, 1900)
        self.assertEqual(spec.embed_dim, 256)
        self.assertEqual(spec.hidden_dim, 256)
        self.assertEqual(spec.min_freq, 4)
        self.assertEqual(spec.expected_params, 9_479_190)
        self.assertIn("--tied-output-init", spec.train_args)
        self.assertIn("uniform_01", spec.train_args)

    def test_describe_is_json_safe(self) -> None:
        spec = parse_arm(_arm(_seed43_args()))
        payload = describe(spec)
        text = json.dumps(payload, ensure_ascii=False)
        round_trip = json.loads(text)
        self.assertEqual(round_trip["expected_params"], 9_479_190)
        self.assertIsNone(round_trip["resume_from"])


class T128ParseTests(unittest.TestCase):
    def test_t128_resolves_to_untied_128_with_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "epoch_12.pt"
            checkpoint.write_bytes(b"placeholder")
            args = [
                "--variant",
                "both",
                "--seed",
                "42",
                "--embed-dim",
                "128",
                "--hidden-dim",
                "256",
                *_v2_paths(),
                "--output-dir",
                r"runs\2026-12-03-corpus-v2\t128-untied128\checkpoints",
                "--results-dir",
                r"runs\2026-12-03-corpus-v2\t128-untied128\results",
                "--resume",
                str(checkpoint),
            ]
            spec = parse_arm(_arm(args, arm_id="T128"))
        self.assertFalse(spec.tied)
        self.assertEqual(spec.embed_dim, 128)
        self.assertEqual(spec.hidden_dim, 256)
        self.assertIsNotNone(spec.resume_from)
        self.assertEqual(spec.expected_params, 12_659_734)


class ConflictRejectionTests(unittest.TestCase):
    def test_conflicting_duplicate_flag_values_are_rejected(self) -> None:
        args = _seed43_args() + ["--seed", "42"]
        with self.assertRaises(ArmSpecError) as ctx:
            parse_arm(_arm(args))
        self.assertTrue(any("conflicting values" in p for p in ctx.exception.problems))

    def test_missing_resume_target_is_rejected(self) -> None:
        args = _seed43_args() + ["--resume", r"D:\no\such\epoch_99.pt"]
        with self.assertRaises(ArmSpecError) as ctx:
            parse_arm(_arm(args))
        self.assertTrue(any("missing file" in p for p in ctx.exception.problems))

    def test_tied_arm_aligns_resolved_embed_to_hidden(self) -> None:
        # An omitted --embed-dim under tying takes the hidden width; a raw
        # embed/hidden mismatch is a recording note, not a launch conflict.
        spec = parse_arm(_arm(_seed43_args()))
        self.assertTrue(spec.tied)
        self.assertEqual(spec.embed_dim, spec.hidden_dim)
        self.assertEqual(spec.embed_dim, 256)

    def test_unknown_variant_is_rejected(self) -> None:
        args = _seed43_args()
        args[args.index("--variant") + 1] = "bogus"
        with self.assertRaises(ArmSpecError) as ctx:
            parse_arm(_arm(args))
        self.assertTrue(any("unknown variant" in p for p in ctx.exception.problems))


class AnchorReconciliationTests(unittest.TestCase):
    def test_anchor_table_pins_the_reconciled_totals(self) -> None:
        self.assertEqual(ANCHORS[(True, 256)], 9_479_190)
        self.assertEqual(ANCHORS[(False, 256)], 16_693_526)
        self.assertEqual(ANCHORS[(False, 128)], 12_659_734)

    def _build_total(self, tied: bool, embed: int, hidden: int, init: str) -> int:
        cfg = Config(
            tie_weights=tied,
            use_attention=True,
            use_copy=True,
            embed_dim=embed,
            hidden_dim=hidden,
            tied_output_init=init,
            dropout=0.0,
        )
        model = build_model(EXPECTED_V, cfg)
        model.to("cpu").float()
        self.assertEqual(str(next(model.parameters()).device), "cpu")
        return sum(p.numel() for p in model.parameters())

    def test_anchor_totals_match_cpu_builds(self) -> None:
        self.assertEqual(self._build_total(True, 256, 256, "uniform_01"), ANCHORS[(True, 256)])
        self.assertEqual(self._build_total(False, 256, 256, "uniform_01"), ANCHORS[(False, 256)])
        self.assertEqual(self._build_total(False, 128, 256, "default"), ANCHORS[(False, 128)])

    def test_replaced_spec_keeps_frozen_shape(self) -> None:
        spec = parse_arm(_arm(_seed43_args()))
        shifted = dataclasses.replace(spec, expected_params=1)
        self.assertEqual(shifted.expected_params, 1)


class RealQueueParseTests(unittest.TestCase):
    """Parse against the shipped queue file; no model, GPU or runs/ write."""

    QUEUE_PATH = PROJECT_ROOT / "state" / "training_queue.json"

    def _queue_by_id(self) -> dict[str, dict]:
        payload = json.loads(self.QUEUE_PATH.read_text(encoding="utf-8"))
        return {item["id"]: item for item in payload["queue"]}

    def test_every_queue_arm_parses_or_reports_explainable_problems(self) -> None:
        by_id = self._queue_by_id()
        failures: list[str] = []
        for arm_id, arm in by_id.items():
            try:
                parse_arm(arm)
            except ArmSpecError as exc:
                failures.append(f"{arm_id}: {'; '.join(exc.problems)}")
        self.assertEqual(failures, [])

    def test_core_arms_match_expected_resolution(self) -> None:
        by_id = self._queue_by_id()

        t128 = parse_arm(by_id["A03_untied128_base_s42"])
        self.assertFalse(t128.tied)
        self.assertEqual(t128.embed_dim, 128)
        self.assertEqual(t128.hidden_dim, 256)
        self.assertTrue(t128.resume_from is not None)
        self.assertEqual(t128.resume_from.name, "epoch_12.pt")
        self.assertEqual(t128.expected_params, 12_659_734)

        seed43 = parse_arm(by_id["A04_tied256_base_s43"])
        self.assertTrue(seed43.tied)
        self.assertEqual(seed43.embed_dim, 256)
        self.assertEqual(seed43.seed, 43)
        self.assertIsNone(seed43.resume_from)
        self.assertEqual(seed43.lock_mhz, 1900)
        self.assertEqual(seed43.expected_params, 9_479_190)

        c0 = parse_arm(by_id["A02_untied256_base_s42"])
        self.assertFalse(c0.tied)
        self.assertEqual(c0.expected_params, 16_693_526)

        c1 = parse_arm(by_id["A01_tied256_base_s42"])
        self.assertTrue(c1.tied)
        self.assertEqual(c1.expected_params, 9_479_190)


if __name__ == "__main__":
    unittest.main()
