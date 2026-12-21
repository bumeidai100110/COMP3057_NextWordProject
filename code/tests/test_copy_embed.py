"""Contract tests for the D1 ``copy_embed_score`` copy-head mechanism.

The mechanism swaps the additive hidden-state copy scorer for a dot product
against rows of the tied shared embedding matrix. These cases build on CPU in
fp32; no training is launched, no GPU is touched and nothing is written under
``runs/``. Parameter anchor assertions use the real frozen vocabulary size
V=28,181; the forward/backward smoke step may use a small synthetic vocabulary.
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.arm_spec import ArmSpecError, parse_arm  # noqa: E402
from nwlm.config import PROJECT_ROOT, Config  # noqa: E402
from nwlm.errors import ConfigError  # noqa: E402
from nwlm.models import build_model  # noqa: E402

EXPECTED_V = 28_181
ANCHOR_TIED_OFF = 9_479_190
ANCHOR_TIED_ON = 9_413_398
COPY_HEAD_DELTA = 65_792

VOCAB = PROJECT_ROOT / "data" / "corpus" / "vocab_mf4.json"
MANIFEST = PROJECT_ROOT / "data" / "corpus" / "manifest_v2.json"
SUBSET = PROJECT_ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"


def _config(embed_score: bool, tied: bool = True) -> Config:
    return Config(
        tie_weights=tied,
        use_attention=True,
        use_copy=True,
        embed_dim=256,
        hidden_dim=256,
        tied_output_init="uniform_01",
        dropout=0.0,
        copy_embed_score=embed_score,
    )


def _total(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class AnchorParameterTests(unittest.TestCase):
    def test_flag_off_tied_keeps_legacy_head_and_anchor(self) -> None:
        model = build_model(EXPECTED_V, _config(embed_score=False))
        model.to("cpu").float()
        self.assertEqual(_total(model), ANCHOR_TIED_OFF)
        self.assertTrue(hasattr(model.copy_head, "key_projection"))
        self.assertTrue(hasattr(model.copy_head, "score"))
        self.assertFalse(hasattr(model.copy_head, "W_q"))

    def test_flag_on_tied_drops_mlp_and_hits_embed_anchor(self) -> None:
        off = build_model(EXPECTED_V, _config(embed_score=False))
        on = build_model(EXPECTED_V, _config(embed_score=True))
        off.to("cpu").float()
        on.to("cpu").float()

        self.assertEqual(_total(on), ANCHOR_TIED_ON)
        self.assertEqual(ANCHOR_TIED_OFF - _total(on), COPY_HEAD_DELTA)

        on_keys = set(on.state_dict().keys())
        self.assertNotIn("copy_head.key_projection.weight", on_keys)
        self.assertNotIn("copy_head.score.weight", on_keys)
        self.assertIn("copy_head.W_q.weight", on_keys)

        off_breakdown = off.param_breakdown()
        on_breakdown = on.param_breakdown()
        self.assertEqual(sum(on_breakdown.values()), _total(on))
        for group in off_breakdown:
            delta = off_breakdown[group] - on_breakdown[group]
            if group == "copy_head":
                self.assertEqual(delta, COPY_HEAD_DELTA)
            else:
                self.assertEqual(delta, 0, f"group {group} must not change")

    def test_flag_on_untied_is_rejected_at_build(self) -> None:
        with self.assertRaises(ConfigError):
            build_model(EXPECTED_V, _config(embed_score=True, tied=False))


class ForwardBackwardTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.cfg = Config(
            tie_weights=True,
            use_attention=True,
            use_copy=True,
            embed_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            copy_embed_score=True,
        )
        self.model = build_model(32, self.cfg).to("cpu").float()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=5e-4)

    def test_three_steps_are_finite_with_nonzero_gradients(self) -> None:
        batch = torch.randint(0, 32, (4, 6))
        targets = torch.randint(0, 32, (4,))
        for step in range(3):
            log_probs = self.model(batch)
            loss = F.nll_loss(log_probs, targets)
            self.assertTrue(torch.isfinite(loss), f"step {step} loss is not finite")
            loss.backward()
            self.optimizer.step()
            self.model.freeze_pad_row()

        embedding_grad = self.model.embedding.weight.grad
        wq_grad = self.model.copy_head.W_q.weight.grad
        self.assertIsNotNone(embedding_grad)
        self.assertIsNotNone(wq_grad)
        self.assertGreater(embedding_grad.abs().sum().item(), 0.0)
        self.assertGreater(wq_grad.abs().sum().item(), 0.0)

    def test_copy_diagnostics_keep_valid_ranges(self) -> None:
        batch = torch.randint(0, 32, (4, 6))
        _, aux = self.model.forward_with_aux(batch)

        p_generate = aux["p_generate"]
        copy_attention = aux["copy_attention"]
        self.assertTrue(torch.all((p_generate >= 0.0) & (p_generate <= 1.0)))
        self.assertTrue(torch.all((copy_attention >= 0.0) & (copy_attention <= 1.0)))
        row_sums = copy_attention.sum(dim=-1)
        self.assertTrue(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5))


class CliAndContractTests(unittest.TestCase):
    def _v2_paths(self) -> list[str]:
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

    def test_cli_help_exposes_the_flag(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_CODE_DIR)
        result = subprocess.run(
            [sys.executable, str(_CODE_DIR / "train.py"), "--help"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertIn("--copy-embed-score", result.stdout)

    def test_contract_parses_tied_embed_score_arm(self) -> None:
        arm = {
            "id": "C1_copy_embed",
            "expected_params": ANCHOR_TIED_ON,
            "args": [
                "--variant",
                "both",
                "--seed",
                "42",
                "--hidden-dim",
                "256",
                "--tie-weights",
                "--copy-embed-score",
                "--tied-output-init",
                "uniform_01",
                *self._v2_paths(),
                "--output-dir",
                r"runs\2026-12-03-corpus-v2\c1-copy-embed\checkpoints",
                "--results-dir",
                r"runs\2026-12-03-corpus-v2\c1-copy-embed\results",
            ],
        }
        spec = parse_arm(arm)
        self.assertTrue(spec.copy_embed_score)
        self.assertTrue(spec.tied)
        self.assertIn("--copy-embed-score", spec.train_args)
        self.assertEqual(spec.expected_params, ANCHOR_TIED_ON)

    def test_contract_rejects_untied_embed_score(self) -> None:
        arm = {
            "id": "bad-untied",
            "args": [
                "--variant",
                "both",
                "--seed",
                "42",
                "--copy-embed-score",
                *self._v2_paths(),
                "--output-dir",
                r"runs\tmp\checkpoints",
                "--results-dir",
                r"runs\tmp\results",
            ],
        }
        with self.assertRaises(ArmSpecError) as ctx:
            parse_arm(arm)
        self.assertTrue(any("tie-weights" in p for p in ctx.exception.problems))


if __name__ == "__main__":
    unittest.main()
