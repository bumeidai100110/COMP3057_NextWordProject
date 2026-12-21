"""Contract tests for the D2 ``copy_embed_residual`` copy-head mechanism.

The mechanism keeps the baseline additive hidden-state MLP copy score and adds
a zero-init embedding-space residual on top of it:

    s = s_mlp(h, lstm_states) + alpha * cos(tanh(W_q h), E[context]) / tau

``alpha`` starts at zero and ``log_tau`` starts at zero (tau = 1), so at init
the head is numerically identical to the C1 baseline. These cases build on CPU
in fp32; no training is launched, no GPU is touched and nothing is written
under ``runs/``. Anchor assertions use the real frozen vocabulary size
V=28,181; the forward/backward smoke step uses a small synthetic vocabulary.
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
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.arm_spec import ArmSpecError, parse_arm  # noqa: E402
from nwlm.config import PROJECT_ROOT, Config, validate_config  # noqa: E402
from nwlm.errors import ConfigError  # noqa: E402
from nwlm.models import CopyHead, build_model  # noqa: E402

EXPECTED_V = 28_181
ANCHOR_BASELINE = 9_479_190
ANCHOR_RESIDUAL = 9_544_728
W_Q_NUMEL = 65_536
RESIDUAL_SCALARS = 2
RESIDUAL_DELTA = W_Q_NUMEL + RESIDUAL_SCALARS

VOCAB = PROJECT_ROOT / "data" / "corpus" / "vocab_mf4.json"
MANIFEST = PROJECT_ROOT / "data" / "corpus" / "manifest_v2.json"
SUBSET = PROJECT_ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"


def _config(residual: bool, tied: bool = True) -> Config:
    return Config(
        tie_weights=tied,
        use_attention=True,
        use_copy=True,
        embed_dim=256,
        hidden_dim=256,
        tied_output_init="uniform_01",
        dropout=0.0,
        copy_embed_residual=residual,
    )


def _total(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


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


class AnchorParameterTests(unittest.TestCase):
    def test_flag_off_tied_keeps_baseline_anchor(self) -> None:
        model = build_model(EXPECTED_V, _config(residual=False))
        model.to("cpu").float()
        self.assertEqual(_total(model), ANCHOR_BASELINE)
        self.assertTrue(hasattr(model.copy_head, "key_projection"))
        self.assertTrue(hasattr(model.copy_head, "score"))
        self.assertFalse(hasattr(model.copy_head, "W_q"))
        self.assertFalse(hasattr(model.copy_head, "alpha"))
        self.assertFalse(hasattr(model.copy_head, "log_tau"))

    def test_flag_on_tied_total_and_residual_breakdown(self) -> None:
        off = build_model(EXPECTED_V, _config(residual=False))
        on = build_model(EXPECTED_V, _config(residual=True))
        off.to("cpu").float()
        on.to("cpu").float()

        self.assertEqual(_total(on), ANCHOR_RESIDUAL)
        self.assertEqual(ANCHOR_RESIDUAL - ANCHOR_BASELINE, RESIDUAL_DELTA)

        breakdown_off = off.param_breakdown()
        breakdown_on = on.param_breakdown()
        self.assertEqual(sum(breakdown_on.values()), _total(on))
        for group in breakdown_off:
            delta = breakdown_off[group] - breakdown_on[group]
            if group == "copy_head":
                self.assertEqual(delta, -RESIDUAL_DELTA)
            else:
                self.assertEqual(delta, 0, f"group {group} must not change")

        head = on.copy_head
        self.assertEqual(head.W_q.weight.shape, (256, 256))
        self.assertIsNone(head.W_q.bias)
        self.assertEqual(head.W_q.weight.numel(), W_Q_NUMEL)
        self.assertEqual(head.alpha.shape, ())
        self.assertEqual(head.log_tau.shape, ())
        self.assertEqual(head.alpha.numel(), 1)
        self.assertEqual(head.log_tau.numel(), 1)
        # The branch starts inactive: zero gate and unit temperature.
        self.assertTrue(torch.equal(head.alpha, torch.zeros(())))
        self.assertTrue(torch.equal(head.log_tau, torch.zeros(())))

    def test_flag_on_untied_is_rejected_at_build(self) -> None:
        with self.assertRaises(ConfigError):
            build_model(EXPECTED_V, _config(residual=True, tied=False))


class IdentityTests(unittest.TestCase):
    def test_zero_alpha_matches_off_arm_cpu_fp32(self) -> None:
        torch.manual_seed(42)
        off = build_model(EXPECTED_V, _config(residual=False))
        torch.manual_seed(42)
        on = build_model(EXPECTED_V, _config(residual=True))
        off.eval()
        on.eval()

        generator = torch.Generator().manual_seed(7)
        batch = torch.randint(0, EXPECTED_V, (4, 8), generator=generator)
        logits_off = off(batch)
        logits_on = on(batch)
        max_abs_diff = (logits_off - logits_on).abs().max().item()
        self.assertLessEqual(max_abs_diff, 1e-6)

        # Existing tensors must be bit-identical: the branch added no global
        # RNG consumption that would shift an existing initialiser's draw.
        state_off = off.state_dict()
        state_on = on.state_dict()
        mismatched = [key for key in state_off if not torch.equal(state_off[key], state_on[key])]
        self.assertEqual(mismatched, [])
        extra = [key for key in state_on if key not in state_off]
        self.assertEqual(
            set(extra), {"copy_head.W_q.weight", "copy_head.alpha", "copy_head.log_tau"}
        )


class GradientFlowTests(unittest.TestCase):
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
            copy_embed_residual=True,
        )
        self.model = build_model(32, self.cfg).to("cpu").float()

    def test_nonzero_alpha_opens_alpha_and_log_tau_gradients(self) -> None:
        # At alpha = 0 the query matrix gradient carries a zero factor, but
        # the gate scalar itself is still reachable; a small non-zero alpha is
        # used here so the temperature scalar receives a live gradient too.
        self.model.train()
        with torch.no_grad():
            self.model.copy_head.alpha.fill_(0.1)

        batch = torch.randint(0, 32, (4, 6))
        targets = torch.randint(0, 32, (4,))
        log_probs = self.model(batch)
        loss = F.nll_loss(log_probs, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        alpha_grad = self.model.copy_head.alpha.grad
        tau_grad = self.model.copy_head.log_tau.grad
        wq_grad = self.model.copy_head.W_q.weight.grad
        self.assertIsNotNone(alpha_grad)
        self.assertIsNotNone(tau_grad)
        self.assertIsNotNone(wq_grad)
        self.assertGreater(alpha_grad.abs().sum().item(), 0.0)
        self.assertGreater(tau_grad.abs().sum().item(), 0.0)
        self.assertGreater(wq_grad.abs().sum().item(), 0.0)


class TauSemanticsTests(unittest.TestCase):
    def test_larger_log_tau_shrinks_residual_magnitude(self) -> None:
        # The residual term is alpha * cos(q, k) / exp(log_tau). Holding the
        # query, keys and gate fixed, a larger log_tau raises tau and shrinks
        # the residual magnitude monotonically.
        head = CopyHead(8, 8, residual_embed=True).eval()
        embedding = torch.nn.Embedding(32, 8)
        final_state = torch.randn(2, 8)
        context = torch.randint(0, 32, (2, 6))
        with torch.no_grad():
            head.alpha.fill_(1.0)

        keys = embedding(context)
        query = torch.tanh(head.W_q(final_state)).unsqueeze(1)
        cos = F.cosine_similarity(query, keys, dim=-1)

        magnitudes: list[float] = []
        for log_tau in (-1.0, 1.0):
            with torch.no_grad():
                head.log_tau.fill_(log_tau)
            residual = head.alpha * cos / torch.exp(head.log_tau)
            magnitudes.append(residual.abs().mean().item())

        self.assertGreater(magnitudes[0], magnitudes[1])


class ConflictTests(unittest.TestCase):
    def test_config_validation_rejects_both_flags(self) -> None:
        errors = validate_config(Config(copy_embed_score=True, copy_embed_residual=True))
        self.assertTrue(any("mutually exclusive" in message for message in errors))

    def test_model_build_rejects_both_flags(self) -> None:
        with self.assertRaises(ConfigError):
            build_model(
                32,
                Config(tie_weights=True, copy_embed_score=True, copy_embed_residual=True),
            )

    def test_arm_spec_rejects_both_flags(self) -> None:
        arm = {
            "id": "bad-both",
            "args": [
                "--variant",
                "both",
                "--seed",
                "42",
                "--tie-weights",
                "--copy-embed-score",
                "--copy-embed-residual",
                *_v2_paths(),
                "--output-dir",
                r"runs\tmp\checkpoints",
                "--results-dir",
                r"runs\tmp\results",
            ],
        }
        with self.assertRaises(ArmSpecError) as ctx:
            parse_arm(arm)
        self.assertTrue(any("mutually exclusive" in problem for problem in ctx.exception.problems))

    def test_cli_rejects_both_flags_with_nonzero_exit(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_CODE_DIR)
        result = subprocess.run(
            [sys.executable, str(_CODE_DIR / "train.py"), "--copy-embed-score",
             "--copy-embed-residual"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("mutually exclusive", result.stderr)


class QueueSpecTests(unittest.TestCase):
    def test_contract_parses_tied_residual_arm(self) -> None:
        arm = {
            "id": "C1_copy_residual",
            "expected_params": ANCHOR_RESIDUAL,
            "args": [
                "--variant",
                "both",
                "--seed",
                "42",
                "--hidden-dim",
                "256",
                "--tie-weights",
                "--copy-embed-residual",
                "--tied-output-init",
                "uniform_01",
                *_v2_paths(),
                "--output-dir",
                r"runs\2026-12-03-corpus-v2\c1-copy-residual\checkpoints",
                "--results-dir",
                r"runs\2026-12-03-corpus-v2\c1-copy-residual\results",
            ],
        }
        spec = parse_arm(arm)
        self.assertTrue(spec.copy_embed_residual)
        self.assertFalse(spec.copy_embed_score)
        self.assertTrue(spec.tied)
        self.assertIn("--copy-embed-residual", spec.train_args)
        self.assertEqual(spec.expected_params, ANCHOR_RESIDUAL)

    def test_contract_rejects_untied_residual(self) -> None:
        arm = {
            "id": "bad-untied-residual",
            "args": [
                "--variant",
                "both",
                "--seed",
                "42",
                "--copy-embed-residual",
                *_v2_paths(),
                "--output-dir",
                r"runs\tmp\checkpoints",
                "--results-dir",
                r"runs\tmp\results",
            ],
        }
        with self.assertRaises(ArmSpecError) as ctx:
            parse_arm(arm)
        self.assertTrue(any("tie-weights" in problem for problem in ctx.exception.problems))


if __name__ == "__main__":
    unittest.main()
