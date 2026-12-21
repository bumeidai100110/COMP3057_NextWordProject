"""Contract tests for the A11 ``copy_ctx_key`` copy-head mechanism.

The mechanism keeps the D2 zero-init residual branch and adds a low-rank
contextual term to the copy key:

    key   = E[ctx] + U(tanh(V(h_ctx)))
    score = s_mlp + alpha * cos(tanh(W_q h), key) / tau

``U`` (32x256) stays zero-initialised; ``V`` (256x32) draws a small
N(0, 0.01) sample so the low-rank pair cannot freeze at zero. With
``alpha = 0`` the head is still bit-identical to the A01 baseline. These
cases build on CPU in fp32; no training is launched, no GPU is touched and
nothing is written under ``runs/``. Anchor assertions use the real frozen
vocabulary size V=28,181; the forward/backward smoke step uses a small
synthetic vocabulary.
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

from nwlm.arm_spec import CTX_KEY_ANCHOR, ArmSpecError, parse_arm  # noqa: E402
from nwlm.config import PROJECT_ROOT, Config, validate_config  # noqa: E402
from nwlm.errors import ConfigError  # noqa: E402
from nwlm.models import build_model  # noqa: E402

EXPECTED_V = 28_181
ANCHOR_BASELINE = 9_479_190
ANCHOR_RESIDUAL = 9_544_728
ANCHOR_CTX_KEY = 9_561_112
CTX_DELTA = 16_384
CTX_RANK = 32

VOCAB = PROJECT_ROOT / "data" / "corpus" / "vocab_mf4.json"
MANIFEST = PROJECT_ROOT / "data" / "corpus" / "manifest_v2.json"
SUBSET = PROJECT_ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"


def _config(ctx_key: bool, tied: bool = True) -> Config:
    return Config(
        tie_weights=tied,
        use_attention=True,
        use_copy=True,
        embed_dim=256,
        hidden_dim=256,
        tied_output_init="uniform_01",
        dropout=0.0,
        copy_ctx_key=ctx_key,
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
        model = build_model(EXPECTED_V, _config(ctx_key=False))
        model.to("cpu").float()
        self.assertEqual(_total(model), ANCHOR_BASELINE)
        self.assertFalse(hasattr(model.copy_head, "ctx_u"))
        self.assertFalse(hasattr(model.copy_head, "ctx_v"))

    def test_flag_on_tied_total_and_contextual_breakdown(self) -> None:
        residual = build_model(EXPECTED_V, Config(
            tie_weights=True,
            use_attention=True,
            use_copy=True,
            embed_dim=256,
            hidden_dim=256,
            tied_output_init="uniform_01",
            dropout=0.0,
            copy_embed_residual=True,
        ))
        on = build_model(EXPECTED_V, _config(ctx_key=True))
        residual.to("cpu").float()
        on.to("cpu").float()

        self.assertEqual(_total(on), ANCHOR_CTX_KEY)
        self.assertEqual(ANCHOR_CTX_KEY - ANCHOR_RESIDUAL, CTX_DELTA)

        breakdown_res = residual.param_breakdown()
        breakdown_on = on.param_breakdown()
        self.assertEqual(sum(breakdown_on.values()), _total(on))
        for group in breakdown_res:
            delta = breakdown_res[group] - breakdown_on[group]
            if group == "copy_head":
                self.assertEqual(delta, -CTX_DELTA)
            else:
                self.assertEqual(delta, 0, f"group {group} must not change")

        head = on.copy_head
        self.assertEqual(head.ctx_v.weight.shape, (CTX_RANK, 256))
        self.assertEqual(head.ctx_u.weight.shape, (256, CTX_RANK))
        self.assertIsNone(head.ctx_v.bias)
        self.assertIsNone(head.ctx_u.bias)
        self.assertEqual(head.ctx_v.weight.numel(), 256 * CTX_RANK)
        self.assertEqual(head.ctx_u.weight.numel(), CTX_RANK * 256)
        # V starts from a small non-zero sample so the pair cannot freeze at
        # zero; U stays zero-initialised.
        self.assertGreater(head.ctx_v.weight.norm().item(), 0.0)
        self.assertTrue(torch.equal(head.ctx_u.weight, torch.zeros_like(head.ctx_u.weight)))

    def test_flag_on_untied_is_rejected_at_build(self) -> None:
        with self.assertRaises(ConfigError):
            build_model(EXPECTED_V, _config(ctx_key=True, tied=False))


class InitContractTests(unittest.TestCase):
    def test_ctx_v_init_nonzero_and_ctx_u_zero(self) -> None:
        model = build_model(EXPECTED_V, _config(ctx_key=True))
        model.to("cpu").float()
        head = model.copy_head
        self.assertGreater(head.ctx_v.weight.norm().item(), 0.0)
        self.assertTrue(torch.equal(head.ctx_u.weight, torch.zeros_like(head.ctx_u.weight)))

    def test_one_optimizer_step_moves_ctx_v(self) -> None:
        torch.manual_seed(0)
        cfg = Config(
            tie_weights=True,
            use_attention=True,
            use_copy=True,
            embed_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            copy_ctx_key=True,
        )
        model = build_model(32, cfg).to("cpu").float()
        model.train()
        head = model.copy_head
        with torch.no_grad():
            # alpha starts at zero, which multiplies the whole contextual term
            # to zero; open it so the branch gradient path is live.
            head.alpha.fill_(0.1)

        opt = torch.optim.SGD(model.parameters(), lr=1.0)
        v0 = head.ctx_v.weight.detach().clone()
        u0 = head.ctx_u.weight.detach().clone()

        def micro_step() -> None:
            batch = torch.randint(0, 32, (4, 6))
            targets = torch.randint(0, 32, (4,))
            opt.zero_grad()
            loss = F.nll_loss(model(batch), targets)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            opt.step()

        micro_step()
        # U moves on the first backward: its gradient carries tanh(V h), which
        # is non-zero because V was initialised non-zero.
        self.assertGreater((head.ctx_u.weight.detach() - u0).norm().item(), 0.0)
        # V's first-backward gradient carries U^T, still zero while U sits at
        # zero, so V only moves after U has been updated; a second micro-step
        # unblocks it.
        micro_step()
        self.assertGreater((head.ctx_v.weight.detach() - v0).norm().item(), 0.0)
        self.assertGreater((head.ctx_u.weight.detach() - u0).norm().item(), 0.0)

    def test_init_does_not_change_param_total(self) -> None:
        model = build_model(EXPECTED_V, _config(ctx_key=True))
        model.to("cpu").float()
        self.assertEqual(CTX_KEY_ANCHOR, ANCHOR_CTX_KEY)
        self.assertEqual(_total(model), CTX_KEY_ANCHOR)


class IdentityTests(unittest.TestCase):
    def test_zero_alpha_zero_init_matches_off_arm_cpu_fp32(self) -> None:
        torch.manual_seed(42)
        off = build_model(EXPECTED_V, _config(ctx_key=False))
        torch.manual_seed(42)
        on = build_model(EXPECTED_V, _config(ctx_key=True))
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
            set(extra),
            {
                "copy_head.W_q.weight",
                "copy_head.alpha",
                "copy_head.log_tau",
                "copy_head.ctx_v.weight",
                "copy_head.ctx_u.weight",
            },
        )

    def test_zero_alpha_random_contextual_still_matches_off_arm(self) -> None:
        # Design insurance: alpha multiplies the whole residual term on the
        # outside, so even non-zero U/V cannot move the output while alpha = 0.
        torch.manual_seed(42)
        off = build_model(EXPECTED_V, _config(ctx_key=False))
        torch.manual_seed(42)
        on = build_model(EXPECTED_V, _config(ctx_key=True))
        off.eval()
        on.eval()

        branch_gen = torch.Generator().manual_seed(3)
        with torch.no_grad():
            on.copy_head.ctx_v.weight.normal_(generator=branch_gen)
            on.copy_head.ctx_u.weight.normal_(generator=branch_gen)
            on.copy_head.W_q.weight.normal_(generator=branch_gen)

        generator = torch.Generator().manual_seed(7)
        batch = torch.randint(0, EXPECTED_V, (4, 8), generator=generator)
        max_abs_diff = (off(batch) - on(batch)).abs().max().item()
        self.assertLessEqual(max_abs_diff, 1e-6)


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
            copy_ctx_key=True,
        )
        self.model = build_model(32, self.cfg).to("cpu").float()

    def test_nonzero_alpha_opens_alpha_tau_and_low_rank_gradients(self) -> None:
        self.model.train()
        branch_gen = torch.Generator().manual_seed(3)
        with torch.no_grad():
            # The low-rank path is dead while either side is zero: dL/dU
            # carries tanh(V h) and dL/dV carries U^T. Seed the branch with
            # small non-zero weights so both gradients are live, then open
            # alpha.
            self.model.copy_head.ctx_v.weight.normal_(0.01, generator=branch_gen)
            self.model.copy_head.ctx_u.weight.normal_(0.01, generator=branch_gen)
            self.model.copy_head.W_q.weight.normal_(0.01, generator=branch_gen)
            self.model.copy_head.alpha.fill_(0.1)

        batch = torch.randint(0, 32, (4, 6))
        targets = torch.randint(0, 32, (4,))
        log_probs = self.model(batch)
        loss = F.nll_loss(log_probs, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        head = self.model.copy_head
        for param in (head.alpha, head.log_tau, head.ctx_u.weight, head.ctx_v.weight):
            self.assertIsNotNone(param.grad)
            self.assertGreater(param.grad.abs().sum().item(), 0.0)


class ConflictTests(unittest.TestCase):
    def test_config_validation_rejects_ctx_with_score(self) -> None:
        errors = validate_config(Config(copy_embed_score=True, copy_ctx_key=True))
        self.assertTrue(any("mutually exclusive" in message for message in errors))

    def test_config_validation_rejects_ctx_with_residual(self) -> None:
        errors = validate_config(Config(copy_embed_residual=True, copy_ctx_key=True))
        self.assertTrue(any("mutually exclusive" in message for message in errors))

    def test_model_build_rejects_ctx_with_score(self) -> None:
        with self.assertRaises(ConfigError):
            build_model(
                32,
                Config(tie_weights=True, copy_embed_score=True, copy_ctx_key=True),
            )

    def test_model_build_rejects_ctx_with_residual(self) -> None:
        with self.assertRaises(ConfigError):
            build_model(
                32,
                Config(tie_weights=True, copy_embed_residual=True, copy_ctx_key=True),
            )

    def test_arm_spec_rejects_ctx_with_score(self) -> None:
        arm = {
            "id": "bad-ctx-score",
            "args": [
                "--variant",
                "both",
                "--seed",
                "42",
                "--tie-weights",
                "--copy-ctx-key",
                "--copy-embed-score",
                *_v2_paths(),
                "--output-dir",
                r"runs\tmp\checkpoints",
                "--results-dir",
                r"runs\tmp\results",
            ],
        }
        with self.assertRaises(ArmSpecError) as ctx:
            parse_arm(arm)
        self.assertTrue(any("mutually exclusive" in p for p in ctx.exception.problems))

    def test_arm_spec_rejects_ctx_with_residual(self) -> None:
        arm = {
            "id": "bad-ctx-resid",
            "args": [
                "--variant",
                "both",
                "--seed",
                "42",
                "--tie-weights",
                "--copy-ctx-key",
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
        self.assertTrue(any("mutually exclusive" in p for p in ctx.exception.problems))

    def test_cli_rejects_ctx_with_score_nonzero_exit(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_CODE_DIR)
        result = subprocess.run(
            [sys.executable, str(_CODE_DIR / "train.py"), "--copy-ctx-key",
             "--copy-embed-score"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("mutually exclusive", result.stderr)

    def test_cli_rejects_ctx_with_residual_nonzero_exit(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_CODE_DIR)
        result = subprocess.run(
            [sys.executable, str(_CODE_DIR / "train.py"), "--copy-ctx-key",
             "--copy-embed-residual"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("mutually exclusive", result.stderr)


class QueueSpecTests(unittest.TestCase):
    def test_contract_parses_tied_ctx_key_arm(self) -> None:
        arm = {
            "id": "A11_tied256_copyctx_s42",
            "expected_params": ANCHOR_CTX_KEY,
            "args": [
                "--variant",
                "both",
                "--seed",
                "42",
                "--hidden-dim",
                "256",
                "--tie-weights",
                "--copy-ctx-key",
                "--tied-output-init",
                "uniform_01",
                *_v2_paths(),
                "--output-dir",
                r"runs\2026-12-03-corpus-v2\a11-tied256-copyctx-s42\checkpoints",
                "--results-dir",
                r"runs\2026-12-03-corpus-v2\a11-tied256-copyctx-s42\results",
            ],
        }
        spec = parse_arm(arm)
        self.assertTrue(spec.copy_ctx_key)
        self.assertFalse(spec.copy_embed_score)
        self.assertFalse(spec.copy_embed_residual)
        self.assertTrue(spec.tied)
        self.assertEqual(spec.mechanism, "copyctx")
        self.assertIn("--copy-ctx-key", spec.train_args)
        self.assertEqual(spec.expected_params, ANCHOR_CTX_KEY)

    def test_contract_rejects_untied_ctx_key(self) -> None:
        arm = {
            "id": "bad-untied-ctx",
            "args": [
                "--variant",
                "both",
                "--seed",
                "42",
                "--copy-ctx-key",
                *_v2_paths(),
                "--output-dir",
                r"runs\tmp\checkpoints",
                "--results-dir",
                r"runs\tmp\results",
            ],
        }
        with self.assertRaises(ArmSpecError) as ctx:
            parse_arm(arm)
        self.assertTrue(any("tie-weights" in p for p in ctx.exception.problems))


class SubsetDenominatorTests(unittest.TestCase):
    def test_oov_targets_enter_only_oov_tier_and_counts_are_consistent(self) -> None:
        sys.path.insert(0, str(_CODE_DIR / "tools"))
        from copy_subset_eval import classify_targets

        UNK = 1
        # target: UNK, low-freq in-vocab, regular in-vocab, low-freq in-vocab, UNK
        target = torch.tensor([UNK, 5, 7, 9, UNK])
        counts = torch.tensor([0, 0, 0, 0, 0, 3, 0, 100, 0, 2])
        masks = classify_targets(target, counts, cutoff=5, unk_id=UNK)

        oov = masks["oov_target"]
        low = masks["low_frequency"]
        in_vocab = masks["in_vocab"]
        regular = masks["regular"]
        all_mask = masks["all"]

        self.assertTrue(torch.equal(all_mask, torch.ones_like(target, dtype=torch.bool)))
        self.assertEqual(int(oov.sum()), 2)
        self.assertEqual(int(low.sum()), 2)
        self.assertEqual(int(in_vocab.sum()), 3)
        self.assertEqual(int(regular.sum()), 1)

        # OOV positions must not leak into the low-frequency denominator.
        self.assertTrue(torch.equal(oov & low, torch.zeros_like(oov)))
        # Tier bookkeeping: all = oov + in-vocab; low and regular tile in-vocab.
        self.assertEqual(int(all_mask.sum()), int(oov.sum()) + int(in_vocab.sum()))
        self.assertEqual(int(in_vocab.sum()), int(low.sum()) + int(regular.sum()))
        self.assertTrue(torch.equal(low | regular, in_vocab))


if __name__ == "__main__":
    unittest.main()
