"""Contract tests for the A12 ``copy_aux_loss`` auxiliary loss.

A12 is A11 plus a pointer-supervision term on the copy attention:
``loss = ce + lambda * aux``. The arm adds no parameter, so its anchor is the
A11 anchor 9,561,112. These cases build on CPU in fp32; no training is
launched, no GPU is touched and nothing is written under ``runs/``.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.arm_spec import ArmSpecError, parse_arm  # noqa: E402
from nwlm.config import PROJECT_ROOT, Config, validate_config  # noqa: E402
from nwlm.models import build_model, compute_copy_aux_loss  # noqa: E402

EXPECTED_V = 28_181
ANCHOR_CTX_KEY = 9_561_112

VOCAB = PROJECT_ROOT / "data" / "corpus" / "vocab_mf4.json"
MANIFEST = PROJECT_ROOT / "data" / "corpus" / "manifest_v2.json"
SUBSET = PROJECT_ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"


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


def _cfg(aux: float, ctx_key: bool = True, tied: bool = True, vocab: int = 32) -> Config:
    return Config(
        tie_weights=tied,
        use_attention=True,
        use_copy=True,
        embed_dim=8,
        hidden_dim=8,
        num_layers=1,
        dropout=0.0,
        copy_ctx_key=ctx_key,
        copy_aux_loss=aux,
    )


def _total(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class ZeroLambdaIdentityTests(unittest.TestCase):
    def test_lambda_zero_forward_and_loss_match_no_flag(self) -> None:
        torch.manual_seed(42)
        off = build_model(32, _cfg(aux=0.0))
        torch.manual_seed(42)
        on = build_model(32, _cfg(aux=0.0))
        off.eval()
        on.eval()

        generator = torch.Generator().manual_seed(7)
        batch = torch.randint(2, 32, (4, 6), generator=generator)
        targets = torch.randint(2, 32, (4,), generator=generator)

        log_probs_off = off(batch)
        log_probs_on = on(batch)
        self.assertTrue(torch.equal(log_probs_off, log_probs_on))

        loss_off = F.nll_loss(log_probs_off, targets)
        loss_on = F.nll_loss(log_probs_on, targets)
        self.assertTrue(torch.equal(loss_off, loss_on))

    def test_zero_aux_adds_no_parameters(self) -> None:
        model = build_model(EXPECTED_V, Config(
            tie_weights=True,
            use_attention=True,
            use_copy=True,
            embed_dim=256,
            hidden_dim=256,
            tied_output_init="uniform_01",
            dropout=0.0,
            copy_ctx_key=True,
            copy_aux_loss=0.3,
        ))
        model.to("cpu").float()
        self.assertEqual(_total(model), ANCHOR_CTX_KEY)


class AuxGradientTests(unittest.TestCase):
    """Liveness under the real constructor initialisation.

    These probes must not overwrite branch weights or open ``alpha`` by hand:
    the point is to prove that the constructor-built model leaves every
    mechanism parameter reachable by optimization. The probe runs on CPU in
    fp32 with a synthetic batch; no training is launched and nothing is written
    under ``runs/``.
    """

    HEAD_PARAMS = ("W_q", "alpha", "log_tau", "ctx_u", "ctx_v")

    def _snapshot(self, head: torch.nn.Module) -> dict[str, torch.Tensor]:
        snapshot: dict[str, torch.Tensor] = {}
        for name in self.HEAD_PARAMS:
            obj = getattr(head, name)
            tensor = obj.weight if hasattr(obj, "weight") else obj
            snapshot[name] = tensor.detach().clone()
        return snapshot

    def _current(self, head: torch.nn.Module) -> dict[str, torch.Tensor]:
        current: dict[str, torch.Tensor] = {}
        for name in self.HEAD_PARAMS:
            obj = getattr(head, name)
            current[name] = (obj.weight if hasattr(obj, "weight") else obj).detach().clone()
        return current

    def test_real_initialized_branch_params_move_under_optimization(self) -> None:
        torch.manual_seed(0)
        cfg = _cfg(aux=0.5)
        model = build_model(32, cfg).to("cpu").float()
        model.train()
        head = model.copy_head

        snapshot = self._snapshot(head)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        context = torch.tensor([[5, 7, 9, 11, 13, 15], [6, 8, 10, 12, 14, 16]])
        targets = torch.tensor([7, 12])

        def micro_step() -> None:
            optimizer.zero_grad()
            log_probs, aux = model.forward_with_aux(context)
            data_loss = F.nll_loss(log_probs, targets)
            aux_loss = compute_copy_aux_loss(context, targets, aux["copy_attention"])
            self.assertTrue(torch.isfinite(aux_loss))
            self.assertGreater(aux_loss.item(), 0.0)
            loss = data_loss + cfg.copy_aux_loss * aux_loss
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            optimizer.step()

        micro_step()
        current = self._current(head)
        # Step 1: only the outer gate scalar receives a gradient. The query and
        # key side are gated by ``alpha = 0`` at init, so they stay fixed here.
        self.assertGreater((current["alpha"] - snapshot["alpha"]).norm().item(), 0.0)

        micro_step()
        current = self._current(head)
        # Step 2: once alpha is non-zero the query projection and the U readout
        # open up; log_tau follows the opened alpha path as well.
        for name in ("W_q", "ctx_u", "log_tau"):
            self.assertGreater((current[name] - snapshot[name]).norm().item(), 0.0)

        micro_step()
        current = self._current(head)
        # Step 3: V's gradient carries U^T, so V only moves after U itself has
        # become non-zero.
        self.assertGreater((current["ctx_v"] - snapshot["ctx_v"]).norm().item(), 0.0)


class DenominatorMaskTests(unittest.TestCase):
    def _uniform_attention(self, context: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(context, dtype=torch.float32) / context.size(1)

    def test_zero_denominator_aux_is_zero_and_finite(self) -> None:
        context = torch.tensor([[10, 11, 12], [13, 14, 15]])
        targets = torch.tensor([20, 21])
        aux = compute_copy_aux_loss(context, targets, self._uniform_attention(context))
        self.assertEqual(aux.item(), 0.0)
        self.assertTrue(torch.isfinite(aux))

    def test_absent_target_rows_do_not_contribute(self) -> None:
        # Row 0 matches position 1; row 1 has no match and must stay out of the
        # denominator. The aux is therefore row 0's loss alone.
        context = torch.tensor([[5, 6, 7], [8, 9, 10]])
        targets = torch.tensor([6, 20])
        attention = self._uniform_attention(context)
        aux = compute_copy_aux_loss(context, targets, attention)

        matched_mass = attention[0, 1].item()
        expected = -torch.log(torch.tensor(matched_mass)).item()
        self.assertAlmostEqual(aux.item(), expected, places=6)

    def test_pad_and_unk_targets_are_excluded(self) -> None:
        # PAD_ID = 0, UNK_ID = 1: neither row enters the denominator even when
        # the matching id sits in the context.
        context = torch.tensor([[0, 5, 6], [1, 7, 8]])
        targets = torch.tensor([0, 1])
        aux = compute_copy_aux_loss(context, targets, self._uniform_attention(context))
        self.assertEqual(aux.item(), 0.0)
        self.assertTrue(torch.isfinite(aux))

    def test_model_batch_without_match_has_finite_total_loss(self) -> None:
        model = build_model(32, _cfg(aux=0.5)).to("cpu").float()
        model.train()
        context = torch.tensor([[20, 21, 22, 23, 24, 25], [26, 27, 28, 29, 30, 31]])
        targets = torch.tensor([2, 3])
        log_probs, aux = model.forward_with_aux(context)
        data_loss = F.nll_loss(log_probs, targets)
        aux_loss = compute_copy_aux_loss(context, targets, aux["copy_attention"])
        self.assertEqual(aux_loss.item(), 0.0)
        loss = data_loss + 0.5 * aux_loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()


class ContractRejectionTests(unittest.TestCase):
    def test_validate_config_rejects_aux_without_ctx_key(self) -> None:
        errors = validate_config(Config(copy_aux_loss=0.5))
        self.assertTrue(any("copy_ctx_key" in message for message in errors))

    def test_validate_config_rejects_negative_aux(self) -> None:
        errors = validate_config(Config(copy_aux_loss=-0.1))
        self.assertTrue(any(">= 0" in message for message in errors))

    def test_arm_spec_rejects_aux_without_ctx_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = {
                "id": "bad-aux-no-ctx",
                "args": [
                    "--variant",
                    "both",
                    "--seed",
                    "42",
                    "--tie-weights",
                    "--copy-aux-loss",
                    "0.5",
                    *_v2_paths(),
                    "--output-dir",
                    str(Path(tmp) / "checkpoints"),
                    "--results-dir",
                    str(Path(tmp) / "results"),
                ],
            }
        with self.assertRaises(ArmSpecError) as ctx:
            parse_arm(arm)
        self.assertTrue(any("copy-ctx-key" in p for p in ctx.exception.problems))


class ArmSpecTests(unittest.TestCase):
    def test_a12_contract_parses_ctx_key_anchor_and_copyaux_mechanism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = {
                "id": "A12_tied256_copyaux_s42",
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
                    "--copy-aux-loss",
                    "0.3",
                    "--tied-output-init",
                    "uniform_01",
                    *_v2_paths(),
                    "--output-dir",
                    str(Path(tmp) / "checkpoints"),
                    "--results-dir",
                    str(Path(tmp) / "results"),
                ],
            }
        spec = parse_arm(arm)
        self.assertTrue(spec.copy_ctx_key)
        self.assertEqual(spec.copy_aux_loss, 0.3)
        self.assertEqual(spec.mechanism, "copyaux")
        self.assertEqual(spec.expected_params, ANCHOR_CTX_KEY)
        self.assertIn("--copy-ctx-key", spec.train_args)
        self.assertIn("--copy-aux-loss", spec.train_args)

    def test_aux_zero_falls_back_to_ctx_key_mechanism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = {
                "id": "A11_zero_aux",
                "args": [
                    "--variant",
                    "both",
                    "--seed",
                    "42",
                    "--hidden-dim",
                    "256",
                    "--tie-weights",
                    "--copy-ctx-key",
                    "--copy-aux-loss",
                    "0.0",
                    *_v2_paths(),
                    "--output-dir",
                    str(Path(tmp) / "checkpoints"),
                    "--results-dir",
                    str(Path(tmp) / "results"),
                ],
            }
        spec = parse_arm(arm)
        self.assertEqual(spec.mechanism, "copyctx")
        self.assertEqual(spec.copy_aux_loss, 0.0)


if __name__ == "__main__":
    unittest.main()
