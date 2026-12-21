"""Contract tests for the spec-A inter-layer attention arm (``C1_inter_甲``).

Covers:
  * the split two-layer LSTM reproduces a native ``nn.LSTM(num_layers=2)``;
  * flag-off keeps the baseline parameter total with no interlayer group;
  * flag-on adds exactly 131,073 parameters under the ``interlayer`` group;
  * a zero alpha is an exact residual identity, not a near-match by chance;
  * the attention is strictly causal;
  * a non-zero alpha yields a finite loss and live gradients.

All checks run on CPU; threads are capped so probing does not compete with the
training arm sharing this host. No corpus, GPU, training epoch or ``runs/``
write is involved.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.arm_spec import parse_arm  # noqa: E402
from nwlm.config import PROJECT_ROOT, Config  # noqa: E402
from nwlm.models import InterlayerAttention, build_model  # noqa: E402

torch.set_num_threads(2)

EXPECTED_V = 28_181
HIDDEN = 256
BATCH = 4
SEQ_LEN = 8

BASELINE_TIED_TOTAL = 9_479_190
INTERLAYER_TOTAL = 9_610_263
INTERLAYER_GROUP = 131_073


def _base_config(**overrides: object) -> Config:
    base: dict[str, object] = dict(
        tie_weights=True,
        use_attention=True,
        use_copy=True,
        embed_dim=256,
        hidden_dim=HIDDEN,
        num_layers=2,
        dropout=0.0,
        tied_output_init="uniform_01",
    )
    base.update(overrides)
    return Config(**base)


def _fixed_batch() -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    return torch.randint(0, EXPECTED_V, (BATCH, SEQ_LEN), generator=generator)


def _tied_logits(model: nn.Module, context: torch.Tensor) -> torch.Tensor:
    _, _, final_state, _ = model.encode(context)
    logits = F.linear(model.dropout(final_state), model.embedding.weight) + model.output_bias
    return model._mask_pad_column(logits)


def _transfer_native_to_split(off_model: nn.Module, on_model: nn.Module) -> None:
    """Copy the native two-layer weights onto the split single-layer stack."""
    native = off_model.lstm.state_dict()
    on_model.lstm_layer0.load_state_dict(
        {
            "weight_ih_l0": native["weight_ih_l0"],
            "weight_hh_l0": native["weight_hh_l0"],
            "bias_ih_l0": native["bias_ih_l0"],
            "bias_hh_l0": native["bias_hh_l0"],
        }
    )
    on_model.lstm_layer1.load_state_dict(
        {
            "weight_ih_l0": native["weight_ih_l1"],
            "weight_hh_l0": native["weight_hh_l1"],
            "bias_ih_l0": native["bias_ih_l1"],
            "bias_hh_l0": native["bias_hh_l1"],
        }
    )


class SplitStackEquivalenceTests(unittest.TestCase):
    """The split stack must match a native 2-layer LSTM layer for layer."""

    def test_split_layers_match_native_two_layer_lstm_fp64(self) -> None:
        embed, hidden = 32, 24
        native = nn.LSTM(embed, hidden, num_layers=2, dropout=0.0, batch_first=True).double()
        layer0 = nn.LSTM(embed, hidden, num_layers=1, dropout=0.0, batch_first=True).double()
        layer1 = nn.LSTM(hidden, hidden, num_layers=1, dropout=0.0, batch_first=True).double()

        state = native.state_dict()
        layer0.load_state_dict(
            {
                "weight_ih_l0": state["weight_ih_l0"],
                "weight_hh_l0": state["weight_hh_l0"],
                "bias_ih_l0": state["bias_ih_l0"],
                "bias_hh_l0": state["bias_hh_l0"],
            }
        )
        layer1.load_state_dict(
            {
                "weight_ih_l0": state["weight_ih_l1"],
                "weight_hh_l0": state["weight_hh_l1"],
                "bias_ih_l0": state["bias_ih_l1"],
                "bias_hh_l0": state["bias_hh_l1"],
            }
        )

        x = torch.randn(5, 6, embed, dtype=torch.float64)
        native_out, (native_h, _) = native(x)
        h0, _ = layer0(x)
        h1, (h1_n, _) = layer1(h0)

        self.assertTrue(torch.allclose(native_out, h1, atol=1e-6))
        self.assertTrue(torch.allclose(native_h[1], h1_n[0], atol=1e-6))


class OffArmParameterTests(unittest.TestCase):
    """Flag off: baseline anchor and no interlayer parameters anywhere."""

    def test_flag_off_tied_matches_baseline_anchor(self) -> None:
        model = build_model(EXPECTED_V, _base_config())
        model.eval()
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(total, BASELINE_TIED_TOTAL)
        breakdown = model.param_breakdown()
        self.assertEqual(breakdown.get("interlayer", 0), 0)
        self.assertIsNone(model.interlayer)
        state_keys = set(model.state_dict().keys())
        self.assertFalse(any(k.startswith("interlayer.") for k in state_keys))


class OnArmParameterTests(unittest.TestCase):
    """Flag on: the only added parameters are W_K', W_V' and alpha."""

    def test_flag_on_tied_total_and_interlayer_group(self) -> None:
        model = build_model(EXPECTED_V, _base_config(interlayer_attn=True))
        model.eval()
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertEqual(total, INTERLAYER_TOTAL)
        breakdown = model.param_breakdown()
        self.assertEqual(breakdown["interlayer"], INTERLAYER_GROUP)
        # The LSTM ledger must keep the split recurrent weights, not absorb them.
        self.assertEqual(breakdown["lstm"], 1_052_672)
        self.assertEqual(breakdown["other"], 0)

    def test_interlayer_shapes_and_zero_init(self) -> None:
        model = build_model(EXPECTED_V, _base_config(interlayer_attn=True))
        attn = model.interlayer
        self.assertEqual(attn.key_proj.weight.shape, (HIDDEN, HIDDEN))
        self.assertEqual(attn.value_proj.weight.shape, (HIDDEN, HIDDEN))
        self.assertIsNone(attn.key_proj.bias)
        self.assertIsNone(attn.value_proj.bias)
        self.assertEqual(attn.alpha.shape, ())
        self.assertTrue(attn.alpha.requires_grad)
        self.assertTrue(torch.equal(attn.alpha, torch.zeros(())))


class AlphaIdentityTests(unittest.TestCase):
    """alpha = 0 must be a construction-level identity, not a near match."""

    def test_zero_alpha_logits_match_off_arm_cpu_fp32(self) -> None:
        torch.manual_seed(42)
        off = build_model(EXPECTED_V, _base_config())
        torch.manual_seed(42)
        on = build_model(EXPECTED_V, _base_config(interlayer_attn=True))
        _transfer_native_to_split(off, on)
        on.load_state_dict(off.state_dict(), strict=False)

        off.eval()
        on.eval()
        off_logits = _tied_logits(off, _fixed_batch())
        on_logits = _tied_logits(on, _fixed_batch())
        max_diff = (off_logits - on_logits).abs().max().item()
        self.assertLess(max_diff, 1e-5)

    def test_zero_alpha_gates_new_matrix_gradients_to_zero(self) -> None:
        # y = h1 + alpha * attended. At alpha = 0 the residual term vanishes,
        # so dL/dW_K' and dL/dW_V' carry a factor alpha and are exactly zero;
        # dL/dalpha = attended^T * dL/dy can still be non-zero, so the gate
        # itself is reachable even though the matrices are not yet updated.
        on = build_model(EXPECTED_V, _base_config(interlayer_attn=True))
        on.train()
        x = _fixed_batch()
        targets = torch.randint(0, EXPECTED_V, (BATCH,))
        log_probs = on(x)
        loss = F.nll_loss(log_probs, targets)
        loss.backward()

        self.assertIsNotNone(on.interlayer.alpha.grad)
        self.assertEqual(on.interlayer.key_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(on.interlayer.value_proj.weight.grad.abs().sum().item(), 0.0)


class CausalityTests(unittest.TestCase):
    """Position t may only read lower-layer states up to position t."""

    def test_future_lower_states_do_not_change_current_output(self) -> None:
        torch.manual_seed(1)
        module = InterlayerAttention(HIDDEN).eval()
        upper = torch.randn(BATCH, SEQ_LEN, HIDDEN)
        lower = torch.randn(BATCH, SEQ_LEN, HIDDEN)

        out_clean = module(upper, lower)
        lower_tampered = lower.clone()
        t = 4
        lower_tampered[:, t + 1 :, :] = 1e4
        out_tampered = module(upper, lower_tampered)

        self.assertTrue(torch.allclose(out_clean[:, : t + 1], out_tampered[:, : t + 1], atol=1e-6))


class RandomAlphaTrainingTests(unittest.TestCase):
    """A non-zero alpha keeps the loss finite and opens gradient flow."""

    def test_nonzero_alpha_loss_finite_and_grads_flow(self) -> None:
        on = build_model(EXPECTED_V, _base_config(interlayer_attn=True))
        with torch.no_grad():
            on.interlayer.alpha.fill_(0.1)
        on.train()
        x = _fixed_batch()
        targets = torch.randint(0, EXPECTED_V, (BATCH,))

        log_probs = on(x)
        loss = F.nll_loss(log_probs, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        self.assertGreater(on.interlayer.alpha.grad.abs().sum().item(), 0.0)
        self.assertGreater(on.interlayer.key_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(on.interlayer.value_proj.weight.grad.abs().sum().item(), 0.0)


class QueueArmSpecTests(unittest.TestCase):
    """The shipped queue entry declares the spec-A anchor and its flag."""

    QUEUE_PATH = PROJECT_ROOT / "state" / "training_queue.json"

    def test_interlayer_queue_arm_resolves_to_anchor(self) -> None:
        payload = json.loads(self.QUEUE_PATH.read_text(encoding="utf-8"))
        arm = next(a for a in payload["queue"] if a["id"] == "A07_tied256_interlyr_s42")
        spec = parse_arm(arm)
        self.assertEqual(spec.expected_params, INTERLAYER_TOTAL)
        self.assertTrue(spec.tied)
        self.assertEqual(spec.embed_dim, HIDDEN)
        self.assertIn("--interlayer-attn", spec.train_args)


if __name__ == "__main__":
    unittest.main()
