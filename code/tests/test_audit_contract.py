"""Audit-03 contract tests: tying storage, PAD row, parameter counts, init
scale, head equivalence and gradient-path integrity.

All tests run on CPU with a synthetic tiny vocabulary; no real corpus, no GPU,
no training epoch.

Run::

  & 'D:\\Anything\\python\\python.exe' -m pytest code/tests/test_audit_contract.py -q
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.models import build_model  # noqa: E402
from nwlm.data import PAD_ID  # noqa: E402

VOCAB_SIZE = 16
HIDDEN = 8
BATCH = 4
SEQ_LEN = 6


def _cfg(tied: bool, **overrides) -> Config:
    base = dict(
        use_attention=False,
        use_copy=False,
        embed_dim=4,
        hidden_dim=HIDDEN,
        num_layers=2,
        dropout=0.0,
    )
    base.update(overrides)
    return Config(tie_weights=tied, **base)


class TyingStorageContractTests(unittest.TestCase):
    def test_01_tied_output_aliases_embedding_storage(self):
        model = build_model(VOCAB_SIZE, _cfg(tied=True))
        self.assertEqual(
            model.output_weight.data_ptr(),
            model.embedding.weight.data_ptr(),
            "tied head must read the embedding matrix storage directly",
        )
        state_keys = set(model.state_dict().keys())
        self.assertNotIn("output.weight", state_keys)
        self.assertIn("output_bias", state_keys)

    def test_02_pad_row_zero_after_init_and_after_steps(self):
        for tied in (False, True):
            model = build_model(VOCAB_SIZE, _cfg(tied=tied))
            self.assertEqual(
                torch.linalg.norm(model.embedding.weight[PAD_ID]).item(), 0.0
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
            x = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))
            y = torch.randint(0, VOCAB_SIZE, (BATCH,))
            for _ in range(5):
                optimizer.zero_grad(set_to_none=True)
                loss = F.nll_loss(model(x), y)
                loss.backward()
                optimizer.step()
                model.freeze_pad_row()
            self.assertEqual(
                torch.linalg.norm(model.embedding.weight[PAD_ID]).item(), 0.0,
                f"PAD row drifted for tied={tied}",
            )

    def test_03_parameter_counts_match_analytic_formula(self):
        for tied in (False, True):
            model = build_model(VOCAB_SIZE, _cfg(tied=tied))
            E = 4 if not tied else HIDDEN
            H = HIDDEN
            V = VOCAB_SIZE
            LSTM = (
                4 * H * E + 4 * H * H + 2 * 4 * H  # layer 0
                + 4 * H * H + 4 * H * H + 2 * 4 * H  # layer 1
            )
            expected = {"embedding": V * E, "lstm": LSTM}
            if tied:
                expected["output_bias"] = V
            else:
                # Linear weight + its bias both land in the `output` group.
                expected["output"] = V * H + V
            breakdown = model.param_breakdown()
            for group, count in expected.items():
                self.assertEqual(
                    breakdown[group],
                    count,
                    f"tied={tied} group {group}: {breakdown[group]} != {count}",
                )
            total = sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.assertEqual(total, sum(expected.values()))

    def test_04_initial_logit_std_falls_in_switch_band(self):
        torch.manual_seed(42)
        h = torch.randn(BATCH, HIDDEN)

        # Historical default: shared N(0,1) matrix -> inflated logit scale.
        legacy = build_model(VOCAB_SIZE, _cfg(tied=True))
        legacy_logits = F.linear(h, legacy.embedding.weight) + legacy.output_bias
        legacy_std = legacy_logits.std().item()
        self.assertGreater(legacy_std, 2.0)

        # AWD-style U(-0.1, 0.1) init -> sane near-uniform start.
        fixed = build_model(
            VOCAB_SIZE, _cfg(tied=True, tied_output_init="uniform_01")
        )
        fixed_logits = F.linear(h, fixed.embedding.weight) + fixed.output_bias
        fixed_std = fixed_logits.std().item()
        self.assertGreater(fixed_std, 0.05)
        self.assertLess(fixed_std, 0.8)
        self.assertGreater(legacy_std / fixed_std, 5.0)
        probs = F.softmax(fixed_logits, dim=-1)
        self.assertLess(probs.max(dim=-1).values.mean().item(), 0.1)

    def test_08_tied_untied_share_init_scale_band(self):
        """P0-1: C0 (untied@256) and C1 (tied@256) use the same init scheme;
        their initial logit std must sit in one order of magnitude.
        """
        torch.manual_seed(42)
        h = torch.randn(BATCH, HIDDEN)
        tied = build_model(
            VOCAB_SIZE,
            _cfg(tied=True, embed_dim=HIDDEN, tied_output_init="uniform_01"),
        )
        untied = build_model(
            VOCAB_SIZE,
            _cfg(tied=False, embed_dim=HIDDEN, tied_output_init="uniform_01"),
        )
        tied_std = F.linear(h, tied.embedding.weight).std().item()
        untied_std = F.linear(h, untied.output.weight).std().item()
        ratio = max(tied_std, untied_std) / max(min(tied_std, untied_std), 1e-12)
        self.assertTrue(
            0.5 <= ratio <= 2.0,
            f"tied/untied logit-std ratio {ratio:.4f} outside [0.5, 2.0]; "
            f"tied={tied_std:.6f}, untied={untied_std:.6f}",
        )

    def test_09_derived_layers_match_resolved_width(self):
        """P0-2: every readout / copy-head layer consumes the resolved embed width."""
        cfg = _cfg(
            tied=False,
            use_attention=True,
            use_copy=True,
            embed_dim=HIDDEN,
        )
        model = build_model(VOCAB_SIZE, cfg)
        embed = cfg.resolved_embed_dim
        hidden = HIDDEN
        self.assertEqual(model.embedding.embedding_dim, embed)
        self.assertEqual(model.readout.lexical_query.in_features, hidden)
        self.assertEqual(model.readout.lexical_query.out_features, embed)
        self.assertEqual(model.readout.lexical_projection.in_features, embed)
        self.assertEqual(model.readout.lexical_projection.out_features, hidden)
        self.assertEqual(
            model.copy_head.generation_gate[0].in_features, 2 * hidden + embed
        )

    def test_10_audit_switches_default_off(self):
        """P0-1/P0-3: no default drift; historical arms stay on the old path."""
        defaults = Config()
        self.assertEqual(defaults.tied_output_init, "default")
        self.assertFalse(defaults.learnable_logit_scale)
        self.assertFalse(defaults.optimizer_param_groups)
        self.assertFalse(defaults.asgd_exclude_norm_bias)
        self.assertFalse(defaults.zero_copy_pad)

    def test_05_tied_forward_matches_explicit_linear(self):
        model = build_model(VOCAB_SIZE, _cfg(tied=True))
        model.eval()
        x = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))

        log_probs, _ = model.forward_with_aux(x)
        _, _, final_state, _ = model.encode(x)
        expected_logits = (
            F.linear(model.dropout(final_state), model.embedding.weight)
            + model.output_bias
        )
        pad_mask = torch.zeros(expected_logits.size(-1), dtype=torch.bool)
        pad_mask[PAD_ID] = True
        expected_logits = expected_logits.masked_fill(pad_mask, -1e9)
        expected = F.log_softmax(expected_logits, dim=-1)

        self.assertTrue(
            torch.allclose(log_probs, expected, rtol=1e-6, atol=1e-7),
            "tied forward log-probs diverge from explicit linear + bias + mask",
        )

    def test_07_randomized_bptt_slice_keeps_target_alignment(self):
        # Mirror training.py randomized BPTT: the context tail is trimmed, the
        # target stays the true next word after the retained tail.
        ids = torch.arange(50)
        context_len = 32
        bptt_len = 16
        context = ids[:context_len].unsqueeze(0)
        target = ids[context_len]
        trimmed = context[:, context.size(1) - bptt_len:]
        self.assertEqual(trimmed.shape[1], bptt_len)
        self.assertEqual(int(ids[context_len - 1]), int(trimmed[0, -1]))
        self.assertEqual(int(target), int(ids[context_len]))

    def test_06_single_batch_overfit_keeps_gradient_path(self):
        torch.manual_seed(0)
        model = build_model(VOCAB_SIZE, _cfg(tied=True))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        # One fixed, repeating batch; memorising it exercises every gradient path.
        x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]] * BATCH)
        y = torch.tensor([9] * BATCH)
        last_loss = float("inf")
        for _ in range(120):
            optimizer.zero_grad(set_to_none=True)
            log_probs = model(x)
            loss = F.nll_loss(log_probs, y)
            loss.backward()
            optimizer.step()
            last_loss = loss.item()
        self.assertLess(last_loss, 0.1, f"single-batch loss stuck at {last_loss}")
        # The shared embedding must receive a gradient (no silent detach).
        self.assertIsNotNone(model.embedding.weight.grad)
        self.assertGreater(model.embedding.weight.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
