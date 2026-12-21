"""Contract tests for the A1 weight-tying architecture.

Covers:
  * the output projection reads the same storage as the embedding matrix
    (``data_ptr`` equality, no adaptation Linear inserted);
  * the tied head learns only a vocabulary bias;
  * the PAD embedding row stays exactly zero after an optimiser step;
  * a legacy state dict carrying the old ``output.weight`` key loads without
    failing closed;
  * the reported parameter count is printed and is finite and positive.

Standalone: runs under ``python -m pytest`` and directly with the project
interpreter; no GPU or real corpus required.

Run::

  & 'D:\\Anything\\python\\python.exe' -m pytest code/tests/test_weight_tying.py -q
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

from nwlm.config import Config  # noqa: E402
from nwlm.models import build_model  # noqa: E402
from nwlm.data import PAD_ID  # noqa: E402


VOCAB_SIZE = 16
HIDDEN = 8
BATCH = 4
SEQ_LEN = 6


def _tied_config() -> Config:
    return Config(
        tie_weights=True,
        use_attention=False,
        use_copy=False,
        embed_dim=128,
        hidden_dim=HIDDEN,
        num_layers=1,
        dropout=0.0,
    )


class WeightTyingContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = _tied_config()
        self.model = build_model(VOCAB_SIZE, self.cfg)

    def test_output_weight_shares_embedding_storage(self):
        self.assertEqual(
            self.model.output_weight.data_ptr(),
            self.model.embedding.weight.data_ptr(),
            "output projection must alias the embedding matrix storage",
        )

    def test_no_adaptation_linear_is_inserted(self):
        state_keys = set(self.model.state_dict().keys())
        self.assertNotIn("output.weight", state_keys)
        self.assertNotIn("output.bias", state_keys)
        self.assertIn("output_bias", state_keys)
        # The tied branch must not own a second vocab-sized matrix.
        self.assertFalse(hasattr(self.model, "output"))

    def test_embedding_width_aligns_to_hidden(self):
        self.assertEqual(self.model.embedding.weight.shape[1], HIDDEN)

    def test_parameter_count_is_reported_and_positive(self):
        total = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[tying] tied model parameters: {total:,}")
        self.assertGreater(total, 0)
        # The embedding matrix is the only vocab-sized weight; no duplicated head.
        self.assertEqual(self.model.embedding.weight.numel(), VOCAB_SIZE * HIDDEN)

    def test_pad_row_stays_zero_after_step(self):
        torch.manual_seed(0)
        x = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))
        y = torch.randint(0, VOCAB_SIZE, (BATCH,))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=5e-4)
        log_probs = self.model(x)
        loss = F.nll_loss(log_probs, y)
        loss.backward()
        optimizer.step()
        self.model.freeze_pad_row()
        pad_row = self.model.embedding.weight[PAD_ID]
        self.assertEqual(torch.linalg.norm(pad_row).item(), 0.0)

    def test_pad_column_mask_is_applied(self):
        self.model.eval()
        x = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))
        logits = F.linear(self.model.dropout(self.model.encode(x)[2]),
                          self.model.embedding.weight) + self.model.output_bias
        masked = self.model._mask_pad_column(logits)
        self.assertTrue(torch.all(masked[:, PAD_ID] == -1e9))

    def test_legacy_checkpoint_output_weight_key_loads(self):
        # Simulate an old-architecture state dict that carries ``output.weight``.
        legacy_state = self.model.state_dict()
        legacy_state["output.weight"] = torch.zeros(VOCAB_SIZE, HIDDEN)
        fresh = build_model(VOCAB_SIZE, self.cfg)
        missing, unexpected = fresh.load_state_dict(legacy_state, strict=False)
        self.assertIn("output.weight", unexpected)
        # New tied keys are present in the fresh model; nothing required is missing.
        self.assertNotIn("output_bias", missing)


if __name__ == "__main__":
    unittest.main()
