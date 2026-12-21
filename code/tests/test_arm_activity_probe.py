"""CPU-only unit tests for the arm activity probe aggregation helpers.

No corpus, checkpoint, GPU or backward pass is involved; a tiny random model
is built in memory and the probe helpers read its ``forward_with_aux`` output.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.models import build_model  # noqa: E402

import arm_activity_probe as probe  # noqa: E402

VOCAB = 12
HIDDEN = 8
SEQ = 4


def _cfg(**overrides: object) -> Config:
    base: dict[str, object] = dict(
        context_len=SEQ,
        embed_dim=HIDDEN,
        hidden_dim=HIDDEN,
        num_layers=2,
        dropout=0.0,
        attention_heads=2,
        tie_weights=True,
        use_attention=False,
        use_copy=False,
    )
    base.update(overrides)
    return Config(**base)


def _batch() -> torch.Tensor:
    generator = torch.Generator().manual_seed(3)
    return torch.randint(0, VOCAB, (4, SEQ), generator=generator)


class ProbeHelperTests(unittest.TestCase):
    def test_copy_stats_reads_gate_and_attention(self) -> None:
        model = build_model(VOCAB, _cfg(use_copy=True)).to("cpu").float()
        model.eval()
        with torch.no_grad():
            _log_probs, aux = model.forward_with_aux(_batch())
        report = probe.copy_stats(aux)
        self.assertTrue(report["present"])
        self.assertIn("p_gen", report)
        for key in ("mean", "min", "max"):
            self.assertIn(key, report["p_gen"])
        self.assertIn("mean_max_copy_attention", report["copy"])
        self.assertIn("uniform_baseline", report["copy"])

    def test_copy_stats_absent_without_copy_head(self) -> None:
        model = build_model(VOCAB, _cfg()).to("cpu").float()
        model.eval()
        with torch.no_grad():
            _log_probs, aux = model.forward_with_aux(_batch())
        report = probe.copy_stats(aux)
        self.assertFalse(report["present"])

    def test_interlayer_stats_reports_zero_init_alpha(self) -> None:
        model = build_model(VOCAB, _cfg(interlayer_attn=True)).to("cpu").float()
        report = probe.interlayer_stats(model)
        self.assertTrue(report["present"])
        self.assertEqual(report["alpha_abs"]["value"], 0.0)

    def test_interlayer_stats_absent_without_branch(self) -> None:
        model = build_model(VOCAB, _cfg()).to("cpu").float()
        report = probe.interlayer_stats(model)
        self.assertFalse(report["present"])


if __name__ == "__main__":
    unittest.main()
