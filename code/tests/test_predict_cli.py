"""CLI smoke for ``predict.py``: a tiny random CPU model, no real checkpoint.

The fixture builds a small random model in a temporary directory, saves a
minimal checkpoint payload, and drives the real ``predict.py`` subprocess. No
trained checkpoint is loaded, no corpus is read, and ``CUDA_VISIBLE_DEVICES``
is cleared so the subprocess stays on CPU.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import Vocabulary  # noqa: E402
from nwlm.generation import generate_text, predict_aux  # noqa: E402
from nwlm.models import build_model  # noqa: E402

ITOS = [
    "<pad>",
    "<unk>",
    "it",
    "is",
    "a",
    "truth",
    "universally",
    "acknowledged",
    "that",
    "casaubon",
    "house",
    "world",
]
PROMPT = "it is a truth universally acknowledged that"


def _cfg() -> Config:
    return Config(
        context_len=8,
        embed_dim=16,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        use_attention=False,
        use_copy=True,
        tie_weights=True,
        gen_max_len=4,
        gen_temperature=0.8,
        gen_top_k=5,
    )


def _build() -> tuple[torch.nn.Module, Vocabulary, Config]:
    cfg = _cfg()
    vocab = Vocabulary.from_itos(ITOS)
    model = build_model(vocab.vocab_size, cfg).to("cpu").float()
    model.eval()
    return model, vocab, cfg


class PredictAuxTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model, self.vocab, self.cfg = _build()

    def test_predict_aux_fields_are_present(self) -> None:
        aux = predict_aux(self.model, self.vocab, PROMPT, self.cfg, torch.device("cpu"))
        self.assertEqual(len(aux["top5"]), 5)
        for item in aux["top5"]:
            self.assertIn("word", item)
            self.assertIsInstance(item["probability"], float)
            self.assertGreaterEqual(item["probability"], 0.0)
            self.assertLessEqual(item["probability"], 1.0)
        self.assertIsInstance(aux["mean_p_generate"], float)
        diagnostic = aux["copy_diagnostic"]
        self.assertIsNotNone(diagnostic)
        for key in ("argmax_position", "surface_token", "decoded_token", "weight"):
            self.assertIn(key, diagnostic)

    def test_seed_makes_sampling_reproducible(self) -> None:
        first = generate_text(
            self.model,
            self.vocab,
            PROMPT,
            self.cfg,
            torch.device("cpu"),
            max_len=4,
            temperature=0.8,
            top_k=5,
            seed=1234,
        )
        second = generate_text(
            self.model,
            self.vocab,
            PROMPT,
            self.cfg,
            torch.device("cpu"),
            max_len=4,
            temperature=0.8,
            top_k=5,
            seed=1234,
        )
        self.assertEqual(first["continuation"], second["continuation"])


class PredictCliSubprocessTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        model, vocab, cfg = _build()
        self.checkpoint = self.root / "tiny.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": cfg.to_resolved_dict(),
                "vocab_itos": vocab.itos,
                "token_counts": vocab.token_counts.tolist(),
            },
            self.checkpoint,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, out_json: Path, seed: int) -> dict:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        completed = subprocess.run(
            [
                sys.executable,
                str(_CODE_DIR / "predict.py"),
                "--checkpoint",
                str(self.checkpoint),
                "--prompt",
                PROMPT,
                "--generate",
                "--device",
                "cpu",
                "--seed",
                str(seed),
                "--max-len",
                "4",
                "--temperature",
                "0.8",
                "--top-k",
                "5",
                "--json",
                str(out_json),
            ],
            cwd=str(_CODE_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(out_json.read_text(encoding="utf-8"))

    def test_json_record_is_complete_and_seed_reproducible(self) -> None:
        first = self._run(self.root / "first.json", 1234)
        second = self._run(self.root / "second.json", 1234)

        self.assertEqual(len(first["top5"]), 5)
        self.assertIn("mean_p_generate", first)
        self.assertIsNotNone(first["copy_diagnostic"])
        self.assertIn("continuation_tokens", first["continuation"])
        self.assertIn("full_text", first["continuation"])
        self.assertIn("command", first)

        self.assertEqual(first["top5"], second["top5"])
        self.assertEqual(
            first["continuation"]["continuation_tokens"],
            second["continuation"]["continuation_tokens"],
        )


if __name__ == "__main__":
    unittest.main()
