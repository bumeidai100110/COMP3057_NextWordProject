"""Atomic tests for the pre-evaluation best-state bundle.

Covers:
  * when evaluation raises, the restored best state has already been persisted
    to ``<variant>.pt`` and that bundle reloads;
  * on the normal path the pre-eval and post-eval saves target the same path,
    so only one final ``<variant>.pt`` remains and it carries the final
    metrics-bearing bundle.

Runs on CPU against a synthetic in-memory bundle; no corpus, GPU, lock or
``runs/`` write is involved.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm import training  # noqa: E402
from nwlm.config import Config  # noqa: E402
from nwlm.data import DataBundle, Segment, Vocabulary  # noqa: E402
from nwlm.models import build_model  # noqa: E402

VOCAB_SIZE = 12
HIDDEN = 8
SEQ = 4
BATCH = 4


def _vocab() -> Vocabulary:
    itos = ["<pad>", "<unk>"] + [f"w{i}" for i in range(VOCAB_SIZE - 2)]
    return Vocabulary.from_itos(itos)


def _segment(seed: int) -> Segment:
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB_SIZE, (12,), generator=generator).tolist()
    return Segment(book_id=0, title="synthetic", raw=[f"w{i}" for i in ids], ids=ids)


def _bundle(tmp: Path) -> DataBundle:
    vocab = _vocab()
    segments = [_segment(7), _segment(11)]
    return DataBundle(
        cfg=Config(),
        vocab=vocab,
        train_segments=segments,
        val_segments=segments,
        test_id_segments=segments,
        test_ood_segments=segments,
        proper_noun_ids=set(),
        stats={"vocab_size": VOCAB_SIZE},
        token_counts=torch.zeros(VOCAB_SIZE, dtype=torch.long),
    )


def _cfg(tmp: Path) -> Config:
    return Config(
        context_len=SEQ,
        embed_dim=HIDDEN,
        hidden_dim=HIDDEN,
        num_layers=1,
        dropout=0.0,
        attention_heads=2,
        batch_size=BATCH,
        lr=5e-4,
        weight_decay=1e-4,
        epochs=1,
        patience=4,
        grad_clip=5.0,
        seed=42,
        num_workers=0,
        early_stop_metric="all",
        tie_weights=True,
        use_attention=False,
        use_copy=False,
        output_dir=tmp / "checkpoints",
        results_dir=tmp / "results",
    )


def _run_patches(evaluated):
    if callable(evaluated):
        evaluator = evaluated
    else:
        evaluator = lambda *a, **k: evaluated  # noqa: E731
    return [
        patch.object(training, "get_device", lambda: torch.device("cpu")),
        patch.object(
            training,
            "collect_manifest",
            lambda cfg, model, variant: {
                "config": cfg.to_resolved_dict(),
                "parameters": {},
                "toolchain": {},
            },
        ),
        patch.object(training, "attach_snapshot_extras", lambda *a, **k: None),
        patch.object(training, "evaluate_variant", evaluator),
    ]


class EarlyBundleTests(unittest.TestCase):
    def test_eval_exception_leaves_loadable_bundle(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        cfg = _cfg(tmp)
        data = _bundle(tmp)

        def boom(*_args, **_kwargs):
            raise RuntimeError("eval exploded after early save")

        patches = _run_patches(boom)
        for p in patches:
            p.start()
        try:
            with self.assertRaises(RuntimeError):
                training.train_variant(cfg, data, "basic", verbose=False)
        finally:
            for p in patches:
                p.stop()

        bundle_path = cfg.output_dir / "basic.pt"
        self.assertTrue(bundle_path.exists())
        payload = torch.load(bundle_path, map_location="cpu", weights_only=False)
        for key in ("model_state_dict", "config", "vocab_itos", "token_counts"):
            self.assertIn(key, payload)

        model = build_model(VOCAB_SIZE, cfg)
        model.load_state_dict(payload["model_state_dict"])

    def test_normal_path_keeps_one_final_bundle(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        cfg = _cfg(tmp)
        data = _bundle(tmp)
        evaluated = {
            "test_id": {},
            "test_ood": {},
            "copy_oov": {"n": 0},
            "copy_diagnostics": {},
            "generation": {},
            "generation_examples": [],
        }

        patches = _run_patches(evaluated)
        for p in patches:
            p.start()
        try:
            metrics = training.train_variant(cfg, data, "basic", verbose=False)
        finally:
            for p in patches:
                p.stop()

        bundle_files = [p for p in cfg.output_dir.iterdir() if p.name == "basic.pt"]
        tmp_files = list(cfg.output_dir.glob("*.tmp"))
        self.assertEqual(len(bundle_files), 1)
        self.assertEqual(tmp_files, [])

        payload = torch.load(bundle_files[0], map_location="cpu", weights_only=False)
        self.assertIsNotNone(payload["metrics"])
        self.assertEqual(payload["metrics"]["variant"], "basic")
        self.assertEqual(metrics["variant"], "basic")


if __name__ == "__main__":
    unittest.main()
