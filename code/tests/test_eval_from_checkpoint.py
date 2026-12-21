"""Coverage for the checkpoint-only evaluation backfill entry.

Exercises ``eval_from_checkpoint.run_evaluation`` against a synthetic tiny
checkpoint and bundle: no real corpus, no GPU, no training. The first run must
produce the same metrics schema an arm writes at the end of training; the
second run must skip without rewriting the file.

Run::

  & 'D:\\Anything\\python\\python.exe' -m pytest code/tests/test_eval_from_checkpoint.py -q
"""

from __future__ import annotations

import copy
import math
import sys
import tempfile
from pathlib import Path

import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import DataBundle, Segment, Vocabulary  # noqa: E402
from nwlm.models import build_model  # noqa: E402

import eval_from_checkpoint as entry  # noqa: E402


EXPECTED_TOP_LEVEL = {
    "variant",
    "config",
    "parameters",
    "best_val_loss",
    "best_val_metric",
    "asgd_trigger_epoch",
    "paused",
    "test_id",
    "test_ood",
    "copy_oov",
    "copy_diagnostics",
    "generation",
    "generation_examples",
    "data",
}
EXPECTED_METRIC_KEYS = {
    "n",
    "loss",
    "perplexity",
    "top1",
    "top5",
    "subsets",
    "mention_positions",
}

ITOS = ["<pad>", "<unk>", "a", "b", "c", "d", "e"]


def _make_config(tmp_path: Path) -> Config:
    return Config(
        context_len=4,
        embed_dim=8,
        hidden_dim=8,
        num_layers=1,
        batch_size=4,
        num_workers=0,
        dropout=0.0,
        gen_max_len=4,
        gen_top_k=3,
        output_dir=tmp_path / "checkpoints",
        results_dir=tmp_path / "results",
    )


def _make_bundle(cfg: Config) -> DataBundle:
    vocab = Vocabulary.from_itos(ITOS, token_counts=[1] * len(ITOS))
    raw = ["a", "b", "c", "d", "e"] * 16
    ids = vocab.encode(raw)
    segment = Segment(book_id=0, title="synthetic", raw=raw, ids=ids)
    stats = {
        "context_len": cfg.context_len,
        "vocab_size": vocab.vocab_size,
        "splits": {
            "train": {"tokens": len(ids)},
            "val": {"tokens": len(ids)},
            "test_id": {"tokens": len(ids)},
            "test_ood": {"tokens": len(ids)},
        },
    }
    return DataBundle(
        cfg=cfg,
        vocab=vocab,
        train_segments=[segment],
        val_segments=[segment],
        test_id_segments=[segment],
        test_ood_segments=[segment],
        proper_noun_ids=set(),
        stats=stats,
        token_counts=vocab.token_counts,
    )


def _save_checkpoint(run_dir: Path, cfg: Config, bundle: DataBundle) -> Path:
    torch.manual_seed(0)
    model = build_model(bundle.vocab.vocab_size, cfg)
    state = copy.deepcopy(model.state_dict())
    payload = {
        "schema_version": 1,
        "variant": "basic",
        "epoch": 1,
        "model_state_dict": state,
        "best_state_dict": copy.deepcopy(state),
        "best_val_loss": 2.125,
        "history": [{"epoch": 1, "train_loss": 2.2, "val_loss": 2.125}],
        "config": cfg.to_resolved_dict(),
    }
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / "epoch_01.pt"
    torch.save(payload, path)
    return path


def _check_metric_block(block: dict) -> None:
    assert EXPECTED_METRIC_KEYS <= set(block)
    assert block["n"] > 0
    assert math.isfinite(block["perplexity"]) and block["perplexity"] > 0.0
    assert 0.0 <= block["top1"] <= 1.0
    assert 0.0 <= block["top5"] <= 1.0


def test_metrics_produced_from_checkpoint() -> None:
    with tempfile.TemporaryDirectory() as directory:
        run_dir = Path(directory)
        cfg = _make_config(run_dir)
        bundle = _make_bundle(cfg)
        _save_checkpoint(run_dir, cfg, bundle)

        metrics = entry.run_evaluation(
            run_dir, data=bundle, write_finished=False, verbose=False
        )

        metrics_path = run_dir / "results" / "both_metrics.json"
        assert metrics_path.exists()
        assert EXPECTED_TOP_LEVEL == set(metrics)
        assert metrics["variant"] == "basic"
        assert metrics["best_val_loss"] == 2.125
        assert metrics["best_val_metric"] == cfg.early_stop_metric
        assert metrics["asgd_trigger_epoch"] is None
        assert metrics["paused"] is False
        assert metrics["copy_oov"] == {"n": 0}
        assert metrics["copy_diagnostics"] == {}

        _check_metric_block(metrics["test_id"])
        _check_metric_block(metrics["test_ood"])
        assert metrics["generation_examples"]
        assert "mean_length" in metrics["generation"]


def test_run_evaluation_is_idempotent() -> None:
    with tempfile.TemporaryDirectory() as directory:
        run_dir = Path(directory)
        cfg = _make_config(run_dir)
        bundle = _make_bundle(cfg)
        _save_checkpoint(run_dir, cfg, bundle)

        entry.run_evaluation(run_dir, data=bundle, write_finished=False, verbose=False)
        metrics_path = run_dir / "results" / "both_metrics.json"
        first = metrics_path.stat()

        metrics_again = entry.run_evaluation(
            run_dir, data=bundle, write_finished=False, verbose=False
        )

        second = metrics_path.stat()
        assert second.st_mtime_ns == first.st_mtime_ns
        assert metrics_again["best_val_loss"] == 2.125
