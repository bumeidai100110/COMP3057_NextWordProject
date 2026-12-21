"""Coverage for the rank-distribution statistics helpers.

Exercises competition ranking (including ties), denominator masking (PAD / OOV /
punctuation), and the summary statistics against handcrafted logits. No real
corpus, no GPU, no training.

Run::

    & 'D:\\Anything\\python\\python.exe' -m pytest code/tests/test_rank_stats.py -q
"""

from __future__ import annotations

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
from nwlm.data import (  # noqa: E402
    PAD_ID,
    DataBundle,
    Segment,
    Vocabulary,
    punctuation_ids,  # noqa: E402
)

import rank_stats as entry  # noqa: E402

ITOS = ["<pad>", "<unk>", "a", "b", "c", "d", "."]


def _make_config(tmp_path: Path) -> Config:
    return Config(
        context_len=2,
        embed_dim=8,
        hidden_dim=8,
        num_layers=1,
        batch_size=6,
        num_workers=0,
        dropout=0.0,
        gen_max_len=4,
        gen_top_k=3,
        output_dir=tmp_path / "checkpoints",
        results_dir=tmp_path / "results",
    )


def _make_bundle(cfg: Config) -> DataBundle:
    vocab = Vocabulary.from_itos(ITOS, token_counts=[1] * len(ITOS))
    raw = ["a", "b", "c", "d", "z", "a", ".", "b"]
    ids = vocab.encode(raw)
    segment = Segment(book_id=0, title="synthetic", raw=raw, ids=ids)
    stats = {
        "context_len": cfg.context_len,
        "vocab_size": vocab.vocab_size,
        "splits": {"train": {"tokens": len(ids)}, "val": {"tokens": len(ids)}},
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


class StubModel:
    """Tiny model stand-in returning handcrafted fixed log-probabilities."""

    def __init__(self, log_probs: torch.Tensor) -> None:
        self.log_probs = log_probs

    def eval(self) -> None:
        return None

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.log_probs

    def __call__(self, context: torch.Tensor) -> torch.Tensor:
        return self.forward(context)


def test_competition_rank_basic() -> None:
    scores = torch.tensor([3.0, 1.0, 2.0])
    assert entry.competition_rank(scores, 0) == 1
    assert entry.competition_rank(scores, 1) == 3
    assert entry.competition_rank(scores, 2) == 2


def test_competition_rank_tie_takes_smallest() -> None:
    scores = torch.tensor([2.0, 2.0, 1.0])
    assert entry.competition_rank(scores, 0) == 1
    assert entry.competition_rank(scores, 1) == 1
    assert entry.competition_rank(scores, 2) == 3


def test_target_in_vocab_mask() -> None:
    vocab = Vocabulary.from_itos(ITOS, token_counts=[1] * len(ITOS))
    assert entry.target_in_vocab(2, "a", vocab) is True
    assert entry.target_in_vocab(PAD_ID, "<pad>", vocab) is False
    assert entry.target_in_vocab(1, "z", vocab) is False


def test_summarize_ranks_known_values() -> None:
    stats = entry.summarize_ranks([1, 2, 3, 4])
    assert stats["n"] == 4
    assert stats["median"] == 2.5
    assert stats["p25"] == 1.75
    assert stats["p75"] == 3.25
    assert stats["mrr"] == 0.5208


def test_summarize_ranks_empty() -> None:
    stats = entry.summarize_ranks([])
    assert stats == {"n": 0, "median": None, "p25": None, "p75": None, "mrr": None}


def test_scan_split_excludes_oov_and_punctuation() -> None:
    with tempfile.TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        cfg = _make_config(tmp_path)
        data = _make_bundle(cfg)
        vocab = data.vocab
        punct_ids = punctuation_ids(vocab)
        assert punct_ids == {6}

        # Six rows match the six dataset windows. Handcrafted scores:
        # row0 target c(4) rank1, row1 target d(5) tied rank1,
        # row2 target z OOV excluded, row3 target a(2) rank4,
        # row4 target "." punctuation excluded from word,
        # row5 target b(3) rank1.
        log_probs = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 4.0, 4.0, 4.0, 4.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 5.0, 5.0, 5.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
            ]
        )
        model = StubModel(log_probs)

        ranks = entry.scan_split(model, data, cfg, "id", vocab, punct_ids, torch.device("cpu"))

        assert ranks["overall"] == [1, 1, 4, 1, 1]
        assert ranks["word"] == [1, 1, 4, 1]

        overall = entry.summarize_ranks(ranks["overall"])
        word = entry.summarize_ranks(ranks["word"])
        assert overall["n"] == 5
        assert overall["mrr"] == 0.85
        assert word["n"] == 4
        assert word["mrr"] == 0.8125
