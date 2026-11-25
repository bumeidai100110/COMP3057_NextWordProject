"""Rebuild the data pipeline and emit Stage-1 corpus / vocabulary diagnostics.

This script is measurement only: it never trains a model, never writes into the
canonical run, and never builds morphology tables. Outputs:

  * ``runs/2026-11-26-morph/diagnostics/corpus_vocab.json``
  * ``runs/2026-11-26-morph/diagnostics/vocab_composition.json``

Run with the project interpreter from any working directory:

  & 'D:\\Anything\\python\\python.exe' code\\tools\\build_corpus_diagnostics.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Make ``nwlm`` importable regardless of the current working directory.
# code/tools/build_corpus_diagnostics.py -> parents[1] == code, parents[2] == root
_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import TEST_BOOKS, TRAIN_BOOKS, Config  # noqa: E402
from nwlm.data import (  # noqa: E402
    PUNCT_TOKENS,
    NextWordDataset,
    prepare_data,
)
from nwlm.provenance import collect_provenance  # noqa: E402
from nwlm.utils import ensure_dir, save_json  # noqa: E402

_SPECIAL_TOKENS = ("<pad>", "<unk>")
_REPO_ROOT = _CODE_DIR.parent
_DIAG_DIR = _REPO_ROOT / "runs" / "2026-11-26-morph" / "diagnostics"

# Stage-1 baseline targets recorded from the task brief. Each entry is compared
# against the freshly measured value; mismatches are kept as FAIL rows instead
# of being rounded away.
EXPECTED = {
    "vocab_total_types": 10_622,
    "train_tokens": 983_219,
    "train_word_tokens": 820_151,
    "train_punct_tokens": 163_068,
    "train_punct_ratio": 0.1659,
    "min_freq": 3,
    "context_len": 32,
    "test_id_targets": 122_650,
    "test_ood_oov": 14_709,
    "train_ratio": 0.8,
    "val_ratio": 0.1,
    "test_id_ratio": 0.1,
}

BOUNDARY_WORDS = [
    "left",
    "saw",
    "rose",
    "better",
    "156",
    "lvi",
    "bennet's",
    "happen",
    "happy",
    "go",
    "went",
    "exceedingly",
    "luckiest",
    "retains",
]


def _verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _ratio(part: int, total: int) -> float:
    return part / total if total else 0.0


def build_corpus_report(data, cfg: Config) -> dict:
    """Assemble expected-vs-actual corpus and vocabulary measurements."""
    vocab = data.vocab
    train_tokens = [token for segment in data.train_segments for token in segment.raw]
    train_word = sum(1 for token in train_tokens if token not in PUNCT_TOKENS)
    train_punct = len(train_tokens) - train_word

    checks: list[dict] = []

    def add_check(name: str, expected: object, actual: object, note: str = "") -> None:
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            delta = round(actual - expected, 4)
            ok = abs(actual - expected) <= 1e-9
        else:
            delta = None
            ok = actual == expected
        checks.append(
            {
                "name": name,
                "expected": expected,
                "actual": actual,
                "delta": delta,
                "verdict": _verdict(ok),
                "note": note,
            }
        )

    add_check("vocab_total_types", EXPECTED["vocab_total_types"], vocab.vocab_size)
    add_check("train_tokens", EXPECTED["train_tokens"], len(train_tokens))
    add_check("train_word_tokens", EXPECTED["train_word_tokens"], train_word)
    add_check("train_punct_tokens", EXPECTED["train_punct_tokens"], train_punct)
    add_check(
        "train_punct_ratio",
        EXPECTED["train_punct_ratio"],
        round(_ratio(train_punct, len(train_tokens)), 4),
        "Punctuation share of the training token stream.",
    )
    add_check("min_freq", EXPECTED["min_freq"], cfg.min_freq)
    add_check("context_len", EXPECTED["context_len"], cfg.context_len)

    kept_below_min = [
        token
        for token, count in vocab.counts.items()
        if count < cfg.min_freq and token in vocab.stoi
    ]
    checks.append(
        {
            "name": "min_freq_enforced",
            "expected": [],
            "actual": kept_below_min,
            "delta": None,
            "verdict": _verdict(not kept_below_min),
            "note": "Every type kept in the vocabulary must have train count >= min_freq.",
        }
    )

    # Per-book split bookkeeping, mirroring data._build_segments exactly.
    book_splits: list[dict] = []
    for book in TRAIN_BOOKS:
        train_seg = next(s for s in data.train_segments if s.book_id == book.book_id)
        val_seg = next(s for s in data.val_segments if s.book_id == book.book_id)
        test_id_seg = next(s for s in data.test_id_segments if s.book_id == book.book_id)
        total = len(train_seg.raw) + len(val_seg.raw) + len(test_id_seg.raw)
        book_splits.append(
            {
                "book_id": book.book_id,
                "title": book.title,
                "train_tokens": len(train_seg.raw),
                "val_tokens": len(val_seg.raw),
                "test_id_tokens": len(test_id_seg.raw),
                "raw_total": total,
                "train_ratio": round(len(train_seg.raw) / total, 4),
                "val_ratio": round(len(val_seg.raw) / total, 4),
                "test_id_ratio": round(len(test_id_seg.raw) / total, 4),
            }
        )

    for book in TEST_BOOKS:
        ood_seg = next(s for s in data.test_ood_segments if s.book_id == book.book_id)
        book_splits.append(
            {
                "book_id": book.book_id,
                "title": book.title,
                "test_ood_tokens": len(ood_seg.raw),
            }
        )

    dataset_sizes = {
        split_name: len(NextWordDataset(segments, cfg.context_len))
        for split_name, segments in (
            ("train", data.train_segments),
            ("val", data.val_segments),
            ("test_id", data.test_id_segments),
            ("test_ood", data.test_ood_segments),
        )
    }

    splits = {
        "train": {
            "segments": len(data.train_segments),
            "tokens": sum(len(segment.raw) for segment in data.train_segments),
        },
        "val": {
            "segments": len(data.val_segments),
            "tokens": sum(len(segment.raw) for segment in data.val_segments),
        },
        "test_id": {
            "segments": len(data.test_id_segments),
            "tokens": sum(len(segment.raw) for segment in data.test_id_segments),
        },
        "test_ood": {
            "segments": len(data.test_ood_segments),
            "tokens": sum(len(segment.raw) for segment in data.test_ood_segments),
        },
    }

    add_check("test_id_targets", EXPECTED["test_id_targets"], dataset_sizes["test_id"])
    add_check("test_ood_oov", EXPECTED["test_ood_oov"], data.stats["splits"]["test_ood"]["oov"])

    return {
        "checks": checks,
        "specials": [
            {"token": token, "id": vocab.stoi[token]} for token in _SPECIAL_TOKENS
        ],
        "split_ratios": {
            "train": EXPECTED["train_ratio"],
            "val": EXPECTED["val_ratio"],
            "test_id": EXPECTED["test_id_ratio"],
            "note": "Ratios are fixed by config; each training book is cut 0.8 / 0.1 / 0.1.",
        },
        "splits": splits,
        "segments_per_book": book_splits,
        "dataset_samples": dataset_sizes,
    }


def build_composition_report(data) -> dict:
    """Assemble the vocabulary composition table for the morphology stage."""
    vocab = data.vocab

    punct_types = [token for token in vocab.itos if token in PUNCT_TOKENS]
    special_types = [token for token in vocab.itos if token in _SPECIAL_TOKENS]
    word_types = [
        token
        for token in vocab.itos
        if token not in PUNCT_TOKENS and token not in _SPECIAL_TOKENS
    ]

    digit_tokens = [token for token in vocab.itos if re.fullmatch(r"\d+", token)]
    # Roman set: letters I, V, X, L, C, D, M. Single letters i/v/x are common
    # words and match by construction; the definition is recorded downstream.
    roman_tokens = [
        token for token in vocab.itos if re.fullmatch(r"[ivxlcdm]+", token) and len(token) >= 1
    ]
    apostrophe_tokens = [token for token in vocab.itos if "'" in token]

    boundary: dict[str, dict] = {}
    for word in BOUNDARY_WORDS:
        index = vocab.stoi.get(word)
        frequency = (
            int(vocab.token_counts[index].item()) if index is not None else None
        )
        boundary[word] = {
            "in_vocab": index is not None,
            "id": index,
            "frequency": frequency,
        }

    return {
        "counts": {
            "word_types": len(word_types),
            "punct_types": len(punct_types),
            "special_types": len(special_types),
            "total": vocab.vocab_size,
        },
        "punctuation_ids": {token: vocab.stoi[token] for token in sorted(punct_types)},
        "digit_tokens": {
            "definition": "Vocabulary types matching the regular expression ^\\d+$.",
            "count": len(digit_tokens),
            "examples": digit_tokens[:10],
        },
        "roman_numeral_tokens": {
            "definition": (
                "Vocabulary types matching ^[ivxlcdm]+$ (lowercase Roman-set letters). "
                "Single-letter common words such as i, v, x match by construction."
            ),
            "count": len(roman_tokens),
            "examples": roman_tokens[:10],
        },
        "apostrophe_tokens": {
            "definition": "Vocabulary types containing an apostrophe character.",
            "count": len(apostrophe_tokens),
            "examples": apostrophe_tokens[:10],
        },
        "boundary_words": boundary,
    }


def main() -> int:
    cfg = Config()
    data = prepare_data(cfg, verbose=False)

    provenance = collect_provenance(seed=cfg.seed, device="cuda")
    ensure_dir(_DIAG_DIR)

    corpus_report = build_corpus_report(data, cfg)
    corpus_report["provenance"] = provenance
    save_json(corpus_report, _DIAG_DIR / "corpus_vocab.json")

    composition_report = build_composition_report(data)
    composition_report["provenance"] = provenance
    save_json(composition_report, _DIAG_DIR / "vocab_composition.json")

    print(f"[Diagnostics] Wrote {_DIAG_DIR / 'corpus_vocab.json'}")
    print(f"[Diagnostics] Wrote {_DIAG_DIR / 'vocab_composition.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
