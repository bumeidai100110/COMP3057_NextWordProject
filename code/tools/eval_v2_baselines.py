"""Evaluate SmoothedUnigram and InterpolatedBigram baselines on the v2 contract.

Runs pure CPU n-gram counting on:
1. The v2 half-corpus subset (21 books, ~4.25M tokens) used by A01-A19.
2. Optionally the full 38-book v2 training pool (~8.26M tokens) as a scaling reference.

Evaluates against the exact v2 Test-ID (38 books' last 10%, n=824,923) and
Test-OOD (books 145 & 153, n=554,203) splits with identical context_len=32,
vocab_mf4.json, and min_freq=4.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.baselines import build_baselines, evaluate_baselines  # noqa: E402
from nwlm.config import Config, PROJECT_ROOT  # noqa: E402
from nwlm.data import prepare_data_v2, punctuation_ids  # noqa: E402
from nwlm.utils import Stopwatch, save_json  # noqa: E402


def _eval_one(
    label: str,
    subset_file: Path | None,
    manifest_file: Path,
    vocab_file: Path,
) -> dict:
    cfg = Config(
        corpus_manifest=manifest_file,
        subset_file=subset_file,
        vocab_file=vocab_file,
        context_len=32,
        min_freq=4,
    )
    with Stopwatch() as timer:
        data = prepare_data_v2(cfg, verbose=False)
        unigram, bigram = build_baselines(data.train_segments, data.vocab.vocab_size)
        punct = punctuation_ids(data.vocab)
        test_id = evaluate_baselines(
            data.test_id_segments, cfg.context_len, unigram, bigram, punct
        )
        test_ood = evaluate_baselines(
            data.test_ood_segments, cfg.context_len, unigram, bigram, punct
        )
    return {
        "label": label,
        "elapsed_seconds": round(timer.elapsed, 3),
        "subset_file": str(subset_file.relative_to(PROJECT_ROOT).as_posix()) if subset_file else None,
        "corpus_manifest": str(manifest_file.relative_to(PROJECT_ROOT).as_posix()),
        "vocab_file": str(vocab_file.relative_to(PROJECT_ROOT).as_posix()),
        "vocab_size": data.vocab.vocab_size,
        "train_tokens": sum(len(s.ids) for s in data.train_segments),
        "test_id": test_id,
        "test_ood": test_ood,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate v2 Unigram and Bigram baselines.")
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "runs" / "2026-12-08-v2-baselines" / "results" / "baselines_v2.json"),
    )
    parser.add_argument("--skip-full", action="store_true")
    args = parser.parse_args()

    manifest = PROJECT_ROOT / "data" / "corpus" / "manifest_v2.json"
    vocab = PROJECT_ROOT / "data" / "corpus" / "vocab_mf4.json"
    subset = PROJECT_ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"

    half_res = _eval_one("v2_half_corpus_s42", subset, manifest, vocab)
    payload: dict = {"half_corpus": half_res}
    if not args.skip_full:
        payload["full_corpus_38books"] = _eval_one("v2_full_38books", None, manifest, vocab)

    out_path = Path(args.out)
    save_json(payload, out_path)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
