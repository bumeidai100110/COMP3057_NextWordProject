"""Inspect the corpus, vocabulary, OOV rates and baseline performance."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from nwlm.baselines import build_baselines, evaluate_baselines
from nwlm.config import BOOKS_DIR, DEFAULT_RESULTS_DIR, Config
from nwlm.data import prepare_data, punctuation_ids
from nwlm.utils import ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect data and baselines")
    parser.add_argument("--data-dir", default=str(BOOKS_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--context-len", type=int, default=None)
    parser.add_argument("--min-freq", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(data_dir=Path(args.data_dir), results_dir=Path(args.results_dir))
    overrides = {}
    if args.context_len is not None:
        overrides["context_len"] = args.context_len
    if args.min_freq is not None:
        overrides["min_freq"] = args.min_freq
    if args.smoke_test:
        overrides.update(
            {
                "smoke_test": True,
                "max_train_tokens": 20_000,
                "max_eval_tokens": 5_000,
            }
        )
    cfg = replace(cfg, **overrides)
    ensure_dir(cfg.results_dir)

    data = prepare_data(cfg, download=args.download, verbose=True)
    unigram, bigram = build_baselines(data.train_segments, data.vocab.vocab_size)

    splits = {
        "val": data.val_segments,
        "test_id": data.test_id_segments,
        "test_ood": data.test_ood_segments,
    }
    punct_ids = punctuation_ids(data.vocab)
    baseline_results = {
        name: evaluate_baselines(
            segments, cfg.context_len, unigram, bigram, punct_ids=punct_ids
        )
        for name, segments in splits.items()
    }

    inspection = {
        "data": data.stats,
        "baselines": baseline_results,
        "proper_noun_examples": sorted(
            data.vocab.itos[index] for index in data.proper_noun_ids
        )[:100],
    }
    save_json(inspection, Path(cfg.results_dir) / "data_inspection.json")

    print("\nBaselines")
    print(
        f"{'split':<10} {'unigram PPL':>12} {'uni Top-1':>10} {'uni Top-5':>10} "
        f"{'bigram PPL':>12} {'bi Top-1':>10} {'bi Top-5':>10}"
    )
    for name, result in baseline_results.items():
        uni = result["unigram"]
        bi = result["bigram"]
        print(
            f"{name:<10} {uni['perplexity']:>12.2f} {uni['top1']:>10.4f} "
            f"{uni['top5']:>10.4f} {bi['perplexity']:>12.2f} "
            f"{bi['top1']:>10.4f} {bi['top5']:>10.4f}"
        )
    print(f"\nSaved: {Path(cfg.results_dir) / 'data_inspection.json'}")


if __name__ == "__main__":
    main()
