"""Run baselines and all model variants on the same held-out test sets."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from nwlm.baselines import build_baselines, evaluate_baselines
from nwlm.config import (
    BOOKS_DIR,
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_RESULTS_DIR,
    Config,
)
from nwlm.data import prepare_data, punctuation_ids
from nwlm.training import VARIANT_FLAGS, run_all_variants
from nwlm.utils import ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full comparison experiment")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(VARIANT_FLAGS),
        default=list(VARIANT_FLAGS),
    )
    parser.add_argument("--data-dir", default=str(BOOKS_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--context-len", type=int, default=None)
    parser.add_argument("--min-freq", type=int, default=None)
    parser.add_argument(
        "--attention-view",
        choices=["both", "lexical", "contextual"],
        default=None,
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--early-stop-metric",
        choices=["word", "all"],
        default=None,
        help="Validation loss used for early stopping (default: word).",
    )
    parser.add_argument(
        "--copy-readout",
        action="store_true",
        help="Let M2 read the M1 readout instead of the raw LSTM state.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        results_dir=Path(args.results_dir),
        smoke_test=args.smoke_test,
    )

    overrides = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.patience is not None:
        overrides["patience"] = args.patience
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.context_len is not None:
        overrides["context_len"] = args.context_len
    if args.min_freq is not None:
        overrides["min_freq"] = args.min_freq
    if args.attention_view is not None:
        overrides["attention_view"] = args.attention_view
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.early_stop_metric is not None:
        overrides["early_stop_metric"] = args.early_stop_metric
    if args.copy_readout:
        overrides["copy_reads_readout"] = True
    if args.smoke_test:
        overrides.setdefault("epochs", 1)
        overrides.setdefault("batch_size", 32)
        overrides.setdefault("max_train_tokens", 20_000)
        overrides.setdefault("max_eval_tokens", 5_000)
        overrides.setdefault("patience", 1)
    cfg = replace(cfg, **overrides)

    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.results_dir)

    data = prepare_data(cfg, download=args.download, verbose=True)
    save_json(data.stats, Path(cfg.results_dir) / "data_stats.json")

    unigram, bigram = build_baselines(data.train_segments, data.vocab.vocab_size)
    punct_ids = punctuation_ids(data.vocab)
    baselines = {
        "test_id": evaluate_baselines(
            data.test_id_segments, cfg.context_len, unigram, bigram, punct_ids=punct_ids
        ),
        "test_ood": evaluate_baselines(
            data.test_ood_segments, cfg.context_len, unigram, bigram, punct_ids=punct_ids
        ),
    }
    save_json(baselines, Path(cfg.results_dir) / "baselines.json")
    print("\nBaselines")
    print(f"  Test-ID  unigram PPL {baselines['test_id']['unigram']['perplexity']:.2f} | "
          f"bigram PPL {baselines['test_id']['bigram']['perplexity']:.2f}")
    print(f"  Test-OOD unigram PPL {baselines['test_ood']['unigram']['perplexity']:.2f} | "
          f"bigram PPL {baselines['test_ood']['bigram']['perplexity']:.2f}")

    results = run_all_variants(cfg, data, variants=args.variants, verbose=True)

    summary = {"baselines": baselines, "models": results}
    save_json(summary, Path(cfg.results_dir) / "summary.json")


if __name__ == "__main__":
    main()
