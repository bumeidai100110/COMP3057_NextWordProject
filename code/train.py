"""Command-line entry point for training and evaluating one or all variants."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from nwlm.config import (
    BOOKS_DIR,
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_RESULTS_DIR,
    Config,
)
from nwlm.data import prepare_data
from nwlm.training import (
    ResumeCheckpointError,
    train_variant,
    run_all_variants,
)
from nwlm.utils import ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Next-word LSTM experiments")
    parser.add_argument(
        "--variant",
        choices=["basic", "attn", "copy", "both", "all"],
        default="all",
        help="Model variant to train (default: all).",
    )
    parser.add_argument("--data-dir", default=str(BOOKS_DIR), help="Directory containing pg*.txt files.")
    parser.add_argument("--output-dir", default=str(DEFAULT_CHECKPOINT_DIR), help="Checkpoint directory.")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR), help="Metrics directory.")
    parser.add_argument("--download", action="store_true", help="Download missing Gutenberg books.")
    parser.add_argument("--smoke-test", action="store_true", help="Small subset and one epoch.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--context-len", type=int, default=None)
    parser.add_argument("--min-freq", type=int, default=None)
    parser.add_argument(
        "--attention-view",
        choices=["both", "lexical", "contextual"],
        default=None,
        help="M1 ablation: which attention view to use.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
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
    parser.add_argument(
        "--attn-temperature",
        action="store_true",
        help="Learn a per-head temperature for the readout softmax (B1).",
    )
    parser.add_argument(
        "--attn-pos",
        action="store_true",
        help="Add a fixed sinusoidal term to the readout keys (B1).",
    )
    parser.add_argument(
        "--attn-gate-l2",
        type=float,
        default=None,
        help="Penalty weight pulling the fusion gate towards 0.5 (B1).",
    )
    parser.add_argument(
        "--extra-train-ids",
        default=None,
        help="Comma-separated Gutenberg ids appended to the training split only (B3 data arm).",
    )
    parser.add_argument(
        "--extra-data-dir",
        default=None,
        help="Directory holding pg<id>.txt for --extra-train-ids.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Epoch checkpoint to resume training from; continues at epoch+1.",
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
    if args.num_workers is not None:
        overrides["num_workers"] = args.num_workers
    if args.early_stop_metric is not None:
        overrides["early_stop_metric"] = args.early_stop_metric
    if args.copy_readout:
        overrides["copy_reads_readout"] = True
    if args.attn_temperature:
        overrides["attn_temperature"] = True
    if args.attn_pos:
        overrides["attn_pos_encoding"] = True
    if args.attn_gate_l2 is not None:
        overrides["attn_gate_l2"] = args.attn_gate_l2
    if args.extra_train_ids:
        overrides["extra_train_ids"] = [
            int(part) for part in args.extra_train_ids.split(",") if part.strip()
        ]
    if args.extra_data_dir:
        overrides["extra_data_dir"] = Path(args.extra_data_dir)

    if args.smoke_test:
        overrides.setdefault("epochs", 1)
        overrides.setdefault("batch_size", 32)
        overrides.setdefault("max_train_tokens", 20_000)
        overrides.setdefault("max_eval_tokens", 5_000)
        overrides.setdefault("patience", 1)

    if args.resume and args.variant == "all":
        print(
            "[Error] --resume requires an explicit --variant; refusing to resume "
            "all variants.",
            file=sys.stderr,
        )
        sys.exit(2)

    cfg = replace(cfg, **overrides)
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.results_dir)

    data = prepare_data(cfg, download=args.download, verbose=True)
    save_json(data.stats, Path(cfg.results_dir) / "data_stats.json")

    try:
        if args.variant == "all":
            run_all_variants(cfg, data, verbose=True)
        else:
            train_variant(
                cfg,
                data,
                args.variant,
                verbose=True,
                resume_path=args.resume,
            )
    except ResumeCheckpointError as error:
        print(f"[Error] Resume failed closed: {error}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
