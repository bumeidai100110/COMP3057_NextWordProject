"""Command-line entry point for training and evaluating one or all variants."""

from __future__ import annotations

import argparse
import os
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
from nwlm.provenance import collect_snapshot, config_paths_outside_tree
from nwlm.runtime_lock import check_startup_blockers
from nwlm.training import (
    ResumeCheckpointError,
    run_all_variants,
    train_variant,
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
    parser.add_argument(
        "--data-dir", default=str(BOOKS_DIR), help="Directory containing pg*.txt files."
    )
    parser.add_argument(
        "--output-dir", default=str(DEFAULT_CHECKPOINT_DIR), help="Checkpoint directory."
    )
    parser.add_argument(
        "--results-dir", default=str(DEFAULT_RESULTS_DIR), help="Metrics directory."
    )
    parser.add_argument("--download", action="store_true", help="Download missing Gutenberg books.")
    parser.add_argument("--smoke-test", action="store_true", help="Small subset and one epoch.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--context-len", type=int, default=None)
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=None,
        help="Override the embedding width (embed_dim). Default leaves the Config default.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        help="Override the LSTM hidden width (hidden_dim). Default leaves the Config default.",
    )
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
    parser.add_argument(
        "--tie-weights",
        action="store_true",
        help="A1: tie the output projection to the embedding matrix.",
    )
    parser.add_argument(
        "--weight-drop",
        type=float,
        default=None,
        help="A2: DropConnect probability on recurrent weight_hh matrices.",
    )
    parser.add_argument(
        "--embedding-dropout",
        type=float,
        default=None,
        help="A2: dropout applied on the embedding output.",
    )
    parser.add_argument(
        "--variational-dropout",
        type=float,
        default=None,
        help="A2: one dropout mask shared across the time axis.",
    )
    parser.add_argument(
        "--nt-asgd",
        action="store_true",
        help="A2: switch to ASGD on the non-monotonic trigger.",
    )
    parser.add_argument(
        "--randomized-bptt",
        action="store_true",
        help="A2: random truncated BPTT length per batch.",
    )
    parser.add_argument(
        "--doc-mixture",
        action="store_true",
        help="A3: deeply-contextualised layer-wise output mixture.",
    )
    parser.add_argument(
        "--ar-weight",
        type=float,
        default=None,
        help="A2: activation regularization (AR) weight.",
    )
    parser.add_argument(
        "--tar-weight",
        type=float,
        default=None,
        help="A2: temporal activation regularization (TAR) weight.",
    )
    parser.add_argument(
        "--tied-output-init",
        choices=["default", "uniform_01"],
        default=None,
        help="Audit P0-1: head initialization scheme. uniform_01 applies U(-0.1, 0.1) "
        "to both tied and untied heads; default keeps the historical N(0,1) path.",
    )
    parser.add_argument(
        "--learnable-logit-scale",
        action="store_true",
        help="Audit P0-1: learnable scalar logit temperature on the tied head. Off by default.",
    )
    parser.add_argument(
        "--optimizer-param-groups",
        action="store_true",
        help="Audit P0-3: split optimizer into decay / no-decay groups (bias and LN excluded).",
    )
    parser.add_argument(
        "--asgd-exclude-norm-bias",
        action="store_true",
        help="Audit P0-3: ASGD running average excludes bias and LayerNorm parameters.",
    )
    parser.add_argument(
        "--zero-copy-pad",
        action="store_true",
        help="Audit P0-3: zero copy probability mass on the PAD vocabulary column.",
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
    if args.embed_dim is not None:
        overrides["embed_dim"] = args.embed_dim
    if args.hidden_dim is not None:
        overrides["hidden_dim"] = args.hidden_dim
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
    if args.tie_weights:
        overrides["tie_weights"] = True
    if args.weight_drop is not None:
        overrides["weight_drop"] = args.weight_drop
    if args.embedding_dropout is not None:
        overrides["embedding_dropout"] = args.embedding_dropout
    if args.variational_dropout is not None:
        overrides["variational_dropout"] = args.variational_dropout
    if args.nt_asgd:
        overrides["nt_asgd"] = True
    if args.randomized_bptt:
        overrides["randomized_bptt"] = True
    if args.doc_mixture:
        overrides["doc_mixture"] = True
    if args.ar_weight is not None:
        overrides["ar_weight"] = args.ar_weight
    if args.tar_weight is not None:
        overrides["tar_weight"] = args.tar_weight
    if args.tied_output_init is not None:
        overrides["tied_output_init"] = args.tied_output_init
    if args.learnable_logit_scale:
        overrides["learnable_logit_scale"] = True
    if args.optimizer_param_groups:
        overrides["optimizer_param_groups"] = True
    if args.asgd_exclude_norm_bias:
        overrides["asgd_exclude_norm_bias"] = True
    if args.zero_copy_pad:
        overrides["zero_copy_pad"] = True

    if args.smoke_test:
        overrides.setdefault("epochs", 1)
        overrides.setdefault("batch_size", 32)
        overrides.setdefault("max_train_tokens", 20_000)
        overrides.setdefault("max_eval_tokens", 5_000)
        overrides.setdefault("patience", 1)

    if args.resume and args.variant == "all":
        print(
            "[Error] --resume requires an explicit --variant; refusing to resume all variants.",
            file=sys.stderr,
        )
        sys.exit(2)

    cfg = replace(cfg, **overrides)
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.results_dir)

    blockers = check_startup_blockers()
    if blockers and os.environ.get("NWLM_RUN_FORCE") != "1":
        print("[Error] refusing to start: an existing run holder was detected:", file=sys.stderr)
        for blocker in blockers:
            print(f"  - {blocker}", file=sys.stderr)
        print("Set NWLM_RUN_FORCE=1 to bypass this check explicitly.", file=sys.stderr)
        sys.exit(2)
    elif blockers:
        print("[Warn] NWLM_RUN_FORCE=1: bypassing the startup lock check.", file=sys.stderr)

    outside = config_paths_outside_tree(cfg)
    if outside:
        print(
            "[Error] refusing to start: configured paths resolve outside the repository root:",
            file=sys.stderr,
        )
        for item in outside:
            print(f"  - {item}", file=sys.stderr)
        sys.exit(2)

    # Per-run code snapshot before any data or model work (D-0036 §10.3/10.5).
    run_dir = Path(cfg.results_dir).parent
    try:
        collect_snapshot(run_dir)
    except OSError as error:
        print(
            f"[Error] refusing to start: code snapshot could not be written: {error}",
            file=sys.stderr,
        )
        sys.exit(2)

    data = prepare_data(cfg, download=args.download, verbose=True)
    save_json(data.stats, Path(cfg.results_dir) / "data_stats.json")

    try:
        if args.variant == "all":
            run_all_variants(cfg, data, verbose=True)
        else:
            result = train_variant(
                cfg,
                data,
                args.variant,
                verbose=True,
                resume_path=args.resume,
            )
            if isinstance(result, dict) and result.get("paused"):
                # Distinct exit code for a graceful stop-after-epoch pause.
                sys.exit(10)
    except ResumeCheckpointError as error:
        print(f"[Error] Resume failed closed: {error}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
