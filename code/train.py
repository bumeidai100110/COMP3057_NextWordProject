"""Command-line entry point for training and evaluating one or all variants."""

from __future__ import annotations

import argparse
import hashlib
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
from nwlm.corpus_gate import (
    DEFAULT_MANIFEST,
    CorpusGateError,
    author_overlap_report,
    check_corpus_contract,
    check_extra_paths_resolvable,
    check_manifest_paths_exist,
    check_training_ids,
    load_manifest,
    load_subset,
)
from nwlm.data import prepare_data, prepare_data_v2
from nwlm.lemma_map import lemma_target_stats
from nwlm.provenance import collect_snapshot, config_paths_outside_tree
from nwlm.runtime_lock import check_startup_blockers
from nwlm.training import (
    ResumeCheckpointError,
    arm_pause_requested,
    run_all_variants,
    train_variant,
)
from nwlm.utils import ensure_dir, load_json, save_json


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
        "--subset-file",
        default=None,
        help="JSON subset file whose `ids` list selects the training books "
        "(v2 corpus arm). Overrides --extra-train-ids when provided.",
    )
    parser.add_argument(
        "--corpus-manifest",
        default=None,
        help="Path to the v2 40-book corpus manifest (defaults to the "
        "repository manifest). Enables the v2 corpus pipeline.",
    )
    parser.add_argument(
        "--vocab-file",
        default=None,
        help="Frozen v2 vocabulary JSON. Defaults to data/corpus/vocab_mf<min_freq>.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Gate, resolve corpus, load/build vocabulary, split and print "
        "statistics, then exit 0. No model is built, no training runs, and no "
        "code snapshot is written.",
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
        "--interlayer-attn",
        action="store_true",
        help="Layer 1 attends causally to layer 0 states with a zero-init residual gate.",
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
    parser.add_argument(
        "--copy-embed-score",
        action="store_true",
        help="D1: score copy nominations against tied shared-embedding rows "
        "instead of the additive hidden-state MLP. Requires --tie-weights.",
    )
    parser.add_argument(
        "--copy-embed-residual",
        action="store_true",
        help="D2: keep the additive MLP copy score and add a zero-init "
        "embedding-space residual on top of it. Requires --tie-weights. "
        "Mutually exclusive with --copy-embed-score.",
    )
    parser.add_argument(
        "--copy-ctx-key",
        action="store_true",
        help="A11: keep the D2 zero-init residual branch and add a low-rank "
        "contextual term to the copy key. Requires --tie-weights. "
        "Mutually exclusive with --copy-embed-score and --copy-embed-residual.",
    )
    parser.add_argument(
        "--copy-aux-loss",
        type=float,
        default=None,
        help="A12: weight lambda for the copy pointer-supervision auxiliary "
        "loss. 0.0 disables it and leaves the forward path unchanged. "
        "Requires --copy-ctx-key (A12 is A11 plus this loss).",
    )
    parser.add_argument(
        "--lemma-form",
        action="store_true",
        help="A13: condition the tied surface readout on the predicted lemma "
        "representation. Requires --tie-weights.",
    )
    parser.add_argument(
        "--lemma-vocab-size",
        type=int,
        default=None,
        help="A13: number of lemma head rows. Optional; when omitted the size "
        "is read from the lemma-map artifact. If passed it must match the "
        "artifact's lemma_vocab_size.",
    )
    parser.add_argument(
        "--lemma-loss-weight",
        type=float,
        default=None,
        help="A13: lambda weight for the auxiliary lemma CE. Pre-declared at "
        "0.5 by the config default; overriding is for diagnostics only.",
    )
    parser.add_argument(
        "--lemma-map-path",
        default=None,
        help="A13: lemma-map artifact directory or payload JSON. Defaults to "
        "the signed-off v5 product under runs/.",
    )
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--dropout", type=float, default=None, help="Override dropout.")
    parser.add_argument(
        "--lr-scheduler",
        choices=["none", "cosine"],
        default=None,
        help="Learning rate schedule (default: none).",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=None,
        help="Linear warmup epochs for cosine scheduler.",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=None,
        help="Minimum learning rate floor for cosine scheduler.",
    )
    parser.add_argument(
        "--open-vocab-copy",
        action="store_true",
        help="Supervise copy head on OOV targets that appear in the context window.",
    )
    parser.add_argument(
        "--open-vocab-copy-weight",
        type=float,
        default=None,
        help="Loss weight applied to copyable-OOV training rows (default: 1.0).",
    )
    return parser.parse_args()


def _variant_paused(result: object) -> bool:
    """True when one variant's metrics result marks a graceful pause."""
    return isinstance(result, dict) and bool(result.get("paused"))


def _arm_paused(results: object) -> bool:
    """True when the all-variant arm paused, by metrics flag or the sentinel."""
    if isinstance(results, dict) and any(_variant_paused(r) for r in results.values()):
        return True
    return arm_pause_requested()


def main() -> None:
    args = parse_args()
    copy_switches = [
        ("--copy-embed-score", args.copy_embed_score),
        ("--copy-embed-residual", args.copy_embed_residual),
        ("--copy-ctx-key", args.copy_ctx_key),
    ]
    active = [flag for flag, on in copy_switches if on]
    if len(active) > 1:
        print(
            f"[Error] {' and '.join(active)} are mutually exclusive: one "
            "replaces the MLP copy score, one adds an embedding residual on "
            "top of it, one adds a low-rank contextual key term.",
            file=sys.stderr,
        )
        sys.exit(2)
    if args.copy_aux_loss is not None and args.copy_aux_loss < 0.0:
        print(
            f"[Error] --copy-aux-loss={args.copy_aux_loss} must be >= 0.",
            file=sys.stderr,
        )
        sys.exit(2)
    if args.copy_aux_loss is not None and args.copy_aux_loss > 0.0 and not args.copy_ctx_key:
        print(
            "[Error] --copy-aux-loss > 0 requires --copy-ctx-key: A12 is A11 "
            "plus the auxiliary loss.",
            file=sys.stderr,
        )
        sys.exit(2)
    if args.lemma_form and not args.tie_weights:
        print("[Error] --lemma-form requires --tie-weights.", file=sys.stderr)
        sys.exit(2)
    if args.lemma_loss_weight is not None and args.lemma_loss_weight < 0.0:
        print(
            f"[Error] --lemma-loss-weight={args.lemma_loss_weight} must be >= 0.",
            file=sys.stderr,
        )
        sys.exit(2)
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
    if args.subset_file:
        try:
            load_subset(args.subset_file)
        except CorpusGateError as error:
            print(f"[Error] refusing to start: invalid subset file: {error}", file=sys.stderr)
            sys.exit(2)
        overrides["subset_file"] = Path(args.subset_file)
    elif args.extra_train_ids:
        overrides["extra_train_ids"] = [
            int(part) for part in args.extra_train_ids.split(",") if part.strip()
        ]
    if args.corpus_manifest:
        overrides["corpus_manifest"] = Path(args.corpus_manifest)
    if args.vocab_file:
        overrides["vocab_file"] = Path(args.vocab_file)
    if args.extra_data_dir:
        overrides["extra_data_dir"] = Path(args.extra_data_dir)
    if args.tie_weights:
        overrides["tie_weights"] = True
    if args.interlayer_attn:
        overrides["interlayer_attn"] = True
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
    if args.copy_embed_score:
        overrides["copy_embed_score"] = True
    if args.copy_embed_residual:
        overrides["copy_embed_residual"] = True
    if args.copy_ctx_key:
        overrides["copy_ctx_key"] = True
    if args.copy_aux_loss is not None:
        overrides["copy_aux_loss"] = args.copy_aux_loss
    if args.lemma_form:
        overrides["lemma_form"] = True
        if args.lemma_vocab_size is not None:
            overrides["lemma_vocab_size"] = args.lemma_vocab_size
        if args.lemma_loss_weight is not None:
            overrides["lemma_loss_weight"] = args.lemma_loss_weight
        if args.lemma_map_path:
            overrides["lemma_map_path"] = Path(args.lemma_map_path)
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.dropout is not None:
        overrides["dropout"] = args.dropout
    if args.lr_scheduler is not None:
        overrides["lr_scheduler"] = args.lr_scheduler
    if args.warmup_epochs is not None:
        overrides["warmup_epochs"] = args.warmup_epochs
    if args.min_lr is not None:
        overrides["min_lr"] = args.min_lr
    if args.open_vocab_copy:
        overrides["open_vocab_copy"] = True
    if args.open_vocab_copy_weight is not None:
        overrides["open_vocab_copy_weight"] = args.open_vocab_copy_weight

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

    # Corpus gate (fail-closed). Rejection happens before the code snapshot and
    # any data preparation, so a refused run leaves no code_snapshot/ behind.
    is_v2 = cfg.subset_file is not None or cfg.corpus_manifest is not None
    selected_ids: list[int] = []

    if is_v2:
        manifest_path = Path(cfg.corpus_manifest) if cfg.corpus_manifest else DEFAULT_MANIFEST
        try:
            manifest = load_manifest(manifest_path)
        except CorpusGateError as error:
            print(
                f"[Error] refusing to start: corpus manifest unavailable: {error}",
                file=sys.stderr,
            )
            sys.exit(2)

        if cfg.subset_file:
            subset = load_subset(cfg.subset_file)
            selected_ids = list(subset["ids"])
        else:
            selected_ids = [
                int(book["ebook_id"]) for book in manifest["books"] if book["role"] == "train"
            ]

        # Gate order: training ids -> manifest path existence -> subset manifest
        # hash cross-check -> contract.
        for label, blockers in (
            ("training ids", check_training_ids(selected_ids, manifest_path)),
            ("manifest paths", check_manifest_paths_exist(selected_ids, manifest_path)),
        ):
            if blockers:
                print(
                    f"[Error] refusing to start: corpus gate rejected the {label}:",
                    file=sys.stderr,
                )
                for blocker in blockers:
                    print(f"  - {blocker}", file=sys.stderr)
                sys.exit(2)

        if cfg.subset_file:
            subset_hash = subset.get("manifest_sha256")
            if subset_hash:
                current_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
                if subset_hash != current_hash:
                    print(
                        "[Error] refusing to start: subset manifest_sha256 does "
                        "not match the current manifest",
                        file=sys.stderr,
                    )
                    sys.exit(2)

        contract_blockers = check_corpus_contract(required="v2")
        if contract_blockers:
            print(
                "[Error] refusing to start: corpus contract rejected the v2 arm:",
                file=sys.stderr,
            )
            for blocker in contract_blockers:
                print(f"  - {blocker}", file=sys.stderr)
            sys.exit(2)
    else:
        # Legacy v1 B3 arm: extra ids are appended to the training split only.
        gate_blockers = check_training_ids(cfg.extra_train_ids or [])
        if gate_blockers:
            print(
                "[Error] refusing to start: corpus gate rejected the training set:",
                file=sys.stderr,
            )
            for blocker in gate_blockers:
                print(f"  - {blocker}", file=sys.stderr)
            sys.exit(2)

        path_blockers = check_extra_paths_resolvable(
            cfg.extra_train_ids or [], cfg.extra_data_dir, cfg.data_dir
        )
        if path_blockers:
            print(
                "[Error] refusing to start: corpus path resolution rejected the training set:",
                file=sys.stderr,
            )
            for blocker in path_blockers:
                print(f"  - {blocker}", file=sys.stderr)
            sys.exit(2)

    # Dry-run: gate, corpus resolution, vocabulary load and split only. No
    # model, no training, and no code snapshot is written.
    if args.dry_run:
        if is_v2:
            data = prepare_data_v2(cfg, verbose=False)
        else:
            data = prepare_data(cfg, download=False, verbose=False)
        splits = data.stats["splits"]
        print(f"[DryRun] train_tokens: {splits['train']['tokens']}")
        print(f"[DryRun] val_tokens: {splits['val']['tokens']}")
        print(f"[DryRun] test_id_tokens: {splits['test_id']['tokens']}")
        print(f"[DryRun] test_ood_tokens: {splits['test_ood']['tokens']}")
        print(f"[DryRun] V: {data.vocab.vocab_size}")
        return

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

    if is_v2:
        data = prepare_data_v2(cfg, verbose=True)
    else:
        data = prepare_data(cfg, download=args.download, verbose=True)
    stats_path = Path(cfg.results_dir) / "data_stats.json"
    save_json(data.stats, stats_path)
    # Record author overlap (informational only) as a top-level key; existing
    # keys and their meanings are preserved untouched.
    stats_payload = load_json(stats_path)
    overlap_ids = selected_ids if is_v2 else (cfg.extra_train_ids or [])
    stats_payload["author_overlap"] = author_overlap_report(overlap_ids)
    save_json(stats_payload, stats_path)
    if data.lemma_map is not None:
        lemma_stats = lemma_target_stats(
            data.train_segments + data.val_segments, data.lemma_map
        )
        save_json(lemma_stats, Path(cfg.results_dir) / "lemma_stats.json")

    try:
        if args.variant == "all":
            all_results = run_all_variants(cfg, data, verbose=True)
            if _arm_paused(all_results):
                # Distinct exit code for a graceful stop-after-epoch pause.
                sys.exit(10)
        else:
            result = train_variant(
                cfg,
                data,
                args.variant,
                verbose=True,
                resume_path=args.resume,
            )
            if _variant_paused(result):
                # Distinct exit code for a graceful stop-after-epoch pause.
                sys.exit(10)
    except ResumeCheckpointError as error:
        print(f"[Error] Resume failed closed: {error}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
