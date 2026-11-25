"""Re-measure saved checkpoints without retraining.

Use this after a metric-definition change: the weights are untouched, only the
measurement is recomputed. The vocabulary rebuilt from the corpus is compared
against the checkpoint, so a drifted corpus stops the run instead of silently
producing meaningless numbers.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from nwlm.config import BOOKS_DIR, CANONICAL_RUN
from nwlm.data import NextWordDataset, make_loader, prepare_data
from nwlm.generation import load_checkpoint
from nwlm.provenance import collect_provenance
from nwlm.training import VARIANT_FLAGS, evaluate_variant
from nwlm.utils import count_parameters, ensure_dir, get_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-evaluate saved checkpoints")
    parser.add_argument(
        "--checkpoint-dir", default=str(CANONICAL_RUN / "checkpoints")
    )
    parser.add_argument("--results-dir", default=str(CANONICAL_RUN / "results"))
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(VARIANT_FLAGS),
        default=list(VARIANT_FLAGS),
    )
    parser.add_argument(
        "--no-provenance",
        action="store_true",
        help="Drop the provenance block to reproduce the pre-stage-3 metrics schema.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    ensure_dir(args.results_dir)
    data = None

    for variant in args.variants:
        path = Path(args.checkpoint_dir) / f"{variant}.pt"
        if not path.exists():
            print(f"[Skip] {variant}: {path} not found")
            continue

        print(f"\n=== {variant} ===")
        print(f"[Checkpoint] {path}")
        model, vocab, cfg, checkpoint = load_checkpoint(path, device)
        cfg = replace(cfg, data_dir=BOOKS_DIR, results_dir=Path(args.results_dir))

        if data is None:
            data = prepare_data(cfg, verbose=False)
            if data.vocab.itos != list(checkpoint["vocab_itos"]):
                raise RuntimeError(
                    "Vocabulary rebuilt from the current corpus does not match the "
                    "checkpoint. Re-evaluation would not be comparable; check that "
                    "the corpus and min_freq are unchanged."
                )
            print(
                f"[Data] {data.vocab.vocab_size:,} types, "
                f"vocabulary verified against checkpoint"
            )

        pin = device.type == "cuda"
        test_id_loader = make_loader(
            NextWordDataset(data.test_id_segments, cfg.context_len, return_raw=True),
            cfg.batch_size,
            shuffle=False,
            pin_memory=pin,
        )
        test_ood_loader = make_loader(
            NextWordDataset(data.test_ood_segments, cfg.context_len, return_raw=True),
            cfg.batch_size,
            shuffle=False,
            pin_memory=pin,
        )

        evaluated = evaluate_variant(
            model, data, cfg, device, test_id_loader, test_ood_loader
        )

        previous = checkpoint.get("metrics", {})
        metrics = {
            "variant": variant,
            "config": cfg.to_dict(),
            "parameters": count_parameters(model),
            "best_val_loss": previous.get("best_val_loss"),
            "best_val_metric": previous.get("best_val_metric", "all"),
            **evaluated,
            "data": data.stats,
            "reevaluated_from": str(path),
        }
        if not args.no_provenance:
            metrics["provenance"] = collect_provenance(
                seed=cfg.seed, device=str(device)
            )
        out = Path(args.results_dir) / f"{variant}_metrics.json"
        save_json(metrics, out)

        word = evaluated["test_id"]["subsets"]["word_target"]
        print(
            f"[Result] Test-ID WORD ppl {word.get('perplexity', 0):.2f} | "
            f"Top-1 {word.get('top1', 0):.4f} | Top-5 {word.get('top5', 0):.4f}"
        )
        print(f"[Save] {out}")


if __name__ == "__main__":
    main()
