"""Summarise all variant metric files into one comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nwlm.config import CANONICAL_RUN

DEFAULT_RESULTS = CANONICAL_RUN / "results"
VARIANTS = ["basic", "attn", "copy", "both"]


def row(name: str, block: dict) -> str:
    word = block["subsets"].get("word_target", {})
    return (
        f"{name:<12} {block['perplexity']:>8.2f} {block['top1']:>8.2%} {block['top5']:>8.2%}"
        f" {word.get('perplexity', 0):>8.2f} {word.get('top1', 0):>8.2%} {word.get('top5', 0):>8.2%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise variant metric files")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    args = parser.parse_args()
    RESULTS = Path(args.results_dir)

    print(f"{'variant':<12} {'ALL ppl':>8} {'t1':>8} {'t5':>8} {'WORD ppl':>8} {'t1':>8} {'t5':>8}")
    for variant in VARIANTS:
        path = RESULTS / f"{variant}_metrics.json"
        if not path.exists():
            print(f"{variant:<12} not available")
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        metric = m.get("best_val_metric", "all")
        print(
            f"--- {variant}  params {m['parameters']:,}  "
            f"best val loss ({metric}) {m['best_val_loss']:.4f}"
        )
        print("    " + row("Test-ID", m["test_id"]))
        print("    " + row("Test-OOD", m["test_ood"]))

    print("\nsubsets (Test-ID, top-1): frequency buckets / proper nouns / early mention")
    for variant in VARIANTS:
        path = RESULTS / f"{variant}_metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        s = m["test_id"]["subsets"]
        ment = m["test_id"].get("mention_positions", {})
        zero = s["freq_0_2"]
        cov = m["test_id"].get("freq_coverage", {})
        parts = [
            f"f0-2 {zero.get('top1', 0):.3f} (n={zero.get('n', 0):,})",
            f"f3-5 {s['freq_3_5'].get('top1', 0):.3f}",
            f"f6-20 {s['freq_6_20'].get('top1', 0):.3f}",
            f"f21-100 {s['freq_21_100'].get('top1', 0):.3f}",
            f"f101+ {s['freq_101_plus'].get('top1', 0):.3f}",
            f"proper {s['proper_noun'].get('top1', 0):.3f}",
            f"early {ment.get('early_mention', {}).get('top1', 0):.3f}",
            f"late {ment.get('late_mention', {}).get('top1', 0):.3f}",
        ]
        coverage = ""
        if cov:
            coverage = f" | cov {cov['covered']:,}/{cov['total']:,}"
        print(f"  {variant:<6} " + " | ".join(parts) + coverage)

    print("\ncopy module")
    for variant in ("copy", "both"):
        path = RESULTS / f"{variant}_metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        oov = m.get("copy_oov", {})
        diag = m.get("copy_diagnostics", {})
        print(
            f"  {variant:<6} OOV-copy n={oov.get('n', 0):,} t1={oov.get('top1', 0):.3f} "
            f"t5={oov.get('top5', 0):.3f} | p_gen={diag.get('mean_p_generate', 0):.3f} "
            f"copy_entropy={diag.get('mean_copy_entropy', 0):.3f}"
        )


if __name__ == "__main__":
    main()
