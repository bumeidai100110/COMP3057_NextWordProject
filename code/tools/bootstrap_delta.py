"""Bootstrap a confidence interval for the word-target ppl delta of two runs.

The two dumps must come from the same split in the same loader order; the assert
on identical target ids enforces it. Resampling uses one shared index vector per
iteration, so the comparison is paired: every replicate sees the same windows in
both variants, and the interval reflects the model change rather than the split.

Percentile interval, 1000 replicates, fixed seed. The point estimate is the full
sample, not the mean of the replicates.

Usage:
    python code/tools/bootstrap_delta.py \
        --baseline runs/X/token_losses/basic_test_id.npz \
        --candidate runs/X/token_losses/attn_test_id.npz \
        --output runs/X/results/bootstrap_attn_vs_basic.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap a ppl delta interval.")
    parser.add_argument("--baseline", required=True, help="Baseline per-token loss dump.")
    parser.add_argument("--candidate", required=True, help="Candidate per-token loss dump.")
    parser.add_argument("--output", required=True, help="Destination JSON.")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--label", default="")
    return parser.parse_args()


def load_words(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return word-target losses, target ids and split name for one dump."""
    with np.load(path, allow_pickle=False) as payload:
        mask = payload["is_word"].astype(bool)
        return (
            payload["loss"].astype(np.float64)[mask],
            payload["target"].astype(np.int64)[mask],
            payload["split"],
        )


def ppl(mean_loss: np.ndarray) -> np.ndarray:
    """Perplexity from a mean negative log-likelihood, capped like the evaluator."""
    return np.exp(np.minimum(mean_loss, 20.0))


def main() -> int:
    args = parse_args()
    base_loss, base_target, base_split = load_words(args.baseline)
    cand_loss, cand_target, cand_split = load_words(args.candidate)

    if base_loss.size != cand_loss.size:
        raise SystemExit(
            f"[FAIL] row count differs: {base_loss.size} vs {cand_loss.size}"
        )
    if not np.array_equal(base_target, cand_target):
        raise SystemExit("[FAIL] target ids are not aligned; the dumps are not paired")
    if str(base_split) != str(cand_split):
        raise SystemExit(f"[FAIL] split differs: {base_split} vs {cand_split}")

    n = base_loss.size
    base_ppl = float(ppl(np.asarray(base_loss.mean())))
    cand_ppl = float(ppl(np.asarray(cand_loss.mean())))
    delta_pct = (cand_ppl - base_ppl) / base_ppl * 100.0

    rng = np.random.default_rng(args.seed)
    deltas = np.empty(args.iterations, dtype=np.float64)
    for index in range(args.iterations):
        rows = rng.integers(0, n, n)
        replicate_base = base_loss[rows].mean()
        replicate_cand = cand_loss[rows].mean()
        deltas[index] = (math.exp(replicate_cand) - math.exp(replicate_base)) / math.exp(
            replicate_base
        ) * 100.0

    low, high = np.percentile(deltas, [2.5, 97.5])
    report = {
        "label": args.label or f"{Path(args.candidate).stem} vs {Path(args.baseline).stem}",
        "metric": "word_target perplexity",
        "point": {
            "baseline_ppl": round(base_ppl, 4),
            "candidate_ppl": round(cand_ppl, 4),
            "delta_pct": round(delta_pct, 4),
        },
        "interval": {
            "method": "paired percentile bootstrap",
            "iterations": args.iterations,
            "seed": args.seed,
            "low_pct": round(float(low), 4),
            "high_pct": round(float(high), 4),
            "crosses_zero": bool(low <= 0.0 <= high),
            "width_pct": round(float(high - low), 4),
        },
        "replicates": {
            "mean_pct": round(float(deltas.mean()), 4),
            "sd_pct": round(float(deltas.std(ddof=1)), 4),
        },
        "sample": {"word_targets": int(n), "split": str(base_split)},
        "inputs": {
            "baseline": Path(args.baseline).as_posix(),
            "candidate": Path(args.candidate).as_posix(),
        },
        "verdict": (
            "unresolved: interval touches or includes zero"
            if (low <= 0.0 <= high)
            else "resolved: interval excludes zero"
        ),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Bootstrap] {report['label']}: {base_ppl:.4f} -> {cand_ppl:.4f} "
        f"({delta_pct:+.4f}%) 95% CI [{low:+.4f}, {high:+.4f}]"
    )
    print(f"[Bootstrap] verdict: {report['verdict']}")
    print(f"[Save] {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
