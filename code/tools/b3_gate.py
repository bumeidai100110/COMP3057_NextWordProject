"""Decide whether the 20-book data arm is good enough to justify the 40-book arm.

The rule is fixed before the run starts (`D-0021`), so the decision cannot be
adjusted after seeing the numbers. Three conditions must all hold:

1. Test-ID word-target perplexity is lower than the canonical `both` checkpoint
   with a paired 95 % interval that excludes zero in the improving direction.
2. Test-OOD satisfies the same condition.
3. The best validation loss improves by at least 1.0 % relative to the canonical
   `both` value, so the decision is not made on test data alone.

Usage:
    python code/tools/b3_gate.py --test-id runs/X/results/bootstrap_both_vs_canonical_test_id.json \
        --test-ood runs/X/results/bootstrap_both_vs_canonical_test_ood.json \
        --metrics runs/X/results/both_metrics.json \
        --baseline-val-loss 4.337187256223219 --output runs/X/gate_20books.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply the pre-declared data-arm gate.")
    parser.add_argument("--test-id", required=True, help="Bootstrap JSON for the Test-ID pair.")
    parser.add_argument("--test-ood", required=True, help="Bootstrap JSON for the Test-OOD pair.")
    parser.add_argument("--metrics", required=True, help="Metrics JSON of the expanded-corpus run.")
    parser.add_argument("--baseline-val-loss", type=float, required=True,
                        help="Canonical best validation loss in nats.")
    parser.add_argument("--val-margin", type=float, default=0.01,
                        help="Relative validation improvement required (default 0.01 = 1 %%).")
    parser.add_argument("--output", required=True, help="Destination gate JSON.")
    return parser.parse_args()


def interval_row(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    point = payload["point"]
    interval = payload["interval"]
    low = float(interval["low_pct"])
    high = float(interval["high_pct"])
    improves = float(point["delta_pct"]) < 0.0
    resolved = not interval["crosses_zero"]
    return {
        "baseline_ppl": point["baseline_ppl"],
        "candidate_ppl": point["candidate_ppl"],
        "delta_pct": point["delta_pct"],
        "low_pct": low,
        "high_pct": high,
        "improves": improves,
        "resolved": resolved,
        "passes": improves and resolved and high < 0.0,
    }


def main() -> int:
    args = parse_args()
    test_id = interval_row(Path(args.test_id))
    test_ood = interval_row(Path(args.test_ood))

    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    candidate_val = float(metrics["best_val_loss"])
    required_val = args.baseline_val_loss * (1.0 - args.val_margin)
    val_pass = candidate_val < required_val

    passes = bool(test_id["passes"] and test_ood["passes"] and val_pass)
    report = {
        "rule": "D-0021 data-arm gate, fixed before the run",
        "conditions": {
            "test_id_ppl_improves_with_interval": test_id["passes"],
            "test_ood_ppl_improves_with_interval": test_ood["passes"],
            "validation_improves_relative": val_pass,
        },
        "validation": {
            "baseline_best_val_loss": round(args.baseline_val_loss, 6),
            "candidate_best_val_loss": round(candidate_val, 6),
            "required_below": round(required_val, 6),
            "relative_improvement_pct": round(
                (args.baseline_val_loss - candidate_val) / args.baseline_val_loss * 100.0, 4
            ),
            "margin_pct": round(args.val_margin * 100.0, 4),
        },
        "test_id": test_id,
        "test_ood": test_ood,
        "verdict": "proceed to 40 books" if passes else "stop at 20 books",
        "proceed": passes,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Gate] Test-ID {test_id['delta_pct']:+.4f}% "
        f"[{test_id['low_pct']:+.4f}, {test_id['high_pct']:+.4f}] pass={test_id['passes']}"
    )
    print(
        f"[Gate] Test-OOD {test_ood['delta_pct']:+.4f}% "
        f"[{test_ood['low_pct']:+.4f}, {test_ood['high_pct']:+.4f}] pass={test_ood['passes']}"
    )
    print(
        f"[Gate] val best loss {candidate_val:.6f} vs required < {required_val:.6f} "
        f"pass={val_pass}"
    )
    print(f"[Gate] verdict: {report['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
