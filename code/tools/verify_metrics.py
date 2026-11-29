"""Compare two suite JSONs on headline scalar fields; exit 0 on match, 1 otherwise.

Used by the delivery self-check: re-run ``metric_suite.py`` into a second JSON,
then diff it against the stored artifact. Numeric fields match within ``--tol``
(default 1e-4, four-decimal tolerance); integer fields must be equal exactly.

Usage:
    python code/tools/verify_metrics.py --expected runs/.../a.json --actual runs/.../b.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def collect(report: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for split, split_report in report["splits"].items():
        out[split] = {
            "n_all": split_report["n"]["all"],
            "n_word": split_report["n"]["word_target"],
            "ppl_word": split_report["perplexity"]["word_target"]["point"],
            "rank_mean": split_report["gold_rank"]["mean"]["point"],
            "rank_median": split_report["gold_rank"]["median"],
            "top1_word": split_report["top1"]["word_target"]["point"],
            "top5_word": split_report["top5"]["word_target"]["point"],
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify two suite JSONs match on headline fields.")
    parser.add_argument("--expected", required=True)
    parser.add_argument("--actual", required=True)
    parser.add_argument("--tol", type=float, default=1e-4)
    args = parser.parse_args()

    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))
    actual = json.loads(Path(args.actual).read_text(encoding="utf-8"))
    exp = collect(expected)
    act = collect(actual)

    if set(exp) != set(act):
        print(f"[FAIL] split sets differ: {sorted(exp)} vs {sorted(act)}")
        return 1

    ok = True
    for split in exp:
        for field, exp_value in exp[split].items():
            act_value = act[split][field]
            if isinstance(exp_value, int):
                match = exp_value == act_value
            else:
                match = exp_value is not None and act_value is not None and abs(exp_value - act_value) <= args.tol
            status = "match" if match else "MISMATCH"
            if not match:
                ok = False
            print(f"[{status}] {split} {field}: expected={exp_value} actual={act_value}")

    print("[PASS] all headline fields match" if ok else "[FAIL] some fields differ")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
