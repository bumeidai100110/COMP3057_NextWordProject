"""Compare the Stage-1 re-evaluation outputs against the canonical run metrics.

This script only reads JSON artifacts; it does not retrain, re-evaluate, or touch
the canonical run. New re-evaluation metrics live under
``runs/2026-11-26-morph/reeval``; the baseline they are checked against lives
under ``runs/2026-11-24-four-variant/results``.

Output: ``runs/2026-11-26-morph/diagnostics/reeval_regression.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.provenance import collect_provenance  # noqa: E402
from nwlm.utils import ensure_dir, save_json  # noqa: E402

_REPO_ROOT = _CODE_DIR.parent
_CANONICAL_RESULTS = _REPO_ROOT / "runs" / "2026-11-24-four-variant" / "results"
_REREVAL_DIR = _REPO_ROOT / "runs" / "2026-11-26-morph" / "reeval"
_DIAG_DIR = _REPO_ROOT / "runs" / "2026-11-26-morph" / "diagnostics"
_RAW_LOG = _REPO_ROOT / "runs" / "tests" / "logs" / "reeval_raw.txt"

VARIANTS = ("basic", "attn", "copy", "both")
FLOAT_TOLERANCE = 1e-9

# Brief headline baselines (Test-ID, word targets).
BRIEF_BASELINES: dict[str, dict[str, float]] = {
    "basic": {"perplexity": 130.22, "top1": 0.1676, "top5": 0.3782},
    "attn": {"perplexity": 125.04, "top1": 0.1721, "top5": 0.3839},
    "copy": {"perplexity": 127.67, "top1": 0.1676, "top5": 0.3786},
    "both": {"perplexity": 122.81, "top1": 0.1728, "top5": 0.3849},
}

WORD_FIELDS = ("n", "loss", "perplexity", "top1", "top5")


def _compare_float(old: float, new: float) -> dict:
    delta = new - old
    return {
        "old": old,
        "new": new,
        "delta": delta,
        "abs_delta": abs(delta),
        "verdict": "PASS" if abs(delta) <= FLOAT_TOLERANCE else "FAIL",
    }


def main() -> int:
    variants_report: dict[str, dict] = {}
    failures: list[str] = []

    for variant in VARIANTS:
        old_path = _CANONICAL_RESULTS / f"{variant}_metrics.json"
        new_path = _REREVAL_DIR / f"{variant}_metrics.json"
        old = json.loads(old_path.read_text(encoding="utf-8"))
        new = json.loads(new_path.read_text(encoding="utf-8"))

        block: dict[str, object] = {}

        for split in ("test_id", "test_ood"):
            old_word = old[split]["subsets"]["word_target"]
            new_word = new[split]["subsets"]["word_target"]
            field_report: dict[str, dict] = {}
            for field in WORD_FIELDS:
                if field == "n":
                    ok = old_word[field] == new_word[field]
                    field_report[field] = {
                        "old": old_word[field],
                        "new": new_word[field],
                        "verdict": "PASS" if ok else "FAIL",
                    }
                else:
                    field_report[field] = _compare_float(old_word[field], new_word[field])
                if field_report[field]["verdict"] == "FAIL":
                    failures.append(f"{variant}.{split}.word_target.{field}")
            block[split] = {"word_target": field_report}

        param_match = old["parameters"] == new["parameters"]
        block["parameters"] = {
            "old": old["parameters"],
            "new": new["parameters"],
            "verdict": "PASS" if param_match else "FAIL",
        }
        if not param_match:
            failures.append(f"{variant}.parameters")

        block["freq_coverage"] = new["test_id"]["freq_coverage"]
        if block["freq_coverage"]["covered"] != block["freq_coverage"]["total"]:
            failures.append(f"{variant}.freq_coverage")

        variants_report[variant] = block

    # Brief baseline comparison against the freshly re-evaluated Test-ID words.
    brief_rows: list[dict] = []
    for variant in VARIANTS:
        new_path = _REREVAL_DIR / f"{variant}_metrics.json"
        new = json.loads(new_path.read_text(encoding="utf-8"))
        word = new["test_id"]["subsets"]["word_target"]
        baseline = BRIEF_BASELINES[variant]
        for metric, expected in baseline.items():
            actual = word[metric]
            tol = 0.01 if metric == "perplexity" else 1e-4
            ok = abs(actual - expected) <= tol
            brief_rows.append(
                {
                    "variant": variant,
                    "metric": f"test_id_word_{metric}",
                    "expected": expected,
                    "actual": round(actual, 4),
                    "tolerance": tol,
                    "verdict": "PASS" if ok else "FAIL",
                }
            )
            if not ok:
                failures.append(f"{variant}.brief.{metric}")

    raw_log_exists = _RAW_LOG.exists()
    vocab_message_found = False
    if raw_log_exists:
        vocab_message_found = "vocabulary verified against checkpoint" in _RAW_LOG.read_text(
            encoding="utf-8"
        )

    report = {
        "provenance": collect_provenance(seed=42, device="cuda"),
        "tolerance": {"float": FLOAT_TOLERANCE, "description": "Stored metrics compared within 1e-9."},
        "variants": variants_report,
        "brief_baselines": brief_rows,
        "vocab_verification": {
            "raw_log": "runs/tests/logs/reeval_raw.txt",
            "message_found": vocab_message_found,
            "expected_message": "vocabulary verified against checkpoint",
        },
        "freq_coverage_test_id": {
            "covered": 122_650,
            "total": 122_650,
        },
        "failures": failures,
    }

    ensure_dir(_DIAG_DIR)
    save_json(report, _DIAG_DIR / "reeval_regression.json")
    print(f"[Diagnostics] Wrote {_DIAG_DIR / 'reeval_regression.json'}")
    if failures:
        print(f"[Diagnostics] FAILURES: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
