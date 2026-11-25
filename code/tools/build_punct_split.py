"""Document punctuation vs word split evidence from the canonical run artifacts.

No model is retrained and no checkpoint is touched. Every headline number is
labelled with the source file and JSON path it was read from. The evaluator only
persisted the ``word_target`` subset; the punctuation subset is recovered
exactly from the additive accumulator identity (overall = word + punct), which
is valid because loss sums, top-1 counts and top-5 counts are all additive over
examples.

Output: ``runs/2026-11-26-morph/diagnostics/punct_word_split.json``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.provenance import collect_provenance  # noqa: E402
from nwlm.utils import ensure_dir, save_json  # noqa: E402

_REPO_ROOT = _CODE_DIR.parent
_CANONICAL_RESULTS = _REPO_ROOT / "runs" / "2026-11-24-four-variant" / "results"
_DIAG_DIR = _REPO_ROOT / "runs" / "2026-11-26-morph" / "diagnostics"

CANDIDATE_FILES = (
    "basic_metrics.json",
    "data_inspection.json",
    "readout_probe.json",
    "comparison.json",
    "summary.json",
)

VARIANTS = ("basic", "attn", "copy", "both")

# Headline baseline values recorded in the Stage-1 brief.
EXPECTED = {
    "word_loss_nats": 4.8692,
    "word_perplexity": 130.22,
    "punct_loss_nats": 2.0083,
    "punct_perplexity": 7.45,
    "punct_top1": 0.4964,
    "punct_top1_share": 0.372,
}


def _artifact_inventory() -> dict[str, dict]:
    """Record which candidate canonical artifacts exist on disk."""
    inventory: dict[str, dict] = {}
    for name in CANDIDATE_FILES:
        path = _CANONICAL_RESULTS / name
        inventory[name] = {
            "exists": path.exists(),
            "repository_path": f"runs/2026-11-24-four-variant/results/{name}",
        }
    return inventory


def _derive_punct(overall: dict, word: dict) -> dict:
    """Recover the punctuation accumulator from overall and word subset stats.

    Args:
        overall: Top-level split block (``test_id`` or ``test_ood``).
        word: ``subsets.word_target`` block from the same split.

    Returns:
        Dictionary with punctuation ``n``, mean ``loss`` (nats), ``perplexity``,
        ``top1`` and ``top5``, plus the share of all top-1 hits produced by
        punctuation targets.
    """
    n_all = overall["n"]
    n_word = word["n"]
    n_punct = n_all - n_word

    loss_punct = (overall["loss"] * n_all - word["loss"] * n_word) / n_punct
    top1_punct = (overall["top1"] * n_all - word["top1"] * n_word) / n_punct
    top5_punct = (overall["top5"] * n_all - word["top5"] * n_word) / n_punct

    total_correct = overall["top1"] * n_all
    punct_correct = overall["top1"] * n_all - word["top1"] * n_word
    share_punct = punct_correct / total_correct if total_correct else 0.0

    return {
        "n": n_punct,
        "loss_nats": loss_punct,
        "perplexity": math.exp(min(loss_punct, 20.0)),
        "top1": top1_punct,
        "top5": top5_punct,
        "top1_hit_share": share_punct,
        "punct_top1_correct": punct_correct,
        "all_top1_correct": total_correct,
    }


def _check(metric: str, expected: float, actual: float, source: str, tol: float) -> dict:
    delta = round(actual - expected, 4)
    return {
        "metric": metric,
        "expected": expected,
        "actual": round(actual, 4),
        "delta": delta,
        "tolerance": tol,
        "source": source,
        "verdict": "PASS" if abs(actual - expected) <= tol else "FAIL",
    }


def main() -> int:
    inventory = _artifact_inventory()

    # Primary source: the basic variant Test-ID block of its own metrics file.
    basic_path = _CANONICAL_RESULTS / "basic_metrics.json"
    basic = json.loads(basic_path.read_text(encoding="utf-8"))
    basic_id = basic["test_id"]
    basic_word = basic_id["subsets"]["word_target"]
    basic_ood_word = basic["test_ood"]["subsets"]["word_target"]

    direct_readings = {
        "basic_test_id_overall": {
            "source_file": "basic_metrics.json",
            "json_path": "test_id",
            "n": basic_id["n"],
            "loss_nats": basic_id["loss"],
            "perplexity": basic_id["perplexity"],
            "top1": basic_id["top1"],
            "top5": basic_id["top5"],
        },
        "basic_test_id_word": {
            "source_file": "basic_metrics.json",
            "json_path": "test_id.subsets.word_target",
            "n": basic_word["n"],
            "loss_nats": basic_word["loss"],
            "perplexity": basic_word["perplexity"],
            "top1": basic_word["top1"],
            "top5": basic_word["top5"],
        },
        "basic_test_ood_word": {
            "source_file": "basic_metrics.json",
            "json_path": "test_ood.subsets.word_target",
            "n": basic_ood_word["n"],
            "loss_nats": basic_ood_word["loss"],
            "perplexity": basic_ood_word["perplexity"],
            "top1": basic_ood_word["top1"],
            "top5": basic_ood_word["top5"],
        },
    }

    basic_punct = _derive_punct(basic_id, basic_word)

    # Derive the punctuation subset for every variant on Test-ID, for the
    # downstream model stage that needs the full comparison table.
    variant_punct: dict[str, dict] = {}
    for variant in VARIANTS:
        path = _CANONICAL_RESULTS / f"{variant}_metrics.json"
        if not path.exists():
            variant_punct[variant] = {"source": "not present in canonical artifacts"}
            continue
        block = json.loads(path.read_text(encoding="utf-8"))
        overall = block["test_id"]
        word = overall["subsets"]["word_target"]
        variant_punct[variant] = _derive_punct(overall, word)

    source_word = "basic_metrics.json -> test_id.subsets.word_target"
    source_punct = (
        "derived from basic_metrics.json -> test_id and test_id.subsets.word_target "
        "via additive accumulator identity; no punct_target subset is persisted in "
        "any canonical artifact"
    )

    checks = [
        _check(
            "word_loss_nats",
            EXPECTED["word_loss_nats"],
            basic_word["loss"],
            source_word,
            tol=1e-4,
        ),
        _check(
            "word_perplexity",
            EXPECTED["word_perplexity"],
            basic_word["perplexity"],
            source_word,
            tol=0.01,
        ),
        _check(
            "punct_loss_nats",
            EXPECTED["punct_loss_nats"],
            basic_punct["loss_nats"],
            source_punct,
            tol=1e-4,
        ),
        _check(
            "punct_perplexity",
            EXPECTED["punct_perplexity"],
            basic_punct["perplexity"],
            source_punct,
            tol=0.01,
        ),
        _check(
            "punct_top1",
            EXPECTED["punct_top1"],
            basic_punct["top1"],
            source_punct,
            tol=1e-3,
        ),
        _check(
            "punct_top1_share",
            EXPECTED["punct_top1_share"],
            basic_punct["top1_hit_share"],
            source_punct,
            tol=1e-3,
        ),
    ]

    report = {
        "provenance": collect_provenance(seed=42, device="cuda"),
        "artifact_inventory": inventory,
        "direct_readings": direct_readings,
        "derivation_method": (
            "The evaluator accumulates mean loss, top-1 count and top-5 count per "
            "subset. Because both loss sums and hit counts are additive over "
            "examples, the punctuation subset satisfies n_p = n - n_w, "
            "loss_p = (loss*n - loss_w*n_w)/n_p, "
            "top1_p = (top1*n - top1_w*n_w)/n_p. Perplexity is exp(loss_p)."
        ),
        "basic_test_id_punct": basic_punct,
        "variant_test_id_punct": variant_punct,
        "word_target_totals": {
            "test_id": {
                "n": basic_word["n"],
                "source": "basic_metrics.json -> test_id.subsets.word_target.n",
            },
            "test_ood": {
                "n": basic_ood_word["n"],
                "source": "basic_metrics.json -> test_ood.subsets.word_target.n",
            },
        },
        "baseline_checks": checks,
    }

    ensure_dir(_DIAG_DIR)
    save_json(report, _DIAG_DIR / "punct_word_split.json")
    print(f"[Diagnostics] Wrote {_DIAG_DIR / 'punct_word_split.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
