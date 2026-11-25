"""Assemble the three-way comparison artifact from saved evaluation JSONs.

Reads the canonical Stage-1 basic metrics (read-only, never re-run) and the
stage-4 ``m1_eval.json`` / ``m2_eval.json`` produced by ``evaluate_morph.py``,
then writes ``comparison.json``. Every numeric cell carries an explicit
``source`` path so a report number can be traced back to its JSON origin.

Usage::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' tools\\build_comparison.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.provenance import collect_provenance  # noqa: E402
from nwlm.utils import load_json, save_json  # noqa: E402

ROOT = _CODE_DIR.parent
MORPH_DIR = ROOT / "runs" / "2026-11-26-morph"
CANONICAL_BASIC = (
    ROOT / "runs" / "2026-11-24-four-variant" / "results" / "basic_metrics.json"
)
RESULTS_DIR = MORPH_DIR / "results"

METRIC_KEYS = ("loss", "perplexity", "top1", "top5")
GROUPS = ("surface_flat", "surface_composed", "lemma")
SPLITS = ("test_id", "test_ood")

# Subsets mirrored from the canonical evaluation, plus the three OOV bands.
SUBSET_NAMES = (
    "freq_0_2",
    "freq_3_5",
    "freq_6_20",
    "freq_21_100",
    "freq_101_plus",
    "proper_noun",
    "oov_context",
    "oov_target",
    "oov_attested",
    "oov_inventable",
    "oov_lexical_gap",
)


def _cell(value: float | None, source: str) -> dict:
    """One metric cell with its provenance source path."""
    return {"value": value, "source": source}


def _block_from_eval(eval_json: dict, split: str, target_path: str, group: str) -> dict:
    """Pull one metric group block from a stage-4 eval JSON."""
    node = eval_json["splits"][split]
    if target_path.startswith("target_classes."):
        bucket = target_path.split(".", 1)[1]
        block = node["target_classes"][bucket].get(group)
    else:
        block = node["subsets"][target_path].get(group)
    if block is None:
        return {metric: _cell(None, "not applicable: group absent for this variant") for metric in METRIC_KEYS}
    return {metric: _cell(block.get(metric), f"this run: {eval_json['variant']}_eval.json -> splits.{split}.{target_path}.{group}.{metric}") for metric in METRIC_KEYS}


def _block_from_basic(basic: dict, split: str, subset: str) -> dict:
    """Pull the flat surface block from the canonical basic metrics JSON."""
    node = basic[split]
    if subset == "all":
        block = node
    else:
        block = node["subsets"].get(subset, {"n": 0})
    return {
        "surface_flat": {
            metric: _cell(
                block.get(metric),
                f"canonical:basic_metrics.json -> {split}.{'subsets.' + subset if subset != 'all' else ''}.{metric}".replace("..", "."),
            )
            for metric in METRIC_KEYS
        },
        "surface_composed": {
            metric: _cell(None, "not applicable: basic Stage-1 model has one flat head")
            for metric in METRIC_KEYS
        },
        "lemma": {
            metric: _cell(None, "not applicable: basic Stage-1 model has no lemma head")
            for metric in METRIC_KEYS
        },
    }


def _delta(variant_block: dict, basic_block: dict) -> dict:
    """Absolute and relative-percentage deltas of a variant against basic."""
    out: dict[str, dict] = {}
    for group in GROUPS:
        out[group] = {}
        for metric in METRIC_KEYS:
            v = variant_block[group][metric]["value"]
            b = basic_block[group][metric]["value"]
            if v is None or b is None:
                out[group][metric] = {"abs": None, "rel_pct": None}
                continue
            abs_delta = v - b
            rel_pct = (abs_delta / abs(b) * 100.0) if b != 0 else None
            out[group][metric] = {"abs": abs_delta, "rel_pct": rel_pct}
    return out


def main() -> int:
    basic = load_json(CANONICAL_BASIC)
    m1_eval = load_json(RESULTS_DIR / "m1_eval.json")
    m2_eval = load_json(RESULTS_DIR / "m2_eval.json")

    targets = ["all", "word_target", "punct_target", *SUBSET_NAMES]
    comparison: dict = {"splits": {}}

    for split in SPLITS:
        comparison["splits"][split] = {}
        for target in targets:
            target_path = (
                f"target_classes.{target}"
                if target in ("all", "word_target", "punct_target")
                else target
            )
            basic_block = _block_from_basic(basic, split, target)
            m1_block = {
                group: _block_from_eval(m1_eval, split, target_path, group)
                for group in GROUPS
            }
            m2_block = {
                group: _block_from_eval(m2_eval, split, target_path, group)
                for group in GROUPS
            }
            comparison["splits"][split][target] = {
                "basic": basic_block,
                "m1": m1_block,
                "m2": m2_block,
                "delta_m1_vs_basic": _delta(m1_block, basic_block),
                "delta_m2_vs_basic": _delta(m2_block, basic_block),
            }

    save_json(
        {
            "provenance": collect_provenance(seed=42, device="cuda"),
            "source_files": {
                "basic": str(CANONICAL_BASIC),
                "m1_eval": str(RESULTS_DIR / "m1_eval.json"),
                "m2_eval": str(RESULTS_DIR / "m2_eval.json"),
            },
            "comparison": comparison,
        },
        RESULTS_DIR / "comparison.json",
    )
    print(f"[Save] {RESULTS_DIR / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
