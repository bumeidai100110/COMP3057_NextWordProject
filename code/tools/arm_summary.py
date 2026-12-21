"""Post-pillar summary table built from on-disk arm results and checkpoints.

Reads ``both_metrics.json``, ``both_history.json`` and ``checkpoints/both.pt``
for each arm and renders a side-by-side markdown table (plus an optional JSON
dump). Missing files or fields are recorded as ``null``; a value is never
borrowed from another arm. The checkpoint is loaded on CPU only, so the reader
does not hold GPU memory.

Usage::

    python code/tools/arm_summary.py
    python code/tools/arm_summary.py --arm A01_tied256_base_s42
    python code/tools/arm_summary.py --json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
ROOT = _TOOLS_DIR.parents[1]

QUEUE_FILE = ROOT / "state" / "training_queue.json"
RUNS_DIR = ROOT / "runs" / "2026-12-03-corpus-v2"
OUTPUT_MD = ROOT / "report" / "ARM_SUMMARY.md"

#: Baseline pillar always present in the default table.
BASELINE_ARM = "A01_tied256_base_s42"

#: One-line control variable per queued arm; unknown arms report null.
CONTROL_VARIABLES: dict[str, str] = {
    "A01_tied256_base_s42": "Baseline: weight tying, 256 embed, seed 42",
    "A02_untied256_base_s42": "Remove weight tying; output head parametrized independently",
    "A03_untied128_base_s42": "Untied with a narrow 128 embedding",
    "A04_tied256_base_s43": "Same as A01, seed changed to 43 only",
    "A05_tied256_copyembed_s42": "Copy score replaced by shared-embedding dot product",
    "A06_tied256_copyresid_s42": "Copy score as a zero-init residual over the MLP scorer",
    "A07_tied256_interlyr_s42": "Inter-layer attention with zero-init residual alpha",
    "A08_tied256_interlyr_s43": "Inter-layer attention arm re-run with seed 43",
    "A09_tied256_copyresid_s43": "Residual copy arm re-run with seed 43",
    "A10_tied256_lemmaform_s42": "Lemma/form dual-head readout (parked by user)",
    "A11_tied256_copyctx_s42": (
        "Copy key augmented with low-rank context U/V (r=32, zero-init); "
        "score keeps the A06 residual form"
    ),
    "A13_tied256_lemmaform_s42": (
        "Lemma/form dual-head readout; lemma head predicts the lemma class, "
        "weighted lemma embedding conditions the tied surface readout; "
        "form head is not a second softmax"
    ),
    "A14_tied256_copyctx_s43": "Seed replication of A11 with seed 43",
    "A15_tied256_basic_s42": "Basic tied 256 LM (no attention readout, no copy head); isolation basic1",
    "A16_tied256_attn_s42": "Tied 256 LM with attention readout only (no copy head); isolation 1.1.1",
    "A17_tied256_copy_s42": "Tied 256 LM with copy head only (no attention readout); isolation 1.2",
    "A18_tied256_interlyr_s42": "Basic tied 256 LM plus interlayer attention; isolation 1.1.2",
    "A19_untied256_basic_s42": "Basic untied 256 LM (no attention readout, no copy head); isolation basic0",
    "A20_tied256_fullcorpus_s42": "Full 38-book corpus scaling arm; tied 256 both, identical architecture to A01",
    "A21_tied512_fullcorpus_openvocab_s42": "Full 38-book corpus + 512-dim + cosine LR + dropout 0.4 + open-vocab pointer copy",
}

VARIANT_PREFIXES = ("both", "basic", "attn", "copy")


def _find_variant_files(run_dir: Path) -> tuple[Path | None, Path | None, Path | None]:
    """Resolve metrics JSON, history JSON, and checkpoint bundle across all variants."""
    results_dir = run_dir / "results"
    ckpt_dir = run_dir / "checkpoints"
    metrics_path: Path | None = None
    history_path: Path | None = None
    ckpt_path: Path | None = None
    for prefix in VARIANT_PREFIXES:
        if metrics_path is None:
            candidate = results_dir / f"{prefix}_metrics.json"
            if candidate.is_file():
                metrics_path = candidate
        if history_path is None:
            candidate = results_dir / f"{prefix}_history.json"
            if candidate.is_file():
                history_path = candidate
        if ckpt_path is None:
            candidate = ckpt_dir / f"{prefix}.pt"
            if candidate.is_file():
                ckpt_path = candidate
    return metrics_path, history_path, ckpt_path

COLUMNS = [
    "arm",
    "control_variable",
    "params",
    "best_val_ppl",
    "best_epoch",
    "test_id_ppl",
    "test_id_top1",
    "test_id_word_ppl",
    "test_ood_ppl",
    "test_ood_top1",
    "test_ood_word_ppl",
    "mean_p_generate",
    "alpha_final",
    "delta_vs_A01",
]

#: Markdown header labels; data keys stay ASCII, report-facing headers are Chinese.
HEADERS: dict[str, str] = {
    "control_variable": "控制变量",
    "delta_vs_A01": "delta_vs_A01",
}


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _load_json_list(path: Path) -> list[Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, list) else None


def done_registry_arms(registry: dict[str, Any]) -> list[str]:
    """Ids of registry arms marked finished (``status == "done"``)."""
    return [
        arm["id"]
        for arm in registry.get("arms", [])
        if isinstance(arm, dict)
        and arm.get("status") == "done"
        and isinstance(arm.get("id"), str)
    ]


def _best_ppl(metrics: dict[str, Any] | None) -> float | None:
    if not metrics:
        return None
    value = metrics.get("best_val_ppl")
    if isinstance(value, (int, float)):
        return float(value)
    loss = metrics.get("best_val_loss")
    if isinstance(loss, (int, float)) and math.isfinite(float(loss)):
        return math.exp(float(loss))
    return None


def _best_epoch(history: list[Any] | None, metrics: dict[str, Any] | None) -> int | None:
    if not history:
        return None
    key = "val_word_loss" if (metrics or {}).get("best_val_metric") == "word" else "val_loss"
    best_epoch: int | None = None
    best_loss: float | None = None
    for row in history:
        if not isinstance(row, dict):
            continue
        loss = row.get(key)
        if not isinstance(loss, (int, float)):
            continue
        if best_loss is None or loss < best_loss:
            best_loss, best_epoch = loss, row.get("epoch")
    return best_epoch


def _split(metrics: dict[str, Any] | None, split: str, key: str) -> Any:
    block = (metrics or {}).get(split)
    if not isinstance(block, dict):
        return None
    value = block.get(key)
    return value if isinstance(value, (int, float)) else None


def _word_ppl(metrics: dict[str, Any] | None, split: str) -> Any:
    block = (metrics or {}).get(split)
    if not isinstance(block, dict):
        return None
    subsets = block.get("subsets")
    if not isinstance(subsets, dict):
        return None
    word = subsets.get("word_target")
    if not isinstance(word, dict):
        return None
    value = word.get("perplexity")
    return value if isinstance(value, (int, float)) else None


def _extract_alpha(state_dict: Any) -> float | None:
    if not isinstance(state_dict, dict):
        return None
    value = state_dict.get("interlayer.alpha")
    if value is None:
        return None
    try:
        return float(value.item()) if hasattr(value, "item") else float(value)
    except (TypeError, ValueError):
        return None


def _checkpoint_alpha(ckpt: Path) -> float | None:
    if not ckpt.is_file():
        return None
    try:
        import torch

        obj = torch.load(ckpt, map_location="cpu", weights_only=False)
    except Exception:
        return None
    state = obj.get("model_state_dict", obj) if isinstance(obj, dict) else None
    return _extract_alpha(state)


def _build_row(arm_id: str, run_dir: Path) -> dict[str, Any]:
    metrics_path, history_path, ckpt_path = _find_variant_files(run_dir)
    metrics = _load_json(metrics_path) if metrics_path else None
    history = _load_json_list(history_path) if history_path else None
    copy_diag = (metrics or {}).get("copy_diagnostics")
    row: dict[str, Any] = {
        "arm": arm_id,
        "control_variable": CONTROL_VARIABLES.get(arm_id),
        "params": metrics.get("parameters") if metrics else None,
        "best_val_ppl": _best_ppl(metrics),
        "best_epoch": _best_epoch(history, metrics),
        "test_id_ppl": _split(metrics, "test_id", "perplexity"),
        "test_id_top1": _split(metrics, "test_id", "top1"),
        "test_id_word_ppl": _word_ppl(metrics, "test_id"),
        "test_ood_ppl": _split(metrics, "test_ood", "perplexity"),
        "test_ood_top1": _split(metrics, "test_ood", "top1"),
        "test_ood_word_ppl": _word_ppl(metrics, "test_ood"),
        "mean_p_generate": (
            copy_diag.get("mean_p_generate") if isinstance(copy_diag, dict) else None
        ),
        "alpha_final": _checkpoint_alpha(ckpt_path) if ckpt_path else None,
        "delta_vs_A01": None,
    }
    return row


def _queue_run_dirs(queue_file: Path) -> dict[str, str]:
    doc = _load_json(queue_file) or {"queue": []}
    run_dirs: dict[str, str] = {}
    for arm in doc.get("queue", []):
        if isinstance(arm, dict) and isinstance(arm.get("id"), str):
            run_dirs[arm["id"]] = arm.get("run_dir") or ""
    return run_dirs


def collect(arm_ids: list[str] | None, root: Path = ROOT) -> list[dict[str, Any]]:
    run_dirs = _queue_run_dirs(root / "state" / "training_queue.json")
    if arm_ids:
        ids = list(arm_ids)
    else:
        ids = list(run_dirs.keys())
        if BASELINE_ARM not in ids:
            ids.insert(0, BASELINE_ARM)

    rows: list[dict[str, Any]] = []
    baseline_ppl: float | None = None
    for arm_id in ids:
        recorded = run_dirs.get(arm_id)
        run_dir = root / recorded if recorded else RUNS_DIR / arm_id
        row = _build_row(arm_id, run_dir)
        rows.append(row)
        if arm_id == BASELINE_ARM:
            baseline_ppl = row["best_val_ppl"]

    for row in rows:
        if row["arm"] != BASELINE_ARM and row["best_val_ppl"] is not None and baseline_ppl is not None:
            row["delta_vs_A01"] = round(row["best_val_ppl"] - baseline_ppl, 4)
    return rows


def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_markdown(rows: list[dict[str, Any]]) -> str:
    headers = [HEADERS.get(column, column) for column in COLUMNS]
    lines = [
        "# Arm Summary",
        "",
        "Per-arm on-disk results; generated by ``code/tools/arm_summary.py``. "
        "Missing values are written ``null``.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(column)) for column in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize finished arm results")
    parser.add_argument("--arm", action="append", default=[], help="restrict to one arm")
    parser.add_argument("--json", action="store_true", help="print JSON instead of markdown")
    parser.add_argument("--root", default=None, help="repository root override")
    args = parser.parse_args(argv)

    root = Path(args.root) if args.root else ROOT
    rows = collect(args.arm or None, root=root)

    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        markdown = render_markdown(rows)
        OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_MD.write_text(markdown, encoding="utf-8")
        print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
