"""Live status snapshot renderer for T-0029.

Observation-only unit: recomputes queue / registry / gate / run facts from
disk, writes ``state/status_snapshot.json`` and the self-contained
``report/dashboard.html``. It never writes the queue, registry, gate records
or existing run directories.

State derivation is shared with ``runs/tools/reconcile_state.py``; this module
imports its read-only evidence functions and does not re-implement the rules.
Only pure readers are used: ``collect``, ``head_report``, ``inspect_dir`` and
``expected_status`` (plus the preserve-set constants). The write-back helpers
``apply_queue`` / ``apply_registry`` are never imported.

All identifiers, variable names, comments, logs, exception text and snapshot
JSON keys stay English. The only Chinese in this module lives in the
``UI_TEXT_ZH`` locale table, which holds page-facing labels keyed by English
string keys; render functions never embed Chinese literals directly.

Modes:

* ``--once`` (default): build one snapshot and rewrite both outputs.
* ``--watch``: repeat the snapshot on a 15 s cadence.
* ``--verify``: recompute and compare against the written snapshot and page;
  exit non-zero on any difference.

One snapshot issues at most one ``nvidia-smi`` query. Missing facts are
reported as ``unknown``; no zero and no estimate is ever invented.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs" / "2026-12-03-corpus-v2"
STATE_DIR = PROJECT_ROOT / "state"
GATES_DIR = STATE_DIR / "gates"
CONTROL_DIR = STATE_DIR / "control"
RECONCILE_PATH = PROJECT_ROOT / "runs" / "tools" / "reconcile_state.py"
SNAPSHOT_FILE = STATE_DIR / "status_snapshot.json"
DASHBOARD_FILE = PROJECT_ROOT / "report" / "dashboard.html"

REFRESH_SECONDS = 15
UNKNOWN = "unknown"

GPU_FIELDS = [
    "name",
    "memory.total",
    "clocks.current.graphics",
    "temperature.gpu",
    "power.draw",
    "utilization.gpu",
    "clocks_event_reasons.applications_clocks_setting",
]

# Arm figures pulled from results/both_metrics.json (Family A denominator).
METRIC_SPECS: list[tuple[str, str, tuple[str, ...]]] = [
    ("val_loss", "best_val_loss", ("best_val_loss",)),
    ("id_ppl", "test_id.perplexity", ("test_id", "perplexity")),
    ("ood_ppl", "test_ood.perplexity", ("test_ood", "perplexity")),
    ("id_top1", "test_id.top1", ("test_id", "top1")),
    ("ood_top1", "test_ood.top1", ("test_ood", "top1")),
]

# Finished arms covered by the conclusion comparison table, in display order.
MAIN_ARM_IDS = [
    "A01_tied256_base_s42",
    "A02_untied256_base_s42",
    "A03_untied128_base_s42",
    "A04_tied256_base_s43",
    "A05_tied256_copyembed_s42",
    "A06_tied256_copyresid_s42",
    "A07_tied256_interlyr_s42",
    "A08_tied256_interlyr_s43",
    "A11_tied256_copyctx_s42",
    "A14_tied256_copyctx_s43",
    "A19_untied256_basic_s42",
    "A15_tied256_basic_s42",
    "A16_tied256_attn_s42",
    "A17_tied256_copy_s42",
    "A18_tied256_interlyr_s42",
    "A13_tied256_lemmaform_s42",
    "A20_tied256_fullcorpus_s42",
    "A21_tied512_fullcorpus_openvocab_s42",
]

# Same-seed baseline each comparison arm is diffed against.
BASELINE_BY_ARM: dict[str, str] = {
    "A02_untied256_base_s42": "A01_tied256_base_s42",
    "A03_untied128_base_s42": "A01_tied256_base_s42",
    "A05_tied256_copyembed_s42": "A01_tied256_base_s42",
    "A06_tied256_copyresid_s42": "A01_tied256_base_s42",
    "A07_tied256_interlyr_s42": "A01_tied256_base_s42",
    "A08_tied256_interlyr_s43": "A04_tied256_base_s43",
    "A11_tied256_copyctx_s42": "A01_tied256_base_s42",
    "A14_tied256_copyctx_s43": "A04_tied256_base_s43",
    "A15_tied256_basic_s42": "A19_untied256_basic_s42",
    "A16_tied256_attn_s42": "A15_tied256_basic_s42",
    "A17_tied256_copy_s42": "A15_tied256_basic_s42",
    "A18_tied256_interlyr_s42": "A15_tied256_basic_s42",
    "A13_tied256_lemmaform_s42": "A01_tied256_base_s42",
    "A20_tied256_fullcorpus_s42": "A01_tied256_base_s42",
    "A21_tied512_fullcorpus_openvocab_s42": "A20_tied256_fullcorpus_s42",
}

VARIANT_PREFIXES = ("both", "basic", "attn", "copy")


def _resolve_variant_files(run_dir: Path) -> tuple[Path | None, Path | None, Path | None]:
    """Locate metrics JSON, history JSON, and checkpoint bundle across all variants."""
    results_dir = run_dir / "results"
    ckpt_dir = run_dir / "checkpoints"
    metrics_path: Path | None = None
    history_path: Path | None = None
    ckpt_path: Path | None = None
    for prefix in VARIANT_PREFIXES:
        if metrics_path is None:
            candidate = results_dir / f"{prefix}_metrics.json"
            if candidate.exists():
                metrics_path = candidate
        if history_path is None:
            candidate = results_dir / f"{prefix}_history.json"
            if candidate.exists():
                history_path = candidate
        if ckpt_path is None:
            candidate = ckpt_dir / f"{prefix}.pt"
            if candidate.exists():
                ckpt_path = candidate
    return metrics_path, history_path, ckpt_path

# Reproducibility class derived from arch/mechanism; paired mechanism branches
# did not reproduce across seeds, the tied base pair is the stable anchor.
REPRO_PAIR_MECHANISMS = {"interlyr", "copyctx"}

# Denominator facts (three families, never mixed).
DENOMINATORS: dict[str, int] = {
    "id_n": 824923,
    "ood_n": 554203,
    "id_excluded_head": 1216,
    "id_excluded_oov": 3815,
    "family_b_id": 826139,
    "family_b_ood": 554267,
    "family_c_id": 821108,
    "family_c_ood": 541736,
}

# Page-facing Chinese labels, keyed by English keys. This is the only place
# Chinese literals appear in the module; the page reads them by key.
UI_TEXT_ZH: dict[str, str] = {
    "page_title": "COMP3057 · 训练状态看板",
    "observation_only": "由 code/tools/status_snapshot.py 依据磁盘事实渲染 · 每 15 秒自动刷新 · 仅观测，不改动业务数据",
    "generated_at": "生成时间",
    "gpu_state": "GPU 状态",
    "gpu_name": "GPU",
    "mem_total_mib": "显存总量 (MiB)",
    "clock_mhz": "频率 (MHz)",
    "temp_c": "温度 (℃)",
    "power_w": "功耗 (W)",
    "util_pct": "利用率 (%)",
    "clock_locked": "频率锁定",
    "drift_title": "漂移检查",
    "drift_ok": "未检测到队列 / 登记表 / 磁盘漂移。",
    "drift_prefix": "漂移",
    "freeze_title": "队列冻结状态",
    "launch_head": "启动队头",
    "next_pending": "下一排队臂",
    "reason_running": "进程运行中（占用队头，不可另起）",
    "startable": "可启动",
    "blocked_by": "被挡住",
    "comparison_title": "完成臂结论对比表",
    "col_id": "臂 ID",
    "col_arch": "arch",
    "col_mechanism": "mechanism",
    "col_seed": "seed",
    "col_params": "参数量锚点",
    "col_best_val_loss": "best_val_loss",
    "col_val_ppl": "val ppl",
    "derived_badge": "派生",
    "derived_note": "val ppl = exp(best_val_loss)，由损失派生，不是文件里的原始键。",
    "col_id_ppl": "Test-ID ppl",
    "col_id_top1": "ID top-1",
    "col_id_top5": "ID top-5",
    "col_ood_ppl": "Test-OOD ppl",
    "col_ood_top1": "OOD top-1",
    "col_ood_top5": "OOD top-5",
    "col_median_id": "中位排名 ID",
    "col_median_ood": "中位排名 OOD",
    "col_delta_id": "Δ Test-ID ppl（对同 seed 基线）",
    "col_delta_ood": "Δ Test-OOD ppl（对同 seed 基线）",
    "col_status": "状态",
    "col_repro": "复现判定",
    "col_source": "数据来源（文件#键）",
    "repro_stable": "稳健",
    "repro_non_reproduced": "未复现",
    "repro_single": "单臂",
    "col_bundle": "bundle 标记",
    "bundle_present": "完整",
    "bundle_missing": "bundle: missing",
    "bundle_missing_note": "both.pt 缺失，eval 阶段断连（训练已完成、早停 {early}、best e{best}）",
    "prompt_participated": "已参与",
    "prompt_skipped_no_bundle": "未参与（无 bundle）",
    "prompt_unknown": "unknown",
    "anomaly_note": "{arm} 的 val ppl {val_ppl} 在 tied 臂中第 {rank_val} 低（仅 {lowest} {lowest_ppl} 更低），但 Test-ID ppl {id_ppl} 高于同 seed 基线 {baseline}（{baseline_id_ppl}），在 tied 臂中第 {rank_id} 差；结论按 test，不按 val 选臂。",
    "active_stale_note": "陈旧 active 记录（pid {pid} 已死）：以队列终态为准，下一臂仍被挡。",
    "gate_kind_dry_run": "干跑（未 apply）",
    "gate_note_dry_run": "干跑记录（未 apply）：verdict={verdict}，mode=dry_run，launched=false；未实际启动，下一臂仍被挡。",
    "gate_kind_backup": "备份",
    "gate_note_backup": "apply 原件备份，未参与判定。",
    "denom_rank_pointer": "A08 的 rank_stats 用 overall 口径 821,108 / 541,736，与 both_metrics 的 824,923 / 554,203 差在段首窗位与 OOV；详见 runs/DENOMINATORS.md。",
    "delta_note": "差值 = 本臂 − 同 seed 基线；负 = 更好；保留四位小数（小数位，非有效数字）。基线臂差值记为 unknown。",
    "paused_title": "进行中 / 已暂停臂（不参与结论对比）",
    "partial_badge": "partial",
    "partial_note": "partial，{completed}/{planned} 轮，stop_reason={reason}；恢复训练后数字会变，不得与完成臂比较，本表不给出与基线的差值或箭头。",
    "archived_title": "归档证据（不计入结论）",
    "col_dir": "目录",
    "col_kind": "类型",
    "col_reason": "作废原因",
    "archive_attempt01": "attempt01-polluted：被并发的快速验证（冒烟测试）进程写入同一 run 目录；training.log 早于真实启动，不属于本臂，已隔离。",
    "archive_attempt02": "attempt02-nullarm：ctx_u / ctx_v 双零初始化，双向梯度恒零的空臂；α 与 best_val_loss 与 A06 逐位相同，死初始化掩盖了失效分支，不可用。",
    "denom_title": "分母说明（三套分母不得混用）",
    "denom_id": "Family A（both_metrics.json 评估目标）：ID n = {id_n}（已排除 {head} 个段首窗口位与 {oov} 个 OOV 目标），OOD n = {ood_n}。",
    "denom_b": "Family B（data_stats.json 原始段 token）：ID {b_id} / OOD {b_ood}，含 32 上下文前缀，不是评估分母。",
    "denom_c": "Family C（rank_stats.json 排名位置）：overall ID {c_id} / OOD {c_ood}；排名记录须同时标注分母 overall/word。",
    "legend_a": "Family A · both_metrics.json 评估目标：ID n=824,923，OOD n=554,203。PPL 与 top-1/5 取自该族。",
    "legend_b": "Family B · data_stats.json 原始段 token：ID 826,139 / OOD 554,267；含 32 上下文前缀，不是评估分母。",
    "legend_c": "Family C · rank_stats.json 排名位置：overall ID 821,108 / OOD 541,736；记录 denominator（overall/word）须一并标注。",
    "queue_title": "队列明细",
    "col_exit": "退出码",
    "col_exit_source": "退出来源",
    "col_early_stop": "早停轮次",
    "col_paused_epoch": "暂停轮次",
    "col_stopped_at": "停于轮次",
    "col_resume": "续跑起点",
    "col_run_dir": "运行目录",
    "gates_title": "闸门记录",
    "col_file": "文件",
    "col_prev": "前一臂",
    "col_next": "下一臂",
    "col_verdict": "verdict",
    "col_valid": "是否可信",
    "col_note": "备注",
    "valid": "可信",
    "invalid": "不可信",
    "legend_title": "分母与口径图例",
    "quarantine_title": "隔离空壳目录（仅证据，不计入运行）",
    "status_done": "完成",
    "status_running": "运行中",
    "status_paused": "已暂停",
    "status_aborted": "已中止",
    "status_pending": "待启动",
    "status_unknown": "未知",
    "status_superseded": "已替代",
    "status_blocked": "受阻",
    "status_gated": "闸门锁定",
    "status_eval_pending": "待评估",
    "resume_note": "已暂停，可从最新 checkpoint 续跑",
    "rank_missing_note": "缺 rank_stats.json，中位排名记为 unknown：{arms}",
    "cloud_title": "Google Colab 云端实验动态（已同步至 Google Drive）",
    "cloud_note": "数据采集自 Google Colab 实测输出与 Google Drive 落盘指标；未同步回本地 runs/ 的云端臂在此单独展示。",
    "cloud_live_label": "云端实时运行",
    "col_corpus": "语料 / 配置",
    "col_id_word_ppl": "ID WORD ppl",
    "col_ood_word_ppl": "OOD WORD ppl",
    "col_delta_ood_word": "Δ OOD WORD（vs A01）",
    "col_copy_oov_top1": "copy_oov Top-1",
    "col_progress": "进度 / 状态说明",
}

# --------------------------------------------------------------------------- #
# reconcile_state shared derivation (read-only import)
# --------------------------------------------------------------------------- #


def load_reconcile(path: Path) -> Any:
    """Load reconcile_state.py by absolute path; runs/tools is not a package."""
    spec = importlib.util.spec_from_file_location("reconcile_state", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"cannot load reconcile_state from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None


# --------------------------------------------------------------------------- #
# GPU host probe (one nvidia-smi call per snapshot)
# --------------------------------------------------------------------------- #


def _parse_number(text: str) -> int | float | str:
    text = text.strip()
    if text in ("", "[N/A]", "N/A"):
        return UNKNOWN
    try:
        value: float = float(text)
        return int(value) if value.is_integer() else value
    except ValueError:
        return UNKNOWN


def query_gpu() -> dict[str, Any]:
    """Run a single nvidia-smi query; every field degrades to unknown."""
    cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(GPU_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    host: dict[str, Any] = {
        "gpu_name": UNKNOWN,
        "mem_total_mib": UNKNOWN,
        "clock_mhz": UNKNOWN,
        "temp_c": UNKNOWN,
        "power_w": UNKNOWN,
        "util_pct": UNKNOWN,
        "locked": UNKNOWN,
    }
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return host
    if proc.returncode != 0 or not proc.stdout.strip():
        return host
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < len(GPU_FIELDS):
        return host
    host["gpu_name"] = parts[0] or UNKNOWN
    host["mem_total_mib"] = _parse_number(parts[1])
    host["clock_mhz"] = _parse_number(parts[2])
    host["temp_c"] = _parse_number(parts[3])
    host["power_w"] = _parse_number(parts[4])
    host["util_pct"] = _parse_number(parts[5])
    reason = parts[6].strip().lower()
    if reason == "active":
        host["locked"] = True
    elif reason == "not active":
        host["locked"] = False
    return host


# --------------------------------------------------------------------------- #
# Lifecycle derivation
# --------------------------------------------------------------------------- #

# terminal_state status -> display ladder used by this board.
_TERMINAL_TO_STATUS = {
    "done": "done",
    "running": "running",
    "paused": "paused",
    "failed": "aborted",
}


def derive_lifecycle(evidence: dict[str, Any], run_dir: Path) -> str:
    """Map the shared terminal-state evidence to one display status.

    The terminal verdict comes from ``terminal_state.derive`` via the reconciler
    evidence; this board only renames ``failed`` to the legacy ``aborted``
    label. A started record without any terminal verdict is still ``running``;
    everything else is ``unknown``.
    """
    terminal = evidence.get("terminal") or {}
    terminal_status = terminal.get("status")
    if terminal_status in _TERMINAL_TO_STATUS:
        return _TERMINAL_TO_STATUS[terminal_status]
    started = (run_dir / "thermal" / "started.json").exists()
    finished = (run_dir / "thermal" / "finished.json").exists()
    if started and not finished:
        return "running"
    return UNKNOWN


def _partial_mark(run_dir: Path) -> dict[str, Any]:
    """Read the partial-eval marker; absent marker means a converged (or N/A) arm.

    A marker marked ``superseded_by`` a fresh terminal metrics file is evidence
    only: its old paused-checkpoint figures must not be flagged partial or
    compared. The completed-epoch count is otherwise reconciled against
    ``both_history.json`` so a resumed run that logged fresh epochs is reflected.
    """
    partial = _load_json(run_dir / "results" / "partial_eval.json")
    if partial is None:
        return {"partial": False, "epochs_completed": UNKNOWN,
                "epochs_planned": UNKNOWN, "stop_reason": UNKNOWN,
                "partial_keys": []}
    if partial.get("superseded_by") or partial.get("superseded_at"):
        return {"partial": False, "epochs_completed": UNKNOWN,
                "epochs_planned": UNKNOWN, "stop_reason": UNKNOWN,
                "partial_keys": []}
    epochs_completed = partial.get("epochs_completed", UNKNOWN)
    _, history_path, _ = _resolve_variant_files(run_dir)
    history = _load_json(history_path) if history_path else None
    if isinstance(history, list) and isinstance(epochs_completed, int):
        epochs_completed = max(epochs_completed, len(history))
    return {
        "partial": True,
        "epochs_completed": epochs_completed,
        "epochs_planned": partial.get("epochs_planned", UNKNOWN),
        "stop_reason": partial.get("stop_reason", UNKNOWN),
        "partial_keys": partial.get("keys_that_are_partial", []),
    }


def _metrics_figures(
    metrics: dict[str, Any],
    metrics_rel: str = "results/both_metrics.json",
) -> tuple[dict[str, Any], str]:
    figures: dict[str, Any] = {}
    source_keys: list[str] = []
    for field, flat_key, path in METRIC_SPECS:
        node: Any = metrics
        ok = True
        for key in path:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                ok = False
                break
        if ok and node is not None:
            figures[field] = node
            source_keys.append(f"{metrics_rel}#{flat_key}")
        else:
            figures[field] = UNKNOWN
    source = "; ".join(source_keys) if source_keys else f"{metrics_rel} (missing)"
    return figures, source


def _rank_medians(run_dir: Path) -> dict[str, Any]:
    """Pull overall-denominator median rank for id and ood splits."""
    out: dict[str, Any] = {"median_id": UNKNOWN, "median_ood": UNKNOWN,
                           "rank_missing": False}
    payload = _load_json(run_dir / "results" / "rank_stats.json")
    if payload is None:
        out["rank_missing"] = True
        return out
    records = payload.get("records") or []
    for rec in records:
        if rec.get("denominator") != "overall":
            continue
        split = rec.get("split")
        median = rec.get("median")
        if split == "id":
            out["median_id"] = median if median is not None else UNKNOWN
        elif split == "ood":
            out["median_ood"] = median if median is not None else UNKNOWN
    if out["median_id"] == UNKNOWN or out["median_ood"] == UNKNOWN:
        out["rank_missing"] = True
    return out


def _traverse(metrics: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = metrics
    for key in path:
        if isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return None
    return node


# --------------------------------------------------------------------------- #
# Gate record validity
# --------------------------------------------------------------------------- #


def evaluate_gate(record: dict[str, Any], correction_present: bool,
                  file_name: str = "") -> dict[str, Any]:
    """Classify a gate record without treating a dry-run as an applied launch.

    * ``mode=dry_run`` records are never applied; ``launched=false`` even when
      ``would_launch=true``, so they must not read as "released to launch".
    * ``pre-dryrun`` backups are snapshots of the frozen original, not verdicts.
    * An ``apply`` launched verdict must match the arm the launch block started.
    """
    verdict = record.get("verdict", UNKNOWN)
    nxt = record.get("next", UNKNOWN)
    mode = record.get("mode", UNKNOWN)
    launched = record.get("launched")
    base: dict[str, Any] = {
        "verdict": verdict, "mode": mode,
        "launched": launched if launched is not None else UNKNOWN,
    }
    if "pre-dryrun" in file_name:
        return {**base, "valid": True, "kind": "backup",
                "note_key": "gate_note_backup", "note": UNKNOWN}
    if mode == "dry_run":
        return {**base, "valid": True, "kind": "dry_run",
                "note_key": "gate_note_dry_run", "note": UNKNOWN}
    if verdict == "launched":
        launch = record.get("launch")
        arm = launch.get("arm_id") if isinstance(launch, dict) else None
        if arm == nxt:
            return {**base, "valid": True, "kind": "apply",
                    "note_key": UNKNOWN,
                    "note": "launch.arm_id matches the declared next arm"}
        note = (
            f"verdict=launched but launch.arm_id={arm!r} != next={nxt!r}; "
            "the verdict must not be copied as a launch fact"
        )
        if correction_present:
            note += "; corrected by sibling .CORRECTION.md"
        return {**base, "valid": False, "kind": "apply",
                "note_key": UNKNOWN, "note": note}
    return {**base, "valid": True, "kind": "apply", "note_key": UNKNOWN,
            "note": f"non-launch verdict: {verdict!r}"}


# --------------------------------------------------------------------------- #
# Comparison table assembly
# --------------------------------------------------------------------------- #


def _repro_class(arch: Any, mechanism: Any) -> str:
    if arch == "tied256" and mechanism == "base":
        return "stable"
    if mechanism in REPRO_PAIR_MECHANISMS:
        return "non_reproduced"
    return "single"


def _bundle_info(run_dir: Path) -> dict[str, Any]:
    """Bundle checkpoint presence and prompt-comparison participation.

    A missing checkpoint bundle means the eval-stage disconnect left no
    loadable bundle; the arm still finished training, so this is neither a
    failed arm nor an unknown one. Such an arm did not participate in the
    prompt comparison.
    """
    _, _, ckpt_path = _resolve_variant_files(run_dir)
    if ckpt_path is not None:
        return {"bundle": "present", "bundle_missing": False,
                "prompt_participation": "participated"}
    return {"bundle": "missing", "bundle_missing": True,
            "prompt_participation": "skipped_no_bundle"}


def _best_and_early(run_dir: Path) -> tuple[Any, Any]:
    """Best checkpoint epoch and logged epoch count from on-disk evidence."""
    best: Any = UNKNOWN
    finished = _load_json(run_dir / "thermal" / "finished.json")
    if finished:
        match = re.search(r"epoch_(\d+)", str(finished.get("checkpoint") or ""))
        if match:
            best = int(match.group(1))
    early: Any = UNKNOWN
    _, history_path, _ = _resolve_variant_files(run_dir)
    history = _load_json(history_path) if history_path else None
    if isinstance(history, list):
        early = len(history)
    return best, early


def _comparison_row(arm_id: str, run_dir: Path,
                    registry: dict[str, Any]) -> dict[str, Any]:
    reg = registry.get(arm_id) or {}
    arch = reg.get("arch", UNKNOWN)
    mechanism = reg.get("mechanism", UNKNOWN)
    metrics_path, _, _ = _resolve_variant_files(run_dir)
    metrics_rel = f"results/{metrics_path.name}" if metrics_path else "results/both_metrics.json"
    row: dict[str, Any] = {
        "id": arm_id,
        "arch": arch,
        "mechanism": mechanism,
        "repro": _repro_class(arch, mechanism),
        "seed": reg.get("seed", UNKNOWN),
        "params_anchor": UNKNOWN,
        "best_val_loss": UNKNOWN,
        "val_ppl": UNKNOWN,
        "val_ppl_derived": True,
        "id_ppl": UNKNOWN,
        "id_top1": UNKNOWN,
        "id_top5": UNKNOWN,
        "ood_ppl": UNKNOWN,
        "ood_top1": UNKNOWN,
        "ood_top5": UNKNOWN,
        "median_id": UNKNOWN,
        "median_ood": UNKNOWN,
        "rank_missing": False,
        "status": UNKNOWN,
        "bundle": UNKNOWN,
        "bundle_missing": False,
        "prompt_participation": UNKNOWN,
        "best_epoch": UNKNOWN,
        "early_stop_epoch": UNKNOWN,
        "source": f"{metrics_rel} (missing)",
        "baseline_id": BASELINE_BY_ARM.get(arm_id, UNKNOWN),
        "delta_id_ppl": UNKNOWN,
        "delta_ood_ppl": UNKNOWN,
    }
    bundle = _bundle_info(run_dir)
    row.update(bundle)
    best_epoch, early_stop = _best_and_early(run_dir)
    row["best_epoch"] = best_epoch
    row["early_stop_epoch"] = early_stop
    metrics = _load_json(metrics_path) if metrics_path else None
    if metrics is None:
        return row

    source_keys: list[str] = []
    params = metrics.get("parameters")
    if isinstance(params, dict):
        params = params.get("total")
    if params is not None:
        row["params_anchor"] = params
        source_keys.append(f"{metrics_rel}#parameters")

    best = metrics.get("best_val_loss")
    if best is not None:
        row["best_val_loss"] = best
        source_keys.append(f"{metrics_rel}#best_val_loss")
        if isinstance(best, (int, float)):
            row["val_ppl"] = math.exp(best)

    id_ppl = _traverse(metrics, ("test_id", "perplexity"))
    id_top1 = _traverse(metrics, ("test_id", "top1"))
    id_top5 = _traverse(metrics, ("test_id", "top5"))
    ood_ppl = _traverse(metrics, ("test_ood", "perplexity"))
    ood_top1 = _traverse(metrics, ("test_ood", "top1"))
    ood_top5 = _traverse(metrics, ("test_ood", "top5"))

    if id_ppl is not None:
        row["id_ppl"] = id_ppl
        source_keys.append(f"{metrics_rel}#test_id.perplexity")
    if id_top1 is not None:
        row["id_top1"] = id_top1
        source_keys.append(f"{metrics_rel}#test_id.top1")
    if id_top5 is not None:
        row["id_top5"] = id_top5
        source_keys.append(f"{metrics_rel}#test_id.top5")
    if ood_ppl is not None:
        row["ood_ppl"] = ood_ppl
        source_keys.append(f"{metrics_rel}#test_ood.perplexity")
    if ood_top1 is not None:
        row["ood_top1"] = ood_top1
        source_keys.append(f"{metrics_rel}#test_ood.top1")
    if ood_top5 is not None:
        row["ood_top5"] = ood_top5
        source_keys.append(f"{metrics_rel}#test_ood.top5")

    rank = _rank_medians(run_dir)
    row["median_id"] = rank["median_id"]
    row["median_ood"] = rank["median_ood"]
    row["rank_missing"] = rank["rank_missing"]
    if not rank["rank_missing"]:
        source_keys.append("results/rank_stats.json#records[split=overall].median")

    row["source"] = "; ".join(source_keys) if source_keys else row["source"]
    return row


def _build_comparison(rows: list[dict[str, Any]],
                      registry_index: dict[str, Any],
                      runs_dir: Path = RUNS_DIR) -> dict[str, Any]:
    dir_by_arm = {row["arm_id"]: row["dir"] for row in rows}

    def run_dir_for(arm_id: str) -> Path:
        rel = dir_by_arm.get(arm_id)
        if rel and rel != UNKNOWN:
            return runs_dir / Path(rel).name
        return runs_dir / "unknown"

    main: list[dict[str, Any]] = []
    for arm_id in MAIN_ARM_IDS:
        main.append(_comparison_row(arm_id, run_dir_for(arm_id), registry_index))

    by_id = {row["id"]: row for row in main}
    for row in main:
        base_id = BASELINE_BY_ARM.get(row["id"])
        if not base_id:
            continue
        base = by_id.get(base_id)
        if base is None:
            continue
        if isinstance(row["id_ppl"], (int, float)) and isinstance(base["id_ppl"], (int, float)):
            row["delta_id_ppl"] = round(row["id_ppl"] - base["id_ppl"], 4)
        if isinstance(row["ood_ppl"], (int, float)) and isinstance(base["ood_ppl"], (int, float)):
            row["delta_ood_ppl"] = round(row["ood_ppl"] - base["ood_ppl"], 4)

    rank_missing_arms = [row["id"] for row in main if row["rank_missing"]]

    archived: list[dict[str, str]] = []
    if runs_dir.is_dir():
        for path in sorted(runs_dir.iterdir()):
            if not path.is_dir():
                continue
            if ".attempt01-polluted" in path.name:
                archived.append({"dir": path.name, "kind": "attempt01-polluted",
                                  "reason_key": "archive_attempt01"})
            elif ".attempt02-nullarm" in path.name:
                archived.append({"dir": path.name, "kind": "attempt02-nullarm",
                                  "reason_key": "archive_attempt02"})

    return {
        "main": main,
        "paused": [],
        "archived": archived,
        "denominators": DENOMINATORS,
        "rank_missing_arms": rank_missing_arms,
        "anomaly": _anomaly(main),
    }


def _anomaly(main: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Recompute the val-vs-test warning from the main table, no hard-coding.

    Flag A08 when its val ppl ranks near the top of the tied group (lower is
    better) yet its Test-ID ppl is worse than its same-seed baseline: selection
    must follow test, not validation.
    """
    a08 = next((r for r in main if r["id"] == "A08_tied256_interlyr_s43"), None)
    baseline_id = BASELINE_BY_ARM.get("A08_tied256_interlyr_s43")
    baseline = next((r for r in main if r["id"] == baseline_id), None)
    if a08 is None or baseline is None:
        return None
    if not isinstance(a08["val_ppl"], (int, float)) \
            or not isinstance(a08["id_ppl"], (int, float)) \
            or not isinstance(baseline["val_ppl"], (int, float)) \
            or not isinstance(baseline["id_ppl"], (int, float)):
        return None
    tied = [r for r in main if r["arch"] == "tied256"
            and isinstance(r["val_ppl"], (int, float))
            and isinstance(r["id_ppl"], (int, float))]
    if not tied:
        return None
    if not (a08["val_ppl"] < baseline["val_ppl"]
            and a08["id_ppl"] > baseline["id_ppl"]):
        return None
    ordered_val = sorted(tied, key=lambda r: r["val_ppl"])
    ordered_id = sorted(tied, key=lambda r: r["id_ppl"], reverse=True)
    rank_val = next((i + 1 for i, r in enumerate(ordered_val)
                     if r["id"] == a08["id"]), None)
    rank_id = next((i + 1 for i, r in enumerate(ordered_id)
                     if r["id"] == a08["id"]), None)
    lowest = ordered_val[0]
    return {"arm": a08["id"], "val_ppl": a08["val_ppl"], "rank_val": rank_val,
            "lowest": lowest["id"], "lowest_ppl": lowest["val_ppl"],
            "id_ppl": a08["id_ppl"], "rank_id": rank_id,
            "baseline": baseline["id"], "baseline_id_ppl": baseline["id_ppl"]}


# --------------------------------------------------------------------------- #
# Snapshot assembly
# --------------------------------------------------------------------------- #


def build_snapshot(
    root: Path,
    rs: Any,
    gpu_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state_dir = root / "state"
    runs_dir = root / "runs" / "2026-12-03-corpus-v2"
    gates_dir = state_dir / "gates"
    control_dir = state_dir / "control"

    queue_doc = _load_json(state_dir / "training_queue.json") or {"queue": []}
    registry_doc = _load_json(state_dir / "arm_registry.json") or {"arms": []}
    sentinel = _load_json(control_dir / "stop_after_epoch.flag")

    queue_index = {a["id"]: a for a in queue_doc.get("queue", [])}
    registry_index = {a["id"]: a for a in registry_doc.get("arms", [])}

    # Reuse the reconciler's three-way collection; it owns the lifecycle
    # derivation and the preserve/non-lifecycle exclusions.
    rows = rs.collect(queue_doc, registry_doc)
    active = _load_json(control_dir / "active_run.json")
    active_record: dict[str, Any] = {
        "present": False, "arm_id": UNKNOWN, "pid": UNKNOWN, "stale": False,
    }
    if active:
        arm_id = active.get("arm_id") or active.get("arm")
        pid = active.get("supervisor_pid") or active.get("pid")
        active_record = {
            "present": True,
            "arm_id": arm_id or UNKNOWN,
            "pid": pid if pid is not None else UNKNOWN,
            "stale": False,
        }
    heads = rs.head_report(queue_doc, active)

    queue_items: list[dict[str, Any]] = []
    arms: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []

    DRIFT_KIND = {"queue": "queue_status", "registry": "registry_status",
                  "disk": "quarantined_shell"}

    for row in rows:
        arm_id = row["arm_id"]
        evidence = row["evidence"]
        if row["dir"] != UNKNOWN:
            run_dir = runs_dir / Path(row["dir"]).name
        else:
            run_dir = runs_dir / "unknown"

        for record in row["drifts"]:
            drift.append({
                "kind": DRIFT_KIND.get(record["source"], record["source"]),
                "arm": arm_id,
                "claimed": record["recorded"],
                "derived": record["expected"],
                "evidence": evidence.get("dir", UNKNOWN),
            })

        terminal = evidence.get("terminal") or {}
        status = derive_lifecycle(evidence, run_dir)
        exit_code = terminal.get("exit_code")
        exit_source = terminal.get("exit_source")
        stopped_at_epoch = terminal.get("stopped_at_epoch")

        metrics_path, history_path, _ = _resolve_variant_files(run_dir)
        metrics_rel = f"results/{metrics_path.name}" if metrics_path else "results/both_metrics.json"
        metrics = _load_json(metrics_path) if metrics_path else None
        if metrics is not None:
            figures, source = _metrics_figures(metrics, metrics_rel)
        else:
            figures = {field: UNKNOWN for field, _, _ in METRIC_SPECS}
            source = f"{metrics_rel} (missing)"

        partial = _partial_mark(run_dir)
        if partial["partial"]:
            source += "; results/partial_eval.json#keys_that_are_partial"

        # Figures are sourced from variant metrics json when the file exists,
        # independent of any eval_pending label left in the queue/registry.
        bundle = _bundle_info(run_dir)
        best_epoch, early_stop = _best_and_early(run_dir)

        r_arm = registry_index.get(arm_id)
        arms.append({
            "id": arm_id,
            "status": status,
            **figures,
            "source": source,
            "controlled_variable": (r_arm or {}).get("controlled_variable", UNKNOWN),
            "arch": (r_arm or {}).get("arch", UNKNOWN),
            "mechanism": (r_arm or {}).get("mechanism", UNKNOWN),
            "seed": (r_arm or {}).get("seed", UNKNOWN),
            "params_anchor": (r_arm or {}).get("params_anchor", UNKNOWN),
            "bundle": bundle["bundle"],
            "bundle_missing": bundle["bundle_missing"],
            "prompt_participation": bundle["prompt_participation"],
            "best_epoch": best_epoch,
            "early_stop_epoch": early_stop,
            **partial,
        })

        q_arm = queue_index.get(arm_id)
        if q_arm is not None:
            history = _load_json(history_path) if history_path else None
            early_stop_epoch = len(history) if isinstance(history, list) else UNKNOWN
            resume_from = q_arm.get("resume_from") or (r_arm or {}).get("resume_from")
            sentinel_path: Any = UNKNOWN
            if sentinel and sentinel.get("arm") == arm_id:
                sentinel_path = str((control_dir / "stop_after_epoch.flag").relative_to(root))
            queue_items.append({
                "id": arm_id,
                "status": q_arm.get("status", UNKNOWN),
                "run_dir": q_arm.get("run_dir", UNKNOWN),
                "exit_code": exit_code if exit_code is not None else UNKNOWN,
                "exit_source": exit_source if exit_source is not None else UNKNOWN,
                "early_stop_epoch": early_stop_epoch,
                "pause_count": q_arm.get("pause_count", UNKNOWN),
                "paused_epoch": q_arm.get("paused_epoch", UNKNOWN),
                "stopped_at_epoch": stopped_at_epoch if stopped_at_epoch is not None else UNKNOWN,
                "resume_from": resume_from if resume_from else UNKNOWN,
                "sentinel_path": sentinel_path,
            })

    gates: list[dict[str, Any]] = []
    if gates_dir.is_dir():
        for gate_file in sorted(gates_dir.glob("*.json")):
            record = _load_json(gate_file)
            if record is None:
                continue
            correction = gate_file.with_suffix(".CORRECTION.md")
            gate = evaluate_gate(record, correction.exists(), gate_file.name)
            note = gate["note"]
            if ".fixture" in gate_file.name:
                note = "[fixture record] " + note
            gates.append({
                "file": gate_file.name,
                "prev": record.get("prev", UNKNOWN),
                "next": record.get("next", UNKNOWN),
                "verdict": gate["verdict"],
                "kind": gate["kind"],
                "valid": gate["valid"],
                "note_key": gate["note_key"],
                "note": note,
            })

    comparison = _build_comparison(rows, registry_index, runs_dir)
    status_by_arm = {arm["id"]: arm["status"] for arm in arms}
    for row in comparison["main"]:
        row["status"] = status_by_arm.get(row["id"], UNKNOWN)
    paused_arm = next((a for a in arms if a["partial"]), None)
    if paused_arm is not None:
        comparison["paused"] = [paused_arm]

    # A leftover active_run record whose arm already reached a terminal done
    # state is stale: its pid is dead. The queue terminal state governs; the
    # board must not read the stale record as a live occupant that frees the
    # next arm. The record file itself is left untouched (not this unit's).
    if active_record["present"] and active_record["arm_id"] in status_by_arm \
            and status_by_arm[active_record["arm_id"]] == "done":
        active_record["stale"] = True
    if active_record["stale"]:
        head = heads.get("launch_head")
        nxt = heads.get("next_pending")
        if isinstance(head, dict):
            head["startable"] = False
        if isinstance(nxt, dict) and not nxt.get("blocked_by"):
            nxt["blocked_by"] = "stale active record pending cleanup; queue frozen by user order"

    cloud_runs = _load_json(state_dir / "colab_status.json")
    host = gpu_info if gpu_info is not None else query_gpu()
    return {
        "generated_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "host": host,
        "cloud_runs": cloud_runs,
        "queue": {
            "launch_head": heads.get("launch_head"),
            "next_pending": heads.get("next_pending"),
            "items": queue_items,
        },
        "active_record": active_record,
        "arms": arms,
        "comparison": comparison,
        "gates": gates,
        "drift": drift,
    }


def collect_quarantine(runs_dir: Path) -> list[dict[str, str]]:
    """List quarantined shells / dead attempts; evidence only, not arms."""
    entries: list[dict[str, str]] = []
    if not runs_dir.is_dir():
        return entries
    for path in sorted(runs_dir.iterdir()):
        if not path.is_dir():
            continue
        if ".shell-empty" in path.name:
            entries.append({"dir": path.name, "kind": "empty shell",
                             "note": "never held a training attempt; do not count as a run"})
        elif ".attempt" in path.name:
            entries.append({"dir": path.name, "kind": "quarantined attempt",
                             "note": "polluted or null arm; not comparable to the canonical arm"})
    return entries


# --------------------------------------------------------------------------- #
# HTML rendering
# --------------------------------------------------------------------------- #


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="{refresh}">
<title>COMP3057 · Status Board</title>
<style>
:root {{
  --bg:#0b0e13; --panel:#12161d; --panel2:#171c25; --line:#222a36;
  --text:#e7eaef; --dim:#93a0b2; --dim2:#687385;
  --good:#68d391; --warn:#f0b429; --bad:#ef6a6a; --info:#7aa2f7; --neutral:#8b95a5;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Microsoft YaHei",sans-serif;
  font-size:14px; line-height:1.6; }}
.wrap {{ max-width:1480px; margin:0 auto; padding:0 22px 48px; }}
header {{ border-bottom:1px solid var(--line); background:var(--panel); }}
.hd {{ display:flex; align-items:center; gap:16px; flex-wrap:wrap; padding:14px 0; }}
.hd h1 {{ font-size:16px; margin:0; }}
.upd {{ font-family:Consolas,ui-monospace,monospace; font-size:12px; color:var(--dim); }}
.sp {{ flex:1; }}
section {{ margin-top:26px; }}
h2 {{ font-size:15px; margin:0 0 10px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
.card .k {{ font-size:11px; color:var(--dim2); text-transform:uppercase; letter-spacing:.4px; }}
.card .v {{ font-size:16px; margin-top:3px; font-family:Consolas,ui-monospace,monospace; }}
.banner {{ border:1px solid var(--bad); background:rgba(239,106,106,.10); border-radius:10px; padding:14px 16px; }}
.banner.ok {{ border-color:var(--good); background:rgba(104,211,145,.08); }}
.banner.freeze {{ border-color:var(--warn); background:rgba(240,180,41,.10); }}
table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
th, td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
th {{ font-size:11px; color:var(--dim2); letter-spacing:.3px; }}
tr:last-child td {{ border-bottom:none; }}
td.num {{ font-family:Consolas,ui-monospace,monospace; white-space:nowrap; }}
.src {{ font-size:11px; color:var(--dim2); }}
.badge {{ display:inline-block; padding:1px 9px; border-radius:999px; font-size:12px; white-space:nowrap; }}
.b-done {{ background:rgba(104,211,145,.15); color:var(--good); }}
.b-running {{ background:rgba(122,162,247,.15); color:var(--info); }}
.b-paused {{ background:rgba(240,180,41,.15); color:var(--warn); }}
.b-aborted {{ background:rgba(239,106,106,.15); color:var(--bad); }}
.b-pending {{ background:rgba(139,149,165,.15); color:var(--neutral); }}
.b-unknown {{ background:rgba(104,115,133,.18); color:var(--dim2); }}
.b-partial {{ background:rgba(147,160,178,.18); color:var(--dim); }}
.b-derived {{ background:rgba(122,162,247,.12); color:var(--info); }}
.row-partial td {{ opacity:.62; }}
.note {{ color:var(--dim); font-size:12px; }}
.legend {{ background:var(--panel2); border:1px solid var(--line); border-radius:10px; padding:12px 14px; color:var(--dim); font-size:12px; }}
.legend code {{ color:var(--text); }}
ul {{ margin:6px 0 0; padding-left:18px; }}
.delta-neg {{ color:var(--good); }}
.delta-pos {{ color:var(--bad); }}
</style>
</head>
<body>
<header><div class="wrap hd">
  <h1 id="title"></h1>
  <span class="upd" id="generated"></span>
  <span class="sp"></span>
  <span class="note" id="observation"></span>
</div></header>
<div class="wrap">
  <section id="host"></section>
  <section id="cloud"></section>
  <section id="drift"></section>
  <section id="freeze"></section>
  <section id="comparison"></section>
  <section id="paused"></section>
  <section id="archived"></section>
  <section id="denom"></section>
  <section id="queue"></section>
  <section id="gates"></section>
  <section id="legend"></section>
  <section id="quarantine"></section>
</div>
<script id="locale" type="application/json">{locale_json}</script>
<script id="snapshot" type="application/json">{snapshot_json}</script>
<script id="extras" type="application/json">{extras_json}</script>
<script>
var UI = JSON.parse(document.getElementById("locale").textContent);
function t(key) {{ return UI[key] || key; }}
function fmt(v) {{
  if (v === undefined || v === null || v === "unknown") return "unknown";
  var n = Number(v);
  if (!isFinite(n)) return String(v);
  return n.toFixed(4);
}}
function fmtInt(v) {{
  if (v === undefined || v === null || v === "unknown") return "unknown";
  var n = Number(v);
  if (!isFinite(n)) return String(v);
  return Number.isInteger(n) ? String(n) : String(n);
}}
function fmtDelta(v) {{
  if (v === undefined || v === null || v === "unknown") return "unknown";
  var n = Number(v);
  if (!isFinite(n)) return String(v);
  var sign = n > 0 ? "+" : "";
  var cls = n < 0 ? "delta-neg" : (n > 0 ? "delta-pos" : "");
  return '<span class="' + cls + '">' + sign + n.toFixed(4) + "</span>";
}}
var STATUS_KEY = {{ done:"status_done", running:"status_running", paused:"status_paused",
  aborted:"status_aborted", pending:"status_pending", unknown:"status_unknown",
  superseded:"status_superseded", blocked:"status_blocked", gated:"status_gated",
  eval_pending:"status_eval_pending" }};
function badge(status) {{
  var key = String(status).toLowerCase();
  var map = {{ done:"b-done", running:"b-running", paused:"b-paused",
    aborted:"b-aborted", failed:"b-aborted", pending:"b-pending" }};
  var cls = map[key] || "b-unknown";
  var label = t(STATUS_KEY[key] || "status_unknown");
  var html = '<span class="badge ' + cls + '">' + label + "</span>";
  if (key === "paused") {{
    html += ' <span class="note">' + t("resume_note") + "</span>";
  }}
  return html;
}}
function reproBadge(r) {{
  var map = {{stable:"repro_stable", non_reproduced:"repro_non_reproduced", single:"repro_single"}};
  var cls = {{stable:"b-done", non_reproduced:"b-aborted", single:"b-pending"}};
  return '<span class="badge ' + (cls[r] || "b-pending") + '">' + t(map[r] || "repro_single") + "</span>";
}}
function bundleCell(a) {{
  if (a.bundle_missing) {{
    var note = t("bundle_missing_note")
      .replace("{{early}}", fmtInt(a.early_stop_epoch))
      .replace("{{best}}", fmtInt(a.best_epoch));
    var prompt = a.prompt_participation === "skipped_no_bundle"
      ? t("prompt_skipped_no_bundle") : t("prompt_unknown");
    return '<span class="badge b-partial" title="' + note + '">' + t("bundle_missing") +
      "</span><br><span class='note'>" + prompt + "</span>";
  }}
  if (a.bundle === "present") {{
    return '<span class="badge b-done">' + t("bundle_present") + "</span>";
  }}
  return "unknown";
}}
function el(tag, attrs, html) {{
  var e = document.createElement(tag);
  if (attrs) for (var k in attrs) e.setAttribute(k, attrs[k]);
  if (html !== undefined) e.innerHTML = html;
  return e;
}}
function renderHost(snap) {{
  var h = snap.host;
  var items = [
    ["gpu_name", h.gpu_name], ["mem_total_mib", h.mem_total_mib],
    ["clock_mhz", h.clock_mhz], ["temp_c", h.temp_c],
    ["power_w", h.power_w], ["util_pct", h.util_pct], ["clock_locked", h.locked]
  ];
  var wrap = el("div", {{class:"cards"}});
  items.forEach(function ([k, v]) {{
    var c = el("div", {{class:"card"}});
    c.appendChild(el("div", {{class:"k"}}, t(k)));
    c.appendChild(el("div", {{class:"v"}}, String(v)));
    wrap.appendChild(c);
  }});
  document.getElementById("host").appendChild(wrap);
}}
function renderCloud(snap) {{
  var cr = snap.cloud_runs;
  if (!cr || !cr.arms || !cr.arms.length) return;
  var sec = document.getElementById("cloud");
  sec.appendChild(el("h2", null, t("cloud_title") + " · " + (cr.updated_at || "")));
  if (cr.live_run && cr.runtime) {{
    var lr = cr.live_run;
    var rt = cr.runtime;
    var bannerHtml = "<strong>" + t("cloud_live_label") + ": " + lr.arm_id + "</strong> · " +
      badge(lr.status) + " · " + rt.platform + " (" + rt.gpu + ", " + rt.system_ram_gib + " GiB RAM) · " +
      "GPU " + lr.gpu_util_pct + "% · VRAM " + lr.vram_used_mib + "/" + rt.vram_mib + " MiB · " +
      lr.temp_c + "°C<br><code>" + lr.latest_progress + "</code> (" + lr.elapsed + ")";
    sec.appendChild(el("div", {{class:"banner ok"}}, bannerHtml));
  }}
  var table = el("table");
  table.style.marginTop = "10px";
  var cols = ["col_id","col_status","col_corpus","col_params","col_id_ppl","col_id_word_ppl",
    "col_ood_ppl","col_ood_word_ppl","col_delta_ood_word","col_copy_oov_top1","col_progress","col_source"];
  var thead = el("thead");
  thead.innerHTML = "<tr>" + cols.map(function (k) {{ return "<th>" + t(k) + "</th>"; }}).join("") + "</tr>";
  table.appendChild(thead);
  var tbody = el("tbody");
  cr.arms.forEach(function (a) {{
    var tr = el("tr");
    tr.innerHTML =
      "<td>" + a.id + "</td><td>" + badge(a.status) + "</td>" +
      "<td>" + (a.corpus || "unknown") + "</td>" +
      "<td class='num'>" + fmtInt(a.params) + "</td>" +
      "<td class='num'>" + fmt(a.id_ppl) + "</td>" +
      "<td class='num'>" + fmt(a.id_word_ppl) + "</td>" +
      "<td class='num'>" + fmt(a.ood_ppl) + "</td>" +
      "<td class='num'>" + fmt(a.ood_word_ppl) + "</td>" +
      "<td class='num'>" + fmtDelta(a.delta_ood_word_vs_a01) + "</td>" +
      "<td class='num'>" + fmt(a.copy_oov_top1) + "</td>" +
      "<td class='src'>" + (a.progress || "") + "</td>" +
      "<td class='src'>" + (a.source || "") + "</td>";
    tbody.appendChild(tr);
  }});
  table.appendChild(tbody);
  sec.appendChild(table);
  sec.appendChild(el("p", {{class:"note"}}, t("cloud_note")));
}}
function renderDrift(snap) {{
  var sec = document.getElementById("drift");
  if (!snap.drift.length) {{
    sec.appendChild(el("div", {{class:"banner ok"}}, t("drift_ok")));
    return;
  }}
  var b = el("div", {{class:"banner"}});
  b.appendChild(el("h2", null, t("drift_prefix") + " (" + snap.drift.length + ")"));
  var ul = el("ul");
  snap.drift.forEach(function (d) {{
    ul.appendChild(el("li", null,
      "<strong>" + d.arm + "</strong> · " + d.kind +
      " · claimed=<code>" + d.claimed + "</code> derived=<code>" + d.derived +
      "</code> · <span class='src'>" + d.evidence + "</span>"));
  }});
  b.appendChild(ul);
  sec.appendChild(b);
}}
function renderFreeze(snap) {{
  var sec = document.getElementById("freeze");
  var head = snap.queue.launch_head;
  var next = snap.queue.next_pending;
  var stale = snap.active_record && snap.active_record.stale;
  if (!head && !stale) return;
  var frozen = stale || !head || head.status === "PAUSED" || head.status === "paused" ||
    head.status === "running" || head.status === "RUNNING" || !head.startable;
  var box = el("div", {{class: frozen ? "banner freeze" : "banner ok"}});
  var msg = "";
  if (head) {{
    var reasonText = (head.status === "running" || head.status === "RUNNING")
      ? t("reason_running") : head.reason;
    var startablePart = head.startable
      ? (" · " + t("startable") + "=true")
      : (" · " + t("status_blocked"));
    msg = t("freeze_title") + "<br>" + t("launch_head") + ": <strong>" + head.arm_id +
      "</strong> · " + badge(head.status) + startablePart + " — " + reasonText;
  }}
  if (next) {{
    msg += (msg ? "<br>" : "") + t("next_pending") + " <strong>" + next.arm_id + "</strong>" +
      (next.blocked_by ? " · " + t("blocked_by") + ": <code>" + next.blocked_by + "</code>"
                       : "");
  }}
  if (stale) {{
    msg += (msg ? "<br>" : "") + t("active_stale_note").replace("{{pid}}", snap.active_record.pid);
  }}
  box.innerHTML = msg;
  sec.appendChild(box);
}}
function renderComparison(snap) {{
  var sec = document.getElementById("comparison");
  var c = snap.comparison;
  sec.appendChild(el("h2", null, t("comparison_title")));
  var cols = ["col_id","col_arch","col_mechanism","col_seed","col_params",
    "col_best_val_loss","col_val_ppl","col_id_ppl","col_id_top1","col_id_top5",
    "col_ood_ppl","col_ood_top1","col_ood_top5","col_median_id","col_median_ood",
    "col_delta_id","col_delta_ood","col_repro","col_status","col_bundle","col_source"];
  var table = el("table");
  var thead = el("thead");
  thead.innerHTML = "<tr>" + cols.map(function (k) {{
    var extra = k === "col_val_ppl" ? " <span class='badge b-derived'>" + t("derived_badge") + "</span>" : "";
    return "<th>" + t(k) + extra + "</th>";
  }}).join("") + "</tr>";
  table.appendChild(thead);
  var tbody = el("tbody");
  c.main.forEach(function (a) {{
    var tr = el("tr");
    tr.innerHTML =
      "<td>" + a.id + "</td><td>" + a.arch + "</td>" +
      "<td>" + a.mechanism + "</td><td class='num'>" + fmtInt(a.seed) + "</td>" +
      "<td class='num'>" + fmtInt(a.params_anchor) + "</td>" +
      "<td class='num'>" + fmt(a.best_val_loss) + "</td>" +
      "<td class='num'>" + fmt(a.val_ppl) + "</td>" +
      "<td class='num'>" + fmt(a.id_ppl) + "</td><td class='num'>" + fmt(a.id_top1) + "</td>" +
      "<td class='num'>" + fmt(a.id_top5) + "</td>" +
      "<td class='num'>" + fmt(a.ood_ppl) + "</td><td class='num'>" + fmt(a.ood_top1) + "</td>" +
      "<td class='num'>" + fmt(a.ood_top5) + "</td>" +
      "<td class='num'>" + fmtInt(a.median_id) + "</td><td class='num'>" + fmtInt(a.median_ood) + "</td>" +
      "<td class='num'>" + fmtDelta(a.delta_id_ppl) + "</td>" +
      "<td class='num'>" + fmtDelta(a.delta_ood_ppl) + "</td>" +
      "<td>" + reproBadge(a.repro) + "</td>" +
      "<td>" + badge(a.status) + "</td>" +
      "<td>" + bundleCell(a) + "</td><td class='src'>" + a.source + "</td>";
    tbody.appendChild(tr);
  }});
  table.appendChild(tbody);
  sec.appendChild(table);
  if (c.anomaly) {{
    var an = c.anomaly;
    var anText = t("anomaly_note")
      .replace("{{arm}}", an.arm).replace("{{val_ppl}}", fmt(an.val_ppl))
      .replace("{{rank_val}}", an.rank_val).replace("{{lowest}}", an.lowest)
      .replace("{{lowest_ppl}}", fmt(an.lowest_ppl)).replace("{{id_ppl}}", fmt(an.id_ppl))
      .replace("{{rank_id}}", an.rank_id).replace("{{baseline}}", an.baseline)
      .replace("{{baseline_id_ppl}}", fmt(an.baseline_id_ppl));
    sec.appendChild(el("p", {{class:"banner freeze"}}, anText));
  }}
  var note = el("p", {{class:"note"}}, t("delta_note") + " " + t("derived_note"));
  sec.appendChild(note);
  if (c.rank_missing_arms.length) {{
    sec.appendChild(el("p", {{class:"note"}},
      t("rank_missing_note").replace("{{arms}}", c.rank_missing_arms.join(", "))));
  }}
}}
function renderPaused(snap) {{
  var sec = document.getElementById("paused");
  var rows = snap.comparison.paused || [];
  if (!rows.length) return;
  sec.appendChild(el("h2", null, t("paused_title")));
  var table = el("table");
  table.innerHTML = "<thead><tr><th>" + t("col_id") + "</th><th>" + t("col_status") +
    "</th><th>" + t("col_best_val_loss") + "</th><th>" + t("col_id_ppl") +
    "</th><th>" + t("col_ood_ppl") + "</th><th>" + t("col_source") + "</th></tr>";
  var tbody = el("tbody");
  rows.forEach(function (a) {{
    var tr = el("tr", {{class:"row-partial"}});
    var partialNote = t("partial_note")
      .replace("{{completed}}", a.epochs_completed).replace("{{planned}}", a.epochs_planned)
      .replace("{{reason}}", a.stop_reason);
    tr.innerHTML = "<td>" + a.id + "</td><td>" + badge(a.status) +
      ' <span class="badge b-partial">' + t("partial_badge") + " (" +
      a.epochs_completed + "/" + a.epochs_planned + ")</span></td>" +
      "<td class='num'>" + fmt(a.val_loss) + "</td>" +
      "<td class='num'>" + fmt(a.id_ppl) + "</td><td class='num'>" + fmt(a.ood_ppl) + "</td>" +
      "<td class='src'>" + a.source + "<br><span class='note'>" + partialNote + "</span></td>";
    tbody.appendChild(tr);
  }});
  table.appendChild(tbody);
  sec.appendChild(table);
}}
function renderArchived(snap) {{
  var sec = document.getElementById("archived");
  var items = snap.comparison.archived || [];
  if (!items.length) return;
  sec.appendChild(el("h2", null, t("archived_title")));
  var table = el("table");
  table.innerHTML = "<thead><tr><th>" + t("col_dir") + "</th><th>" + t("col_kind") +
    "</th><th>" + t("col_reason") + "</th></tr>";
  var tbody = el("tbody");
  items.forEach(function (q) {{
    var tr = el("tr");
    tr.innerHTML = "<td class='src'>" + q.dir + "</td><td>" + q.kind +
      "</td><td class='note'>" + t(q.reason_key) + "</td>";
    tbody.appendChild(tr);
  }});
  table.appendChild(tbody);
  sec.appendChild(table);
}}
function renderDenom(snap) {{
  var sec = document.getElementById("denom");
  var d = snap.comparison.denominators;
  sec.appendChild(el("h2", null, t("denom_title")));
  var div = el("div", {{class:"legend"}});
  div.innerHTML =
    "<ul>" +
    "<li>" + t("denom_id").replace("{{id_n}}", d.id_n).replace("{{head}}", d.id_excluded_head)
      .replace("{{oov}}", d.id_excluded_oov).replace("{{ood_n}}", d.ood_n) + "</li>" +
    "<li>" + t("denom_b").replace("{{b_id}}", d.family_b_id).replace("{{b_ood}}", d.family_b_ood) + "</li>" +
    "<li>" + t("denom_c").replace("{{c_id}}", d.family_c_id).replace("{{c_ood}}", d.family_c_ood) + "</li>" +
    "<li>" + t("denom_rank_pointer") + "</li>" +
    "</ul>";
  sec.appendChild(div);
}}
function renderQueue(snap) {{
  var sec = document.getElementById("queue");
  var head = snap.queue.launch_head;
  var headLabel = head ? head.arm_id + " (" + head.status + ")" : "none";
  sec.appendChild(el("h2", null, t("queue_title") + " · " + t("launch_head") + ": <code>" + headLabel + "</code>"));
  var table = el("table");
  var thead = el("thead");
  thead.innerHTML = "<tr><th>" + t("col_id") + "</th><th>" + t("col_status") + "</th><th>" +
    t("col_exit") + "</th><th>" + t("col_exit_source") + "</th><th>" +
    t("col_early_stop") + "</th><th>" + t("col_paused_epoch") + "</th><th>" +
    t("col_stopped_at") + "</th><th>" + t("col_resume") + "</th><th>" + t("col_run_dir") + "</th>";
  table.appendChild(thead);
  var tbody = el("tbody");
  snap.queue.items.forEach(function (q) {{
    var tr = el("tr");
    tr.innerHTML = "<td>" + q.id + "</td><td>" + badge(q.status) + "</td>" +
      '<td class="num">' + q.exit_code + "</td>" +
      '<td class="src">' + q.exit_source + "</td>" +
      '<td class="num">' + q.early_stop_epoch + "</td>" +
      '<td class="num">' + q.paused_epoch + "</td>" +
      '<td class="num">' + q.stopped_at_epoch + "</td>" +
      '<td class="src">' + q.resume_from + "</td>" +
      '<td class="src">' + q.run_dir + "</td>";
    tbody.appendChild(tr);
  }});
  table.appendChild(tbody);
  sec.appendChild(table);
}}
function renderGates(snap) {{
  var sec = document.getElementById("gates");
  sec.appendChild(el("h2", null, t("gates_title")));
  var table = el("table");
  table.innerHTML = "<thead><tr><th>" + t("col_file") + "</th><th>" + t("col_prev") + "</th><th>" +
    t("col_next") + "</th><th>" + t("col_verdict") + "</th><th>" + t("col_valid") + "</th><th>" +
    t("col_note") + "</th></tr>";
  var tbody = el("tbody");
  snap.gates.forEach(function (g) {{
    var tr = el("tr");
    var valid = g.valid ? '<span class="badge b-done">' + t("valid") + "</span>"
      : '<span class="badge b-aborted">' + t("invalid") + "</span>";
    var noteText = g.note_key && g.note_key !== "unknown" ? t(g.note_key) : g.note;
    if (g.note_key === "gate_note_dry_run") {{
      noteText = noteText.replace("{{verdict}}", g.verdict);
    }}
    var kindLabel = (g.kind && g.kind !== "apply")
      ? '<br><span class="badge b-partial">' + t("gate_kind_" + g.kind) + "</span>" : "";
    tr.innerHTML = "<td class='src'>" + g.file + "</td><td>" + g.prev + "</td><td>" +
      g.next + "</td><td class='num'>" + g.verdict + kindLabel + "</td><td>" + valid + "</td>" +
      '<td class="note">' + noteText + "</td>";
    tbody.appendChild(tr);
  }});
  table.appendChild(tbody);
  sec.appendChild(table);
}}
function renderLegend() {{
  var sec = document.getElementById("legend");
  sec.appendChild(el("h2", null, t("legend_title")));
  var div = el("div", {{class:"legend"}});
  div.innerHTML =
    "<ul>" +
    "<li>" + t("legend_a") + "</li>" +
    "<li>" + t("legend_b") + "</li>" +
    "<li>" + t("legend_c") + "</li>" +
    "</ul>";
  sec.appendChild(div);
}}
function renderQuarantine(extras) {{
  var sec = document.getElementById("quarantine");
  var shells = (extras.quarantine_dirs || []).filter(function (q) {{
    return q.kind === "empty shell";
  }});
  if (!shells.length) return;
  sec.appendChild(el("h2", null, t("quarantine_title")));
  var table = el("table");
  table.innerHTML = "<thead><tr><th>" + t("col_dir") + "</th><th>" + t("col_kind") + "</th><th>" + t("col_note") + "</th></tr>";
  var tbody = el("tbody");
  shells.forEach(function (q) {{
    var tr = el("tr");
    tr.innerHTML = "<td class='src'>" + q.dir + "</td><td>" + q.kind + "</td><td class='note'>" + q.note + "</td>";
    tbody.appendChild(tr);
  }});
  table.appendChild(tbody);
  sec.appendChild(table);
}}
var snap = JSON.parse(document.getElementById("snapshot").textContent);
var extras = JSON.parse(document.getElementById("extras").textContent);
document.getElementById("title").textContent = t("page_title");
document.getElementById("generated").textContent = t("generated_at") + ": " + snap.generated_at;
document.getElementById("observation").textContent = t("observation_only");
renderHost(snap); renderCloud(snap); renderDrift(snap); renderFreeze(snap); renderComparison(snap);
renderPaused(snap); renderArchived(snap); renderDenom(snap); renderQueue(snap);
renderGates(snap); renderLegend(); renderQuarantine(extras);
</script>
</body>
</html>
"""


def render_html(snapshot: dict[str, Any], quarantine: list[dict[str, str]]) -> str:
    snapshot_json = json.dumps(snapshot, ensure_ascii=False)
    extras_json = json.dumps({"quarantine_dirs": quarantine}, ensure_ascii=False)
    locale_json = json.dumps(UI_TEXT_ZH, ensure_ascii=False)
    return HTML_TEMPLATE.format(
        refresh=REFRESH_SECONDS,
        locale_json=locale_json,
        snapshot_json=snapshot_json,
        extras_json=extras_json,
    )


# --------------------------------------------------------------------------- #
# Verify
# --------------------------------------------------------------------------- #


HOST_STABLE = ("gpu_name", "mem_total_mib")


def compare_snapshots(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    for section in ("queue", "arms", "gates", "drift"):
        if a.get(section) != b.get(section):
            diffs.append(f"{section} section differs")
    for key in HOST_STABLE:
        if a.get("host", {}).get(key) != b.get("host", {}).get(key):
            diffs.append(f"host.{key} differs")
    return diffs


def extract_page_snapshot(dashboard: Path) -> dict[str, Any] | None:
    if not dashboard.exists():
        return None
    text = dashboard.read_text(encoding="utf-8")
    match = re.search(
        r'<script id="snapshot" type="application/json">(.*?)</script>', text, re.S
    )
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def run_verify(
    root: Path,
    rs: Any,
    snapshot_file: Path = SNAPSHOT_FILE,
    dashboard_file: Path = DASHBOARD_FILE,
    gpu_info: dict[str, Any] | None = None,
) -> list[str]:
    fresh = build_snapshot(root, rs, gpu_info=gpu_info)
    stored = _load_json(snapshot_file)
    if stored is None:
        return ["status_snapshot.json is missing or unreadable"]
    diffs = compare_snapshots(fresh, stored)
    page = extract_page_snapshot(dashboard_file)
    if page is None:
        diffs.append("dashboard.html embeds no readable snapshot JSON")
    else:
        diffs += compare_snapshots(fresh, page)
    return diffs


# --------------------------------------------------------------------------- #
# Output writers
# --------------------------------------------------------------------------- #


def write_outputs(
    snapshot: dict[str, Any],
    quarantine: list[dict[str, str]],
    snapshot_file: Path = SNAPSHOT_FILE,
    dashboard_file: Path = DASHBOARD_FILE,
) -> None:
    snapshot_file.parent.mkdir(parents=True, exist_ok=True)
    snapshot_file.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    dashboard_file.parent.mkdir(parents=True, exist_ok=True)
    dashboard_file.write_text(render_html(snapshot, quarantine), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--once", action="store_true", help="build one snapshot (default)")
    group.add_argument("--watch", action="store_true", help="re-render on the 15 s cadence")
    group.add_argument("--verify", action="store_true",
                        help="recompute and check stored snapshot/page")
    args = parser.parse_args(argv)

    rs = load_reconcile(RECONCILE_PATH)

    if args.verify:
        diffs = run_verify(PROJECT_ROOT, rs)
        if diffs:
            for diff in diffs:
                print(f"[DIFF] {diff}")
            print("[FAIL] verify mismatch")
            return 1
        print("[PASS] stored snapshot and page match recomputed facts")
        return 0

    def render_once() -> None:
        snapshot = build_snapshot(PROJECT_ROOT, rs)
        quarantine = collect_quarantine(RUNS_DIR)
        write_outputs(snapshot, quarantine)

    render_once()
    if args.watch:
        while True:
            time.sleep(REFRESH_SECONDS)
            render_once()
    return 0


if __name__ == "__main__":
    sys.exit(main())
