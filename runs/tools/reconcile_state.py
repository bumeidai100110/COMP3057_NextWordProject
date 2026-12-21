"""Three-way reconciler for queue, registry and on-disk run directories.

Reads three sources without trusting hand-written status fields:

* ``state/training_queue.json`` (the ``queue`` list)
* ``state/arm_registry.json`` (the ``arms`` list)
* run directories under ``runs/2026-12-03-corpus-v2/``

Modes:

* ``--check`` read-only. Compares every arm's recorded status against the
  status the disk evidence supports; exits non-zero when any drift exists.
* ``--apply`` writes only the status fields supported by on-disk evidence,
  then writes the same comparison to the report JSON under ``runs/tests/``.

Terminal statuses come from the single derivation in
``code/tools/terminal_state.py`` (``running`` / ``done`` / ``paused`` /
``failed`` / ``unknown``); this script keeps no second exit-code or status
rule. A ``running`` arm holds no closed terminal claim, so the registry side
is left untouched while the attempt is in flight.

Fallback ladder for arms without parseable terminal evidence:

* ``eval_pending``: checkpoint files exist but ``both_metrics.json`` does not.
* ``pending``: queued arm with no training artifacts on disk.
* ``planned``: not queued and no directory on disk.
* A directory that holds only empty ``checkpoints/`` and ``results/`` subdirs
  (no metrics, no checkpoint, no exit marker, no thermal record) is an empty
  shell that never trained; it must never be reported as a finished or live
  arm.

The reconciler never deletes a directory, checkpoint, log or attempt record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CODE_TOOLS = ROOT / "code" / "tools"
if str(CODE_TOOLS) not in sys.path:
    sys.path.insert(0, str(CODE_TOOLS))

import terminal_state  # noqa: E402

QUEUE_FILE = ROOT / "state" / "training_queue.json"
REGISTRY_FILE = ROOT / "state" / "arm_registry.json"
ACTIVE_FILE = ROOT / "state" / "control" / "active_run.json"
RUNS_DIR = ROOT / "runs" / "2026-12-03-corpus-v2"
REPORT_FILE = ROOT / "runs" / "tests" / "reconcile_state_report.json"
SUBSET_REL = Path("data/corpus/subsets/half_4245162_seed42.json")
EXPECTED_SUBSET_BOOKS = 21

EVAL_PENDING = "eval_pending"

# Terminal status mapping from the single derivation in ``terminal_state``.
QUEUE_TERMINAL = {
    terminal_state.STATUS_DONE: "done",
    terminal_state.STATUS_PAUSED: "PAUSED",
    terminal_state.STATUS_FAILED: "FAILED",
    terminal_state.STATUS_RUNNING: "running",
}
# The registry holds the last closed terminal state. A live attempt is a
# queue-lifecycle fact; the reconciler must not rebrand the registry while an
# arm is still in flight.
REGISTRY_TERMINAL = {
    terminal_state.STATUS_DONE: "done",
    terminal_state.STATUS_PAUSED: "PAUSED",
    terminal_state.STATUS_FAILED: "FAILED",
}

# Terminal / non-lifecycle statuses are kept as recorded; the reconciler only
# checks the live lifecycle ladder against disk evidence.
QUEUE_PRESERVE = {"superseded", "blocked", "gated", "PAUSED", "ABORTED", "FAILED"}
REGISTRY_PRESERVE = {"parked_by_user"}
LIFECYCLE_QUEUE = {"pending", "running", "done", EVAL_PENDING}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _rel_path(path: Path) -> str:
    """POSIX path relative to repo root, matching queue entry storage."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _variant_of(arm: dict[str, Any] | None) -> str | None:
    """Extract ``--variant`` from a queue arm's recorded args."""
    if not arm:
        return None
    args = arm.get("args") or []
    for index, token in enumerate(args):
        if token == "--variant" and index + 1 < len(args):
            return str(args[index + 1]).strip().strip('"').strip("'")
        if token.startswith("--variant="):
            return token.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _resolve_artifact(
    results: Path, kind: str, variant: str | None
) -> Path | None:
    """Locate a variant-prefixed metrics/history file without guessing.

    Ladder: legacy ``both_<kind>.json`` -> ``<variant>_<kind>.json`` -> the
    single matching ``*_<kind>.json`` glob. An ambiguous multi-match and a
    missing file both resolve to ``None`` (unknown), never a guess.
    """
    both = results / f"both_{kind}.json"
    if both.exists():
        return both
    if variant:
        named = results / f"{variant}_{kind}.json"
        if named.exists():
            return named
    matches = sorted(
        p for p in results.glob(f"*_{kind}.json") if p.name != f"both_{kind}.json"
    )
    return matches[0] if len(matches) == 1 else None


def _load_history(
    run_dir: Path, variant: str | None = None
) -> list[dict[str, Any]]:
    history_path = _resolve_artifact(run_dir / "results", "history", variant)
    if history_path is None:
        return []
    try:
        payload = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return payload if isinstance(payload, list) else []


def _best_epoch(history: list[dict[str, Any]]) -> int | None:
    """Epoch with the minimum validation loss from the training history."""
    best_epoch: int | None = None
    best_loss: float | None = None
    for row in history:
        epoch = row.get("epoch")
        loss = row.get("val_loss")
        if not isinstance(epoch, int) or not isinstance(loss, (int, float)):
            continue
        if best_loss is None or loss < best_loss:
            best_loss, best_epoch = loss, epoch
    return best_epoch


def _best_checkpoint(run_dir: Path, best_epoch: int | None) -> Path | None:
    """Best-epoch snapshot; fall back to the legacy ``both.pt`` bundle."""
    ckpt_dir = run_dir / "checkpoints"
    if best_epoch is not None:
        candidate = ckpt_dir / f"epoch_{best_epoch:02d}.pt"
        if candidate.exists():
            return candidate
    both = ckpt_dir / "both.pt"
    return both if both.exists() else None


def resolve_launched_at(
    run_dir: Path, arm_id: str, active: dict[str, Any] | None
) -> tuple[str | None, str]:
    """Resolve the current attempt's start timestamp for staleness filtering.

    Prefer ``active_run.json`` ``started_at`` when it names this arm; otherwise
    fall back to the directory's ``launch_contract.json`` ``recorded_at``;
    ``None`` means the staleness check is skipped by ``derive`` itself.
    """
    if active is not None and active.get("arm_id") == arm_id and active.get("started_at"):
        return str(active["started_at"]), "active_run.started_at"
    contract = run_dir / "launch_contract.json"
    if contract.exists():
        payload = load_json(contract)
        recorded = payload.get("recorded_at")
        if recorded:
            return str(recorded), "launch_contract.recorded_at"
    return None, "none; staleness check skipped"


def inspect_dir(
    run_dir: Path,
    arm_id: str,
    active: dict[str, Any] | None,
    variant: str | None = None,
) -> dict[str, Any]:
    """Collect the disk evidence one run directory carries.

    Terminal state comes from ``terminal_state.derive``; this script keeps no
    second exit-code or status derivation of its own.
    """
    results = run_dir / "results"
    checkpoints = run_dir / "checkpoints"
    metrics = _resolve_artifact(results, "metrics", variant)
    history = _resolve_artifact(results, "history", variant)
    rank_stats = results / "rank_stats.json"
    launched_at, launched_source = resolve_launched_at(run_dir, arm_id, active)
    terminal = (
        terminal_state.derive(run_dir, launched_at) if run_dir.exists() else None
    )

    ckpt_files: list[Path] = []
    if checkpoints.is_dir():
        ckpt_files = sorted(checkpoints.glob("epoch_*.pt"))
        if (checkpoints / "both.pt").exists():
            ckpt_files.append(checkpoints / "both.pt")

    evidence_files: list[Path] = []
    if run_dir.exists():
        evidence_files = [
            p for p in run_dir.rglob("*")
            if p.is_file() and "code_snapshot" not in p.parts
        ]

    metrics_present = metrics is not None and metrics.exists()
    history_present = history is not None and history.exists()
    unknown_terminal = terminal is None or terminal["status"] == terminal_state.STATUS_UNKNOWN
    shell = (
        run_dir.exists()
        and not metrics_present
        and not ckpt_files
        and unknown_terminal
        and not (run_dir / "thermal" / "finished.json").exists()
        and not evidence_files
    )

    alias = run_dir.with_name(run_dir.name + ".shell-empty")
    quarantined_dir = alias if alias.is_dir() else None
    note_present = bool(quarantined_dir and list(alias.glob("*NOTE*.md")))

    return {
        "dir": str(run_dir.relative_to(ROOT)),
        "exists": run_dir.exists(),
        "has_metrics": metrics_present,
        "has_history": history_present,
        "metrics_path": _rel_path(metrics) if metrics else None,
        "history_path": _rel_path(history) if history else None,
        "has_rank_stats": rank_stats.exists(),
        "checkpoint_count": len(ckpt_files),
        "launched_at": launched_at,
        "launched_at_source": launched_source,
        "terminal": terminal,
        "is_shell": shell,
        "quarantined_dir": str(quarantined_dir.relative_to(ROOT)) if quarantined_dir else None,
        "quarantine_note_present": note_present,
    }


def expected_status(terminal: dict[str, Any] | None, evidence: dict[str, Any],
                    in_queue: bool, mapping: dict[str, str]) -> str | None:
    """Map derive() output to a recorded ladder status, with the artifact
    fallback ladder for unknown / absent terminal evidence.

    ``running`` carries no closed terminal claim: ``None`` means the caller
    must skip that side's status comparison rather than force a fallback.
    """
    if terminal is not None and terminal["status"] in mapping:
        return mapping[terminal["status"]]
    if terminal is not None and terminal["status"] == terminal_state.STATUS_RUNNING:
        return None
    if evidence["checkpoint_count"] > 0 and not evidence["has_metrics"]:
        return EVAL_PENDING
    if in_queue:
        return "pending"
    return "planned"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def corpus_audit() -> dict[str, Any]:
    """Compare every arm's data_stats.json against the fixed subset file.

    Reports the subset file path, its sha256, the selected-id count and the
    one-to-one set match against the subset JSON. The missing subset signature
    fields are recorded as a gap, not as a three-way state drift.
    """
    subset_path = ROOT / SUBSET_REL
    subset = load_json(subset_path)
    subset_ids = sorted(int(i) for i in subset["ids"])
    subset_sha = sha256_file(subset_path)
    manifest_sha = subset["manifest_sha256"]

    stats_files = sorted(RUNS_DIR.glob("*/results/data_stats.json"))
    per_arm: list[dict[str, Any]] = []
    by_hash: dict[str, list[str]] = {}
    drifts: list[str] = []

    for stats in stats_files:
        arm_dir = stats.parent.parent.name
        ds = load_json(stats)
        corpus = ds.get("corpus", {})
        selected = sorted(int(i) for i in corpus.get("selected_ids", []))
        file_hash = sha256_file(stats)
        by_hash.setdefault(file_hash, []).append(arm_dir)
        ids_match = selected == subset_ids
        manifest_match = corpus.get("manifest_sha256") == manifest_sha
        if not ids_match:
            drifts.append(f"{arm_dir}: selected_ids do not match subset file")
        if not manifest_match:
            drifts.append(f"{arm_dir}: manifest_sha256 disagrees with subset")
        per_arm.append({
            "dir": arm_dir,
            "selected_ids_count": len(selected),
            "ids_match_subset": ids_match,
            "manifest_sha256": corpus.get("manifest_sha256"),
            "manifest_matches_subset": manifest_match,
            "has_subset_file_field": "subset_file" in corpus,
            "has_subset_sha256_field": "subset_sha256" in corpus,
            "data_stats_sha256": file_hash,
        })

    identical = len(by_hash) == 1
    if not identical:
        drifts.append("data_stats.json files are not byte-identical across arms")

    return {
        "subset_file": str(SUBSET_REL).replace("\\", "/"),
        "subset_sha256": subset_sha,
        "subset_book_count": len(subset_ids),
        "expected_book_count": EXPECTED_SUBSET_BOOKS,
        "subset_manifest_sha256": manifest_sha,
        "data_stats_file_count": len(stats_files),
        "data_stats_identical": identical,
        "data_stats_sha256": next(iter(by_hash)) if identical else None,
        "per_arm": per_arm,
        "gap": {
            "missing_fields": ["corpus.subset_file", "corpus.subset_sha256"],
            "why": "data_stats.json carries manifest and vocab references but no "
                   "subset file path or subset sha256; the shared-book claim can "
                   "only be inferred indirectly from selected_ids + manifest_sha256.",
            "recommendation": "Add corpus.subset_file and corpus.subset_sha256 to "
                              "the training output contract so each data_stats.json "
                              "self-authenticates its subset. This is a code-zone "
                              "change; existing data_stats.json files must not be "
                              "rewritten, and this audit records the gap only.",
        },
        "drifts": drifts,
    }


def queue_index(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {arm["id"]: arm for arm in doc["queue"]}


def registry_index(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {arm["id"]: arm for arm in doc["arms"]}


def dir_path_for(arm_dir: str) -> Path:
    return RUNS_DIR / arm_dir


def collect(queue_doc: dict[str, Any], registry_doc: dict[str, Any]) -> list[dict[str, Any]]:
    q_idx = queue_index(queue_doc)
    r_idx = registry_index(registry_doc)
    arm_ids = sorted(set(q_idx) | set(r_idx))
    active = load_json(ACTIVE_FILE) if ACTIVE_FILE.exists() else None
    rows: list[dict[str, Any]] = []

    for arm_id in arm_ids:
        q_arm = q_idx.get(arm_id)
        r_arm = r_idx.get(arm_id)
        arm_dir = (r_arm or q_arm)["dir"] if r_arm else q_arm["run_dir"].split("/")[-1]
        variant = _variant_of(q_arm)
        evidence = inspect_dir(dir_path_for(arm_dir), arm_id, active, variant)
        in_queue = q_arm is not None

        q_status = q_arm["status"] if q_arm else None
        r_status = r_arm["status"] if r_arm else None
        exp_q = expected_status(evidence["terminal"], evidence, in_queue, QUEUE_TERMINAL)
        exp_r = expected_status(evidence["terminal"], evidence, in_queue, REGISTRY_TERMINAL)
        q_preserved = q_status in QUEUE_PRESERVE
        r_preserved = r_status in REGISTRY_PRESERVE
        lifecycle = q_status in LIFECYCLE_QUEUE or r_status in {"pending", "done", EVAL_PENDING}

        drifts: list[dict[str, str]] = []
        if q_status is not None and exp_q is not None and not q_preserved and q_status != exp_q:
            drifts.append({
                "source": "queue",
                "recorded": q_status,
                "expected": exp_q,
            })
        if (r_status is not None and exp_r is not None and not r_preserved and in_queue
                and r_status != exp_r):
            drifts.append({
                "source": "registry",
                "recorded": r_status,
                "expected": exp_r,
            })
        if evidence["is_shell"] and lifecycle:
            drifts.append({
                "source": "disk",
                "recorded": "empty shell directory",
                "expected": "quarantined shell, not a finished or live arm",
            })
        if in_queue and not evidence["exists"] and q_status in LIFECYCLE_QUEUE:
            if evidence["quarantined_dir"] is None:
                drifts.append({
                    "source": "disk",
                    "recorded": "canonical run directory absent, no .shell-empty alias",
                    "expected": "quarantined .shell-empty directory with a NOTE",
                })
            elif not evidence["quarantine_note_present"]:
                drifts.append({
                    "source": "disk",
                    "recorded": "quarantined directory missing NOTE",
                    "expected": "NOTE recording the rename and reason",
                })

        rows.append({
            "arm_id": arm_id,
            "dir": arm_dir,
            "queue_status": q_status,
            "registry_status": r_status,
            "expected_queue_status": exp_q,
            "expected_registry_status": exp_r,
            "evidence": evidence,
            "drifts": drifts,
        })
    return rows


def _history_contains(history: list[dict[str, Any]], row: dict[str, Any]) -> bool:
    return any(
        isinstance(existing, dict)
        and existing.get("run_dir") == row["run_dir"]
        and existing.get("status") == row["status"]
        and existing.get("exit_code") == row["exit_code"]
        for existing in history
    )


def _done_history_rows(
    arm: dict[str, Any],
    run_dir: Path,
    terminal: dict[str, Any],
    best_epoch: int | None,
) -> list[dict[str, Any]]:
    """Pause segment followed by the resume-to-done segment, from disk facts."""
    rows: list[dict[str, Any]] = []
    prev = sorted((run_dir / "thermal").glob("finished.prev-*.json"))
    if prev:
        prev_rec = load_json(prev[0])
        prev_ckpt = run_dir / "checkpoints" / "epoch_02.pt"
        rows.append({
            "run_dir": arm["run_dir"],
            "args": list(arm.get("args", [])),
            "status": "PAUSED",
            "exit_code": prev_rec.get("exit_code"),
            "stopped_at_epoch": arm.get("paused_epoch") or 2,
            "checkpoint": _rel_path(prev_ckpt) if prev_ckpt.exists() else None,
            "completed_at": prev_rec.get("finished_at"),
            "note": "paused by stop-after-epoch sentinel; resumed into the terminal attempt",
        })
    rows.append({
        "run_dir": arm["run_dir"],
        "args": list(arm.get("args", [])),
        "status": "done",
        "exit_code": terminal["exit_code"],
        "checkpoint": arm.get("checkpoint"),
        "early_stop_epoch": arm.get("early_stop_epoch"),
        "best_epoch": best_epoch,
        "resumed_from": arm.get("resume_from"),
        "completed_at": arm.get("completed_at"),
        "resumed": True,
    })
    return rows


def apply_queue(rows: list[dict[str, Any]], queue_doc: dict[str, Any]) -> list[str]:
    actions: list[str] = []
    by_id = queue_index(queue_doc)
    for row in rows:
        arm = by_id.get(row["arm_id"])
        if arm is None:
            continue
        terminal = row["evidence"]["terminal"]
        if terminal is None or terminal["status"] in (
            terminal_state.STATUS_UNKNOWN,
            terminal_state.STATUS_RUNNING,
        ):
            continue
        target = QUEUE_TERMINAL[terminal["status"]]
        if arm["status"] in QUEUE_PRESERVE and arm["status"] != target:
            continue

        changed = False
        run_dir = RUNS_DIR / row["dir"]
        history_rows: list[dict[str, Any]] = []
        if target == "done":
            history = _load_history(run_dir, _variant_of(arm))
            best_epoch = _best_epoch(history)
            ckpt = _best_checkpoint(run_dir, best_epoch)
            finished_path = run_dir / "thermal" / "finished.json"
            finished = load_json(finished_path) if finished_path.exists() else None
            arm["finished_json"] = (
                _rel_path(finished_path) if finished_path.exists() else None
            )
            arm["checkpoint"] = _rel_path(ckpt) if ckpt else None
            arm["early_stop_epoch"] = len(history) or None
            arm["best_epoch"] = best_epoch
            if finished and finished.get("finished_at"):
                arm["completed_at"] = str(finished["finished_at"])
            # Replace any previously appended closure suffix so a repeat apply
            # converges instead of stacking stale thermal figures.
            prior = re.sub(r" \| 2026-12-06 finished:.*$", "", arm.get("note") or "")
            note = closure_note(row)
            arm["note"] = f"{prior.rstrip()} | {note}" if prior.strip() else note
            # pause_count is historical: a done attempt must not reset it.
            history_rows = _done_history_rows(arm, run_dir, terminal, best_epoch)
            changed = True
        if arm["status"] != target:
            arm["status"] = target
            changed = True
        if terminal["exit_code"] is not None:
            arm["exit_code"] = terminal["exit_code"]
            changed = True
        # Keep an already recorded provenance label; do not downgrade it to the
        # inner marker suffix on a repeat apply. Fill the field only when absent.
        if terminal["exit_source"] is not None and "exit_source" not in arm:
            arm["exit_source"] = terminal["exit_source"]
            changed = True
        if terminal["status"] == terminal_state.STATUS_PAUSED:
            if arm["status"] != "PAUSED":
                arm["pause_count"] = (arm.get("pause_count") or 0) + (
                    terminal["pause_increment"] or 0
                )
            if terminal["stopped_at_epoch"] is not None:
                arm["stopped_at_epoch"] = terminal["stopped_at_epoch"]
            changed = True
        if history_rows:
            history = arm.setdefault("history", [])
            for hrow in history_rows:
                if not _history_contains(history, hrow):
                    history.append(hrow)
        if changed:
            actions.append(f"queue {row['arm_id']}: -> {target}")
    return actions


def apply_registry(rows: list[dict[str, Any]], registry_doc: dict[str, Any],
                   queue_doc: dict[str, Any]) -> list[str]:
    actions: list[str] = []
    by_id = registry_index(registry_doc)
    queued = queue_index(queue_doc)
    for row in rows:
        arm = by_id.get(row["arm_id"])
        if arm is None or arm["status"] in REGISTRY_PRESERVE:
            continue
        # Registry-only arms (not queued) are left untouched; only arms that
        # map onto a queue entry are reconciled here.
        if row["arm_id"] not in queued:
            continue
        terminal = row["evidence"]["terminal"]
        if terminal is None or terminal["status"] in (
            terminal_state.STATUS_UNKNOWN,
            terminal_state.STATUS_RUNNING,
        ):
            continue
        target = REGISTRY_TERMINAL[terminal["status"]]
        changed = False
        if arm["status"] != target:
            arm["status"] = target
            changed = True
        if terminal["exit_code"] is not None:
            arm["exit_code"] = terminal["exit_code"]
            changed = True
        if terminal["status"] == terminal_state.STATUS_PAUSED:
            epoch = terminal["stopped_at_epoch"]
            if epoch is not None:
                arm["paused_epoch"] = epoch
            resume_path = arm.get("resume_from") or ""
            checkpoint = Path(resume_path).name or (
                f"epoch_{epoch:02d}.pt" if epoch is not None else ""
            )
            base = re.sub(
                r"（(?:计划|用户暂停)，尚无目录）。?$",
                "",
                arm.get("controlled_variable") or "",
            ).strip()
            if epoch is not None:
                suffix = (
                    f"当前 PAUSED 于 epoch {epoch:02d}（exit {terminal['exit_code']}），"
                    f"可从 {checkpoint} 续跑"
                )
            else:
                suffix = f"当前 PAUSED（exit {terminal['exit_code']}）"
            new_cv = f"{base}；{suffix}" if base else suffix
            if arm.get("controlled_variable") != new_cv:
                arm["controlled_variable"] = new_cv
                changed = True
        if target == "done":
            arm.pop("paused_epoch", None)
            arm.pop("resume_from", None)
            base = re.sub(r"；?当前 PAUSED.*$", "", arm.get("controlled_variable") or "")
            base = re.sub(
                r"（(?:计划|用户暂停)，尚无目录）。?$", "", base
            ).strip()
            if arm.get("controlled_variable") != base:
                arm["controlled_variable"] = base
                changed = True
        if changed:
            actions.append(f"registry {row['arm_id']}: -> {target}")
    return actions


def closure_note(row: dict[str, Any]) -> str:
    ev = row["evidence"]
    metrics_rel = ev.get("metrics_path")
    history_rel = ev.get("history_path")
    metrics_path = ROOT / metrics_rel if metrics_rel else (
        RUNS_DIR / row["dir"] / "results" / "both_metrics.json"
    )
    history_path = ROOT / history_rel if history_rel else (
        RUNS_DIR / row["dir"] / "results" / "both_history.json"
    )
    metrics = load_json(metrics_path) if metrics_path.exists() else {}
    history = load_json(history_path) if history_path.exists() else []
    best_epoch = next(
        (int(h["epoch"]) for h in history
         if abs(float(h["val_loss"]) - float(metrics.get("best_val_loss", 0))) < 1e-12),
        None,
    )
    thermal_dir = RUNS_DIR / row["dir"] / "thermal"
    attempts = sorted(
        thermal_dir.glob("thermal-attempt*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    detail_path = next(iter(attempts), None)
    if detail_path is None:
        detail_path = thermal_dir / "finished.json"
    thermal = load_json(detail_path) if detail_path and detail_path.exists() else {}
    in_run = thermal.get("in_run", {})
    clock = thermal.get("clock_lock", {})
    best_val = metrics.get("best_val_loss")
    exit_code = (ev.get("terminal") or {}).get("exit_code")
    return (
        f"2026-12-06 finished: exit {exit_code}, "
        f"early stop @epoch {len(history)} (best epoch {best_epoch}, "
        f"best_val_loss {best_val}); in-run peak {in_run.get('peak_temp_c')} C, "
        f"mean {in_run.get('mean_temp_c')} C, lock "
        f"{clock.get('requested_mhz')} MHz (actual {clock.get('actual_mhz')}), "
        f"clock released; closure evidence in this run directory"
    )


# Non-terminal lifecycle statuses occupy the queue head; a live ``running``
# arm still occupies the head and must not be skipped in favor of a pending
# arm behind it.
NON_TERMINAL_HEAD_STATUSES = {"pending", "running", "PAUSED", "ABORTED"}


def _launch_head(queue_doc: dict[str, Any]) -> dict[str, Any] | None:
    for arm in queue_doc["queue"]:
        if arm["status"] in NON_TERMINAL_HEAD_STATUSES:
            return arm
    return None


def _next_pending(queue_doc: dict[str, Any]) -> dict[str, Any] | None:
    for arm in queue_doc["queue"]:
        if arm["status"] == "pending":
            return arm
    return None


def queue_head_pending(queue_doc: dict[str, Any]) -> str | None:
    """Backward-compat helper kept for ``status_snapshot``: next plain pending id."""
    arm = _next_pending(queue_doc)
    return arm["id"] if arm else None


def head_report(
    queue_doc: dict[str, Any], active: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Split the launch head from the next plain-pending arm.

    The head is the first non-terminal arm, even when it is currently running.
    A running arm is never startable; a paused/aborted arm is startable only
    when it holds no active process record. A pending arm behind a non-pending
    head stays blocked and must not read as launchable.
    """
    head = _launch_head(queue_doc)
    pending = _next_pending(queue_doc)

    launch: dict[str, Any] | None = None
    if head is not None:
        status = head["status"]
        active_match = active is not None and active.get("arm_id") == head["id"]
        if status == "pending":
            startable = True
            reason = "plain pending, startable on explicit order"
        elif status == terminal_state.STATUS_RUNNING:
            startable = False
            reason = "process in flight"
        else:
            startable = not active_match
            reason = (
                "paused/aborted placeholder; resume only on explicit instruction"
                if startable
                else "paused/aborted arm still holds an active process record"
            )
        launch = {
            "arm_id": head["id"],
            "status": status,
            "startable": startable,
            "reason": reason,
        }

    next_pending: dict[str, Any] | None = None
    if pending is not None:
        blockers: list[str] = []
        if head is not None and head["status"] != "pending":
            blockers.append(
                f"{head['id']} {head['status'].lower()}, "
                "queue frozen unless explicit instruction"
            )
        next_pending = {
            "arm_id": pending["id"],
            "blocked_by": "; ".join(blockers) if blockers else None,
        }
    return {"launch_head": launch, "next_pending": next_pending}


def build_report(rows: list[dict[str, Any]], actions: list[str],
                 queue_doc: dict[str, Any], mode: str,
                 audit: dict[str, Any],
                 active: dict[str, Any] | None = None) -> dict[str, Any]:
    drift_count = sum(len(row["drifts"]) for row in rows) + len(audit["drifts"])
    heads = head_report(queue_doc, active)
    return {
        "generated_at": datetime.now(UTC).astimezone().isoformat(),
        "mode": mode,
        "tool": "runs/tools/reconcile_state.py",
        "base_commit": "93998d6",
        "launch_head": heads["launch_head"],
        "next_pending": heads["next_pending"],
        "drift_count": drift_count,
        "actions": actions,
        "corpus_audit": audit,
        "arms": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="read-only drift check")
    group.add_argument("--apply", action="store_true", help="apply evidence-backed status fixes")
    args = parser.parse_args(argv)

    queue_doc = load_json(QUEUE_FILE)
    registry_doc = load_json(REGISTRY_FILE)
    active = load_json(ACTIVE_FILE) if ACTIVE_FILE.exists() else None
    rows = collect(queue_doc, registry_doc)
    audit = corpus_audit()

    actions: list[str] = []
    if args.apply:
        actions += apply_queue(rows, queue_doc)
        actions += apply_registry(rows, registry_doc, queue_doc)
        save_json(QUEUE_FILE, queue_doc)
        save_json(REGISTRY_FILE, registry_doc)
        rows = collect(queue_doc, registry_doc)

    report = build_report(rows, actions, queue_doc,
                           "apply" if args.apply else "check", audit, active)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    save_json(REPORT_FILE, report)

    drift_count = report["drift_count"]
    for row in rows:
        for drift in row["drifts"]:
            print(f"[DRIFT] {row['arm_id']} {drift['source']}: "
                  f"{drift['recorded']} != {drift['expected']}")
    for drift in audit["drifts"]:
        print(f"[DRIFT] corpus: {drift}")
    print(f"[AUDIT] subset {audit['subset_file']} sha256 {audit['subset_sha256']}")
    print(f"[AUDIT] subset books {audit['subset_book_count']}; "
          f"data_stats files {audit['data_stats_file_count']} identical="
          f"{audit['data_stats_identical']} sha256 {audit['data_stats_sha256']}")
    if actions:
        print("[APPLIED]")
        for action in actions:
            print(f"  - {action}")

    if drift_count:
        print(f"[FAIL] {drift_count} drift(s); report: {REPORT_FILE}")
        return 1
    print(f"[PASS] queue / registry / disk agree; report: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
