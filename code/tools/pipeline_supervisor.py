"""Unattended pipeline supervisor: finished arm -> gate -> next arm.

The queue runner that used to drain arms sequentially has exited; this
supervisor closes that gap for an explicit arm chain. For each pair
``(prev, next)`` in ``--chain`` it waits for on-disk evidence that ``prev``
finished, runs the existing post-arm gate (reusing its verdict functions, no
copied rules), and only releases ``next`` when the gate clears.

Stop conditions are delegated to :mod:`pipeline_stops`. A persisted halt writes
``state/control/pipeline_halt.json`` and exits 3; self-healing thresholds (one
pause, one resume failure, one red test run) are retried here and never halt.

Usage::

    python code/tools/pipeline_supervisor.py --chain A04_tied256_base_s43,A05_tied256_copyembed_s42
    python code/tools/pipeline_supervisor.py --chain A04_tied256_base_s43,A05_tied256_copyembed_s42
    --dry-run
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
ROOT = _TOOLS_DIR.parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from nwlm.arm_spec import ArmSpecError, parse_arm  # noqa: E402

import pipeline_stops  # noqa: E402
import post_arm_gate  # noqa: E402
import standby_events  # noqa: E402
import thermal_state  # noqa: E402
import train_queue  # noqa: E402

STATE_DIR = ROOT / "state"
CONTROL_DIR = STATE_DIR / "control"
QUEUE_FILE = STATE_DIR / "training_queue.json"
HEARTBEAT_FILE = CONTROL_DIR / "pipeline_supervisor.json"
HALT_FILE = CONTROL_DIR / "pipeline_halt.json"
AUDIT_LOG = STATE_DIR / "audit.log"
COOLDOWN_FILE = CONTROL_DIR / "inter_arm_cooldown.json"
QUEUE_EXIT_FILE = CONTROL_DIR / "queue_exit.json"
RESULTS_MD = ROOT / "report" / "ARM_RESULTS.md"

#: Fixed column order for one arm's results section in ``ARM_RESULTS.md``.
#: Missing values are written as ``null``; keys are never omitted.
RESULT_FIELD_ORDER = [
    "status",
    "attempt",
    "exit_code",
    "started_at",
    "ended_at",
    "wall_clock_s",
    "standby_events",
    "params",
    "expected_params",
    "best_val_ppl",
    "best_epoch",
    "test_id_ppl",
    "test_id_top1",
    "test_id_word_ppl",
    "test_ood_ppl",
    "test_ood_top1",
    "test_ood_word_ppl",
    "seed",
    "resumed",
    "lock_mhz",
    "note",
]

_RESULTS_HEADER = (
    "# Arm Results\n\n"
    "Per-arm result blocks recorded by the pipeline supervisor when an arm finishes.\n"
    "One section per arm; a re-run after a resume overwrites that arm's section.\n\n"
)

#: State machine phases.
WAITING_PREV = "waiting_prev"
GATING = "gating"
LAUNCHING = "launching"
COOLDOWN = "cooldown"
NEXT = "next"
HALTED = "halted"

#: The only terminal state that counts as a completed arm. FAILED and every
#: other non-success terminal state is a stop path; it must never reach the
#: drain record or the completed list.
SUCCESS_STATUS = "done"

#: Terminal marker written when keep_awake loses its DISPLAY request mid-run.
#: The arm is flagged this way instead of being treated as a clean crash.
SCREEN_GUARD_STATUS = "screen_guard_failed"
SCREEN_GUARD_MARKER = "keep_awake/keep_awake-violation.json"

#: One poll cycle between on-disk evidence checks (non-dry-run mode).
DEFAULT_POLL_INTERVAL_S = 15.0
#: Inter-arm settle, mirrored from the queue's inter-arm cooldown.
DEFAULT_COOLDOWN_S = train_queue.INTER_ARM_COOLDOWN_S

#: Annotation attached to a result block when the arm window held S0 standby.
#: Standby is a timing caveat only; it never feeds a stop condition.
STANDBY_WARNING = "epoch timing inflated by S0 standby; not a throughput datum"

GateRunner = Callable[[str, str, bool], dict[str, Any]]
Launcher = Callable[[str, bool], dict[str, Any]]


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class ArmEvidence:
    """On-disk resolved view of one arm's terminal state."""

    finished: bool
    status: str | None
    exit_code: int | None
    metrics: dict[str, Any] | None
    pid: int | None
    reason: str


class PipelineSupervisor:
    """Chain driver. Gate runner and launcher are injectable for tests."""

    def __init__(
        self,
        chain: list[str],
        *,
        dry_run: bool = False,
        queue_file: str | Path | None = None,
        root: Path | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL_S,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        gate_runner: GateRunner | None = None,
        launcher: Launcher | None = None,
        sleeper: Callable[[float], None] | None = None,
        window_reporter: Callable[[Any, Any], dict[str, int]] | None = None,
    ) -> None:
        self.chain = list(chain)
        self.dry_run = dry_run
        self.root = root or ROOT
        self.queue_file = Path(queue_file) if queue_file else QUEUE_FILE
        self.poll_interval = poll_interval
        self.cooldown_s = cooldown_s
        self._gate_runner = gate_runner or self._default_gate_runner
        self._launcher = launcher or self._default_launcher
        self._sleep = sleeper or time.sleep
        self._window_reporter = window_reporter or standby_events.window_report

        self.index = 0
        self.current_arm: str | None = None
        self.phase = WAITING_PREV
        self.arms: list[dict[str, Any]] = []
        self.completed_arms: list[str] = []
        self.counters = {
            "crash_attempts": 0,
            "gate_holds": 0,
            "lease_failures": 0,
            "test_red": 0,
        }

    # ------------------------------------------------------------------ io

    def _load_queue(self) -> dict[str, Any]:
        try:
            doc = json.loads(self.queue_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"version": 1, "queue": []}
        doc.setdefault("queue", [])
        return doc

    def _find_arm(self, doc: dict[str, Any], arm_id: str) -> dict[str, Any] | None:
        for arm in doc["queue"]:
            if arm.get("id") == arm_id:
                return arm
        return None

    def _read_metrics(self, run_dir: Path) -> dict[str, Any] | None:
        primary = run_dir / "results" / "both_metrics.json"
        candidates = [primary, *sorted((run_dir / "results").glob("*_metrics.json"))]
        for path in candidates:
            if not path.is_file():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                return payload
        return None

    def _screen_guard_hit(self, arm_id: str) -> pipeline_stops.StopHit | None:
        """Return a halt hit when the arm's keep_awake wrote a violation marker.

        The marker is the companion's own evidence that its DISPLAY request was
        no longer listed in ``powercfg /requests``; a missing or unparsable
        marker is not a hit, so a clean arm is never flagged.
        """
        doc = self._load_queue()
        arm = self._find_arm(doc, arm_id)
        if arm is None:
            return None
        marker = self.root / arm["run_dir"] / SCREEN_GUARD_MARKER
        if not marker.is_file():
            return None
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
            reason = str(payload.get("reason") or "keep_awake DISPLAY holder missing")
        except (OSError, json.JSONDecodeError):
            reason = "unparsable keep_awake violation marker"
        return pipeline_stops.StopHit(
            code=1,
            reason=f"screen guard failed ({SCREEN_GUARD_STATUS}): {reason}",
            arm_id=arm_id,
            evidence=1.0,
            at=_now(),
        )

    def _audit(
        self,
        command: str,
        arm_id: str,
        pid: int | str | None,
        standby: int | None = None,
    ) -> None:
        """Append one audit line; field style matches ``train_queue.audit``."""
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        standby_field = f" standby={standby}" if standby is not None else ""
        line = (
            f"{_now()} source=pipeline_supervisor command={command} "
            f"arm={arm_id or '-'} pid={pid if pid is not None else '-'}"
            f"{standby_field}\n"
        )
        with AUDIT_LOG.open("a", encoding="utf-8") as handle:
            handle.write(line)

    def _write_heartbeat(self, phase: str, current_arm: str | None) -> None:
        self.phase = phase
        self.current_arm = current_arm
        CONTROL_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "chain": self.chain,
            "index": self.index,
            "current_arm": current_arm,
            "phase": phase,
            "updated_at": _now(),
            "pid": os.getpid(),
            "arms": self.arms,
            "counters": dict(self.counters),
        }
        HEARTBEAT_FILE.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # ------------------------------------------------------- evidence reading

    def _inspect(self, arm_id: str) -> ArmEvidence:
        doc = self._load_queue()
        arm = self._find_arm(doc, arm_id)
        if arm is None:
            return ArmEvidence(False, None, None, None, None, "arm not in queue")

        run_dir = self.root / arm["run_dir"]
        metrics = self._read_metrics(run_dir)
        active = train_queue.load_active()
        pid: int | None = None
        if active and active.get("arm_id") == arm_id:
            pid = active.get("supervisor_pid")
        if pid is None:
            pid = train_queue._evidence_pid(run_dir)

        alive = pid is not None and train_queue._alive(pid)
        fresh = train_queue._fresh_evidence(run_dir)
        status = arm.get("status")

        if status in train_queue.DONE_STATUSES:
            exit_code = train_queue._read_exit_code(
                run_dir, active.get("started_at") if active else None
            )
            return ArmEvidence(True, status, exit_code, metrics, pid, "terminal queue status")

        if alive or fresh:
            return ArmEvidence(
                False, status, None, metrics, pid, "supervisor or training evidence still live"
            )

        if metrics is not None:
            exit_code = train_queue._read_exit_code(run_dir, None)
            return ArmEvidence(
                True, status, exit_code, metrics, pid, "metrics present and pid gone"
            )

        return ArmEvidence(False, status, None, metrics, pid, "no terminal evidence yet")

    def _wait_finished(self, arm_id: str) -> ArmEvidence:
        while True:
            evidence = self._inspect(arm_id)
            if evidence.finished or self.dry_run:
                return evidence
            self._sleep(self.poll_interval)

    def _record_arm_block(self, arm_id: str, evidence: ArmEvidence) -> dict[str, Any]:
        """Persist the per-arm result block. Standby is annotation only."""
        doc = self._load_queue()
        arm = self._find_arm(doc, arm_id)
        run_dir = self.root / arm["run_dir"] if arm else None
        started_at = train_queue._read_started_at(run_dir) if run_dir else None
        active = train_queue.load_active()
        if started_at is None and active and active.get("arm_id") == arm_id:
            started_at = active.get("started_at")

        ended_at = _now()
        started_dt = train_queue._parse_iso(started_at)
        end_dt = datetime.datetime.now().astimezone()
        seconds: float | None = None
        standby_events: int | None = None
        if started_dt is not None:
            seconds = round((end_dt - started_dt).total_seconds(), 4)
            try:
                report = self._window_reporter(started_dt, end_dt)
                standby_events = report.get("standby_events")
            except Exception:  # annotation must never break the chain
                report = {}

        ppl = pipeline_stops._best_ppl(evidence.metrics)
        block: dict[str, Any] = {
            "arm_id": arm_id,
            "exit_code": evidence.exit_code,
            "started_at": started_at,
            "ended_at": ended_at,
            "seconds": seconds,
            "standby_events": standby_events,
            "best_val_ppl": ppl,
        }
        if standby_events:
            block["standby_warning"] = STANDBY_WARNING
        self.arms.append(block)
        # Only a `done` arm counts toward the drain record; a failed or
        # otherwise non-success terminal arm must not appear there.
        if evidence.status == SUCCESS_STATUS and arm_id not in self.completed_arms:
            self.completed_arms.append(arm_id)
        self._audit("arm-ended", arm_id, evidence.pid, standby=standby_events)
        # Report annotation must never break the chain.
        with contextlib.suppress(Exception):
            self._persist_results_md(arm_id, arm, run_dir, evidence, block)
        return block

    # ------------------------------------------------------- results markdown

    @staticmethod
    def _split_metric(metrics: dict[str, Any] | None, split: str, key: str) -> Any:
        block = (metrics or {}).get(split)
        if not isinstance(block, dict):
            return None
        value = block.get(key)
        return value if isinstance(value, (int, float)) else None

    @staticmethod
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

    def _best_epoch(self, run_dir: Path | None, metrics: dict[str, Any] | None) -> int | None:
        if run_dir is None or not isinstance(metrics, dict):
            return None
        variant = metrics.get("variant") or "both"
        history_path = run_dir / "results" / f"{variant}_history.json"
        if not history_path.is_file():
            return None
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(history, list) or not history:
            return None
        key = "val_word_loss" if metrics.get("best_val_metric") == "word" else "val_loss"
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

    def _build_report_row(
        self,
        arm: dict[str, Any] | None,
        spec: Any,
        evidence: ArmEvidence,
        block: dict[str, Any],
        metrics: dict[str, Any] | None,
        run_dir: Path | None,
        attempts: int,
    ) -> dict[str, Any]:
        params = metrics.get("parameters") if isinstance(metrics, dict) else None
        expected = spec.expected_params if spec else None
        notes: list[str] = []
        if params is not None and expected is not None and int(params) != int(expected):
            notes.append(f"ANCHOR_MISMATCH expected={expected} actual={params}")
        standby = block.get("standby_events")
        if standby:
            notes.append(STANDBY_WARNING)
        if attempts > 1:
            notes.append(f"attempts={attempts}")
        return {
            "status": evidence.status,
            "attempt": attempts,
            "exit_code": evidence.exit_code,
            "started_at": block.get("started_at"),
            "ended_at": block.get("ended_at"),
            "wall_clock_s": block.get("seconds"),
            "standby_events": standby,
            "params": params,
            "expected_params": expected,
            "best_val_ppl": block.get("best_val_ppl"),
            "best_epoch": self._best_epoch(run_dir, metrics),
            "test_id_ppl": self._split_metric(metrics, "test_id", "perplexity"),
            "test_id_top1": self._split_metric(metrics, "test_id", "top1"),
            "test_id_word_ppl": self._word_ppl(metrics, "test_id"),
            "test_ood_ppl": self._split_metric(metrics, "test_ood", "perplexity"),
            "test_ood_top1": self._split_metric(metrics, "test_ood", "top1"),
            "test_ood_word_ppl": self._word_ppl(metrics, "test_ood"),
            "seed": spec.seed if spec else None,
            "resumed": (spec.resume_from is not None) if spec else None,
            "lock_mhz": spec.lock_mhz if spec else None,
            "note": "; ".join(notes) if notes else None,
        }

    @staticmethod
    def _md_value(value: Any) -> str:
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    @staticmethod
    def _parse_results_md(text: str) -> dict[str, dict[str, str]]:
        sections: dict[str, dict[str, str]] = {}
        current: str | None = None
        for line in text.splitlines():
            heading = re.match(r"^##\s+(.+?)\s*$", line)
            if heading:
                current = heading.group(1)
                sections.setdefault(current, {})
                continue
            row = re.match(r"^\|\s*([^|]+?)\s*\|\s*(.*?)\s*\|\s*$", line)
            if not current or not row:
                continue
            field, raw = row.group(1).strip(), row.group(2).strip()
            if field in ("字段",) or set(field) <= {"-", " "}:
                continue
            sections[current][field] = raw
        return sections

    @staticmethod
    def _parse_int(value: str | None) -> int | None:
        if value is None or value == "null":
            return None
        try:
            return int(str(value))
        except ValueError:
            return None

    def _render_section(self, arm_id: str, row: dict[str, Any]) -> str:
        lines = [f"## {arm_id}", "", "| 字段 | 值 |", "| --- | --- |"]
        for field in RESULT_FIELD_ORDER:
            lines.append(f"| {field} | {self._md_value(row.get(field))} |")
        return "\n".join(lines) + "\n\n"

    def _persist_results_md(
        self,
        arm_id: str,
        arm: dict[str, Any] | None,
        run_dir: Path | None,
        evidence: ArmEvidence,
        block: dict[str, Any],
    ) -> None:
        spec = self._resolve_spec(arm)
        existing_text = RESULTS_MD.read_text(encoding="utf-8") if RESULTS_MD.exists() else ""
        sections = self._parse_results_md(existing_text)
        previous = sections.get(arm_id) or {}
        attempts = (self._parse_int(previous.get("attempt")) or 0) + 1
        row = self._build_report_row(
            arm, spec, evidence, block, evidence.metrics, run_dir, attempts
        )
        sections[arm_id] = row
        header = "" if existing_text.strip() else _RESULTS_HEADER
        body = "".join(self._render_section(arm, sections[arm]) for arm in sections)
        RESULTS_MD.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_MD.write_text(header + body, encoding="utf-8")

    # ------------------------------------------------------------- stop rules

    def _resolve_spec(self, arm: dict[str, Any] | None):
        if arm is None:
            return None
        try:
            return parse_arm(arm)
        except ArmSpecError:
            return None

    def _pair_ppl(
        self, arm: dict[str, Any] | None, spec: Any, metrics: dict[str, Any] | None
    ) -> tuple[float | None, float | None]:
        """Locate the same-width opposite-tying arm and read both ppl values."""
        if arm is None or spec is None:
            return None, None
        doc = self._load_queue()
        tied_ppl: float | None = pipeline_stops._best_ppl(metrics)
        untied_ppl: float | None = None
        for other in doc["queue"]:
            if other.get("id") == arm["id"]:
                continue
            other_spec = self._resolve_spec(other)
            if other_spec is None:
                continue
            if other_spec.tied == spec.tied:
                continue
            width_match = (
                other_spec.hidden_dim == spec.hidden_dim and other_spec.embed_dim == spec.embed_dim
            )
            if not width_match:
                continue
            other_metrics = self._read_metrics(self.root / other["run_dir"])
            other_ppl = pipeline_stops._best_ppl(other_metrics)
            if spec.tied:
                untied_ppl = other_ppl
            else:
                untied_ppl, tied_ppl = tied_ppl, other_ppl
            break
        return tied_ppl, untied_ppl

    def _stop_context(self, arm_id: str, evidence: ArmEvidence) -> dict[str, Any]:
        """Context for the stop conditions the supervisor owns.

        Conditions 1 (non-finite metrics), 2 (anchor / identity) and 3
        (mechanism harm) are judged by the gate and returned in its
        ``stop_condition``; this sweep covers 4 (thermal chain), 5 (resource /
        lease / repeated hold) and 6 (conclusion reversal) only.
        """
        doc = self._load_queue()
        arm = self._find_arm(doc, arm_id)
        spec = self._resolve_spec(arm)
        metrics = evidence.metrics
        ladder = thermal_state.load_ladder()
        incidents = thermal_state.load_incidents()
        try:
            free_bytes = shutil.disk_usage(str(self.root)).free
        except OSError:
            free_bytes = None
        tied_ppl, untied_ppl = self._pair_ppl(arm, spec, metrics)

        return {
            "thermal": {"arm_id": arm_id, "ladder": ladder, "incidents": incidents},
            "resource": {
                "arm_id": arm_id,
                "free_bytes": free_bytes,
                "lease_failures": self.counters["lease_failures"],
                "gate_holds": self.counters["gate_holds"],
            },
            "reversal": {
                "arm_id": arm_id,
                "tied_ppl": tied_ppl,
                "untied_ppl": untied_ppl,
            },
        }

    def _halt(self, hit: pipeline_stops.StopHit, audit_command: str = "halt") -> int:
        pipeline_stops.write_halt(HALT_FILE, hit)
        self._write_heartbeat(HALTED, hit.arm_id)
        self._audit(audit_command, hit.arm_id, None)
        print(
            f"[supervisor] HALT code={hit.code} arm={hit.arm_id} "
            f"evidence={hit.evidence} reason={hit.reason}",
            flush=True,
        )
        return pipeline_stops.HALT_EXIT_CODE

    def _halt_failed(self, hit: pipeline_stops.StopHit) -> int:
        """Condition-1 halt for a non-success terminal arm; audit marks it arm_failed."""
        return self._halt(hit, audit_command="arm_failed")

    def _resolve_terminal(
        self, arm_id: str, evidence: ArmEvidence
    ) -> tuple[int, ArmEvidence]:
        """Run the shared crash self-heal budget for a finished non-success arm.

        A non-``done`` terminal state (FAILED, non-zero exit) gets one resume
        through the existing crash budget. A second non-success terminal state
        halts under condition 1; only a recovered ``done`` arm proceeds.
        """
        while True:
            code = evidence.exit_code
            non_success = evidence.status != SUCCESS_STATUS
            crashed = code is not None and code != 0 and code != train_queue.EXIT_PAUSED
            if not non_success and not crashed:
                return 0, evidence
            self.counters["crash_attempts"] += 1
            hit = pipeline_stops.eval_nan_inf_or_crash(
                arm_id=arm_id,
                metrics=evidence.metrics,
                exit_code=code,
                crash_attempts=self.counters["crash_attempts"],
            )
            resume_budget_left = (
                self.counters["crash_attempts"] <= pipeline_stops.MAX_CRASH_SELFHEALS
            )
            if hit is None and resume_budget_left:
                self._audit("self-heal-resume", arm_id, None)
                print(
                    f"[supervisor] self-heal resume #{self.counters['crash_attempts']} "
                    f"for arm {arm_id} after exit {code}",
                    flush=True,
                )
                self._launch_next(arm_id, resumed=True)
                evidence = self._wait_finished(arm_id)
                continue
            if hit is None:
                hit = pipeline_stops.StopHit(
                    code=1,
                    reason=(
                        f"arm {arm_id} status={evidence.status} after self-heal "
                        f"resume #{self.counters['crash_attempts']}"
                    ),
                    arm_id=arm_id,
                    evidence=float(code if code is not None else 0),
                    at=_now(),
                )
            return self._halt_failed(hit), evidence

    def _chain_all_done(self) -> tuple[bool, str | None]:
        """Re-check the chain against on-disk terminal state, not index order.

        Walking the chain to its last pair is not completion evidence; every
        arm must actually be ``done`` before the drain record may be written.
        """
        for arm_id in self.chain:
            evidence = self._inspect(arm_id)
            if not evidence.finished or evidence.status != SUCCESS_STATUS:
                return False, arm_id
        return True, None

    def _drain_queue(self) -> None:
        """All chain arms are done; persist the drain record and exit cleanly."""
        payload = {
            "reason": "queue_drained",
            "arms_completed": list(self.completed_arms),
            "at": _now(),
        }
        if not self.dry_run:
            QUEUE_EXIT_FILE.parent.mkdir(parents=True, exist_ok=True)
            QUEUE_EXIT_FILE.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        self._audit("queue-drained", ",".join(self.chain), None)
        print("[supervisor] queue drained; exiting", flush=True)

    # ------------------------------------------------------------- launching

    def _default_gate_runner(self, prev: str, nxt: str, apply: bool) -> dict[str, Any]:
        return post_arm_gate.run_gate(
            prev, nxt, apply=apply, queue_file=str(self.queue_file), root=self.root
        )

    def _default_launcher(self, arm_id: str, resumed: bool) -> dict[str, Any]:
        return train_queue.start(source="pipeline-supervisor")

    def _launch_next(self, nxt: str, resumed: bool) -> dict[str, Any]:
        started = self._launcher(nxt, resumed)
        if started.get("ok"):
            self._audit("start", nxt, started.get("pid"))
        else:
            reason = str(started.get("reason") or "")
            if "claim" in reason.lower() or "lease" in reason.lower():
                self.counters["lease_failures"] += 1
            self._audit("start-refused", nxt, None)
        return started

    # ------------------------------------------------------------------ loop

    def _run_pair(self, prev: str, nxt: str, index: int) -> int:
        self.index = index
        self.counters["crash_attempts"] = 0
        self.counters["test_red"] = 0
        self._write_heartbeat(WAITING_PREV, prev)
        evidence = self._wait_finished(prev)

        # A keep_awake violation means the DISPLAY request was lost mid-run;
        # halt before gating or launching the next arm, never continue silent.
        screen_hit = self._screen_guard_hit(prev)
        if screen_hit is not None:
            return self._halt(screen_hit, audit_command="screen-guard-failed")

        if not evidence.finished:
            self._audit("waiting-prev", prev, evidence.pid)
            print(
                f"[supervisor] phase=waiting_prev arm={prev} status={evidence.status} "
                f"pid={evidence.pid} reason={evidence.reason}",
                flush=True,
            )
            if self.dry_run:
                print(
                    f"[supervisor] dry-run: arm {nxt} will not be started while {prev} is live",
                    flush=True,
                )
            return 0

        # A non-success terminal arm runs the shared self-heal budget; a second
        # non-success state halts under condition 1 instead of draining.
        code, evidence = self._resolve_terminal(prev, evidence)
        if code != 0:
            return code

        # Result block for the finished arm; standby counts annotate timing only.
        self._record_arm_block(prev, evidence)

        # Supervisor-owned sweep: thermal chain, resource/lease/hold, reversal.
        # Conditions 1/2/3 come back from the gate in its stop_condition field.
        context = self._stop_context(prev, evidence)
        hit = (
            pipeline_stops.eval_thermal_chain(**context["thermal"])
            or pipeline_stops.eval_resource(**context["resource"])
            or pipeline_stops.eval_conclusion_reversal(**context["reversal"])
        )
        if hit is not None:
            return self._halt(hit)

        # Gate stage. Test-red retries once; consecutive holds exhaust the
        # condition-5 budget.
        self._write_heartbeat(GATING, nxt)
        while True:
            result = self._gate_runner(prev, nxt, apply=not self.dry_run)
            verdict = result.get("verdict")
            if verdict in (post_arm_gate.VERDICT_CLEARED, post_arm_gate.VERDICT_LAUNCHED):
                self.counters["gate_holds"] = 0
                break

            # Gate-owned stop conditions (1/2/3) are persisted straight from
            # the gate verdict; the supervisor does not re-judge them.
            stop_condition = result.get("stop_condition")
            if stop_condition is not None:
                evidence = result.get("prev_best_val_ppl")
                return self._halt(
                    pipeline_stops.StopHit(
                        code=stop_condition,
                        reason=result.get("refused_reason")
                        or f"gate stop condition {stop_condition}",
                        arm_id=prev,
                        evidence=float(evidence) if isinstance(evidence, (int, float)) else 0.0,
                        at=_now(),
                    )
                )

            if verdict == post_arm_gate.VERDICT_PENDING:
                # "prev still running" is normal waiting, not a refusal; counting
                # it as a hold burned the condition-5 budget within one second.
                self._write_heartbeat(WAITING_PREV, prev)
                self._audit("gate-pending", prev, None)
                if self.dry_run:
                    break
                self._sleep(self.poll_interval)
                continue

            if verdict == post_arm_gate.VERDICT_TEST_FAILED:
                self.counters["test_red"] += 1
                if self.counters["test_red"] > 1:
                    return self._halt(
                        pipeline_stops.StopHit(
                            code=1,
                            reason="atomic test subset red after one retry",
                            arm_id=nxt,
                            evidence=float(post_arm_gate.EXIT_TEST_FAILED),
                            at=_now(),
                        )
                    )
                self._audit("gate-test-red-retry", nxt, None)
                continue

            self.counters["gate_holds"] += 1
            resource_hit = pipeline_stops.eval_resource(
                arm_id=nxt,
                free_bytes=self._free_bytes(),
                lease_failures=self.counters["lease_failures"],
                gate_holds=self.counters["gate_holds"],
            )
            if resource_hit is not None:
                return self._halt(resource_hit)
            self._audit("gate-hold-retry", nxt, None)
            if self.dry_run:
                break

        # Launch stage. A gate that already launched (apply mode) owns the
        # start; otherwise the supervisor releases the arm here.
        self._write_heartbeat(LAUNCHING, nxt)
        launched = bool(result.get("launched"))
        if not launched and not self.dry_run:
            started = self._launch_next(nxt, resumed=False)
            launched = bool(started.get("ok"))
        elif self.dry_run:
            self._audit("would-launch", nxt, None)
            print(f"[supervisor] dry-run: would release arm {nxt} after green gate", flush=True)

        # Cooldown phase reads as cooldown, never idle, mirroring the queue.
        self._write_heartbeat(COOLDOWN, nxt)
        cooldown = self._read_cooldown()
        if cooldown and not self.dry_run:
            self._sleep(self._remaining_cooldown(cooldown))
        self._write_heartbeat(NEXT, nxt)
        self._audit("pair-complete", f"{prev}->{nxt}", None)
        return 0

    def _free_bytes(self) -> int | None:
        try:
            return shutil.disk_usage(str(self.root)).free
        except OSError:
            return None

    def _read_cooldown(self) -> dict[str, Any] | None:
        if not COOLDOWN_FILE.exists():
            return None
        try:
            return json.loads(COOLDOWN_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _remaining_cooldown(self, cooldown: dict[str, Any]) -> float:
        started = cooldown.get("started_at")
        seconds = float(cooldown.get("seconds") or self.cooldown_s)
        if not started:
            return seconds
        try:
            started_at = datetime.datetime.fromisoformat(started)
            elapsed = (datetime.datetime.now().astimezone() - started_at).total_seconds()
        except (TypeError, ValueError):
            return seconds
        return max(0.0, seconds - elapsed)

    def run(self) -> int:
        if len(self.chain) < 2:
            self._audit("chain-too-short", ",".join(self.chain), None)
            print("[supervisor] chain needs at least two arms", flush=True)
            return 0

        # Re-entry after the chain already completed: drain immediately instead
        # of opening a fresh waiting_prev cycle.
        if set(self.chain).issubset(set(self.completed_arms)):
            self._drain_queue()
            return 0

        self._write_heartbeat(WAITING_PREV, self.chain[0])
        self._audit("start", ",".join(self.chain), os.getpid())
        try:
            for index in range(1, len(self.chain)):
                prev, nxt = self.chain[index - 1], self.chain[index]
                exit_code = self._run_pair(prev, nxt, index)
                if exit_code != 0:
                    return exit_code

            # The tail arm was released by the final pair but never gated as a
            # prev; wait for its terminal evidence, record its block, then drain.
            tail = self.chain[-1]
            if not self.dry_run and tail not in self.completed_arms:
                evidence = self._wait_finished(tail)
                if evidence.finished:
                    screen_hit = self._screen_guard_hit(tail)
                    if screen_hit is not None:
                        return self._halt(screen_hit, audit_command="screen-guard-failed")
                    self.counters["crash_attempts"] = 0
                    code, evidence = self._resolve_terminal(tail, evidence)
                    if code != 0:
                        return code
                    self._record_arm_block(tail, evidence)
                    context = self._stop_context(tail, evidence)
                    hit = (
                        pipeline_stops.eval_thermal_chain(**context["thermal"])
                        or pipeline_stops.eval_resource(**context["resource"])
                        or pipeline_stops.eval_conclusion_reversal(**context["reversal"])
                    )
                    if hit is not None:
                        return self._halt(hit)
        except Exception as exc:  # fail closed: persist the error before exiting
            self._write_heartbeat(HALTED, self.current_arm)
            self._audit("error", self.current_arm or "", None)
            print(f"[supervisor] error: {type(exc).__name__}: {exc}", flush=True)
            return 1

        # Drain only after a terminal re-check: a failed arm must never be
        # reported as drained just because the chain index walked through.
        all_done, stalled = self._chain_all_done()
        if not all_done:
            evidence = self._inspect(stalled) if stalled else None
            if evidence is not None and evidence.finished:
                hit = pipeline_stops.StopHit(
                    code=1,
                    reason=(
                        f"arm {stalled} terminal status={evidence.status}; "
                        "chain must not drain over a failed arm"
                    ),
                    arm_id=stalled,
                    evidence=float(evidence.exit_code or 0),
                    at=_now(),
                )
                return self._halt_failed(hit)
            return 0
        self._drain_queue()
        return 0


# --------------------------------------------------------------------------- cli


def _parse_cli(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unattended arm-chain pipeline supervisor")
    parser.add_argument(
        "--chain",
        required=True,
        help="comma-separated arm ids, e.g. A04_tied256_base_s43,A05_tied256_copyembed_s42",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="inspect only; do not apply or launch"
    )
    parser.add_argument("--queue-file", default=None, help="override queue JSON path")
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_S)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_cli(argv)
    chain = [item.strip() for item in args.chain.split(",") if item.strip()]
    supervisor = PipelineSupervisor(
        chain,
        dry_run=args.dry_run,
        queue_file=args.queue_file,
        poll_interval=args.poll_interval,
    )
    return supervisor.run()


if __name__ == "__main__":
    sys.exit(main())
