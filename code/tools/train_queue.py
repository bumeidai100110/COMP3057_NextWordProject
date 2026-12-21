"""Ordered training queue and control-plane back end.

Subcommands (names are the CLI contract the local dashboard falls back to):

* ``start``               Launch the first resumable arm (``pending``,
                          ``ABORTED``, ``PAUSED``) through the architecture
                          supervisor wrapper. Refuses when an arm is already
                          running or a lease is held.
* ``stop --now``          Kill the supervisor process tree, release the GPU
                          clock with ``nvidia-smi -rgc``, mark the arm ABORTED
                          and keep its checkpoints.
* ``stop --after-epoch``  Drop the epoch-boundary sentinel; the running arm
                          finishes the current epoch, persists checkpoint and
                          log, then exits gracefully (PAUSED). The queue stays
                          in place.
* ``run``                  Drain the queue in order, one arm after another. A
                  failure (including any numeric failure such as NaN, a loss
                  that does not drop, or a parameter-count mismatch) stops the
                  queue and is reported; the controller never skips the arm.
* ``serve``                Resident driver over the same ``start`` / preflight
                  / post-gate path. Picks whitelisted arms only, refuses a
                  second live instance, and stops on a control flag, low disk,
                  an empty whitelist queue or three consecutive start failures.

Hard rules honoured here:

* No process starts without the train.py startup gates (lease, live-process
  mutex, in-tree paths, code snapshot).
* Gated arms never auto-start; they need an explicit release decision.
* Every control command writes one audit line to the control log.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
ROOT = _TOOLS_DIR.parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.runtime_lock import (  # noqa: E402
    DRY_RUN_FLAG,
    check_startup_blockers,
    cleanup_dry_run_processes,
)

import terminal_state  # noqa: E402
import thermal_state  # noqa: E402

STATE_DIR = Path(os.environ.get("COMP3057_STATE_DIR", str(ROOT / "state")))
CONTROL_DIR = Path(
    os.environ.get("COMP3057_CONTROL_DIR", str(STATE_DIR / "control"))
)
QUEUE_FILE = Path(
    os.environ.get("COMP3057_QUEUE_FILE", str(STATE_DIR / "training_queue.json"))
)
ACTIVE_FILE = Path(
    os.environ.get("COMP3057_ACTIVE_FILE", str(CONTROL_DIR / "active_run.json"))
)
QUEUE_EXIT_FILE = CONTROL_DIR / "queue_exit.json"
COOLDOWN_FILE = CONTROL_DIR / "inter_arm_cooldown.json"

# Per-run-dir single-instance guard. A claim file is created exclusively
# before the wrapper process starts and held for the whole arm lifetime
# (including the wrapper's pre-launch cooldown window). A second concurrent
# start against the same run_dir is refused until the claim is released or
# judged stale (holder pid dead AND evidence older than the freshness window).
# Paths are derived from ``CONTROL_DIR`` at call time so tests can redirect it.

# Sentinel exit code returned by a guarded foreground launch when the run_dir
# claim was held by another holder; no child process was spawned.
CLAIM_REFUSED = -1
SENTINEL_FILE = CONTROL_DIR / "stop_after_epoch.flag"
AUDIT_DIR = ROOT / "runs" / "tests" / "logs"

PYTHON = os.environ.get("AGENTOPS_PYTHON") or r"D:\Anything\python\python.exe"
WRAPPER_PS1 = _TOOLS_DIR / "arch_arm.ps1"
DETACHED_LAUNCHER = _TOOLS_DIR / "b3_launch_detached.py"
AGENTOPS = _TOOLS_DIR / "agentops.py"

# Cooldown between two consecutive arms in ``run``. The wrapper also enforces a
# pre-launch temperature gate below 70 C; this is the inter-arm settle.
INTER_ARM_COOLDOWN_S = 600.0

# train.py exit code for a graceful stop-after-epoch pause (see train.py main).
EXIT_PAUSED = 10

# A paused arm is resumed in place at most this many times before the runner
# moves on to the next pending arm.
MAX_RESUMES = 3

# Terminal status for an arm that exhausted its resume budget after pausing.
PAUSED_FINAL = "PAUSED_FINAL"

# Arms whose hypothesis cannot be expressed by train.py yet: their args carry no
# distinguishing flag, so launching one would just clone C0 under another name.
BLOCKED_STATUS = "blocked"

# Wrapper base flags that arch_arm.ps1 already supplies from its own env; the
# remaining queue tokens are forwarded through COMP3057_EXTRA.
_BASE_FLAGS = {
    "--variant",
    "--seed",
    "--early-stop-metric",
    "--extra-train-ids",
    "--extra-data-dir",
    "--output-dir",
    "--results-dir",
}

DONE_STATUSES = {"done", "PAUSED", "ABORTED", "FAILED", PAUSED_FINAL}

# A dead supervisor pid is not enough to declare the arm finished: the child
# training process may still be writing its log or thermal heartbeat. Only
# when the pid is gone AND both evidence files are older than this window do we
# reconcile the arm to a terminal state.
FRESHNESS_WINDOW_S = 120.0

# Queue statuses that may still correspond to a live, externally relaunched arm
# when the active record was lost.
RECONSTRUCTABLE_STATUSES = {"running", "PAUSED", "ABORTED"}

# Statuses the controller may pick up automatically. ``pending`` starts fresh;
# ``ABORTED`` / ``PAUSED`` resume an earlier arm. Whether the resume continues
# from a checkpoint is decided by the existing architecture wrapper, not here.
# ``gated`` never auto-starts; ``FAILED`` and ``done`` are not restarted here.
RESUMABLE_STATUSES = {"pending", "ABORTED", "PAUSED"}
RESUMED_FROM_STATUSES = {"ABORTED", "PAUSED"}

#: Clock frequencies the controller accepts at enqueue time. The ladder
#: resolves the actual trial frequency later; anything outside this set is
#: rejected so an invalid pin cannot reach a launch.
ALLOWED_LOCK_MHZ = {1900, 1950}

#: Resident ``serve`` driver: only these id prefixes are picked up; every
#: other resumable arm is skipped without blocking the queue.
SERVE_WHITELIST_PREFIXES = ("A17", "A18", "A13", "A19")

#: Stop condition: free space below this many GiB on the repo drive halts.
SERVE_DISK_FREE_MIN_GIB = 6.0

#: Consecutive start failures before the resident driver halts itself.
SERVE_MAX_START_FAILURES = 3

SERVE_DEFAULT_POLL_S = 20.0

#: Clock pin applied before a serve-launched arm starts training.
SERVE_CLOCK_PIN_MHZ = "1900,1900"

#: ``serve --once`` exit-code convention consumed by the watchdog wrapper:
#: 0 ran one arm and the queue still has work; 3 whitelist drained; 4 stop-all
#: flag; 5 disk low; 6 three consecutive start failures. Anything else is a
#: transient round that the watchdog retries after its sleep interval.
SERVE_EXIT_OK = 0
SERVE_EXIT_DRAINED = 3
SERVE_EXIT_STOP_ALL = 4
SERVE_EXIT_DISK_LOW = 5
SERVE_EXIT_START_FAILURES = 6
SERVE_EXIT_BY_REASON: dict[str, int] = {
    "queue_drained": SERVE_EXIT_DRAINED,
    "stop_all.flag": SERVE_EXIT_STOP_ALL,
    "disk_low": SERVE_EXIT_DISK_LOW,
    "start_failures_3": SERVE_EXIT_START_FAILURES,
}


# --------------------------------------------------------------------------- io


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def load_queue() -> dict[str, Any]:
    doc = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
    doc.setdefault("queue", [])
    return doc


def save_queue(doc: dict[str, Any]) -> None:
    QUEUE_FILE.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _backup_queue() -> Path | None:
    """Copy the current queue ledger aside before an atomic enqueue write."""
    if not QUEUE_FILE.exists():
        return None
    backup = QUEUE_FILE.with_name(QUEUE_FILE.name + ".enqueue-bak.json")
    backup.write_text(QUEUE_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    return backup


def enqueue(
    *,
    arm_id: str,
    script: str,
    run_dir: str,
    args: list[str],
    lock_mhz: int = 1900,
    expected_params: int | None = None,
    expected_snapshot: str | None = None,
    note: str | None = None,
    before: str | None = None,
    after: str | None = None,
) -> dict[str, Any]:
    """Validate and atomically insert a new pending arm into the queue.

    The arm is always written ``pending``; this never starts a process and
    never rewrites an existing entry. Duplicate ids or run dirs, empty args
    and out-of-range lock frequencies are rejected before any write. Without
    an anchor the arm is appended at the tail; ``before`` / ``after`` insert
    adjacent to an existing arm. Repeated inserts before the same anchor keep
    call order: each new arm lands directly ahead of the anchor, so earlier
    inserts stay ahead of later ones.
    """
    doc = load_queue()
    existing = doc["queue"]
    existing_ids = {arm["id"] for arm in existing}
    existing_dirs = {arm.get("run_dir") for arm in existing}

    problems: list[str] = []
    if not arm_id.strip():
        problems.append("arm_id must not be empty")
    if arm_id in existing_ids:
        problems.append(f"arm_id {arm_id!r} already queued")
    if not script.strip():
        problems.append("script must not be empty")
    if not run_dir.strip():
        problems.append("run_dir must not be empty")
    if run_dir in existing_dirs:
        problems.append(f"run_dir {run_dir!r} already queued")
    if not args:
        problems.append("args must be a non-empty list")
    if lock_mhz not in ALLOWED_LOCK_MHZ:
        problems.append(f"lock_mhz {lock_mhz} not in {sorted(ALLOWED_LOCK_MHZ)}")
    if expected_params is not None and (
        not isinstance(expected_params, int) or expected_params < 0
    ):
        problems.append("expected_params must be a non-negative integer")
    if before is not None and after is not None:
        problems.append("--before and --after are mutually exclusive")

    anchor = before or after
    anchor_index: int | None = None
    if anchor is not None:
        if anchor not in existing_ids:
            problems.append(f"anchor arm {anchor!r} not queued")
        else:
            anchor_index = next(i for i, arm in enumerate(existing) if arm["id"] == anchor)

    if problems:
        return {"ok": False, "reason": "; ".join(problems)}

    arm: dict[str, Any] = {
        "id": arm_id,
        "script": script,
        "run_dir": run_dir,
        "args": list(args),
        "status": "pending",
        "lock_mhz": lock_mhz,
        "attempt": 0,
        "history": [],
    }
    if expected_params is not None:
        arm["expected_params"] = expected_params
    if expected_snapshot:
        arm["expected_snapshot"] = expected_snapshot
    if note:
        arm["note"] = note

    backup = _backup_queue()
    if anchor_index is None:
        existing.append(arm)
    elif before is not None:
        existing.insert(anchor_index, arm)
    else:
        existing.insert(anchor_index + 1, arm)

    tmp = QUEUE_FILE.with_name(QUEUE_FILE.name + ".tmp")
    tmp.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    try:
        os.replace(tmp, QUEUE_FILE)
    except OSError:
        if tmp.exists():
            tmp.unlink()
        raise
    return {
        "ok": True,
        "arm_id": arm_id,
        "run_dir": run_dir,
        "backup": str(backup) if backup else None,
    }


def load_active() -> dict[str, Any] | None:
    if not ACTIVE_FILE.exists():
        return None
    try:
        return json.loads(ACTIVE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def save_active(record: dict[str, Any] | None) -> None:
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    if record is None:
        if ACTIVE_FILE.exists():
            ACTIVE_FILE.unlink()
        return
    ACTIVE_FILE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _claim_slug(run_dir: str | Path) -> str:
    """Filesystem-safe short key for a run_dir (hash of the resolved path)."""
    resolved = str(Path(run_dir).resolve())
    return hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]


def _claims_dir() -> Path:
    return CONTROL_DIR / "run_claims"


def _last_refusal_file() -> Path:
    return CONTROL_DIR / "last_refusal.json"


def _claim_path(run_dir: str | Path) -> Path:
    return _claims_dir() / f"{_claim_slug(run_dir)}.lock"


def _read_claim(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _claim_run_dir(run_dir: str | Path, arm_id: str, source: str) -> dict[str, Any]:
    """Atomically occupy a run_dir before launching the wrapper.

    The exclusive ``O_CREAT | O_EXCL`` create makes the occupy-vs-refuse
    decision atomic: a second process racing the same run_dir either wins the
    file or reads the existing holder. A claim whose holder pid is dead and
    whose training evidence is stale may be taken over after an audit line.
    """
    path = _claim_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_claim(path)
    if existing is not None:
        holder_pid = existing.get("holder_pid")
        holder_alive = _alive(holder_pid)
        evidence_fresh = _fresh_evidence(Path(run_dir))
        if not holder_alive and not evidence_fresh:
            audit(source, "claim-takeover", arm_id, holder_pid)
            path.unlink(missing_ok=True)
        else:
            reason = (
                f"run_dir already claimed by pid {holder_pid} "
                f"since {existing.get('claimed_at')}"
            )
            return {
                "ok": False,
                "reason": reason,
                "arm_id": arm_id,
                "holder_pid": holder_pid,
                "claimed_at": existing.get("claimed_at"),
            }

    record = {
        "run_dir": str(run_dir),
        "arm_id": arm_id,
        "holder_pid": os.getpid(),
        "claimed_at": _now(),
        "source": source,
    }
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        os.write(fd, json.dumps(record, indent=2).encode("utf-8"))
    finally:
        os.close(fd)
    return {"ok": True, "claim": record}


def _release_run_dir(run_dir: str | Path) -> None:
    """Drop the run_dir claim; safe to call when no claim exists."""
    path = _claim_path(run_dir)
    if path.exists():
        path.unlink(missing_ok=True)


def _record_refusal(reason: str, arm_id: str | None, blockers: list[str] | None = None) -> dict[str, Any]:
    """Persist the last refused start so the status payload can surface it."""
    refusal = {
        "ok": False,
        "reason": reason,
        "arm_id": arm_id,
        "recorded_at": _now(),
        "blockers": list(blockers or []),
    }
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    _last_refusal_file().write_text(
        json.dumps(refusal, indent=2) + "\n", encoding="utf-8"
    )
    return refusal


def _read_last_refusal() -> dict[str, Any] | None:
    try:
        payload = json.loads(_last_refusal_file().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def audit(source: str, command: str, arm_id: str, pid: int | str | None) -> None:
    """Append one control-audit line: time, source, command, target PID."""
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    day = datetime.datetime.now().astimezone().strftime("%Y%m%d")
    log_path = AUDIT_DIR / f"control-{day}.txt"
    line = (
        f"{_now()} source={source} command={command} arm={arm_id or '-'} "
        f"pid={pid if pid is not None else '-'}\n"
    )
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line)


# --------------------------------------------------------------------- helpers


def _no_selectable_reason(resumable: list[str]) -> str:
    """Explain why the queue still has work but refused to pick any arm."""
    escalation = thermal_state.load_incidents().get("escalation", {})
    if escalation.get("halted"):
        detail = escalation.get("halt_reason") or "no reason recorded"
        return f"thermal ledger halted: {detail}"
    return f"selector returned no arm while {', '.join(resumable)} remain resumable"


def _record_queue_exit(reason: str, pending: list[str]) -> dict[str, Any]:
    """Persist why the drain loop stopped with work still queued."""
    payload = {
        "ok": False,
        "reason": reason,
        "pending": pending,
        "recorded_at": _now(),
    }
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    QUEUE_EXIT_FILE.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def _clear_queue_exit() -> None:
    if QUEUE_EXIT_FILE.exists():
        QUEUE_EXIT_FILE.unlink()


def _record_cooldown(next_arm: str, seconds: float) -> dict[str, Any]:
    """Expose the inter-arm sleep so a waiting queue never reads as ``idle``."""
    now = datetime.datetime.now().astimezone()
    payload = {
        "next_arm": next_arm,
        "started_at": now.isoformat(timespec="seconds"),
        "resume_at": (now + datetime.timedelta(seconds=seconds)).isoformat(
            timespec="seconds"
        ),
        "seconds": seconds,
    }
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    COOLDOWN_FILE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _clear_cooldown() -> None:
    if COOLDOWN_FILE.exists():
        COOLDOWN_FILE.unlink()


def _read_cooldown() -> dict[str, Any] | None:
    if not COOLDOWN_FILE.exists():
        return None
    try:
        return json.loads(COOLDOWN_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_queue_exit() -> dict[str, Any] | None:
    if not QUEUE_EXIT_FILE.exists():
        return None
    try:
        return json.loads(QUEUE_EXIT_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _alive(pid: int | str | None) -> bool:
    """Best-effort liveness check; an unanswerable query reports alive=False.

    ``tasklist`` answers in the console code page when the pid is gone, and that
    localized text is not valid UTF-8. Decoding is forced with
    ``errors="replace"`` so a dead holder degrades to ``False`` instead of
    raising inside the control plane, and a missing stdout is treated as empty
    rather than iterated.
    """
    if pid is None:
        return False
    try:
        completed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    output = completed.stdout or ""
    return str(pid) in output


def _split_args(args: list[str]) -> tuple[str, str, str, list[str]]:
    """Split queue args into ids, seed, variant and wrapper extras.

    The base flags are rebuilt inside arch_arm.ps1 from its environment, so only
    the architecture switches are forwarded through ``COMP3057_EXTRA``. The seed
    and variant are lifted out separately because the wrapper used to hard-code
    both; leaving them in EXTRA would risk a duplicate-flag ambiguity.
    """
    ids = ""
    seed = "42"
    variant = "both"
    extras: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--extra-train-ids":
            ids = args[index + 1]
            index += 2
            continue
        if token == "--seed":
            seed = args[index + 1]
            index += 2
            continue
        if token == "--variant":
            variant = args[index + 1]
            index += 2
            continue
        if token in _BASE_FLAGS:
            index += 2
            continue
        extras.append(token)
        index += 1
    return ids, seed, variant, extras


def _write_launch_contract(arm: dict[str, Any], env: dict[str, str], command: list[str]) -> Path:
    """Persist the env and command used to launch one arm for later replay."""
    run_dir = ROOT / arm["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    contract = {
        "arm_id": arm["id"],
        "recorded_at": _now(),
        "env": {
            "COMP3057_RUNDIR": env["COMP3057_RUNDIR"],
            "COMP3057_LABEL": env["COMP3057_LABEL"],
            "COMP3057_IDS": env["COMP3057_IDS"],
            "COMP3057_SEED": env["COMP3057_SEED"],
            "COMP3057_VARIANT": env["COMP3057_VARIANT"],
            "COMP3057_EXTRA": env["COMP3057_EXTRA"],
            "COMP3057_LOCK_MHZ": env["COMP3057_LOCK_MHZ"],
        },
        "command": command,
        "train_args": arm["args"],
    }
    contract_path = run_dir / "launch_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    return contract_path


def _resolve_arm_lock(arm: dict[str, Any]) -> int:
    """Clock MHz for the arm; 0 means unlocked after clock locking was retired.

    The arm-level ``lock_mhz`` field is authoritative: the operator pinned every
    arm to a fixed value, and the launch contract must record the same number
    the wrapper passes to ``gpu_thermal_log.py --lock-mhz``. Falling back to the
    ladder resolver is only for arms that never declared a value; that resolver
    returns ``None`` once clock locking is retired, which used to make resumed
    arms record ``COMP3057_LOCK_MHZ=0`` while the device was still locked.
    """
    declared = arm.get("lock_mhz")
    if declared is not None:
        return int(declared)
    lock = thermal_state.resolve_lock_mhz(
        arm, thermal_state.load_ladder(), thermal_state.load_incidents()
    )
    return lock if lock is not None else thermal_state.UNLOCKED_MHZ


def _archive_attempt01(run_dir: Path) -> list[str]:
    """Keep the previous relaunch evidence before a resumed arm overwrites it.

    The old attempt01 thermal record is renamed (never deleted or overwritten)
    so a resumed C0 cannot cover its first-run audit. The finished sentinel is
    rotated separately by :func:`_rotate_finished_sentinel` with a timestamp.
    """
    archived: list[str] = []
    thermal_dir = run_dir / "thermal"
    src = thermal_dir / "thermal-attempt01.json"
    dst = thermal_dir / "thermal-attempt01-lock1950.json"
    if src.exists() and not dst.exists():
        src.rename(dst)
        archived.append(str(dst))
    return archived


def _rotate_finished_sentinel(run_dir: Path) -> str | None:
    """Move a stale ``finished.json`` aside before a fresh launch.

    The previous exit marker is renamed to a timestamped sibling (never deleted
    or overwritten) so reconcile cannot read a prior relaunch's death verdict.
    """
    finished = run_dir / "thermal" / "finished.json"
    if not finished.exists():
        return None
    stamp = datetime.datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    dst = finished.with_name(f"finished.prev-{stamp}.json")
    if dst.exists():
        return None
    finished.rename(dst)
    return str(dst)


def _annotate_ladder_rejection(run_dir: Path, ladder: dict[str, Any]) -> None:
    """Mirror the 1950 trial rejection into the rejected arm's thermal record.

    Best-effort: a missing or unreadable record must not block the queue.
    """
    trial = ladder.get("test_1950", {})
    if trial.get("status") != "rejected":
        return
    record_path = run_dir / "thermal" / "thermal-attempt01.json"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    rejection = {
        "status": trial.get("status"),
        "arm": trial.get("arm"),
        "at": trial.get("at"),
        "reason": trial.get("reason"),
    }
    record.setdefault("clock_lock", {})["ladder_rejection"] = rejection
    record.setdefault("thermal_policy", {}).setdefault("clock_lock", {})[
        "ladder_rejection"
    ] = rejection
    try:
        record_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    except OSError:
        pass


def _record_arm_outcome(arm: dict[str, Any], run_dir: Path, exit_code: int) -> None:
    """Bookkeep the ladder trial and, on exit 10, append one thermal incident."""
    lock_mhz = _resolve_arm_lock(arm)
    if exit_code == EXIT_PAUSED:
        epoch = _current_epoch(str(run_dir))
        result = thermal_state.record_incident(
            arm_id=arm["id"],
            run_dir=str(run_dir),
            epoch=epoch,
            source="wrapper-exit10",
            lock_mhz=lock_mhz,
            webhook_url=os.environ.get("COMP3057_ALERT_WEBHOOK"),
        )
        ladder = thermal_state.on_arm_outcome(
            arm_id=arm["id"], lock_mhz=lock_mhz, clean=False
        )
        _annotate_ladder_rejection(run_dir, ladder)
        if result["action"] != "record_only":
            incident = result["incident"]
            print(
                "[ALERT][THERMAL] "
                f"arm={arm['id']} trigger_temp={incident['trigger_temp_c']} "
                f"epoch={incident['epoch']} lock={incident['lock_mhz']} "
                f"incident_count={thermal_state.load_incidents()['count']} "
                f"action={result['action']}",
                flush=True,
            )
    else:
        ladder = thermal_state.on_arm_outcome(
            arm_id=arm["id"], lock_mhz=lock_mhz, clean=exit_code == 0
        )
        _annotate_ladder_rejection(run_dir, ladder)


_TERMINAL_STATUS_MAP = {
    terminal_state.STATUS_DONE: "done",
    terminal_state.STATUS_PAUSED: "PAUSED",
    terminal_state.STATUS_FAILED: "FAILED",
}


def _rel_path(path: Path) -> str | None:
    """POSIX-style path relative to the repo root, matching queue entry storage."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _resolve_results_path(
    run_dir: Path, variant: str | None, prefix: str
) -> Path | None:
    """Locate a ``<variant>_<prefix>.json`` file with a legacy fallback.

    Order: variant-specific file, the legacy ``both_`` file, then any other
    ``*_<prefix>.json`` under ``results``. Returns ``None`` when nothing matches;
    the caller reports the missing file rather than inventing a path.
    """
    results = run_dir / "results"
    candidates: list[Path] = []
    if variant and variant != "both":
        candidates.append(results / f"{variant}_{prefix}.json")
    candidates.append(results / f"both_{prefix}.json")
    if results.is_dir():
        candidates.extend(sorted(results.glob(f"*_{prefix}.json")))
    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            return path
    return None


def _best_epoch(run_dir: Path, variant: str | None = None) -> int | None:
    """Best checkpoint epoch from the validation history, when one exists."""
    history_path = _resolve_results_path(run_dir, variant, "history")
    if history_path is None:
        return None
    try:
        payload = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, list):
        return None
    best_epoch: int | None = None
    best_loss: float | None = None
    for row in payload:
        if not isinstance(row, dict):
            continue
        epoch = row.get("epoch")
        loss = row.get("val_loss")
        if not isinstance(epoch, int) or not isinstance(loss, (int, float)):
            continue
        if best_loss is None or loss < best_loss:
            best_loss, best_epoch = loss, epoch
    return best_epoch


def _stop_epoch(run_dir: Path, variant: str | None = None) -> int | None:
    """Actual epoch the arm stopped on, derived from the training history.

    The stop epoch is the number of completed history rows. The last row's
    ``epoch`` must equal that count; a mismatch means the history is corrupt or
    resumed from a non-contiguous segment, and we raise instead of guessing.
    This is distinct from :func:`_best_epoch`, which keeps the lowest-val-loss
    row.
    """
    history_path = _resolve_results_path(run_dir, variant, "history")
    if history_path is None:
        return None
    try:
        payload = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, list) or not payload:
        return None
    last_epoch: int | None = None
    for row in payload:
        if isinstance(row, dict) and isinstance(row.get("epoch"), int):
            last_epoch = row["epoch"]
    if last_epoch is None:
        return len(payload)
    if last_epoch != len(payload):
        raise ValueError(
            "history epoch mismatch: "
            f"{len(payload)} history row(s) but last epoch={last_epoch}; "
            "refusing to guess the early-stop epoch"
        )
    return len(payload)


def _best_checkpoint(
    run_dir: Path, best_epoch: int | None
) -> tuple[Path | None, str | None]:
    """Pick the checkpoint for the best epoch; fall back to the latest one.

    Returns ``(path, note)``. The note explains the fallback when the best
    epoch's checkpoint is missing; ``None`` means the best epoch file was used.
    The fallback never invents a missing checkpoint name.
    """
    ckpt_dir = run_dir / "checkpoints"
    if best_epoch is not None and ckpt_dir.is_dir():
        for path in ckpt_dir.glob("epoch_*.pt"):
            digits = "".join(ch for ch in path.stem.split("_")[1] if ch.isdigit())
            if digits and int(digits) == best_epoch:
                return path, None
        latest = _latest_checkpoint(run_dir)
        note = (
            f"best epoch {best_epoch} checkpoint missing; "
            "fell back to the latest checkpoint"
        )
        return latest, note
    return _latest_checkpoint(run_dir), None


def _resolve_target_arm(
    doc: dict[str, Any], run_dir: Path | None, arm_id: str | None
) -> dict[str, Any] | None:
    if arm_id:
        found = _arm_by_id(doc, arm_id)
        if found is not None:
            return found
    if run_dir is None:
        return None
    for arm in doc["queue"]:
        arm_dir = Path(arm["run_dir"])
        if arm_dir == run_dir or ROOT / arm_dir == run_dir:
            return arm
    return None


def record_outcome(
    run_dir: str | Path | None = None, arm_id: str | None = None
) -> dict[str, Any]:
    """Persist an arm's terminal state at child exit, derived from disk evidence.

    This is the exit-time write-back the detached wrapper invokes once the
    training child has exited; it does not depend on the ``run`` drain loop or
    a manual reconcile. The verdict comes from :mod:`terminal_state`, so there is
    one derivation implementation.

    Idempotent: a repeated call for the same attempt rewrites the same terminal
    fields without appending a second history row or bumping ``pause_count``.
    Evidence that predates the current launch leaves the entry untouched.
    """
    doc = load_queue()
    active = load_active()

    target_dir = Path(run_dir) if run_dir else None
    if target_dir is None and active is not None:
        target_dir = Path(active["run_dir"])
    if target_dir is None:
        return {"ok": False, "reason": "run_dir and active record both missing"}

    arm = _resolve_target_arm(doc, target_dir, arm_id)
    if arm is None:
        return {"ok": False, "reason": f"no queue arm for {target_dir}"}

    started_at = active.get("started_at") if active else None
    verdict = terminal_state.derive(target_dir, launched_at=started_at)

    if verdict["status"] == terminal_state.STATUS_RUNNING:
        return {"ok": True, "updated": False, "status": "running", "arm_id": arm["id"]}

    queue_status = _TERMINAL_STATUS_MAP.get(verdict["status"])
    if queue_status is None:
        # unknown: no usable terminal evidence yet; leave the entry for the
        # next reconcile rather than guessing a terminal state.
        return {"ok": True, "updated": False, "status": verdict["status"], "arm_id": arm["id"]}

    exit_code = verdict["exit_code"]
    finished_path = target_dir / "thermal" / "finished.json"
    _ids, _seed, variant, _extras = _split_args(arm["args"])
    best_epoch = _best_epoch(target_dir, variant)
    ckpt, ckpt_note = _best_checkpoint(target_dir, best_epoch)
    source_label = (
        "thermal/finished.json"
        if verdict["exit_source"] == "thermal/finished.json"
        else "supervisor.exit.txt"
    )
    if queue_status == "PAUSED":
        # A stop-after-epoch pause is resumable, not an early stop; it has no
        # early-stop epoch, only ``stopped_at_epoch`` from the history length.
        early_stop_epoch: int | None = None
    else:
        try:
            early_stop_epoch = _stop_epoch(target_dir, variant)
        except ValueError as exc:
            return {"ok": False, "reason": str(exc), "arm_id": arm["id"]}
    facts: dict[str, Any] = {
        "exit_code": exit_code,
        "exit_source": source_label,
        "finished_json": _rel_path(finished_path) if finished_path.exists() else None,
        "checkpoint": _rel_path(ckpt) if ckpt else None,
        "best_epoch": best_epoch,
        "early_stop_epoch": early_stop_epoch,
    }
    if ckpt_note:
        facts["checkpoint_note"] = ckpt_note

    already_terminal = (
        arm.get("status") == queue_status
        and arm.get("exit_code") == exit_code
        and arm.get("finished_json") == facts["finished_json"]
    )
    if already_terminal:
        return {"ok": True, "updated": False, "status": queue_status, "arm_id": arm["id"]}

    if queue_status == "PAUSED":
        if arm.get("status") not in DONE_STATUSES:
            arm["pause_count"] = int(arm.get("pause_count", 0)) + 1
    else:
        arm.setdefault("pause_count", int(arm.get("pause_count", 0)))

    arm["status"] = queue_status
    arm.update(facts)
    arm["completed_at"] = _now()
    if queue_status == "PAUSED":
        arm["stopped_at_epoch"] = verdict["stopped_at_epoch"]

    history_row = {
        "run_dir": arm["run_dir"],
        "args": list(arm.get("args", [])),
        "status": queue_status,
        "exit_code": exit_code,
        "checkpoint": facts["checkpoint"],
        "completed_at": arm["completed_at"],
    }
    history = arm.setdefault("history", [])
    if not any(
        isinstance(row, dict)
        and row.get("run_dir") == history_row["run_dir"]
        and row.get("status") == history_row["status"]
        and row.get("exit_code") == history_row["exit_code"]
        for row in history
    ):
        history.append(history_row)

    save_queue(doc)
    _record_arm_outcome(
        arm, target_dir, exit_code if exit_code is not None else 125
    )
    if active is not None and active.get("arm_id") == arm["id"]:
        _release_run_dir(target_dir)
        save_active(None)

    return {
        "ok": True,
        "updated": True,
        "status": queue_status,
        "arm_id": arm["id"],
        "exit_code": exit_code,
    }


def _existing_run_artifacts(run_dir: Path) -> list[str]:
    """List on-disk metrics / checkpoint artifacts for a finished-looking arm."""
    found: list[str] = []
    results = run_dir / "results"
    if results.is_dir():
        found.extend(f"results/{p.name}" for p in results.glob("*_metrics.json"))
    checkpoints = run_dir / "checkpoints"
    if checkpoints.is_dir():
        found.extend(f"checkpoints/{p.name}" for p in checkpoints.glob("epoch_*.pt"))
    return found


def retry_arm(arm_id: str) -> dict[str, Any]:
    """Reset a FAILED arm back to ``pending`` after an infra misjudgment.

    Only ``FAILED`` entries may be retried; a real run that already produced
    metrics or an epoch checkpoint is refused so it cannot be laundered into a
    fresh pending attempt. The attempt counter increments and a history row
    records that the reset was an infra misjudgment, not a training failure.
    The write is backed up and replaced atomically; no process is started.
    """
    doc = load_queue()
    arm = _arm_by_id(doc, arm_id)
    if arm is None:
        return {"ok": False, "reason": f"arm {arm_id!r} not queued"}

    if arm.get("status") != "FAILED":
        return {
            "ok": False,
            "reason": (
                f"arm {arm_id!r} status={arm.get('status')!r}; "
                "retry is only allowed from FAILED"
            ),
        }

    run_dir = ROOT / arm["run_dir"]
    artifacts = _existing_run_artifacts(run_dir)
    if artifacts:
        return {
            "ok": False,
            "reason": (
                f"arm {arm_id!r} already has run artifacts: "
                f"{', '.join(artifacts)}; refusing to reset a completed run"
            ),
        }

    backup = _backup_queue()
    arm["status"] = "pending"
    arm["attempt"] = int(arm.get("attempt", 0)) + 1
    for key in (
        "exit_code",
        "exit_source",
        "finished_json",
        "checkpoint",
        "best_epoch",
        "early_stop_epoch",
        "checkpoint_note",
        "completed_at",
        "stopped_at_epoch",
    ):
        arm.pop(key, None)

    history = arm.setdefault("history", [])
    history.append(
        {
            "run_dir": arm["run_dir"],
            "args": list(arm.get("args", [])),
            "status": "pending",
            "retried_at": _now(),
            "note": "infra misjudgment, not a training failure",
        }
    )

    tmp = QUEUE_FILE.with_name(QUEUE_FILE.name + ".tmp")
    tmp.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    try:
        os.replace(tmp, QUEUE_FILE)
    except OSError:
        if tmp.exists():
            tmp.unlink()
        raise

    return {
        "ok": True,
        "arm_id": arm_id,
        "attempt": arm["attempt"],
        "backup": str(backup) if backup else None,
    }


def _wrapper_env(arm: dict[str, Any], resumed: bool = False) -> dict[str, str]:
    ids, seed, variant, extras = _split_args(arm["args"])
    run_dir = str((ROOT / arm["run_dir"]).resolve())
    env = os.environ.copy()
    env["COMP3057_RUNDIR"] = run_dir
    env["COMP3057_LABEL"] = arm["id"]
    env["COMP3057_IDS"] = ids
    env["COMP3057_SEED"] = seed
    env["COMP3057_VARIANT"] = variant or "both"
    env["COMP3057_EXTRA"] = " ".join(extras)
    env["COMP3057_LOCK_MHZ"] = str(_resolve_arm_lock(arm))
    if resumed:
        env["COMP3057_ARCHIVE_ATTEMPT01"] = "1"
    if arm["id"] == "A02_untied256_base_s42":
        env["COMP3057_CROSS_FREQ"] = "1"
        env.setdefault(
            "COMP3057_CROSS_FREQ_NOTE", "A02 epoch01 @1950, epoch02+ @1900"
        )
    return env


def _arm_by_id(doc: dict[str, Any], arm_id: str) -> dict[str, Any] | None:
    for arm in doc["queue"]:
        if arm["id"] == arm_id:
            return arm
    return None


def _next_pending(doc: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first resumable arm: ``pending``, ``ABORTED`` or ``PAUSED``.

    ``gated`` arms are never picked up; ``FAILED`` and ``done`` arms are not
    restarted automatically, preserving the existing fail-stop semantics. A
    halted thermal ledger refuses every further arm.
    """
    if thermal_state.load_incidents()["escalation"].get("halted"):
        return None
    for arm in doc["queue"]:
        if arm["status"] in RESUMABLE_STATUSES:
            return arm
    return None


def queue_head(doc: dict[str, Any]) -> dict[str, Any] | None:
    """Return the arm the next ``start`` would pick, or None on an empty queue.

    Read-only wrapper around ``_next_pending`` so callers that bind a launch to
    a declared arm id can compare against the same head ``start`` resolves to.
    """
    return _next_pending(doc)


def _nvidia_smi() -> str | None:
    candidate = os.environ.get("NVIDIA_SMI")
    if candidate and Path(candidate).exists():
        return candidate
    system = Path(r"C:\Windows\System32\nvidia-smi.exe")
    if system.exists():
        return str(system)
    return None


def _release_clock(run_dir: Path) -> dict[str, Any]:
    """Ensure ``-rgc`` has run after a forced kill; record the evidence."""
    smi = _nvidia_smi()
    evidence = {"released": False, "smi": smi, "output": "", "error": ""}
    if smi is None:
        evidence["error"] = "nvidia-smi unavailable"
    else:
        completed = subprocess.run(
            [smi, "-rgc"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=20, check=False
        )
        evidence["released"] = completed.returncode == 0
        evidence["output"] = completed.stdout.strip()
        evidence["error"] = completed.stderr.strip()
    thermal_dir = run_dir / "thermal"
    thermal_dir.mkdir(parents=True, exist_ok=True)
    (thermal_dir / "clock_release_after_kill.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )
    return evidence


def _kill_tree(pid: int | str | None) -> list[str]:
    """Kill a process and its subtree; return collected output lines."""
    if pid is None:
        return ["no pid recorded"]
    completed = subprocess.run(
        ["taskkill", "/PID", str(pid), "/T", "/F"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
    )
    return [completed.stdout.strip(), completed.stderr.strip()]


def _is_stale_dry_run_blocker(text: str) -> bool:
    """True when a refusal line names a residual train.py dry-run replay.

    Real holders, active leases and claim refusals carry no ``--dry-run`` in
    their command line, so this isolates only the leaked preflight replay that
    blocked the 2026-12-04 launch.
    """
    if not text or not text.strip():
        return False
    return DRY_RUN_FLAG in text and "train.py" in text


def _blockers_all_dry_run(blockers: list[str]) -> bool:
    """Every gate blocker must name a dry-run replay before self-healing.

    A mixed list (one real holder plus one replay) must not trigger a retry:
    the real holder blocks startup regardless of the replay.
    """
    non_empty = [blocker for blocker in blockers if blocker and blocker.strip()]
    return bool(non_empty) and all(_is_stale_dry_run_blocker(b) for b in non_empty)


def _refusal_is_dry_run(lines: list[str]) -> bool:
    """Combined launcher refusal text names a residual dry-run replay."""
    text = "\n".join(line for line in lines if line and line.strip())
    return bool(text) and _is_stale_dry_run_blocker(text)


def _run_dir_from_blocker(blocker: str) -> Path | None:
    """Recover the run dir named by a blocker's ``--output-dir``/``--results-dir``."""
    tokens = blocker.split()
    for flag in ("--output-dir", "--results-dir"):
        if flag in tokens:
            idx = tokens.index(flag)
            if idx + 1 < len(tokens):
                value = tokens[idx + 1].strip('"')
                candidate = Path(value)
                if not candidate.is_absolute():
                    candidate = ROOT / candidate
                return (
                    candidate.parent
                    if candidate.name in ("checkpoints", "results")
                    else candidate
                )
    return None


_EXIT_MARKER = re.compile(r"wrapper exit\s+(\d+)")


def _read_finished_exit_code(run_dir: Path) -> int | None:
    """Exit code recorded by the thermal wrapper's own ``finished.json``."""
    path = run_dir / "thermal" / "finished.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    value = payload.get("exit_code")
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_iso(value: str | None) -> datetime.datetime | None:
    if not value:
        return None
    try:
        return datetime.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _file_age_s(path: Path) -> float | None:
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return None


def _fresh_evidence(run_dir: Path) -> bool:
    """True when training.log or the thermal heartbeat was written recently."""
    for rel in ("training.log", "thermal/heartbeat.json"):
        age = _file_age_s(run_dir / rel)
        if age is not None and age <= FRESHNESS_WINDOW_S:
            return True
    return False


def _read_started_at(run_dir: Path) -> str | None:
    path = run_dir / "thermal" / "started.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(payload, dict):
        value = payload.get("started_at")
        if isinstance(value, str):
            return value
    return None


def _evidence_pid(run_dir: Path) -> int | None:
    """Best-effort pid: heartbeat child pid first, then the launcher pidfile."""
    heartbeat = run_dir / "thermal" / "heartbeat.json"
    try:
        payload = json.loads(heartbeat.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict):
        child = payload.get("child_pid")
        if child is not None:
            try:
                return int(child)
            except (TypeError, ValueError):
                pass
    pidfile = run_dir / "launch.pid.json"
    try:
        payload = json.loads(pidfile.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict):
        pid = payload.get("pid")
        if pid is not None:
            try:
                return int(pid)
            except (TypeError, ValueError):
                pass
    return None


def _finished_is_after_started(run_dir: Path, started_at: str | None) -> bool:
    """Return False only when the finished sentinel provably predates launch.

    A missing/unparseable ``finished_at``, or a missing ``started_at``, cannot
    prove staleness, so the evidence is kept rather than discarded.
    """
    started = _parse_iso(started_at)
    if started is None:
        return True
    path = run_dir / "thermal" / "finished.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True
    if not isinstance(payload, dict):
        return True
    finished = _parse_iso(payload.get("finished_at"))
    if finished is None:
        return True
    return finished > started


def _marker_is_after_started(run_dir: Path, started_at: str | None) -> bool:
    """Guard the supervisor exit marker against a pre-launch stale file."""
    started = _parse_iso(started_at)
    if started is None:
        return True
    marker = run_dir / "supervisor.exit.txt"
    try:
        mtime = datetime.datetime.fromtimestamp(
            marker.stat().st_mtime
        ).astimezone()
    except OSError:
        return True
    return mtime > started


def _read_exit_code(run_dir: Path, started_at: str | None = None) -> int | None:
    """Resolve a finished arm's exit code from the two on-disk records.

    The thermal wrapper's ``finished.json`` carries the child status and is
    authoritative; the supervisor marker is the fallback for runs where the
    wrapper never reached that write. The marker may carry a provenance suffix
    such as ``wrapper exit 0 (source: child)``, so only the leading integer is
    read. Evidence that provably predates the current launch is ignored: a
    previous relaunch's stale sentinel must not kill the running arm. Returning
    ``None`` means no valid record could be resolved.
    """
    if _finished_is_after_started(run_dir, started_at):
        finished = _read_finished_exit_code(run_dir)
        if finished is not None:
            return finished
    if _marker_is_after_started(run_dir, started_at):
        marker = run_dir / "supervisor.exit.txt"
        if not marker.exists():
            return None
        try:
            text = marker.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None
        match = _EXIT_MARKER.search(text)
        if match is None:
            return None
        return int(match.group(1))
    return None


def _reconstruct_active() -> dict[str, Any] | None:
    """Rebuild a lost active record from queue and run-dir evidence.

    When the active file is missing but a queue arm in a resumable state has
    fresh log or heartbeat evidence, the externally relaunched arm is still live:
    persist the reconstructed record, flip the arm to ``running`` and return it.
    """
    if load_active() is not None:
        return None
    doc = load_queue()
    for arm in doc["queue"]:
        if arm["status"] not in RECONSTRUCTABLE_STATUSES:
            continue
        run_dir = ROOT / arm["run_dir"]
        if not _fresh_evidence(run_dir):
            continue
        pid = _evidence_pid(run_dir)
        if pid is not None and not _alive(pid):
            continue
        started_at = _read_started_at(run_dir) or _now()
        record = {
            "arm_id": arm["id"],
            "supervisor_pid": pid,
            "run_dir": str(run_dir),
            "started_at": started_at,
            "resumed": arm["status"] != "pending",
            "reconstructed": True,
        }
        arm["status"] = "running"
        save_queue(doc)
        save_active(record)
        return record
    return None


def _refresh_active() -> dict[str, Any] | None:
    """Reconcile a finished active arm against its supervisor exit marker."""
    active = load_active()
    if active is None:
        active = _reconstruct_active()
    if active is None:
        return None
    if _alive(active.get("supervisor_pid")):
        return active

    run_dir = ROOT / active["run_dir"]
    # An exit record for this attempt is stronger evidence than log freshness: a
    # dead attempt whose log is still inside the freshness window must not hold
    # the queue. Only when no terminal record exists yet does fresh evidence
    # count, and there it buys a short grace window for the child to flush.
    exit_code = _read_exit_code(run_dir, active.get("started_at"))
    if exit_code is None and _fresh_evidence(run_dir):
        return active

    doc = load_queue()
    arm = _arm_by_id(doc, active["arm_id"])
    if arm is not None:
        if exit_code == EXIT_PAUSED:
            arm["status"] = "PAUSED"
        elif exit_code == 0:
            arm["status"] = "done"
        elif exit_code is None:
            arm["status"] = "FAILED"
        else:
            arm["status"] = "FAILED"
        save_queue(doc)
        _record_arm_outcome(
            arm, ROOT / active["run_dir"], exit_code if exit_code is not None else 125
        )
    _release_run_dir(run_dir)
    save_active(None)
    return None


# ------------------------------------------------------------------- actions


def _refusal(doc: dict[str, Any], blockers: list[str]) -> dict[str, Any]:
    _refresh_active()
    active = load_active()
    detail = list(blockers)
    reason = "refused to start"
    if active is not None:
        holder = (
            f"active arm {active['arm_id']} held by supervisor pid="
            f"{active.get('supervisor_pid')} run_dir={active.get('run_dir')}"
        )
        detail.append(holder)
        reason = (
            f"refused to start: arm {active['arm_id']} already held by "
            f"supervisor pid={active.get('supervisor_pid')}"
        )
    return {"ok": False, "reason": reason, "blockers": detail}


def _prepare_arm(arm: dict[str, Any]) -> dict[str, Any]:
    """Create run-dir skeleton and record the resolved config snapshot path."""
    run_dir = ROOT / arm["run_dir"]
    for sub in ("checkpoints", "results", "thermal", "keep_awake", "code_snapshot"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": str(run_dir.resolve()),
        "expected_snapshot": str((run_dir / "code_snapshot" / "manifest.json").resolve()),
        "resolved_config": str((run_dir / "results" / "run_manifest.json").resolve()),
    }


def _launch_arm(
    source: str,
    doc: dict[str, Any],
    arm: dict[str, Any],
    resumed: bool,
    reason: str,
) -> dict[str, Any]:
    """Claim the run dir and spawn the detached supervisor for one attempt."""
    env = _wrapper_env(arm, resumed=resumed)
    prepared = _prepare_arm(arm)
    run_dir = Path(prepared["run_dir"])
    _rotate_finished_sentinel(run_dir)
    if resumed:
        _archive_attempt01(run_dir)

    claim = _claim_run_dir(run_dir, arm["id"], source)
    if not claim["ok"]:
        refusal = _record_refusal(claim["reason"], arm["id"], [claim["reason"]])
        audit(source, "start-refused", arm["id"], claim.get("holder_pid"))
        return {
            "ok": False,
            "reason": claim["reason"],
            "arm_id": arm["id"],
            "refusal": refusal,
        }

    pidfile = run_dir / "launch.pid.json"
    launcher_log = run_dir / "queue-launcher.log"

    detached_cmd = [
        PYTHON,
        str(DETACHED_LAUNCHER),
        "--log",
        str(launcher_log),
        "--pidfile",
        str(pidfile),
        "--",
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(WRAPPER_PS1),
    ]

    try:
        completed = subprocess.run(
            detached_cmd, cwd=str(ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30
        )
    except (OSError, subprocess.SubprocessError) as error:
        _release_run_dir(run_dir)
        audit(source, "start", arm["id"], None)
        return {"ok": False, "reason": f"launcher failed: {error}"}

    if completed.returncode != 0:
        _release_run_dir(run_dir)
        audit(source, "start", arm["id"], None)
        return {"ok": False, "reason": "detached launcher non-zero", "stderr": completed.stderr}

    record = json.loads(pidfile.read_text(encoding="utf-8"))
    supervisor_pid = record["pid"]

    # Register the supervisor tree in the agentops process registry.
    subprocess.run(
        [
            PYTHON,
            str(AGENTOPS),
            "pid",
            "register",
            "--pid",
            str(supervisor_pid),
            "--task",
            arm["id"],
            "--run-dir",
            str(run_dir),
            "--command",
            " ".join(detached_cmd),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    arm["status"] = "running"
    save_queue(doc)
    _write_launch_contract(arm, env, detached_cmd)
    active_record = {
        "arm_id": arm["id"],
        "supervisor_pid": supervisor_pid,
        "run_dir": str(run_dir),
        "pidfile": str(pidfile),
        "started_at": _now(),
        "resumed": resumed,
        "command": detached_cmd,
    }
    save_active(active_record)
    audit(source, "start", arm["id"], supervisor_pid)

    return {
        "ok": True,
        "arm_id": arm["id"],
        "resumed": resumed,
        "reason": reason,
        "pid": supervisor_pid,
        "run_dir": prepared["run_dir"],
        "expected_snapshot": prepared["expected_snapshot"],
        "resolved_config": prepared["resolved_config"],
        "command": detached_cmd,
    }


def start(source: str = "cli") -> dict[str, Any]:
    """Start the first resumable arm. Refuse on blockers or a live holder.

    The picked arm may be ``pending``, ``ABORTED`` or ``PAUSED``. A resumed arm
    reports ``resumed=True`` and the original status in ``reason``; checkpoint
    continuation itself is the wrapper's decision.

    A refusal whose blocker is a residual ``--dry-run`` replay is healed once:
    the replay tree is evicted and the launch is retried a single time. Refusals
    from a real training holder, an active lease or a run-dir claim are never
    retried.
    """
    blockers = check_startup_blockers()
    doc = load_queue()
    if blockers:
        if _blockers_all_dry_run(blockers):
            target = next(
                (
                    dir_path
                    for dir_path in (_run_dir_from_blocker(b) for b in blockers)
                    if dir_path is not None
                ),
                None,
            )
            cleanup_dry_run_processes(target)
            audit(source, "start-retry-after-dry-run", "", None)
            blockers = check_startup_blockers()
        if blockers:
            refusal = _refusal(doc, blockers)
            audit(source, "start", "", None)
            return refusal

    active = _refresh_active()
    if active is not None:
        refusal = _refusal(doc, [])
        audit(source, "start", active["arm_id"], active.get("supervisor_pid"))
        return refusal

    arm = _next_pending(doc)
    if arm is None:
        audit(source, "start", "", None)
        return {"ok": False, "reason": "queue empty: no resumable arm"}

    old_status = arm["status"]
    resumed = old_status in RESUMED_FROM_STATUSES
    reason = (
        f"resumed arm {arm['id']} from {old_status}"
        if resumed
        else f"started arm {arm['id']} from pending"
    )

    resume_plan = _inject_resume_if_resumable(arm)
    if not resume_plan["ok"]:
        audit(source, "start", arm["id"], None)
        return resume_plan

    result = _launch_arm(source, doc, arm, resumed, reason)
    if not result["ok"] and _refusal_is_dry_run(
        [result.get("reason") or "", result.get("stderr") or ""]
    ):
        cleanup_dry_run_processes(ROOT / arm["run_dir"])
        audit(source, "start-retry-after-dry-run", arm["id"], None)
        result = _launch_arm(source, doc, arm, resumed, reason)
    return result


def stop_now(source: str = "cli") -> dict[str, Any]:
    """Force-kill the active tree, release the clock, keep checkpoints."""
    active = _refresh_active()
    if active is None:
        audit(source, "stop-now", "", None)
        return {"ok": False, "reason": "no active arm"}

    killed = _kill_tree(active.get("supervisor_pid"))
    run_dir = ROOT / active["run_dir"]
    clock = _release_clock(run_dir)
    _release_run_dir(run_dir)

    doc = load_queue()
    arm = _arm_by_id(doc, active["arm_id"])
    if arm is not None:
        arm["status"] = "ABORTED"
        save_queue(doc)
    save_active(None)
    if SENTINEL_FILE.exists():
        SENTINEL_FILE.unlink()

    audit(source, "stop-now", active["arm_id"], active.get("supervisor_pid"))
    return {
        "ok": True,
        "arm_id": active["arm_id"],
        "killed": killed,
        "clock_released": clock["released"],
        "checkpoints_kept": True,
    }


def stop_after_epoch(source: str = "cli") -> dict[str, Any]:
    """Write the epoch-boundary sentinel; the loop exits after the current epoch."""
    active = load_active()
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    SENTINEL_FILE.write_text(
        json.dumps({"requested_at": _now(), "arm": active["arm_id"] if active else None}) + "\n",
        encoding="utf-8",
    )
    audit(source, "stop-after-epoch", active["arm_id"] if active else "", None)
    return {
        "ok": True,
        "arm_id": active["arm_id"] if active else None,
        "sentinel": str(SENTINEL_FILE),
        "note": "queue stays in place; arm becomes PAUSED after the current epoch persists",
    }


def _run_one_foreground(arm: dict[str, Any]) -> int:
    """Run one arm synchronously through the supervisor wrapper; return exit code.

    The run_dir claim is taken before the child spawns and held for the whole
    foreground run, including the wrapper's pre-launch cooldown. Returns
    :data:`CLAIM_REFUSED` when another holder already owns the run_dir; no
    child was spawned in that case.
    """
    env = _wrapper_env(arm)
    run_dir = ROOT / arm["run_dir"]
    if arm.get("status") == BLOCKED_STATUS:
        reason = (
            arm.get("blocked_reason")
            or f"arm {arm['id']} is blocked: its hypothesis has no distinguishing flag"
        )
        _record_refusal(reason, arm["id"], [reason])
        audit("run", "start-blocked", arm["id"], None)
        return CLAIM_REFUSED
    claim = _claim_run_dir(run_dir, arm["id"], "run")
    if not claim["ok"]:
        _record_refusal(claim["reason"], arm["id"], [claim["reason"]])
        audit("run", "start-refused", arm["id"], claim.get("holder_pid"))
        return CLAIM_REFUSED
    command = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(WRAPPER_PS1),
    ]
    _write_launch_contract(arm, env, command)
    proc = subprocess.Popen(command, cwd=str(ROOT), env=env)
    # Publish the running state before waiting: without this the dashboard sees
    # the arm as "pending" and the status payload reports idle for the whole run.
    doc = load_queue()
    live_arm = _arm_by_id(doc, arm["id"])
    if live_arm is not None:
        live_arm["status"] = "running"
        save_queue(doc)
    save_active(
        {
            "arm_id": arm["id"],
            "supervisor_pid": proc.pid,
            "run_dir": str(run_dir),
            "started_at": _now(),
            "resumed": "--resume" in arm.get("args", []),
        }
    )
    audit("run", "foreground-start", arm["id"], proc.pid)
    returncode = proc.wait()
    _release_run_dir(run_dir)
    return returncode


def _latest_checkpoint(run_dir: Path) -> Path | None:
    """Newest ``epoch_*.pt`` by numeric epoch, not filename lexicographic order."""
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    latest: Path | None = None
    latest_epoch = -1
    for path in ckpt_dir.glob("epoch_*.pt"):
        digits = "".join(ch for ch in path.stem.split("_")[1] if ch.isdigit())
        if not digits:
            continue
        epoch = int(digits)
        if epoch > latest_epoch:
            latest_epoch = epoch
            latest = path
    return latest


def _apply_resume_checkpoint(arm: dict[str, Any], ckpt: Path) -> None:
    """Point the arm's ``--resume`` flag at the latest checkpoint, absolute path."""
    args = arm.setdefault("args", [])
    target = str(ckpt.resolve())
    if "--resume" in args:
        idx = args.index("--resume")
        if idx + 1 < len(args):
            args[idx + 1] = target
        else:
            args.append(target)
    else:
        args.extend(["--resume", target])


def _resume_epoch_number(ckpt: Path) -> int | None:
    digits = "".join(ch for ch in ckpt.stem.split("_")[1] if ch.isdigit())
    return int(digits) if digits else None


def _inject_resume_if_resumable(arm: dict[str, Any]) -> dict[str, Any]:
    """Attach ``--resume`` to this round's in-memory args for a resumed arm.

    Only ``PAUSED``/``ABORTED`` arms with an existing ``epoch_NN.pt`` qualify.
    The flag is added to the in-memory launch args only; the queue ledger is
    not rewritten. An existing ``--resume`` is kept as-is. A resumed arm with
    no epoch checkpoint refuses to start instead of silently training from
    scratch.
    """
    if arm["status"] not in RESUMED_FROM_STATUSES:
        return {"ok": True, "resumed": False}

    run_dir = ROOT / arm["run_dir"]
    ckpt = _latest_checkpoint(run_dir)
    if ckpt is None:
        return {
            "ok": False,
            "reason": f"resumed arm {arm['id']} has no epoch checkpoint to resume from",
            "arm_id": arm["id"],
        }

    epoch = _resume_epoch_number(ckpt)
    args = arm.setdefault("args", [])
    if "--resume" not in args:
        args.extend(["--resume", str(ckpt.resolve())])
    epoch_label = f"epoch_{epoch:02d}" if epoch is not None else "epoch_?"
    _serve_log(arm["id"], "resume_inject", epoch_label, detail=str(ckpt.resolve()))
    return {
        "ok": True,
        "resumed": True,
        "checkpoint": str(ckpt.resolve()),
        "epoch": epoch,
    }


def run(source: str = "cli") -> dict[str, Any]:
    """Drain resumable arms sequentially; halt and report on any failure.

    Uses the same selection rule as :func:`start`, so ``ABORTED`` and ``PAUSED``
    arms are resumed in queue order rather than skipped. A numeric/non-zero
    failure still halts the queue without skipping the arm.
    """
    stopped: list[dict[str, Any]] = []
    while True:
        _refresh_active()
        doc = load_queue()
        arm = _next_pending(doc)
        if arm is None:
            resumable = [
                item["id"]
                for item in doc["queue"]
                if item["status"] in RESUMABLE_STATUSES
            ]
            if resumable:
                # Pending work that the selector refuses is a stuck queue, not a
                # finished one: exit loudly so nobody has to notice by accident.
                reason = _no_selectable_reason(resumable)
                _record_queue_exit(reason, resumable)
                audit(source, "run-dead-end", ",".join(resumable), None)
                return {
                    "ok": False,
                    "reason": reason,
                    "pending": resumable,
                    "arms": stopped,
                }
            _clear_queue_exit()
            break

        audit(source, "run", arm["id"], None)
        exit_code = _run_one_foreground(arm)

        if exit_code == CLAIM_REFUSED:
            stopped.append(
                {"arm_id": arm["id"], "exit_code": exit_code, "result": "refused"}
            )
            return {
                "ok": False,
                "reason": "run_dir already claimed by another holder",
                "arms": stopped,
            }

        doc = load_queue()
        arm = _arm_by_id(doc, arm["id"])
        if arm is None:
            break

        _record_arm_outcome(arm, ROOT / arm["run_dir"], exit_code)

        if exit_code == 0:
            arm["status"] = "done"
            save_queue(doc)
            stopped.append({"arm_id": arm["id"], "exit_code": exit_code, "result": "done"})
        elif exit_code == EXIT_PAUSED:
            pause_count = int(arm.get("pause_count", 0)) + 1
            arm["pause_count"] = pause_count
            run_dir = ROOT / arm["run_dir"]
            ckpt = _latest_checkpoint(run_dir)
            epoch = _current_epoch(arm["run_dir"])
            if pause_count <= MAX_RESUMES:
                if ckpt is not None:
                    _apply_resume_checkpoint(arm, ckpt)
                ckpt_name = ckpt.name if ckpt else "latest checkpoint"
                print(
                    f"[Queue] arm {arm['id']} pause #{pause_count}/{MAX_RESUMES} "
                    f"at epoch {epoch}; resuming from {ckpt_name}",
                    flush=True,
                )
                arm["status"] = "PAUSED"
                save_queue(doc)
                stopped.append(
                    {
                        "arm_id": arm["id"],
                        "exit_code": exit_code,
                        "result": "resumed",
                        "pause_count": pause_count,
                    }
                )
            else:
                arm["status"] = PAUSED_FINAL
                print(
                    f"[Queue] arm {arm['id']} pause #{pause_count}/{MAX_RESUMES}; "
                    "giving up (PAUSED_FINAL)",
                    flush=True,
                )
                save_queue(doc)
                stopped.append(
                    {
                        "arm_id": arm["id"],
                        "exit_code": exit_code,
                        "result": "PAUSED_FINAL",
                        "pause_count": pause_count,
                    }
                )
        else:
            # Any non-zero exit - including numeric failures (NaN, loss not
            # dropping, parameter-count mismatch) - halts the queue. The arm
            # is NOT skipped and the failure is reported to the caller.
            arm["status"] = "FAILED"
            save_queue(doc)
            stopped.append({"arm_id": arm["id"], "exit_code": exit_code, "result": "FAILED"})
            return {"ok": False, "reason": "arm failed; queue halted", "arms": stopped}

        pending = _next_pending(load_queue())
        if pending is not None:
            _record_cooldown(pending["id"], INTER_ARM_COOLDOWN_S)
            time.sleep(INTER_ARM_COOLDOWN_S)
            _clear_cooldown()

    return {"ok": True, "arms": stopped, "note": "queue drained or paused"}


def gpu_summary() -> dict[str, Any]:
    smi = _nvidia_smi()
    if smi is None:
        return {"available": False}
    completed = subprocess.run(
        [
            smi,
            "--query-gpu=temperature.gpu,clocks.sm,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        check=False,
    )
    if completed.returncode != 0:
        return {"available": False, "error": (completed.stderr or "").strip()}
    parts = completed.stdout.strip().splitlines()[0].split(",") if completed.stdout.strip() else []
    return {
        "available": True,
        "temperature_c": parts[0].strip() if len(parts) > 0 else None,
        "clock_mhz": parts[1].strip() if len(parts) > 1 else None,
        "memory_used_mib": parts[2].strip() if len(parts) > 2 else None,
        "memory_total_mib": parts[3].strip() if len(parts) > 3 else None,
    }


_EPOCH_BATCH_RE = re.compile(
    r"epoch\s+(\d+)\s*\|\s*batch\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE
)


def _current_epoch(run_dir: str) -> int | None:
    """Best-effort current epoch from the latest persisted epoch checkpoint."""
    checkpoint_dir = ROOT / run_dir / "checkpoints"
    if not checkpoint_dir.is_dir():
        return None
    latest: int | None = None
    for path in checkpoint_dir.glob("epoch_*.pt"):
        digits = "".join(ch for ch in path.stem.split("_")[1] if ch.isdigit())
        if digits:
            latest = max(latest or 0, int(digits))
    return latest


def _parse_progress(run_dir: str) -> dict[str, int | None]:
    """Parse the latest ``epoch NN | batch M/total`` line from training.log.

    The regex tolerates leading indentation and mixed case. When the log cannot
    be read or matched, the epoch falls back to the latest checkpoint count and
    step/total_steps stay null. Parsing must never raise into the status handler.
    """
    result: dict[str, int | None] = {"epoch": None, "step": None, "total_steps": None}
    log_path = ROOT / run_dir / "training.log"
    match: re.Match[str] | None = None
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    for line in reversed(lines):
        match = _EPOCH_BATCH_RE.search(line)
        if match is not None:
            break
    if match is not None:
        result["epoch"] = int(match.group(1))
        result["step"] = int(match.group(2))
        result["total_steps"] = int(match.group(3))
        return result
    result["epoch"] = _current_epoch(run_dir)
    return result


def status_payload() -> dict[str, Any]:
    _refresh_active()
    active = load_active()
    doc = load_queue()
    progress = (
        _parse_progress(active["run_dir"])
        if active
        else {"epoch": None, "step": None, "total_steps": None}
    )
    next_arm = _next_pending(doc)
    cooldown = _read_cooldown()
    if active:
        state = "running"
    elif cooldown:
        state = "cooldown"
    else:
        state = "idle"
    return {
        "active": active,
        "active_arm": active,
        "arm_id": active["arm_id"] if active else None,
        "state": state,
        "cooldown": cooldown,
        "epoch": progress["epoch"],
        "step": progress["step"],
        "total_steps": progress["total_steps"],
        "next_arm": (
            {"id": next_arm["id"], "status": next_arm["status"]} if next_arm else None
        ),
        "queue": [
            {"id": arm["id"], "status": arm["status"], "run_dir": arm["run_dir"]}
            for arm in doc["queue"]
        ],
        "gpu": gpu_summary(),
        "thermal": thermal_state.thermal_summary(),
        "last_refusal": _read_last_refusal(),
        "queue_exit": _read_queue_exit(),
    }


# ------------------------------------------------------------ serve driver


def _serve_pid_file() -> Path:
    return STATE_DIR / "serve.pid.json"


def _serve_log_file() -> Path:
    return STATE_DIR / "serve.log"


def _stop_all_flag() -> Path:
    return CONTROL_DIR / "stop_all.flag"


def _serve_log(
    arm: str | None,
    action: str,
    exit_code: Any = None,
    free_gib: float | None = None,
    peak_c: Any = None,
    detail: str | None = None,
) -> None:
    """Append one audit line to the resident driver log (create-only append).

    The six leading columns are fixed; an optional trailing ``detail`` carries
    the concrete failing items (e.g. preflight mismatches) for grep.
    """

    def _fmt(value: Any) -> str:
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value)

    log_path = _serve_log_file()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = " | ".join(
        [
            _now(),
            arm or "-",
            action,
            _fmt(exit_code),
            _fmt(free_gib),
            _fmt(peak_c),
        ]
    )
    if detail:
        line = f"{line} | {detail}"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _disk_free_gib() -> float | None:
    try:
        return shutil.disk_usage(str(ROOT)).free / (1024**3)
    except OSError:
        return None


def _peak_temp() -> Any:
    summary = gpu_summary()
    return summary.get("temperature_c") if summary.get("available") else None


def _gpu_compute_apps() -> list[str]:
    smi = _nvidia_smi()
    if smi is None:
        return []
    completed = subprocess.run(
        [
            smi,
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        check=False,
    )
    if completed.returncode != 0:
        return []
    holders: list[str] = []
    for line in completed.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        name = line.split(",")[-1].strip().lower()
        if name.endswith("python.exe") or name.endswith("pythonw.exe"):
            holders.append(line)
    return holders


def _gpu_idle() -> tuple[bool, list[str]]:
    """True when no startup holder and no GPU compute app are registered."""
    blockers = check_startup_blockers()
    apps = _gpu_compute_apps()
    busy = blockers + apps
    return not busy, busy


def _pin_clock() -> dict[str, Any]:
    smi = _nvidia_smi()
    if smi is None:
        return {"ok": False, "error": "nvidia-smi unavailable"}
    completed = subprocess.run(
        [smi, "-lgc", SERVE_CLOCK_PIN_MHZ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
    )
    return {
        "ok": completed.returncode == 0,
        "output": completed.stdout.strip(),
        "error": completed.stderr.strip(),
    }


def _read_serve_pid() -> dict[str, Any] | None:
    path = _serve_pid_file()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _claim_serve_pid() -> dict[str, Any] | None:
    """Return the live duplicate record, or claim this driver's pid file.

    A pid file whose recorded pid is dead is treated as stale and overwritten;
    only an alive existing instance refuses a second driver.
    """
    existing = _read_serve_pid()
    if existing is not None and _alive(existing.get("pid")):
        return existing
    record = {
        "pid": os.getpid(),
        "started_at": _now(),
        "host": socket.gethostname(),
    }
    path = _serve_pid_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return None


def _release_serve_pid() -> None:
    with contextlib.suppress(OSError):
        _serve_pid_file().unlink()


def _split_whitelist(raw: str | None) -> list[str] | None:
    """Parse a comma-separated id-prefix override; ``None`` keeps the default."""
    if raw is None:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _is_whitelisted(arm_id: str, prefixes: tuple[str, ...]) -> bool:
    return any(arm_id.startswith(prefix) for prefix in prefixes)


def _pick_serve_arm(
    doc: dict[str, Any], prefixes: tuple[str, ...]
) -> tuple[dict[str, Any] | None, list[str]]:
    """First resumable whitelisted arm in document order; list skipped ids."""
    skipped: list[str] = []
    for arm in doc["queue"]:
        if arm["status"] not in RESUMABLE_STATUSES:
            continue
        if _is_whitelisted(arm["id"], prefixes):
            return arm, skipped
        skipped.append(arm["id"])
    return None, skipped


def _run_preflight(arm_id: str) -> dict[str, Any]:
    """Run the existing preflight CLI; return a normalized pass/fail record."""
    cmd = [PYTHON, str(_TOOLS_DIR / "preflight_arm.py"), "--arm", arm_id, "--json"]
    completed = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
        check=False,
    )
    problems: list[str] = []
    overall = "fail"
    try:
        payload = json.loads(completed.stdout)
        overall = str(payload.get("overall", "fail"))
        for item in payload.get("results", []):
            if not item.get("ok"):
                problems.append(f"{item.get('name', '?')}: {item.get('detail', '')}")
    except (ValueError, AttributeError):
        problems.append(
            (completed.stderr or completed.stdout or "preflight unparseable").strip()[:500]
        )
    return {
        "ok": completed.returncode == 0 and overall == "ok",
        "exit_code": completed.returncode,
        "problems": problems,
    }


def _run_post_gate(prev: str, next_id: str) -> dict[str, Any]:
    """Dry-run the existing post-arm gate; never ``--apply`` from the driver."""
    import post_arm_gate  # local import: gate already imports this module

    return post_arm_gate.run_gate(prev, next_id, apply=False)


def _run_snapshot() -> dict[str, Any]:
    """Refresh the snapshot/tree table and verify; failures are logged only."""
    stages: list[dict[str, Any]] = []
    for stage_args in (["--once"], ["--verify"]):
        completed = subprocess.run(
            [PYTHON, str(_TOOLS_DIR / "status_snapshot.py"), *stage_args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        stages.append(
            {
                "stage": " ".join(stage_args),
                "ok": completed.returncode == 0,
                "exit_code": completed.returncode,
            }
        )
    return {"ok": all(stage["ok"] for stage in stages), "stages": stages}


def _clock_released(run_dir: Path) -> bool | None:
    finished = run_dir / "thermal" / "finished.json"
    if not finished.exists():
        return None
    try:
        return bool(json.loads(finished.read_text(encoding="utf-8")).get("clock_released"))
    except (OSError, ValueError):
        return None


def _ensure_clock_released(run_dir: Path) -> dict[str, Any]:
    released = _clock_released(run_dir)
    if released:
        return {"already_released": True}
    evidence = _release_clock(run_dir)
    return {"already_released": False, "release": evidence}


def _wait_terminal(run_dir: Path, launched_at: str | None, poll_s: float) -> dict[str, Any]:
    """Poll the existing terminal-state derivation until the arm is terminal."""
    while True:
        verdict = terminal_state.derive(run_dir, launched_at=launched_at)
        if verdict["status"] != terminal_state.STATUS_RUNNING:
            return verdict
        time.sleep(poll_s)


def serve(
    once: bool = False,
    poll_seconds: float = SERVE_DEFAULT_POLL_S,
    dry_run: bool = False,
    whitelist: list[str] | None = None,
) -> dict[str, Any]:
    """Resident driver over the existing start / preflight / gate path.

    The driver never implements its own launch: it picks a whitelisted arm,
    runs the existing preflight, calls :func:`start`, waits for the terminal
    marker, writes back the outcome, ensures the clock is released, runs the
    post-arm gate dry-run and refreshes the snapshot. ``--dry-run`` only prints
    the decision and spawns nothing. A ``PAUSED``/``ABORTED`` arm resumes
    through the existing ``--resume`` path; it is logged as ``resume`` rather
    than skipped. ``whitelist`` overrides the built-in id prefixes.
    """
    prefixes = tuple(whitelist) if whitelist else SERVE_WHITELIST_PREFIXES
    duplicate = _claim_serve_pid()
    if duplicate is not None:
        _serve_log(None, "duplicate_driver", None, _disk_free_gib())
        return {"ok": False, "reason": "duplicate driver", "holder": duplicate}

    start_failures: list[dict[str, Any]] = []
    try:
        while True:
            free_gib = _disk_free_gib()

            if _stop_all_flag().exists():
                _serve_log(None, "stop", "stop_all.flag", free_gib)
                return {"ok": True, "reason": "stop_all.flag"}

            if free_gib is not None and free_gib < SERVE_DISK_FREE_MIN_GIB:
                _serve_log(None, "stop", "disk_low", free_gib)
                return {"ok": False, "reason": "disk_low", "free_gib": free_gib}

            active = _refresh_active()
            if active is not None:
                _serve_log(
                    active.get("arm_id"), "wait", None, free_gib, _peak_temp()
                )
                if once:
                    return {"ok": True, "reason": "active_wait_once", "arm_id": active.get("arm_id")}
                time.sleep(poll_seconds)
                continue

            doc = load_queue()
            arm, skipped = _pick_serve_arm(doc, prefixes)
            for skipped_id in skipped:
                _serve_log(skipped_id, "skip", "skipped_not_whitelisted", free_gib)

            if arm is None:
                _serve_log(None, "stop", "queue_drained", free_gib)
                return {"ok": True, "reason": "queue_drained"}

            resumed = arm["status"] in RESUMED_FROM_STATUSES
            action = "resume" if resumed else "start"

            if dry_run:
                _serve_log(arm["id"], "pick", None, free_gib)
                _serve_log(arm["id"], action, "dry_run", free_gib)
                return {
                    "ok": True,
                    "dry_run": True,
                    "arm_id": arm["id"],
                    "resumed": resumed,
                    "skipped": skipped,
                }

            pre = _run_preflight(arm["id"])
            if not pre["ok"]:
                _serve_log(
                    arm["id"],
                    "blocked_by_preflight",
                    pre["exit_code"],
                    free_gib,
                    detail="; ".join(pre["problems"]) or "preflight reported failure",
                )
                if once:
                    return {
                        "ok": False,
                        "reason": "blocked_by_preflight",
                        "arm_id": arm["id"],
                        "problems": pre["problems"],
                    }
                continue

            idle, blockers = _gpu_idle()
            if not idle:
                _serve_log(arm["id"], "lock", "gpu_busy", free_gib)
                if once:
                    return {
                        "ok": False,
                        "reason": "gpu_busy",
                        "arm_id": arm["id"],
                        "blockers": blockers,
                    }
                continue

            _pin_clock()
            result = start(source="serve")
            if not result.get("ok"):
                start_failures.append({"arm_id": arm["id"], "reason": result.get("reason")})
                _serve_log(arm["id"], "start", "failed", free_gib)
                if len(start_failures) >= SERVE_MAX_START_FAILURES:
                    detail = "; ".join(
                        f"{item['arm_id']}: {item.get('reason') or 'no reason'}"
                        for item in start_failures
                    )
                    _serve_log(
                        arm["id"], "stop", "start_failures_3", free_gib, detail=detail
                    )
                    return {
                        "ok": False,
                        "reason": "start_failures_3",
                        "failures": start_failures,
                    }
                if once:
                    return {"ok": False, "reason": "start_failed", "failures": start_failures}
                continue

            start_failures = []
            _serve_log(arm["id"], action, result.get("pid"), free_gib)
            run_dir = Path(result["run_dir"])
            active = load_active()
            launched_at = active.get("started_at") if active else None
            verdict = _wait_terminal(run_dir, launched_at, poll_seconds)
            record_outcome(arm_id=arm["id"])
            _ensure_clock_released(run_dir)
            _serve_log(arm["id"], "terminal", verdict["exit_code"], free_gib)

            next_head = _next_pending(load_queue())
            if next_head is not None:
                gate = _run_post_gate(arm["id"], next_head["id"])
                _serve_log(next_head["id"], "gate", gate.get("verdict"), free_gib)

            snap = _run_snapshot()
            _serve_log(arm["id"], "snapshot", "ok" if snap["ok"] else "degraded", free_gib)

            if once:
                return {"ok": True, "arm_id": arm["id"], "verdict": verdict["status"]}
            time.sleep(poll_seconds)
    finally:
        _release_serve_pid()


# ------------------------------------------------------- supervisor watchdog


def _supervisor_log_file() -> Path:
    return STATE_DIR / "serve-supervisor.log"


def _supervisor_log(action: str, code: int, detail: str = "") -> None:
    """Append one supervisor audit line; keeps a separate file from serve.log."""
    path = _supervisor_log_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{_now()} | supervisor | {action} | {code} | {detail or '-'}"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def supervise_loop(
    invoke_once: Any,
    is_stopped: Any,
    sleeper: Any,
    logger: Any,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """Watchdog over repeated ``serve --once`` rounds.

    ``invoke_once`` returns a serve exit code; raising is treated as a transient
    crash, logged, and retried. Break codes 3/4/5/6 stop the loop; 0/1 continue
    after the sleeper. The supervisor log is physically separate from serve.log.
    """
    rounds = 0
    while True:
        if is_stopped():
            return {"reason": "stop_all.flag", "rounds": rounds}
        try:
            code = int(invoke_once())
        except Exception as error:  # noqa: BLE001 - watchdog survives a crash
            code = 1
            logger("serve_once_error", code, f"{type(error).__name__}: {error}")
        else:
            logger("serve_once_exit", code)
        rounds += 1
        if code in SERVE_EXIT_BY_REASON.values():
            return {"reason": "serve_exit", "code": code, "rounds": rounds}
        if max_rounds is not None and rounds >= max_rounds:
            return {"reason": "max_rounds", "rounds": rounds}
        sleeper()


def supervise(
    whitelist: list[str] | None = None,
    poll_seconds: float = SERVE_DEFAULT_POLL_S,
) -> dict[str, Any]:
    """Run the watchdog loop around in-process ``serve --once`` rounds."""

    def invoke_once() -> int:
        result = serve(once=True, whitelist=whitelist)
        return SERVE_EXIT_BY_REASON.get(
            result.get("reason"), SERVE_EXIT_OK if result.get("ok") else 1
        )

    return supervise_loop(
        invoke_once,
        lambda: _stop_all_flag().exists(),
        lambda: time.sleep(poll_seconds),
        _supervisor_log,
    )


# --------------------------------------------------------------------- cli


def _parse_cli(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ordered training queue controller")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("start", help="launch the first pending arm")

    stop = sub.add_parser("stop", help="stop the active arm")
    mode = stop.add_mutually_exclusive_group(required=True)
    mode.add_argument("--now", action="store_true", help="kill the process tree now")
    mode.add_argument(
        "--after-epoch", action="store_true", help="stop after the current epoch persists"
    )

    sub.add_parser("run", help="drain the queue sequentially")

    record = sub.add_parser(
        "record-outcome", help="write the finished arm's terminal state from evidence"
    )
    record.add_argument("--run-dir", help="arm run directory to reconcile")
    record.add_argument("--arm-id", help="queue arm id to reconcile")

    enq = sub.add_parser("enqueue", help="validate and append a new pending arm")
    enq.add_argument("--arm-id", required=True, help="New arm identifier.")
    enq.add_argument("--script", required=True, help="Launch script path.")
    enq.add_argument("--run-dir", required=True, help="Arm run directory.")
    enq.add_argument(
        "--args",
        nargs="+",
        required=True,
        help="Training CLI arguments, preserved verbatim as a list.",
    )
    enq.add_argument("--lock-mhz", type=int, default=1900, help="Accepted clock pin.")
    enq.add_argument(
        "--expected-params", type=int, default=None, help="Expected parameter count."
    )
    enq.add_argument(
        "--expected-snapshot", default=None, help="Expected code snapshot manifest path."
    )
    enq.add_argument("--note", default=None, help="Free-form arm note.")
    position = enq.add_mutually_exclusive_group()
    position.add_argument("--before", default=None, help="Insert directly before this arm id.")
    position.add_argument("--after", default=None, help="Insert directly after this arm id.")

    retry = sub.add_parser(
        "retry", help="reset a FAILED arm back to pending after an infra misjudgment"
    )
    retry.add_argument("--arm", required=True, help="Queue arm id to retry.")

    serve = sub.add_parser(
        "serve", help="resident driver over the existing start/preflight/gate path"
    )
    serve.add_argument("--once", action="store_true", help="run one decision round")
    serve.add_argument(
        "--poll-seconds",
        type=float,
        default=SERVE_DEFAULT_POLL_S,
        help="idle wait between rounds (seconds)",
    )
    serve.add_argument(
        "--dry-run",
        action="store_true",
        help="print the decision only; start no process",
    )
    serve.add_argument(
        "--whitelist",
        default=None,
        help="comma-separated arm id prefixes; overrides the built-in whitelist",
    )
    serve.epilog = (
        "Exit codes: 0 ran one arm and work remains; 3 whitelist drained; "
        "4 stop-all flag; 5 disk low; 6 three consecutive start failures; "
        "1 other transient round."
    )

    supervise = sub.add_parser(
        "supervise", help="watchdog loop over repeated serve --once rounds"
    )
    supervise.add_argument(
        "--poll-seconds",
        type=float,
        default=SERVE_DEFAULT_POLL_S,
        help="wait between rounds after a transient exit (seconds)",
    )
    supervise.add_argument(
        "--whitelist",
        default=None,
        help="comma-separated arm id prefixes; overrides the built-in whitelist",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_cli(sys.argv[1:] if argv is None else argv)

    if args.command == "start":
        result = start(source="cli")
    elif args.command == "stop" and args.now:
        result = stop_now(source="cli")
    elif args.command == "stop" and args.after_epoch:
        result = stop_after_epoch(source="cli")
    elif args.command == "run":
        result = run(source="cli")
    elif args.command == "record-outcome":
        result = record_outcome(run_dir=args.run_dir, arm_id=args.arm_id)
    elif args.command == "enqueue":
        result = enqueue(
            arm_id=args.arm_id,
            script=args.script,
            run_dir=args.run_dir,
            args=args.args,
            lock_mhz=args.lock_mhz,
            expected_params=args.expected_params,
            expected_snapshot=args.expected_snapshot,
            note=args.note,
            before=args.before,
            after=args.after,
        )
    elif args.command == "retry":
        result = retry_arm(args.arm)
    elif args.command == "serve":
        result = serve(
            once=args.once,
            poll_seconds=args.poll_seconds,
            dry_run=args.dry_run,
            whitelist=_split_whitelist(args.whitelist),
        )
    elif args.command == "supervise":
        result = supervise(
            whitelist=_split_whitelist(args.whitelist),
            poll_seconds=args.poll_seconds,
        )
    else:  # pragma: no cover - argparse enforces the choices
        return 2

    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if args.command == "serve":
        return SERVE_EXIT_BY_REASON.get(
            result.get("reason"), SERVE_EXIT_OK if result.get("ok") else 1
        )
    if args.command == "supervise":
        return int(result.get("code", 0))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
