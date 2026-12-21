"""Startup mutex: refuse to launch a second training arm on top of a live one.

Two independent signals are checked before any data is loaded or GPU touched:

  1. Leases under ``state/locks/*.lock`` (holder, task, expiry, holder pid).
  2. A running Python process whose command line trains this repository
     (``train.py``).

Leases are classified into three states; this module is the single source of
truth for parsing, expiry and pid liveness:

  * ``active``    - not expired, and either no pid was recorded (fail-closed by
                    expiry only) or the recorded pid is still alive. Blocks
                    startup.
  * ``expired``   - past its ``expires`` timestamp, whatever the pid does.
                    Non-blocking; surfaced as a hint only.
  * ``stale-pid`` - still within the expiry window, but the recorded pid no
                    longer exists. Non-blocking; the holder crashed without
                    releasing the lease, so it must not occupy the write zone.

The check is fail-closed: any active blocker is returned to the entry point,
which prints the holder and exits non-zero. Process enumeration is best-effort;
if the OS query cannot run, only the lock-file signal blocks. Set the
``NWLM_RUN_FORCE=1`` environment variable to bypass the check explicitly
(audited escape hatch, prints a warning to stderr).
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import PROJECT_ROOT

if os.name == "nt":
    import ctypes
    from ctypes import wintypes
else:  # pragma: no cover - the supported host is Windows
    ctypes = None
    wintypes = None

LOCKS_DIR = PROJECT_ROOT / "state" / "locks"
TRAIN_COMMAND_MARKERS = ("train.py",)

STATUS_ACTIVE = "active"
STATUS_EXPIRED = "expired"
STATUS_STALE_PID = "stale-pid"

# Win32 constants used for pid liveness.
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_ERROR_ACCESS_DENIED = 5
_ERROR_INVALID_PARAMETER = 87
_ERROR_NOT_FOUND = 1168

# Supervisor / tooling processes embed the train.py entry in their own command
# line (the thermal wrapper launches it after ``--``). They must not be counted
# as a live training holder; only the actual train.py process blocks startup.
_SUPERVISOR_SCRIPTS = (
    "gpu_thermal_log.py",
    "arch_arm.ps1",
    "b3_launch_detached.py",
    "keep_awake.py",
    "train_queue.py",
    "control_api.py",
)


# A preflight replay runs the real train.py with ``--dry-run``: it resolves the
# corpus and vocabulary but builds no model, takes no GPU and writes no
# checkpoint, so it can never be the holder of a run directory. Counting it as
# one made a gate preflight refuse the very launch it had just approved.
DRY_RUN_FLAG = "--dry-run"
# A ``--smoke-test`` run is a self-check on a sibling seat, not a real training
# arm; like the dry-run replay it must never hold the startup mutex.
SMOKE_TEST_FLAG = "--smoke-test"
_NON_HOLDER_FLAGS = (DRY_RUN_FLAG, SMOKE_TEST_FLAG)


def _script_basenames(command_line: str) -> list[str]:
    """Lowercased basenames of every ``.py`` token in the command line."""
    names: list[str] = []
    for token in command_line.split():
        token = token.strip('"').strip("'")
        if token.lower().endswith(".py"):
            names.append(Path(token).name.lower())
    return names


def _is_train_holder(command_line: str) -> bool:
    """True only when the command line launches a real train.py run.

    Matching is by exact script basename (``train.py``), not a substring: a
    fixture stub named ``fake_train.py`` must not count as a holder. Processes
    running from a temp/tmp directory are pytest or ad-hoc stubs and are never
    holders. Supervisor wrappers and ``--dry-run`` replays stay excluded.
    """
    if any(script in command_line for script in _SUPERVISOR_SCRIPTS):
        return False
    if any(flag in command_line for flag in _NON_HOLDER_FLAGS):
        return False
    normalized = _normalize_cmdline(command_line)
    if "\\temp\\" in normalized or "\\tmp\\" in normalized or "/tmp/" in normalized:
        return False
    return TRAIN_COMMAND_MARKERS[0] in _script_basenames(command_line)


def _parse_lease(path: Path) -> dict[str, str]:
    lease: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                lease[key.strip()] = value.strip()
    except OSError:
        return {}
    return lease


def parse_lease(path: Path) -> dict[str, str]:
    """Public lease-file parser; keeps one parsing implementation here."""
    return _parse_lease(path)


def _lease_expired(expires: str | None) -> bool:
    if not expires:
        return True
    try:
        parsed = datetime.datetime.fromisoformat(expires)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=datetime.timezone(datetime.timedelta(hours=8)))
        return datetime.datetime.now(parsed.tzinfo) > parsed
    except ValueError:
        return True


def _pid_alive_windows(pid: int) -> bool:
    """Windows pid liveness via OpenProcess / GetExitCodeProcess.

    ``os.kill(pid, 0)`` must NOT be used here: on Windows CPython routes a
    non-CTRL signal through ``TerminateProcess`` and ``sig=0`` can kill the
    target. We open the process with query-only rights instead.

    Semantics:
      * ``OpenProcess`` succeeds and exit code is ``STILL_ACTIVE`` -> alive.
      * ``OpenProcess`` fails with ``ACCESS_DENIED`` -> the process exists but
        we lack rights; treat it as alive (fail closed).
      * ``INVALID_PARAMETER`` / ``NOT_FOUND`` -> the pid is gone.
      * ``GetExitCodeProcess`` cannot be read -> treat as alive rather than
        evicting a holder we cannot inspect.
    """
    assert ctypes is not None and wintypes is not None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        if error == _ERROR_ACCESS_DENIED:
            return True
        return error not in (_ERROR_INVALID_PARAMETER, _ERROR_NOT_FOUND)
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return True
        return exit_code.value == _STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _pid_alive(pid: int, alive_check: Callable[[int], bool] | None = None) -> bool:
    """Return True when the holder pid still exists.

    ``alive_check`` injectable for tests; the real backend is platform native.
    """
    if alive_check is not None:
        return bool(alive_check(pid))
    if os.name == "nt":
        return _pid_alive_windows(pid)
    try:  # pragma: no cover - POSIX fallback, host is Windows
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def classify_lease(
    lease: dict[str, str],
    alive_check: Callable[[int], bool] | None = None,
) -> tuple[str, str]:
    """Classify one parsed lease into ``active`` / ``expired`` / ``stale-pid``.

    Returns ``(status, reason)`` where ``reason`` is a human-readable evidence
    string used by ``lock list``, ``lock sweep`` and the startup hints.
    """
    if _lease_expired(lease.get("expires")):
        return STATUS_EXPIRED, f"expired at {lease.get('expires') or '?'}"
    raw_pid = (lease.get("pid") or "").strip()
    if not raw_pid:
        # No pid recorded: stale detection stays disabled; the original
        # fail-closed, expiry-only semantics apply.
        return STATUS_ACTIVE, "no pid recorded; held by expiry only"
    try:
        pid = int(raw_pid)
    except ValueError:
        return STATUS_ACTIVE, f"pid field unparsable: {raw_pid!r}"
    if not _pid_alive(pid, alive_check):
        return STATUS_STALE_PID, f"stale pid {pid} not running"
    return STATUS_ACTIVE, f"pid {pid} alive"


@dataclass(frozen=True)
class LeaseRecord:
    """One lease file paired with its parsed fields and classification."""

    path: Path
    lease: dict[str, str]
    status: str
    reason: str


def list_leases() -> list[LeaseRecord]:
    """Enumerate every lease file, parsed and classified."""
    records: list[LeaseRecord] = []
    if LOCKS_DIR.is_dir():
        for path in sorted(LOCKS_DIR.glob("*.lock")):
            lease = _parse_lease(path)
            status, reason = classify_lease(lease)
            records.append(LeaseRecord(path=path, lease=lease, status=status, reason=reason))
    return records


def enumerate_python_processes() -> list[dict[str, object]]:
    """Live ``python.exe`` / ``pythonw.exe`` records without holder classification.

    Unlike :func:`_running_train_processes`, dry-run replays are NOT filtered
    out: residual eviction must be able to see a leaked replay even though it
    can never hold a real run. Returns ``{"pid", "command_line"}`` records; an
    unavailable query backend degrades to an empty list rather than raising.
    """
    query = (
        "Get-CimInstance Win32_Process -Filter "
        "\"Name='python.exe' OR Name='pythonw.exe'\" | "
        "Select-Object ProcessId,CommandLine | ConvertTo-Json -Depth 2"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", query],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if result.returncode != 0 or not (result.stdout or "").strip():
            return []
        payload = json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return []

    if isinstance(payload, dict):
        payload = [payload]
    records: list[dict[str, object]] = []
    own_pid = os.getpid()
    for entry in payload:
        cmd = str(entry.get("CommandLine") or "")
        pid = entry.get("ProcessId")
        if pid == own_pid:
            continue
        records.append({"pid": pid, "command_line": cmd})
    return records


def _running_train_processes() -> list[dict[str, object]]:
    """Best-effort enumeration of live ``train.py`` Python holders."""
    records: list[dict[str, object]] = []
    for record in enumerate_python_processes():
        if _is_train_holder(str(record["command_line"])):
            records.append(record)
    return records


def _normalize_cmdline(text: str) -> str:
    """Lowercase and unify separators so path matching is slash-insensitive."""
    return text.replace("/", "\\").lower()


def _run_dir_token(run_dir: str | Path | None) -> str | None:
    if run_dir is None:
        return None
    return _normalize_cmdline(str(Path(run_dir).resolve()))


def list_dry_run_train_processes(
    run_dir: str | Path | None = None,
    enumerator: Callable[[], list[dict[str, object]]] | None = None,
) -> list[dict[str, object]]:
    """Live ``train.py`` ``--dry-run`` replays, optionally narrowed to one run dir.

    A replay matches when its command line runs ``train.py`` and carries the
    dry-run flag. When ``run_dir`` is given, the command line must also
    reference that directory; replays belonging to another arm are left alone.
    The holder filter in :func:`_is_train_holder` is deliberately not consulted
    here: that filter exists to exclude replays from the startup mutex, while
    cleanup needs to see them.
    """
    records = enumerator() if enumerator is not None else enumerate_python_processes()
    target = _run_dir_token(run_dir)
    matches: list[dict[str, object]] = []
    for record in records:
        cmd = _normalize_cmdline(str(record.get("command_line") or ""))
        if "train.py" not in cmd or DRY_RUN_FLAG not in cmd:
            continue
        if target is not None and target not in cmd:
            continue
        matches.append(record)
    return matches


def kill_process_tree(pid: int | str) -> list[str]:
    """Terminate a pid and every descendant; return collected output lines.

    ``taskkill /T`` walks the whole subtree; killing the direct child alone
    would orphan grandchildren, which is the leak this cleanup exists to
    prevent.
    """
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


def cleanup_dry_run_processes(
    run_dir: str | Path | None = None,
    enumerator: Callable[[], list[dict[str, object]]] | None = None,
    killer: Callable[[int | str], list[str]] | None = None,
) -> dict[str, object]:
    """Evict residual dry-run replays for the repo (or one run dir).

    The enumeration is repeated after the kills so a process that survived the
    tree kill is reported instead of silently ignored. Returns
    ``{"killed", "remaining", "clean"}``.
    """
    kill = killer or kill_process_tree
    targeted = list_dry_run_train_processes(run_dir, enumerator=enumerator)
    killed: list[dict[str, object]] = []
    for record in targeted:
        pid = record.get("pid")
        if pid is not None:
            kill(pid)
        killed.append(record)
    remaining = list_dry_run_train_processes(run_dir, enumerator=enumerator)
    return {"killed": killed, "remaining": remaining, "clean": not remaining}


def _lease_evidence(record: LeaseRecord) -> str:
    lease = record.lease
    return (
        f"zone={lease.get('zone', '?')} agent={lease.get('agent', '?')} "
        f"task={lease.get('task', '?')} expires={lease.get('expires', '?')} "
        f"pid={lease.get('pid', '-')}"
    )


def startup_hints() -> list[str]:
    """Non-blocking notes for expired or stale-pid leases.

    ``active`` leases are never listed here; they belong to
    :func:`check_startup_blockers`.
    """
    hints: list[str] = []
    for record in list_leases():
        if record.status == STATUS_ACTIVE:
            continue
        hints.append(
            f"{record.status} lease {_lease_evidence(record)} "
            f"({record.reason}; file: {record.path.name})"
        )
    return hints


def check_startup_blockers() -> list[str]:
    """Return human-readable blockers; an empty list means launch is clear.

    Signature and return type are fixed: no arguments, ``list[str]``. Only
    ``active`` leases block; expired and stale-pid leases are reported through
    :func:`startup_hints` instead.
    """
    blockers: list[str] = []

    for record in list_leases():
        if record.status != STATUS_ACTIVE:
            continue
        lease = record.lease
        blockers.append(
            "active lease "
            f"zone={lease.get('zone', '?')} held by agent="
            f"{lease.get('agent', '?')} task={lease.get('task', '?')} "
            f"expires={lease.get('expires', '?')} pid={lease.get('pid', '-')} "
            f"(file: {record.path.name})"
        )

    for process in _running_train_processes():
        blockers.append(
            f"live training process pid={process['pid']} command={process['command_line']}"
        )

    return blockers
