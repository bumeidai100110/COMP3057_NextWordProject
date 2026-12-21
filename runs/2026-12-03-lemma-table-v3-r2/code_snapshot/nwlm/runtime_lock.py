"""Startup mutex: refuse to launch a second training arm on top of a live one.

Two independent signals are checked before any data is loaded or GPU touched:

  1. Non-expired leases under ``state/locks/*.lock`` (holder, task, expiry).
  2. A running Python process whose command line trains this repository
     (``train.py``).

The check is fail-closed: any blocker is returned to the entry point, which
prints the holder and exits non-zero. Process enumeration is best-effort; if
the OS query cannot run, only the lock-file signal blocks. Set the
``NWLM_RUN_FORCE=1`` environment variable to bypass the check explicitly
(audited escape hatch, prints a warning to stderr).
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
from pathlib import Path

from .config import PROJECT_ROOT

LOCKS_DIR = PROJECT_ROOT / "state" / "locks"
TRAIN_COMMAND_MARKERS = ("train.py",)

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


def _is_train_holder(command_line: str) -> bool:
    """True only when the command line launches train.py itself."""
    if any(script in command_line for script in _SUPERVISOR_SCRIPTS):
        return False
    return any(marker in command_line for marker in TRAIN_COMMAND_MARKERS)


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


def _running_train_processes() -> list[dict[str, object]]:
    """Best-effort enumeration of live ``train.py`` Python processes.

    Returns a list of ``{"pid", "command_line"}`` records. An unavailable
    query backend degrades to an empty list rather than raising.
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
        if _is_train_holder(cmd):
            records.append({"pid": pid, "command_line": cmd})
    return records


def check_startup_blockers() -> list[str]:
    """Return human-readable blockers; an empty list means launch is clear."""
    blockers: list[str] = []

    if LOCKS_DIR.is_dir():
        for lease_file in sorted(LOCKS_DIR.glob("*.lock")):
            lease = _parse_lease(lease_file)
            if _lease_expired(lease.get("expires")):
                continue
            blockers.append(
                "active lease "
                f"zone={lease.get('zone', '?')} held by agent="
                f"{lease.get('agent', '?')} task={lease.get('task', '?')} "
                f"expires={lease.get('expires', '?')} (file: {lease_file.name})"
            )

    for process in _running_train_processes():
        blockers.append(
            f"live training process pid={process['pid']} command={process['command_line']}"
        )

    return blockers
