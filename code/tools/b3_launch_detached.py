"""Spawn an isolated-console supervisor process for the B3 resume run.

The scheduled task instance exits quickly and returns result 0, while the actual
training runs in a child process that owns its own dedicated console. Previous
attempts were killed together with their console as a single process tree
(0xC000013A); this launcher breaks that coupling.

Creation-flag evidence (see runs/tests/logs/DIAG-13.txt):

* ``DETACHED_PROCESS`` was the first choice, but it is disproven on this host.
  Under DETACHED_PROCESS a console subsystem process (powershell.exe, python.exe
  or cmd.exe) exits silently with code 0 and never runs the marker command; the
  marker file is not written and the redirected log stays empty. DETACHED is
  retained here only as a documented constant, never combined into the flags.
* ``CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP`` with a hidden window gives the
  child a dedicated console that does not inherit the task console, so a console
  close/control event on the task console is not broadcast to the subtree.
* ``CREATE_NO_WINDOW`` alone is not sufficient: it may still land inside the
  parent console, so it is not used.

Usage:
    python code/tools/b3_launch_detached.py --log <path> --pidfile <path> -- <command...>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

DETACHED_PROCESS = 0x00000008  # Disproven on this host: console apps exit code 0 silently.
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NEW_CONSOLE = 0x00000010
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
STARTF_USESHOWWINDOW = 0x00000001
SW_HIDE = 0

# CreateProcess fails with ERROR_ACCESS_DENIED when the parent job does not
# permit breakaway; that is the expected degrade path, not an unexpected error.
ERROR_ACCESS_DENIED = 5

# Job-object detachment (D-0036, audit 03 hardening). CREATE_NEW_CONSOLE |
# CREATE_NEW_PROCESS_GROUP isolates the subtree from console control events but
# does NOT break it out of the initiating session's job object: when that job is
# terminated (external session teardown), the whole subtree dies with it.
# CREATE_BREAKAWAY_FROM_JOB requires the parent job to permit breakaway; where
# it does not, the supported independent-session channel is an InteractiveToken
# scheduled task (verified usable elsewhere on this host), not an inherited job.
JOB_DETACH_CHANNEL = "breakaway-flag-or-scheduled-task"

_WINDOWS_POWERSHELL = Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")


def resolve_command_head(command: list[str]) -> list[str]:
    """Resolve a bare executable name without trusting the inherited PATH.

    The agent host prepends shim directories that can shadow system tools, so a
    bare ``powershell`` raises WinError 2 even though the binary is present.
    """
    if not command:
        return command
    head = command[0]
    if os.sep in head or "/" in head:
        return command
    found = shutil.which(head)
    if found:
        return [found, *command[1:]]
    if head.lower() in {"powershell", "powershell.exe"} and _WINDOWS_POWERSHELL.exists():
        return [str(_WINDOWS_POWERSHELL), *command[1:]]
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, help="File receiving child stdout/stderr.")
    parser.add_argument("--pidfile", required=True, help="JSON file written with child pid.")
    parser.add_argument(
        "--detach-job",
        action="store_true",
        default=True,
        help="Attempt CREATE_BREAKAWAY_FROM_JOB so the child leaves the parent job object.",
    )
    parser.add_argument(
        "--no-breakaway",
        action="store_false",
        dest="detach_job",
        help="Skip the job breakaway attempt and keep the attached console path.",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command after -- to launch.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("no command given after --")
    command = resolve_command_head(command)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path = Path(args.pidfile)
    pid_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["COMP3057_DETACHED"] = "1"

    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = SW_HIDE

    base_flags = CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP
    breakaway = {
        "requested": bool(args.detach_job),
        "applied": False,
        "degraded": False,
        "reason": None,
    }

    def _spawn(flags: int) -> subprocess.Popen:
        return subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            close_fds=True,
            creationflags=flags,
            startupinfo=startupinfo,
            env=env,
        )

    log_handle = open(log_path, "ab", buffering=0)
    try:
        if args.detach_job:
            try:
                child = _spawn(base_flags | CREATE_BREAKAWAY_FROM_JOB)
                breakaway["applied"] = True
            except OSError as exc:
                if getattr(exc, "winerror", None) != ERROR_ACCESS_DENIED:
                    log_handle.close()
                    raise
                # The parent job disallows breakaway: fall back to the attached
                # isolated-console path and record the degrade on disk, so it is
                # never mistaken for a clean job detachment.
                breakaway["degraded"] = True
                breakaway["reason"] = f"winerror {exc.winerror}: {exc.strerror or exc}"
                child = _spawn(base_flags)
        else:
            child = _spawn(base_flags)
    except Exception:
        log_handle.close()
        raise

    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    record = {
        "pid": child.pid,
        "started_at": started_at,
        "command": command,
        "job_detached": breakaway["applied"],
        "detach_channel": JOB_DETACH_CHANNEL,
        "breakaway": breakaway,
    }
    pid_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    audit_path = pid_path.with_name(pid_path.name + ".breakaway-audit.json")
    audit_path.write_text(
        json.dumps(
            {"pid": child.pid, "started_at": started_at, "breakaway": breakaway, "command": command},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if breakaway["degraded"]:
        print(f"[Launcher] breakaway denied ({breakaway['reason']}); degraded to attached console", flush=True)
    print(f"[Launcher] isolated-console child pid {child.pid} -> {pid_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
