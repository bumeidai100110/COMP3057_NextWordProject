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
import subprocess
from datetime import datetime
from pathlib import Path

DETACHED_PROCESS = 0x00000008  # Disproven on this host: console apps exit code 0 silently.
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NEW_CONSOLE = 0x00000010
STARTF_USESHOWWINDOW = 0x00000001
SW_HIDE = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, help="File receiving child stdout/stderr.")
    parser.add_argument("--pidfile", required=True, help="JSON file written with child pid.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Command after -- to launch.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("no command given after --")

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path = Path(args.pidfile)
    pid_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["COMP3057_DETACHED"] = "1"

    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = SW_HIDE

    log_handle = open(log_path, "ab", buffering=0)
    try:
        child = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            close_fds=True,
            creationflags=CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP,
            startupinfo=startupinfo,
            env=env,
        )
    except Exception:
        log_handle.close()
        raise

    record = {
        "pid": child.pid,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": command,
    }
    pid_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"[Launcher] isolated-console child pid {child.pid} -> {pid_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
