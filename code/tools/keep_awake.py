"""Companion process that keeps the host from entering Modern Standby.

Holds a thread-level ``ES_SYSTEM_REQUIRED`` request together with
``ES_CONTINUOUS`` for the lifetime of the process. ``ES_DISPLAY_REQUIRED`` is
deliberately NOT used: the screen may turn off, only system suspend must be
prevented. The request dies with this process; the user's own power plan is
never modified.

Every interval the process writes one heartbeat line and refreshes the raw
``powercfg /requests`` dump in the run directory, so the SYSTEM request holder
can be audited from the saved output.

Usage:
    python code/tools/keep_awake.py --log <heartbeat.log> --requests-dir <dir>
        [--interval 60]
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

POWERCFG = Path(r"C:\Windows\System32\powercfg.exe")


def resolve_powercfg() -> str:
    if POWERCFG.exists():
        return str(POWERCFG)
    return shutil.which("powercfg") or "powercfg"

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
# ES_DISPLAY_REQUIRED (0x2) is intentionally omitted: display may sleep.

_STOP = False


def _handle_stop(signum: int, frame: object) -> None:
    global _STOP
    _STOP = True


def dump_requests(requests_dir: Path, tag: str) -> Path:
    """Save the raw ``powercfg /requests`` output under the run directory."""
    requests_dir.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [resolve_powercfg(), "/requests"],
        capture_output=True,
        encoding="mbcs",
        errors="replace",
        timeout=20,
        check=False,
    )
    target = requests_dir / f"powercfg-{tag}.txt"
    target.write_text(
        (completed.stdout or "") + (completed.stderr or ""), encoding="utf-8"
    )
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, help="Heartbeat log path.")
    parser.add_argument(
        "--requests-dir", required=True, help="Directory for powercfg dumps."
    )
    parser.add_argument("--interval", type=float, default=60.0)
    args = parser.parse_args()

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    requests_dir = Path(args.requests_dir)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    # PID record so the supervisor can cross-check the command line behind the
    # SYSTEM request in powercfg /requests (image path alone is shared with the
    # other python processes in the tree).
    Path(args.requests_dir, "keep_awake.pid").write_text(
        str(os.getpid()), encoding="utf-8"
    )

    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    started = time.time()

    def heartbeat() -> None:
        line = (
            f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
            f"keep-awake alive uptime={time.time() - started:.0f}s"
        )
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    dump_requests(requests_dir, "start")
    heartbeat()

    try:
        while not _STOP:
            time.sleep(args.interval)
            if _STOP:
                break
            heartbeat()
            dump_requests(requests_dir, "latest")
    finally:
        # Release the system requirement; retain the continuous state flag
        # only so the call is well-formed on exit.
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        dump_requests(requests_dir, "exit")

    return 0


if __name__ == "__main__":
    sys.exit(main())
