"""Companion process that keeps the host awake and the display on.

Holds ``ES_SYSTEM_REQUIRED`` together with ``ES_DISPLAY_REQUIRED`` and
``ES_CONTINUOUS`` for the lifetime of the process. Per the 2026-12-04 policy,
training must keep the display on, so the display request is a deliberate
requirement rather than an oversight.

``SetThreadExecutionState`` is thread-scoped, so every hold and every periodic
re-assert runs on the long-lived main thread; no worker thread touches the
execution state. The required bits are released in the ``finally`` path: clean
arm end, Ctrl-C, an exception or a guard violation all drop them, so a later
audit must not read a still-held request as a leak. The request dies with this
process; the user's own power plan is never modified.

Runtime guard: after an initial grace period and then every assertion interval,
the process reads its own ``powercfg /requests`` and requires a ``python.exe``
holder under the ``DISPLAY:`` section. If the holder is gone, the raw dump is
saved, a ``keep_awake-violation.json`` marker is written next to the heartbeat
log and the process exits non-zero so the supervisor can flag the arm as
``screen_guard_failed`` instead of continuing silently.

Every interval the process writes one heartbeat line and refreshes the raw
``powercfg /requests`` dump in the run directory, so the held requests can be
audited from the saved output.

Usage:
    python code/tools/keep_awake.py --log <heartbeat.log> --requests-dir <dir>
        [--interval 60] [--assert-interval 600] [--initial-grace 30]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

POWERCFG = Path(r"C:\Windows\System32\powercfg.exe")

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002
#: Held for the companion's lifetime. The release path keeps ES_CONTINUOUS
#: only, which clears both required bits and lets Windows idle normally again.
_AWAKE_FLAGS = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED

#: Exit code when the runtime guard no longer sees a DISPLAY holder.
VIOLATION_EXIT_CODE = 30

VIOLATION_MARKER = "keep_awake-violation.json"

#: Localized "no request" lines powercfg prints when a section has no holder.
_EMPTY_MARKERS = {"无。", "none.", "none", "n/a", "no"}

_SECTION_RE = re.compile(r"^([A-Za-z一-鿿 ]+):\s*$")


def resolve_powercfg() -> str:
    if POWERCFG.exists():
        return str(POWERCFG)
    return shutil.which("powercfg") or "powercfg"


def split_sections(text: str) -> dict[str, list[str]]:
    """Split a ``powercfg /requests`` dump into ``{header: body lines}``."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        match = _SECTION_RE.match(line.strip())
        if match:
            current = match.group(1).strip()
            sections.setdefault(current, [])
            continue
        if current is not None and line.strip():
            sections[current].append(line)
    return sections


def display_holder_present(text: str) -> tuple[bool, str]:
    """Check the ``DISPLAY:`` section for a python holder.

    Returns ``(found, excerpt)``; the excerpt is the raw DISPLAY body saved for
    the violation record. The parser accepts both the localized ``无。`` and the
    English ``None.`` empty markers.
    """
    sections = split_sections(text)
    body = sections.get("DISPLAY", [])
    excerpt = "\n".join(body)
    for raw in body:
        line = raw.strip()
        if line.lower() in _EMPTY_MARKERS:
            return False, excerpt
        if "python.exe" in line.lower():
            return True, excerpt
    return False, excerpt


def _read_requests_text() -> str:
    completed = subprocess.run(
        [resolve_powercfg(), "/requests"],
        capture_output=True,
        encoding="mbcs",
        errors="replace",
        timeout=20,
        check=False,
    )
    return (completed.stdout or "") + (completed.stderr or "")


def dump_requests(requests_dir: Path, tag: str) -> Path:
    """Save the raw ``powercfg /requests`` output under the run directory."""
    requests_dir.mkdir(parents=True, exist_ok=True)
    text = _read_requests_text()
    target = requests_dir / f"powercfg-{tag}.txt"
    target.write_text(text, encoding="utf-8")
    return target


_STOP = False


def _handle_stop(signum: int, frame: object) -> None:
    global _STOP
    _STOP = True


def _record_violation(requests_dir: Path, excerpt: str) -> None:
    requests_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "reason": "no DISPLAY holder in powercfg /requests",
        "requests_excerpt": excerpt,
    }
    (requests_dir / VIOLATION_MARKER).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, help="Heartbeat log path.")
    parser.add_argument(
        "--requests-dir", required=True, help="Directory for powercfg dumps."
    )
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument(
        "--assert-interval",
        type=float,
        default=600.0,
        help="Seconds between runtime DISPLAY-holder assertions.",
    )
    parser.add_argument(
        "--initial-grace",
        type=float,
        default=30.0,
        help="Seconds after start before the first assertion.",
    )
    args = parser.parse_args(argv)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    requests_dir = Path(args.requests_dir)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    # PID record so the supervisor can cross-check the command line behind the
    # SYSTEM/DISPLAY request in powercfg /requests (image path alone is shared
    # with the other python processes in the tree).
    requests_dir.mkdir(parents=True, exist_ok=True)
    (requests_dir / "keep_awake.pid").write_text(
        str(os.getpid()), encoding="utf-8"
    )

    kernel32 = ctypes.windll.kernel32

    def hold() -> None:
        # Main thread only: the execution state belongs to this thread for the
        # whole process lifetime, and the flag is re-asserted every cycle so a
        # dropped continuous request is recovered before the screen blanks.
        kernel32.SetThreadExecutionState(_AWAKE_FLAGS)

    hold()
    started = time.time()
    last_assert = started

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
            hold()
            heartbeat()

            now = time.time()
            due = (
                now - started >= args.initial_grace
                and now - last_assert >= args.assert_interval
            )
            if due:
                last_assert = now
                requests_text = _read_requests_text()
                found, excerpt = display_holder_present(requests_text)
                if not found:
                    dump_requests(requests_dir, "violation")
                    _record_violation(requests_dir, excerpt)
                    line = (
                        f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
                        "keep_awake-violation: DISPLAY holder missing; "
                        f"excerpt: {excerpt!r}"
                    )
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write(line + "\n")
                    print(line, flush=True)
                    return VIOLATION_EXIT_CODE
            dump_requests(requests_dir, "latest")
    finally:
        # Release both required bits; retaining ES_CONTINUOUS alone keeps the
        # call well-formed on exit and restores normal idle. This release is in
        # ``finally`` on purpose: the request must not outlive this process.
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        dump_requests(requests_dir, "exit")

    return 0


if __name__ == "__main__":
    sys.exit(main())
