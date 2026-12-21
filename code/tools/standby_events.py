"""Count Modern Standby entries inside an arm window, for result annotation.

An epoch that was frozen by S0 standby still reports a normal loss curve, so
wall-clock per epoch quietly stops being a performance number. Every arm result
block carries ``standby_events`` so a window that contains standby is visible
after the fact instead of being averaged into throughput claims.
"""

from __future__ import annotations

import datetime
import subprocess

EVENT_ENTER = 506
EVENT_EXIT = 507

_PS_TEMPLATE = (
    "$ErrorActionPreference='SilentlyContinue';"
    "$e=Get-WinEvent -FilterHashtable @{{LogName='System';Id={eid};"
    "StartTime='{start}';EndTime='{end}'}};"
    "@($e).Count"
)


def _fmt(moment: datetime.datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S")


def count_events(
    start: datetime.datetime, end: datetime.datetime, event_id: int = EVENT_ENTER
) -> int:
    """Number of ``event_id`` entries in the System log inside [start, end]."""
    script = _PS_TEMPLATE.format(eid=event_id, start=_fmt(start), end=_fmt(end))
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    text = (completed.stdout or "").strip().splitlines()
    for line in reversed(text):
        line = line.strip()
        if line.isdigit():
            return int(line)
    return 0


def window_report(start: datetime.datetime, end: datetime.datetime) -> dict[str, int]:
    """Enter/exit counts and the suspended duration they imply."""
    enters = count_events(start, end, EVENT_ENTER)
    exits = count_events(start, end, EVENT_EXIT)
    return {
        "standby_events": enters,
        "standby_resumes": exits,
        "standby_open_at_end": max(0, enters - exits),
    }
