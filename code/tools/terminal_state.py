"""Derive a finished arm's terminal state from on-disk evidence (read-only).

Single source of truth shared by the queue, registry, dashboard and the
reconciler. This module never writes, never starts a process, and never
invents an exit code; a run without parseable terminal evidence is ``unknown``.

Evidence sources:

* ``supervisor.exit.txt`` -- primary marker, ``wrapper exit N (source: X)``.
* ``thermal/finished.json`` -- corroborating ``exit_code``; it must agree with
  the marker. A disagreement is reported as ``unknown`` and named in
  ``evidence``; neither side is preferred over the other.

Stale-marker rule: after a resume, a previous segment's exit marker and
finished record stay on disk. When the caller passes ``launched_at`` (the
current attempt's start timestamp), a record whose mtime or inner
``finished_at`` predates it belongs to the previous segment and is ignored;
after filtering, a running attempt with no fresh terminal evidence reports
``running``. Without ``launched_at`` the module keeps the plain terminal
derivation and says so in ``evidence``.

Statuses:

* ``running`` -- current attempt started, but no fresh terminal record yet.
* ``done`` -- exit code 0.
* ``paused`` -- exit code 10 (stop-after-epoch). The arm stays resumable;
  ``paused`` is never ``aborted`` and never ``failed``.
* ``failed`` -- any other non-zero exit code.
* ``unknown`` -- no parseable terminal evidence, or the two records disagree.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any

EXIT_MARKER_RE = re.compile(r"wrapper exit\s+(-?\d+)\s*\(\s*source:\s*([^)]*)\)")

STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_PAUSED = "paused"
STATUS_FAILED = "failed"
STATUS_UNKNOWN = "unknown"

PAUSE_EXIT_CODE = 10


def _read_marker(run_dir: Path) -> tuple[int | None, str | None, str | None]:
    """Parse ``supervisor.exit.txt`` into ``(exit_code, source, raw_text)``."""
    path = run_dir / "supervisor.exit.txt"
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None, None, None
    match = EXIT_MARKER_RE.search(text)
    if match is None:
        return None, None, text or ""
    try:
        code = int(match.group(1))
    except ValueError:
        return None, None, text
    return code, match.group(2).strip(), text


def _read_finished(run_dir: Path) -> tuple[int | None, str | None]:
    """Return ``(exit_code, finished_at)`` from ``thermal/finished.json``."""
    path = run_dir / "thermal" / "finished.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    if not isinstance(payload, dict):
        return None, None
    value = payload.get("exit_code")
    if value is None or isinstance(value, bool):
        code: int | None = None
    else:
        try:
            code = int(value)
        except (TypeError, ValueError):
            code = None
    finished_at = payload.get("finished_at")
    return code, finished_at if isinstance(finished_at, str) else None


def _variant_from_metrics(root: Path) -> str | None:
    """Read the variant recorded in any ``*_metrics.json`` under results."""
    results = root / "results"
    if not results.is_dir():
        return None
    for path in sorted(results.glob("*_metrics.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("variant"), str):
            return payload["variant"]
    return None


def _history_path(root: Path) -> Path | None:
    """Resolve the history file by variant, falling back to legacy ``both_``."""
    results = root / "results"
    variant = _variant_from_metrics(root)
    candidates: list[Path] = []
    if variant and variant != "both":
        candidates.append(results / f"{variant}_history.json")
    candidates.append(results / "both_history.json")
    if results.is_dir():
        candidates.extend(sorted(results.glob("*_history.json")))
    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            return path
    return None


def _completed_epochs(run_dir: Path) -> int | None:
    """Count completed epochs logged in the resolved history file."""
    path = _history_path(run_dir)
    if path is None:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, list):
        return None
    return len(payload)


def _parse_iso(value: str | None) -> datetime.datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.datetime.fromisoformat(value)
    except ValueError:
        return None


def _file_mtime(path: Path) -> datetime.datetime | None:
    try:
        return datetime.datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    except OSError:
        return None


def _marker_stale(
    root: Path, launched_dt: datetime.datetime
) -> tuple[bool, str | None]:
    """Whether the exit marker predates the current attempt start."""
    mtime = _file_mtime(root / "supervisor.exit.txt")
    if mtime is None:
        return False, None
    return mtime < launched_dt, mtime.isoformat(timespec="seconds")


def _finished_stale(
    root: Path, launched_dt: datetime.datetime
) -> tuple[bool, dict[str, str], bool]:
    """Whether the finished record predates the current attempt start.

    The earlier of mtime and inner ``finished_at`` governs; when the two
    disagree on freshness, the conflict is reported rather than silently
    resolved.
    """
    _, finished_at_raw = _read_finished(root)
    mtime = _file_mtime(root / "thermal" / "finished.json")
    finished_dt = _parse_iso(finished_at_raw)
    stamps = [stamp for stamp in (mtime, finished_dt) if stamp is not None]
    if not stamps:
        return False, {}, False
    conflict = (
        mtime is not None
        and finished_dt is not None
        and (mtime < launched_dt) != (finished_dt < launched_dt)
    )
    detail = {
        "mtime": mtime.isoformat(timespec="seconds") if mtime else "n/a",
        "finished_at": finished_at_raw or "n/a",
    }
    return min(stamps) < launched_dt, detail, conflict


def _result(
    status: str,
    exit_code: int | None,
    exit_source: str | None,
    pause_increment: int | None,
    stopped_at_epoch: int | None,
    evidence: list[str],
) -> dict[str, Any]:
    return {
        "status": status,
        "exit_code": exit_code,
        "exit_source": exit_source,
        "pause_increment": pause_increment,
        "stopped_at_epoch": stopped_at_epoch,
        "evidence": evidence,
    }


def derive(
    run_dir: str | Path, launched_at: str | None = None
) -> dict[str, Any]:
    """Derive the terminal state of one run directory from disk evidence.

    Pure and read-only: no file under ``run_dir`` is created or modified.

    Args:
        run_dir: arm run directory.
        launched_at: ISO-8601 start timestamp of the current attempt, from
            ``state/control/active_run.json`` ``started_at`` or the directory's
            ``launch_contract.json`` ``recorded_at``. ``None`` skips the
            staleness check and keeps the plain terminal derivation.
    """
    root = Path(run_dir)
    evidence: list[str] = []
    launched_dt = _parse_iso(launched_at)

    if launched_at is None:
        evidence.append("launched_at=None; staleness check skipped")
    elif launched_dt is None:
        evidence.append(f"launched_at={launched_at!r} unparseable; staleness check skipped")

    marker_code, marker_source, marker_text = _read_marker(root)
    finished_code, _finished_at_raw = _read_finished(root)

    if launched_dt is not None:
        marker_stale, marker_mtime = _marker_stale(root, launched_dt)
        if marker_stale:
            evidence.append(
                "terminal marker predates launched_at, ignored "
                f"(mtime={marker_mtime}, launched_at={launched_at})"
            )
            marker_code, marker_source = None, None

        finished_stale, finished_detail, finished_conflict = _finished_stale(
            root, launched_dt
        )
        if finished_conflict:
            evidence.append(
                "mtime and finished_at disagree on freshness; earlier stamp governs "
                f"(mtime={finished_detail['mtime']}, finished_at={finished_detail['finished_at']})"
            )
        if finished_stale:
            evidence.append(
                "terminal record predates launched_at, ignored "
                f"(mtime={finished_detail['mtime']}, "
                f"finished_at={finished_detail['finished_at']}, launched_at={launched_at})"
            )
            finished_code = None

    if marker_code is not None:
        evidence.append(
            f"supervisor.exit.txt: wrapper exit {marker_code} (source: {marker_source})"
        )
    elif marker_text:
        evidence.append(f"supervisor.exit.txt: unparseable marker: {marker_text!r}")
    if finished_code is not None:
        evidence.append(f"thermal/finished.json: exit_code={finished_code}")

    if marker_code is not None and finished_code is not None and marker_code != finished_code:
        evidence.append(
            "exit code disagreement: "
            f"supervisor.exit.txt={marker_code}, thermal/finished.json={finished_code}"
        )
        return _result(STATUS_UNKNOWN, None, None, None, None, evidence)

    code = marker_code if marker_code is not None else finished_code
    if code is None:
        if launched_dt is not None:
            evidence.append("no fresh terminal evidence after staleness filter")
            return _result(STATUS_RUNNING, None, None, None, None, evidence)
        evidence.append("no parseable terminal evidence")
        return _result(STATUS_UNKNOWN, None, None, None, None, evidence)

    source = marker_source if marker_source is not None else "thermal/finished.json"

    if code == 0:
        return _result(STATUS_DONE, code, source, None, None, evidence)
    if code == PAUSE_EXIT_CODE:
        stopped_at = _completed_epochs(root)
        history_path = _history_path(root)
        history_label = history_path.name if history_path else "history"
        if stopped_at is not None:
            evidence.append(f"results/{history_label}: {stopped_at} completed epoch(s)")
        return _result(STATUS_PAUSED, code, source, 1, stopped_at, evidence)
    return _result(STATUS_FAILED, code, source, None, None, evidence)
