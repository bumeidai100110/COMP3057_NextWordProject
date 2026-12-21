"""Per-arm clock ladder and thermal incident ledger.

Two queue-side guardrails live here so the runner stays thin and the rules can
be exercised in isolation:

* Clock ladder: C0 resumes fixed at 1900 MHz. A clean first arm with zero
  graceful-stop and zero CRIT hit lets the next arm trial 1950 MHz. One
  graceful-stop or CRIT hit on the 1950 trial rejects the trial, returns every
  remaining arm to 1900 MHz and never re-trials. Frequency may change only
  between arms, never once an arm has started.
* Incident ledger: one incident equals one graceful-stop sentinel event
  (including a pause triggered by a CRIT hit). The ledger accumulates across
  arms and escalates: 1st record only, 2nd alert, 3rd derate future locks to
  1800 MHz then alert, 4th at 1800 MHz halts the queue for human intervention.

There is no in-process agent message bus on this repository; alerts are
persisted to ``state/alerts/``, printed as a single ``[ALERT][THERMAL]`` line,
surfaced in the control-plane status payload, and optionally POSTed to a
``COMP3057_ALERT_WEBHOOK`` URL if one is configured. A webhook failure only
records a warning and must never interrupt training.
"""

from __future__ import annotations

import datetime
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
ROOT = _CODE_DIR.parent
STATE_DIR = Path(os.environ.get("COMP3057_THERMAL_STATE_DIR", str(ROOT / "state")))

LADDER_FILE = STATE_DIR / "thermal_ladder.json"
INCIDENTS_FILE = STATE_DIR / "thermal_incidents.json"
ALERTS_DIR = STATE_DIR / "alerts"

DEFAULT_LOCK_MHZ = 1900
TRIAL_MHZ = 1950
DERATED_MHZ = 1800
# Clock locking is retired: 0 signals the wrapper to run unlocked (no -lgc).
UNLOCKED_MHZ = 0
LOCK_RETIRED_REASON = "user disabled clock locking 2026-12-03"

# Escalation thresholds. Index 1 is record-only, 2 alerts, 3 derates to 1800,
# the 4th while already derated halts the queue.
ALERT_AT = 2
DERATE_AT = 3
HALT_AT = 4

# Two records for the same arm, epoch and source within this many seconds are
# the same pause reported twice; only the first is counted toward escalation.
DEDUP_WINDOW_S = 300.0


def _now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _ladder_file() -> Path:
    return STATE_DIR / "thermal_ladder.json"


def _incidents_file() -> Path:
    return STATE_DIR / "thermal_incidents.json"


def _alerts_dir() -> Path:
    return STATE_DIR / "alerts"


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return json.loads(json.dumps(default))


def _save_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _parse_iso(value: str | None) -> datetime.datetime | None:
    if not value:
        return None
    try:
        return datetime.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _find_duplicate(
    incidents: dict[str, Any],
    arm_id: str,
    epoch: int | None,
    source: str,
    at: str,
) -> dict[str, Any] | None:
    """Return the first matching prior incident inside the dedup window.

    Match requires the same arm, epoch and source, and a recorded timestamp
    within ``DEDUP_WINDOW_S`` seconds. Unparseable timestamps cannot prove a
    match, so they are skipped rather than treated as duplicates.
    """
    new_t = _parse_iso(at)
    if new_t is None:
        return None
    for existing in incidents.get("incidents", []):
        if existing.get("arm") != arm_id:
            continue
        if existing.get("epoch") != epoch:
            continue
        if existing.get("source") != source:
            continue
        old_t = _parse_iso(existing.get("at"))
        if old_t is None:
            continue
        if abs((new_t - old_t).total_seconds()) < DEDUP_WINDOW_S:
            return existing
    return None


def _default_ladder() -> dict[str, Any]:
    return {
        "version": 1,
        "current_mhz": None,
        "fixed_mhz": None,
        "trial_mhz": TRIAL_MHZ,
        "test_1950": {
            "status": "retired",
            "arm": None,
            "at": None,
            "reason": LOCK_RETIRED_REASON,
        },
        "trial_eligible": False,
        "history": [],
    }


def _default_incidents() -> dict[str, Any]:
    return {
        "version": 1,
        "count": 0,
        "escalation": {
            "alert_sent": False,
            "derated_to": None,
            "halted": False,
            "halt_reason": None,
        },
        "incidents": [],
    }


def load_ladder() -> dict[str, Any]:
    doc = _load_json(_ladder_file(), _default_ladder())
    doc.setdefault("current_mhz", None)
    doc.setdefault("fixed_mhz", None)
    doc.setdefault("trial_mhz", TRIAL_MHZ)
    doc.setdefault(
        "test_1950",
        {"status": "retired", "arm": None, "at": None, "reason": LOCK_RETIRED_REASON},
    )
    doc.setdefault("history", [])
    return doc


def save_ladder(doc: dict[str, Any]) -> None:
    _save_json(_ladder_file(), doc)


def load_incidents() -> dict[str, Any]:
    doc = _load_json(_incidents_file(), _default_incidents())
    doc.setdefault("count", len(doc.get("incidents", [])))
    doc.setdefault(
        "escalation",
        {"alert_sent": False, "derated_to": None, "halted": False, "halt_reason": None},
    )
    doc.setdefault("incidents", [])
    return doc


def save_incidents(doc: dict[str, Any]) -> None:
    doc["count"] = len(doc["incidents"])
    _save_json(_incidents_file(), doc)


def resolve_lock_mhz(
    arm: dict[str, Any] | None,
    ladder: dict[str, Any],
    incidents: dict[str, Any],
) -> int | None:
    """Return the lock clock for the next arm, or ``None`` to run unlocked.

    Clock locking is retired: the ladder, trial and arm-level lock fields no
    longer pin a frequency. A halted ledger still refuses every further arm and
    returns ``None``. Callers translate ``None`` to :data:`UNLOCKED_MHZ`.
    """
    escalation = incidents.get("escalation", {})
    if escalation.get("halted"):
        return None
    return None

def _read_thermal_evidence(run_dir: str | Path) -> dict[str, Any]:
    """Best-effort trigger temperature, sample series and lock from the record.

    The current attempt01 record is preferred; the archived lock1950 snapshot
    is the fallback for the relaunch resume. Missing evidence degrades to None
    rather than raising.
    """
    base = Path(run_dir)
    thermal_dir = base / "thermal"
    candidates = [
        thermal_dir / "thermal-attempt01.json",
        thermal_dir / "thermal-attempt01-lock1950.json",
    ]
    record: dict[str, Any] | None = None
    for candidate in candidates:
        if candidate.is_file():
            record = _load_json(candidate, None)
            if isinstance(record, dict):
                break
    if record is None:
        return {"trigger_temp_c": None, "temp_series": [], "lock_mhz": None}

    in_run = record.get("in_run") or {}
    trigger = in_run.get("peak_temp_c")
    series: list[float] = []
    for event in record.get("thermal_events", []) or []:
        temp = event.get("temperature_c")
        if temp is not None:
            series.append(float(temp))
    if trigger is not None and not series:
        series = [float(trigger)]

    clock = record.get("clock_lock") or {}
    lock_mhz = clock.get("requested_mhz")
    return {
        "trigger_temp_c": trigger,
        "temp_series": series[-10:],
        "lock_mhz": lock_mhz,
    }


def _alert_file_path(index: int, at: str) -> Path:
    stamp = at.replace(":", "").replace("-", "")
    return _alerts_dir() / f"thermal_incident_{index:02d}_{stamp}.json"


def _post_webhook(url: str, payload: dict[str, Any]) -> str:
    """POST the alert JSON; any failure returns a warning string, never raises."""
    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return f"webhook HTTP {response.status}"
    except (OSError, urllib.error.URLError, TimeoutError) as error:
        return f"webhook post failed: {type(error).__name__}: {error!r}"


def record_incident(
    *,
    arm_id: str,
    run_dir: str,
    epoch: int | None,
    source: str,
    trigger_temp_c: float | None = None,
    temp_series: list[float] | None = None,
    lock_mhz: int | None = None,
    webhook_url: str | None = None,
) -> dict[str, Any]:
    """Append one graceful-stop incident and run the escalation ladder.

    Returns the incident, the escalation action, the alert file path if one was
    written, and any webhook warning.
    """
    incidents = load_incidents()
    ladder = load_ladder()

    evidence = _read_thermal_evidence(run_dir)
    if trigger_temp_c is None:
        trigger_temp_c = evidence["trigger_temp_c"]
    if temp_series is None:
        temp_series = evidence["temp_series"]
    if lock_mhz is None:
        lock_mhz = evidence["lock_mhz"]

    index = len(incidents["incidents"]) + 1
    escalation = incidents["escalation"]
    at = _now_iso()

    incident: dict[str, Any] = {
        "index": index,
        "arm": arm_id,
        "at": at,
        "trigger_temp_c": trigger_temp_c,
        "temp_series": list(temp_series or []),
        "epoch": epoch,
        "lock_mhz": lock_mhz,
        "source": source,
        "run_dir": run_dir,
    }

    duplicate_of = _find_duplicate(incidents, arm_id, epoch, source, at)
    if duplicate_of is not None:
        # Same pause reported twice inside the window: keep the first record,
        # merge the new temperature series into it, and do not escalate.
        merged = list(duplicate_of.get("temp_series") or []) + list(temp_series or [])
        duplicate_of["temp_series"] = merged[-10:]
        duplicate_of.setdefault("duplicates", []).append(
            {
                "at": at,
                "trigger_temp_c": trigger_temp_c,
                "epoch": epoch,
                "source": source,
            }
        )
        save_incidents(incidents)
        return {
            "incident": duplicate_of,
            "action": "duplicate",
            "alert_file": None,
            "webhook_warning": None,
            "escalation": escalation,
        }

    incidents["incidents"].append(incident)

    action = "record_only"
    alert_file: str | None = None
    webhook_warning: str | None = None

    if index >= HALT_AT and escalation.get("derated_to") == DERATED_MHZ:
        action = "halt"
        escalation["halted"] = True
        escalation["halt_reason"] = (
            f"4th thermal incident on arm {arm_id} already derated to "
            f"{DERATED_MHZ} MHz; queue halted for human intervention"
        )
    elif index == DERATE_AT:
        action = "derate"
        escalation["derated_to"] = DERATED_MHZ
        escalation["alert_sent"] = True
    elif index == ALERT_AT:
        action = "alert"
        escalation["alert_sent"] = True
    # index 1: record only, no alert, no derate.

    if action in ("alert", "derate", "halt"):
        payload = {
            "incident": incident,
            "action": action,
            "escalation": escalation,
            "ladder": ladder,
        }
        alert_path = _alert_file_path(index, at)
        _save_json(alert_path, payload)
        alert_file = str(alert_path)
        if webhook_url:
            webhook_warning = _post_webhook(webhook_url, payload)

    save_incidents(incidents)

    return {
        "incident": incident,
        "action": action,
        "alert_file": alert_file,
        "webhook_warning": webhook_warning,
        "escalation": escalation,
    }


def on_arm_outcome(
    *,
    arm_id: str,
    lock_mhz: int,
    clean: bool,
) -> dict[str, Any]:
    """Update the 1950 trial after an arm finishes.

    A clean 1950 trial accepts the 1950 setting; any graceful-stop or CRIT hit
    rejects it and pins every remaining arm to the fixed 1900 MHz floor. A 1900
    arm that finishes clean only keeps the trial eligible for the next arm.
    """
    ladder = load_ladder()
    trial = ladder["test_1950"]

    if lock_mhz == TRIAL_MHZ:
        ladder["trial_eligible"] = False
        if clean:
            trial["status"] = "accepted"
            trial["arm"] = arm_id
            trial["at"] = _now_iso()
            trial["reason"] = "clean 1950 trial: zero graceful-stop, zero CRIT hit"
            ladder["current_mhz"] = TRIAL_MHZ
        else:
            trial["status"] = "rejected"
            trial["arm"] = arm_id
            trial["at"] = _now_iso()
            trial["reason"] = (
                "graceful-stop or CRIT hit on the 1950 trial; remaining arms "
                f"pinned to {DEFAULT_LOCK_MHZ} MHz"
            )
            ladder["current_mhz"] = DEFAULT_LOCK_MHZ
            ladder["fixed_mhz"] = DEFAULT_LOCK_MHZ
        ladder["history"].append(
            {"arm": arm_id, "lock_mhz": lock_mhz, "clean": clean, "at": _now_iso()}
        )
    elif clean and trial.get("status") == "pending":
        # A clean fixed-1900 arm clears the path for the next arm to trial 1950.
        ladder["trial_eligible"] = True
        ladder["history"].append(
            {"arm": arm_id, "lock_mhz": lock_mhz, "clean": clean, "at": _now_iso()}
        )
    save_ladder(ladder)
    return ladder


def thermal_summary() -> dict[str, Any]:
    """Status-payload fragment: incident count, last incident and ladder."""
    incidents = load_incidents()
    ladder = load_ladder()
    last = incidents["incidents"][-1] if incidents["incidents"] else None
    return {
        "incident_count": incidents["count"],
        "last_incident": last,
        "ladder": ladder,
        "escalation": incidents["escalation"],
    }
