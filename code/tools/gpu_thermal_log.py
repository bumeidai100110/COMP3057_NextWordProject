"""Thermal sidecar for training runs.

The wrapper first waits for the GPU to cool down: the temperature must sit
below its threshold for several consecutive samples, checked immediately and
then once per minute. Utilisation, memory and power are recorded as telemetry
only and never gate the launch. It launches the training command
only after that check passes, samples the GPU on a fixed interval for the
child's whole lifetime, releases any clock lock in ``finally``, records the
observed power limit read-only (no ``-pl`` mutation), and writes a JSON record
containing the cooldown, clock-lock state, peak, mean
and minimum values observed during the run plus the child's exit code.

Clock locking is retired: omitting ``--lock-mhz`` (or passing 0) leaves the
GPU unlocked, records the observed in-run SM clock as telemetry only, and never
issues ``nvidia-smi -lgc``.

Usage:
    python tools/gpu_thermal_log.py --out <record.json> -- <command ...>

Example:
    python tools/gpu_thermal_log.py \
        --out ../runs/tests/logs/TRAIN-07.thermal.json \
        -- python train.py --variant basic --seed 44 --epochs 30

Failure handling:
    * Cooldown fails closed: an invalid reading or a 60-minute timeout prevents
      the child from starting and returns exit code 125 with a JSON record.
    * An in-run sampling failure is the ``unknown`` state: the loop keeps
      running, the missed sample is recorded as a visible trace, and the
      consecutive CRIT counter is neither accumulated nor cleared.
    * Any unexpected wrapper exception still writes the thermal record, keeps
      the error text in ``warning``, and exits non-zero instead of masquerading
      as a clean run; the child's exit code remains authoritative otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

WINDOWS_SMI = Path(r"C:\Windows\System32\nvidia-smi.exe")
QUERY_FIELDS = "temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Repo root: code/tools/gpu_thermal_log.py -> parents[2]. The thermal watchdog
# drops the same epoch-boundary sentinel the training loop honours. The sentinel
# path can be redirected through COMP3057_STOP_FLAG for detached supervisors and
# isolated chain tests; otherwise it lives under the repo control state dir.
THERMAL_SENTINEL = Path(
    os.environ.get("COMP3057_STOP_FLAG")
    or str(PROJECT_ROOT / "state" / "control" / "stop_after_epoch.flag")
)
AUDIT_DIR = PROJECT_ROOT / "runs" / "tests" / "logs"

# Expected factory power limit in watts. The observer is read-only: it records
# the sampled limit and warns on a large deviation, but never issues an
# ``nvidia-smi -pl`` command. The 1% band is the alert tolerance only.
EXPECTED_POWER_LIMIT_W = 175.0
POWER_LIMIT_TOLERANCE_PCT = 0.01
POWER_LIMIT_SOURCE = "nvidia-smi -q -d POWER / Current Power Limit"

# Ladder snapshot stamped into unlocked records after clock locking was retired
# on 2026-12-03.
LOCK_LADDER_RETIRED = "retired: user disabled clock locking 2026-12-03"


def resolve_nvidia_smi() -> str | None:
    """Return a usable nvidia-smi path, or None when the tool is unavailable."""
    candidate = os.environ.get("NVIDIA_SMI")
    if candidate and Path(candidate).exists():
        return candidate
    if WINDOWS_SMI.exists():
        return str(WINDOWS_SMI)
    return shutil.which("nvidia-smi")


def read_gpu(smi: str | None) -> dict[str, Any] | None:
    """Sample one GPU row.

    Returns a dict with temperature_c, power_w, clock_mhz, utilisation_pct and
    memory_mib. Fields the driver reports as N/A stay None. Returns None when
    the sample could not be taken at all.
    """
    if smi is None:
        return None
    try:
        completed = subprocess.run(
            [smi, f"--query-gpu={QUERY_FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    line = completed.stdout.strip().splitlines()
    if not line:
        return None
    parts = [part.strip() for part in line[0].split(",")]
    if len(parts) < 5:
        return None

    def as_number(text: str) -> float | None:
        try:
            return float(text)
        except ValueError:
            return None

    return {
        "temperature_c": as_number(parts[0]),
        "power_w": as_number(parts[1]),
        "clock_mhz": as_number(parts[2]),
        "utilisation_pct": as_number(parts[3]),
        "memory_mib": as_number(parts[4]),
    }


def _cooldown_sample_ready(
    sample: dict[str, Any] | None,
    temp_max: float,
) -> bool:
    """Return True only when the temperature reading is present and below threshold.

    On Windows WDDM the utilisation and memory readings are polluted by desktop
    composition, and power draw is the only clean "working" signal elsewhere; this
    wrapper gates on temperature alone. Utilisation, memory and power are kept as
    telemetry only. A missing sample, or a temperature that could not be parsed,
    counts as not ready: an unknown reading must never be treated as an idle pass.
    """
    if not sample:
        return False
    temp = sample.get("temperature_c")
    if temp is None:
        return False
    return temp < temp_max


def wait_for_cooldown(
    smi: str | None,
    threshold_c: float = 70.0,
    interval_s: float = 60.0,
    timeout_s: float = 3600.0,
    sampler=read_gpu,
    sleeper=time.sleep,
    clock=time.monotonic,
    required_samples: int = 3,
) -> dict[str, Any]:
    """Wait until temperature sits below ``threshold_c`` for consecutive samples.

    The first reading is immediate. Further readings are separated by
    ``interval_s``. The idle gate requires temperature below ``threshold_c`` for
    ``required_samples`` consecutive samples; utilisation, memory and power are
    recorded as telemetry only and never block the gate. A missing or unparsable
    temperature resets the consecutive counter. Invalid readings and timeout are
    failures: thermal protection must fail closed.
    """
    if interval_s <= 0 or timeout_s < 0:
        raise ValueError("cooldown interval must be positive and timeout non-negative")
    if required_samples < 1:
        raise ValueError("cooldown requires at least one consecutive sample")
    started = clock()
    samples: list[dict[str, Any]] = []
    consecutive = 0
    while True:
        elapsed = max(0.0, clock() - started)
        sample = sampler(smi)
        ready = _cooldown_sample_ready(sample, threshold_c)
        if sample is None:
            sample = {
                "temperature_c": None,
                "power_w": None,
                "clock_mhz": None,
                "utilisation_pct": None,
                "memory_mib": None,
            }
        sample["ready"] = ready
        if ready:
            consecutive += 1
        else:
            consecutive = 0
        samples.append({"t_s": round(elapsed, 1), "sample": sample, "ready": ready})
        print(
            f"[Thermal] cooldown check: {sample.get('temperature_c')} C | "
            f"util {sample.get('utilisation_pct')}% | power {sample.get('power_w')} W | "
            f"mem {sample.get('memory_mib')} MiB at {elapsed:.1f} s",
            flush=True,
        )
        if ready and consecutive >= required_samples:
            return {
                "threshold_c": threshold_c,
                "required_samples": required_samples,
                "interval_s": interval_s,
                "timeout_s": timeout_s,
                "wait_s": round(elapsed, 1),
                "passed": True,
                "samples": samples,
            }
        if elapsed >= timeout_s:
            return {
                "threshold_c": threshold_c,
                "required_samples": required_samples,
                "interval_s": interval_s,
                "timeout_s": timeout_s,
                "wait_s": round(elapsed, 1),
                "passed": False,
                "samples": samples,
            }
        sleep_s = min(interval_s, timeout_s - elapsed)
        sleeper(sleep_s)


def write_record(out: str, record: dict[str, Any]) -> Path:
    """Write one wrapper record and return its path."""
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return out_path


def write_sentinel(sentinel_dir: Path, name: str, record: dict[str, Any]) -> Path:
    """Write one lifecycle sentinel file.

    Sentinels survive the case where the wrapper itself is killed before its
    ``finally`` block: a ``started`` sentinel with no matching ``finished``
    sentinel is the fingerprint of an external process-tree teardown rather
    than a model crash.
    """
    sentinel_dir.mkdir(parents=True, exist_ok=True)
    path = sentinel_dir / name
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def classify_run(sentinel_dir: Path) -> str:
    """Classify a run from its sentinel files.

    Returns ``FINISHED`` (finished sentinel present), ``ORPHANED`` (started
    sentinel present, no finished sentinel), or ``NOT_STARTED``.
    """
    sentinel_dir = Path(sentinel_dir)
    if (sentinel_dir / "finished.json").exists():
        return "FINISHED"
    if (sentinel_dir / "started.json").exists():
        return "ORPHANED"
    return "NOT_STARTED"


def run_clock_command(smi: str | None, *arguments: str) -> None:
    """Run one nvidia-smi clock command or raise before training can continue."""
    if smi is None:
        raise RuntimeError("nvidia-smi is required for GPU clock control")
    completed = subprocess.run(
        [smi, *arguments], capture_output=True, text=True, timeout=20
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"nvidia-smi {' '.join(arguments)} failed: {detail}")


def classify_temperature(temp: float | None, warn_c: float, crit_c: float) -> str:
    """Tier an in-run temperature reading: ok / warn / crit."""
    if temp is None:
        return "unknown"
    if temp >= crit_c:
        return "crit"
    if temp >= warn_c:
        return "warn"
    return "ok"


def thermal_step(
    sample: dict[str, Any] | None,
    strikes: int,
    warn_c: float,
    crit_c: float,
    crit_strikes: int,
    crit_window: int = 6,
    crit_hits: int = 3,
    recent: list[bool | None] | None = None,
) -> tuple[str, int, str]:
    """Classify one sample and advance the crit strike / sliding-window state.

    Returns ``(state, strikes, action)`` where ``action`` is one of
    ``none``, ``warn``, ``crit-strike``, ``graceful-stop``. The caller owns the
    graceful wait / terminate escalation and the clock release.

    Two channels can trip the graceful stop: the fast channel keeps the legacy
    consecutive ``crit_strikes`` readings, and the sliding channel counts crit
    hits inside the last ``crit_window`` samples, triggering at ``crit_hits``.
    ``recent`` is the caller-owned sliding-window ledger (``True`` crit,
    ``False`` ok/warn, ``None`` unknown); it is trimmed in place to the window.

    A ``None`` sample, or one whose temperature could not be parsed, is the
    ``unknown`` state: a missing reading is neither a CRIT accumulation nor
    evidence of recovery, so the consecutive CRIT counter and the existing
    window hits are preserved untouched. The WARN tier resets the fast channel,
    matching the original debounce semantics: a warn reading sits below the
    crit band and counts as a partial cool-down.
    """
    if recent is None:
        recent = []
    if sample is None:
        state = "unknown"
    else:
        state = classify_temperature(sample.get("temperature_c"), warn_c, crit_c)
    if state == "crit":
        strikes += 1
        recent.append(True)
        del recent[:-crit_window]
        hits = sum(1 for flag in recent if flag is True)
        if strikes >= crit_strikes or hits >= crit_hits:
            return state, strikes, "graceful-stop"
        return state, strikes, "crit-strike"
    if state == "warn":
        recent.append(False)
        del recent[:-crit_window]
        return state, 0, "warn"
    if state == "unknown":
        recent.append(None)
        del recent[:-crit_window]
        return state, strikes, "none"
    recent.append(False)
    del recent[:-crit_window]
    return state, 0, "none"


def _epoch_batch(train_log: str | None) -> str:
    """Best-effort ``epoch/batch`` label from the training stdout tail."""
    if not train_log:
        return "-"
    path = Path(train_log)
    if not path.exists():
        return "-"
    import re

    last = "-"
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = re.search(r"epoch\s+(\d+)\s*\|\s*batch\s+(\d+)/(\d+)", line)
            if match:
                last = f"epoch {match.group(1)} batch {match.group(2)}/{match.group(3)}"
    except OSError:
        return "-"
    return last


def audit_thermal(action: str, sample: dict[str, Any], train_log: str | None) -> None:
    """Append one thermal-control audit line: time, readings, position, action."""
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    day = datetime.now().astimezone().strftime("%Y%m%d")
    log_path = AUDIT_DIR / f"thermal-{day}.txt"
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    line = (
        f"{stamp} action={action} temp_c={sample.get('temperature_c')} "
        f"power_w={sample.get('power_w')} clock_mhz={sample.get('clock_mhz')} "
        f"epoch_batch={_epoch_batch(train_log)}\n"
    )
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line)


def release_clock(smi: str | None) -> None:
    """Release any locked SM clock (``-rgc``); shared by main and tests."""
    run_clock_command(smi, "-rgc")


def read_power_limit(smi: str | None) -> dict[str, Any]:
    """Read the GPU power limit once, read-only, from ``nvidia-smi -q -d POWER``.

    The ``--query-gpu=power.limit`` column reports ``[N/A]`` on this driver, so
    the parsed source is the ``Current Power Limit`` field of the POWER section.
    An unavailable tool, a failed query, a missing field or an ``N/A`` value
    all degrade to ``status="unknown"`` with ``limit_w=None``: the observer
    never warns, crashes or blocks training on missing data.
    """
    base: dict[str, Any] = {
        "requested_w": EXPECTED_POWER_LIMIT_W,
        "current_w": None,
        "limit_w": None,
        "delta_pct": None,
        "within_tolerance": None,
        "status": "unknown",
        "source": POWER_LIMIT_SOURCE,
        "sampled_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if smi is None:
        return base
    try:
        completed = subprocess.run(
            [smi, "-q", "-d", "POWER"], capture_output=True, text=True, timeout=20
        )
    except (OSError, subprocess.SubprocessError):
        return base
    if completed.returncode != 0:
        return base
    limit_w: float | None = None
    for line in completed.stdout.splitlines():
        if "Current Power Limit" not in line or ":" not in line:
            continue
        raw = line.split(":", 1)[1].strip().replace("W", "").strip()
        if not raw or raw.upper() == "N/A":
            break
        try:
            limit_w = float(raw)
        except ValueError:
            limit_w = None
        break
    if limit_w is None:
        return base
    delta = (limit_w - EXPECTED_POWER_LIMIT_W) / EXPECTED_POWER_LIMIT_W
    base.update(
        {
            "current_w": limit_w,
            "limit_w": limit_w,
            "delta_pct": round(delta * 100, 4),
            "within_tolerance": abs(delta) <= POWER_LIMIT_TOLERANCE_PCT,
            "status": "ok",
        }
    )
    return base


def audit_warn_summary(run: dict[str, Any], duration_s: float, train_log: str | None) -> None:
    """Append one WARN-run summary line: count, peak, first/last time and span."""
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    day = datetime.now().astimezone().strftime("%Y%m%d")
    log_path = AUDIT_DIR / f"thermal-{day}.txt"
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    line = (
        f"{stamp} action=warn-summary count={run['count']} peak_c={run['peak_c']} "
        f"first_t={run['first_t']} last_t={run['last_t']} duration_s={duration_s} "
        f"epoch_batch={_epoch_batch(train_log)}\n"
    )
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line)


def _close_warn_run(
    warn_run: dict[str, Any] | None,
    events: list[dict[str, Any]],
    train_log: str | None,
) -> dict[str, Any] | None:
    """Flush an open WARN run as one summary event and one audit line."""
    if warn_run is None:
        return None
    duration = round(warn_run["last_t"] - warn_run["first_t"], 1)
    summary = {
        "t_s": warn_run["last_t"],
        "state": "warn",
        "phase": "summary",
        "count": warn_run["count"],
        "peak_c": warn_run["peak_c"],
        "first_t": warn_run["first_t"],
        "last_t": warn_run["last_t"],
        "duration_s": duration,
    }
    events.append(summary)
    audit_warn_summary(warn_run, duration, train_log)
    return summary


def _watch_child(
    child: subprocess.Popen[Any],
    smi: str | None,
    args: argparse.Namespace,
    sentinel_dir: Path,
    started: float,
    during: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Sample the GPU, apply tiered thermal response, update heartbeat.

    Returns ``(thermal_events, grace_triggered)``. Graceful stop writes the
    epoch-boundary sentinel; if the child has not exited inside the grace
    window it is terminated. Clock release remains the caller's finally job.

    A contiguous WARN run emits exactly two events: the enter event when the
    tier is first reached and a summary event when it ends; sustained warn
    samples only accumulate in-memory counters. The crit sliding-window ledger
    is owned here and threaded into :func:`thermal_step`.
    """
    crit_strikes = 0
    crit_recent: list[bool | None] = []
    warn_run: dict[str, Any] | None = None
    events: list[dict[str, Any]] = []
    grace_triggered = False
    while child.poll() is None:
        sample = read_gpu(smi)
        t_s = round(time.time() - started, 1)
        if sample is None:
            # Leave a visible trace of the missed sampling window so the record
            # can prove the watchdog was watching; statistics ignore None.
            sample = {
                "t_s": t_s,
                "temperature_c": None,
                "power_w": None,
                "clock_mhz": None,
                "utilisation_pct": None,
                "memory_mib": None,
                "status": "unknown",
            }
        else:
            sample["t_s"] = t_s
        during.append(sample)
        state, crit_strikes, action = thermal_step(
            sample,
            crit_strikes,
            args.thermal_warn_c,
            args.thermal_crit_c,
            args.thermal_crit_strikes,
            args.thermal_crit_window,
            args.thermal_crit_hits,
            crit_recent,
        )
        if state == "warn":
            temp = sample.get("temperature_c")
            if warn_run is None:
                warn_run = {"count": 1, "peak_c": temp, "first_t": t_s, "last_t": t_s}
                audit_thermal("warn", sample, args.train_log)
                events.append({"t_s": t_s, "state": "warn", "phase": "enter"})
            else:
                warn_run["count"] += 1
                warn_run["peak_c"] = (
                    temp if warn_run["peak_c"] is None else max(warn_run["peak_c"], temp)
                )
                warn_run["last_t"] = t_s
        else:
            if warn_run is not None:
                _close_warn_run(warn_run, events, args.train_log)
                warn_run = None
            if state == "unknown":
                events.append({"t_s": t_s, "state": state})
            elif action == "crit-strike":
                audit_thermal("crit-strike", sample, args.train_log)
                events.append({"t_s": sample.get("t_s"), "state": state})
            elif action == "graceful-stop":
                audit_thermal("graceful-stop", sample, args.train_log)
                events.append({"t_s": sample.get("t_s"), "state": state})
                THERMAL_SENTINEL.write_text(
                    json.dumps(
                        {"source": "thermal-watchdog", "temp_c": sample.get("temperature_c")}
                    )
                    + "\n",
                    encoding="utf-8",
                )
                grace_triggered = True
                deadline = time.time() + args.thermal_grace_s
                while child.poll() is None and time.time() < deadline:
                    time.sleep(args.interval)
                if child.poll() is None:
                    audit_thermal("terminate-after-grace", sample, args.train_log)
                    events.append({"t_s": sample.get("t_s"), "state": "terminated"})
                    child.terminate()
                break
        write_sentinel(sentinel_dir, "heartbeat.json", {
            "t_s": round(time.time() - started, 1),
            "child_pid": child.pid,
            "thermal_state": state,
            "crit_strikes": crit_strikes,
            "last_sample": sample,
        })
        time.sleep(args.interval)
    if warn_run is not None:
        _close_warn_run(warn_run, events, args.train_log)
    return events, grace_triggered


def summarise(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce the in-run samples to peak, mean and minimum values."""
    temps = [s["temperature_c"] for s in samples if s.get("temperature_c") is not None]
    powers = [s["power_w"] for s in samples if s.get("power_w") is not None]
    clocks = [s["clock_mhz"] for s in samples if s.get("clock_mhz") is not None]
    if not temps:
        return {"samples": len(samples), "peak_temp_c": None, "mean_temp_c": None,
                "min_temp_c": None, "peak_power_w": None, "mean_power_w": None,
                "peak_clock_mhz": None}
    return {
        "samples": len(samples),
        "peak_temp_c": max(temps),
        "mean_temp_c": round(sum(temps) / len(temps), 2),
        "min_temp_c": min(temps),
        "peak_power_w": max(powers) if powers else None,
        "mean_power_w": round(sum(powers) / len(powers), 2) if powers else None,
        "peak_clock_mhz": max(clocks) if clocks else None,
    }


def _actual_clock_mhz(samples: list[dict[str, Any]]) -> int | None:
    """Observed SM clock: mode of the non-zero in-run samples, else None."""
    clocks = [
        int(s["clock_mhz"]) for s in samples
        if s.get("clock_mhz") is not None and int(s["clock_mhz"]) > 0
    ]
    if not clocks:
        return None
    return Counter(clocks).most_common(1)[0][0]


def _load_ladder_snapshot() -> dict[str, Any] | None:
    """Best-effort copy of the queue clock ladder for this arm's record."""
    path = PROJECT_ROOT / "state" / "thermal_ladder.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Path of the JSON record to write")
    parser.add_argument("--interval", type=float, default=10.0,
                        help="Sampling interval in seconds (default: 10)")
    parser.add_argument("--label", default="", help="Human-readable run label")
    parser.add_argument(
        "--sentinel-dir",
        default="",
        help="Directory for started/heartbeat/finished sentinels (default: parent of --out)",
    )
    parser.add_argument("--cooldown-temp-c", type=float, default=70.0,
                        help="Start only below this GPU temperature in C (default: 70)")
    parser.add_argument("--cooldown-below", type=float, default=None,
                        help="Legacy alias of --cooldown-temp-c (kept for old scripts)")
    parser.add_argument("--cooldown-samples", type=int, default=3,
                        help="Consecutive temperature-below-threshold samples "
                        "required before launch (default: 3)")
    parser.add_argument("--cooldown-interval", type=float, default=60.0,
                        help="Seconds between failed cooldown checks (default: 60)")
    parser.add_argument("--cooldown-timeout", type=float, default=3600.0,
                        help="Abort before training after this many seconds (default: 3600)")
    parser.add_argument("--lock-mhz", type=int, default=None,
                        help="SM clock to lock in MHz; omit or pass 0 to run "
                        "unlocked (default: unlocked, no -lgc)")
    parser.add_argument("--thermal-warn-c", type=float, default=78.0,
                        help="In-run WARN tier temperature in C (default: 78)")
    parser.add_argument("--thermal-crit-c", type=float, default=85.0,
                        help="In-run CRIT tier temperature in C (default: 85)")
    parser.add_argument("--thermal-crit-strikes", type=int, default=3,
                        help="Consecutive CRIT samples before graceful stop (default: 3)")
    parser.add_argument("--thermal-crit-window", type=int, default=6,
                        help="Sliding-window size for the CRIT hit channel (default: 6)")
    parser.add_argument("--thermal-crit-hits", type=int, default=3,
                        help="CRIT hits inside the window that trip graceful stop (default: 3)")
    parser.add_argument("--thermal-grace-s", type=float, default=900.0,
                        help="Seconds to wait for the in-flight epoch and final "
                        "evaluation to persist after graceful stop before terminating "
                        "the child (default: 900)")
    parser.add_argument("--train-log", default="",
                        help="Training stdout log, for epoch/batch in thermal audit")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="Command to run; prefix it with -- to separate it from flags")
    args = parser.parse_args()

    threshold_c = (
        args.cooldown_below if args.cooldown_below is not None else args.cooldown_temp_c
    )

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("no command given; pass it after --")

    smi = resolve_nvidia_smi()
    warning = ""
    launch_started = time.time()
    try:
        cooldown = wait_for_cooldown(
            smi,
            threshold_c=threshold_c,
            interval_s=args.cooldown_interval,
            timeout_s=args.cooldown_timeout,
            required_samples=args.cooldown_samples,
        )
    except (RuntimeError, ValueError) as error:
        record = {
            "label": args.label,
            "command": command,
            "exit_code": 125,
            "duration_s": 0.0,
            "total_duration_s": round(time.time() - launch_started, 1),
            "interval_s": args.interval,
            "started_at": None,
            "idle_before": None,
            "idle_after": None,
            "cooldown": None,
            "clock_lock": {
                "enabled": False,
                "requested_mhz": None,
                "actual_mhz": None,
                "acquired": False,
                "released": False,
                "ladder": LOCK_LADDER_RETIRED,
            },
            "in_run": summarise([]),
            "warning": f"cooldown aborted: {error}",
        }
        out_path = write_record(args.out, record)
        print(f"[Thermal] {record['warning']} | record: {out_path}", flush=True)
        return 125
    if not cooldown["passed"]:
        record = {
            "label": args.label,
            "command": command,
            "exit_code": 125,
            "duration_s": 0.0,
            "total_duration_s": round(time.time() - launch_started, 1),
            "interval_s": args.interval,
            "started_at": None,
            "idle_before": None,
            "idle_after": None,
            "cooldown": cooldown,
            "clock_lock": {
                "enabled": False,
                "requested_mhz": None,
                "actual_mhz": None,
                "acquired": False,
                "released": False,
                "ladder": LOCK_LADDER_RETIRED,
            },
            "in_run": summarise([]),
            "warning": "cooldown timed out; training child was not started",
        }
        out_path = write_record(args.out, record)
        print(f"[Thermal] {record['warning']} | record: {out_path}", flush=True)
        return 125

    sentinel_dir = Path(args.sentinel_dir) if args.sentinel_dir else Path(args.out).parent
    power_limit_info = read_power_limit(smi)
    if power_limit_info["status"] == "ok" and power_limit_info["within_tolerance"] is False:
        print(
            f"[Thermal][WARN] power limit {power_limit_info['limit_w']} W vs requested "
            f"{EXPECTED_POWER_LIMIT_W} W (delta {power_limit_info['delta_pct']}%); "
            "observing only, not modified",
            flush=True,
        )
        audit_thermal(
            "power-limit-warn",
            {"power_w": power_limit_info["limit_w"]},
            args.train_log,
        )
    start_idle = None
    end_idle = None
    started: float | None = None
    child = None
    during: list[dict[str, Any]] = []
    lock_enabled = args.lock_mhz is not None and args.lock_mhz > 0
    clock_locked = False
    clock_released: bool | None = None
    exit_code = 125
    thermal_events: list[dict[str, Any]] = []
    thermal_grace_triggered = False
    wrapper_failed = False
    try:
        if lock_enabled:
            run_clock_command(smi, "-lgc", f"{args.lock_mhz},{args.lock_mhz}")
            clock_locked = True
        start_idle = read_gpu(smi)
        started = time.time()
        write_sentinel(sentinel_dir, "started.json", {
            "label": args.label,
            "command": command,
            "started_at": (
                datetime.fromtimestamp(started).astimezone()
                .isoformat(timespec="seconds")
            ),
        })
        print("[Thermal] sampling started | "
              f"idle before launch: {start_idle}", flush=True)
        child = subprocess.Popen(command)
        thermal_events, thermal_grace_triggered = _watch_child(
            child, smi, args, sentinel_dir, started, during
        )
        if thermal_grace_triggered:
            warning = (warning + " | " if warning else "") + "thermal watchdog graceful stop"
    except KeyboardInterrupt:
        if child is not None:
            child.terminate()
        warning = (warning + " | " if warning else "") + "interrupted by operator"
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        wrapper_failed = True
        warning = (warning + " | " if warning else "") + str(error)
    except Exception as error:
        # Catch-all: the record must still be written after the finally block
        # finishes the child and releases the clock. Preserve the original
        # exception identity (type + repr) in the warning field.
        wrapper_failed = True
        warning = (warning + " | " if warning else "") + (
            f"thermal wrapper error: {type(error).__name__}: {error!r}"
        )
    finally:
        if child is not None:
            exit_code = child.wait()
        if lock_enabled:
            try:
                release_clock(smi)
                clock_released = True
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                clock_released = False
                warning = (warning + " | " if warning else "") + f"clock release failed: {error}"
                if exit_code == 0:
                    exit_code = 125
        end_idle = read_gpu(smi)
        write_sentinel(sentinel_dir, "finished.json", {
            "exit_code": exit_code,
            "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "clock_released": clock_released,
            "warning": warning,
        })

    if wrapper_failed and exit_code == 0:
        # A wrapper-side failure must not masquerade as a clean zero exit.
        exit_code = 125

    summary = summarise(during)
    actual_mhz = _actual_clock_mhz(during)
    if lock_enabled:
        clock_lock: dict[str, Any] = {
            "enabled": True,
            "requested_mhz": args.lock_mhz,
            "actual_mhz": actual_mhz,
            "acquired": clock_locked,
            "released": clock_released,
            "ladder": _load_ladder_snapshot(),
        }
    else:
        clock_lock = {
            "enabled": False,
            "requested_mhz": None,
            "actual_mhz": actual_mhz,
            "acquired": None,
            "released": None,
            "ladder": LOCK_LADDER_RETIRED,
        }
    if os.environ.get("COMP3057_CROSS_FREQ") == "1":
        clock_lock["cross_frequency"] = True
        clock_lock["note"] = os.environ.get(
            "COMP3057_CROSS_FREQ_NOTE", "C0 epoch01 @1950, epoch02+ @1900"
        )
    record = {
        "label": args.label,
        "command": command,
        "exit_code": exit_code,
        "duration_s": round(time.time() - started, 1) if started is not None else 0.0,
        "total_duration_s": round(time.time() - launch_started, 1),
        "interval_s": args.interval,
        "started_at": (
            datetime.fromtimestamp(started).astimezone().isoformat(timespec="minutes")
            if started is not None else None
        ),
        "idle_before": start_idle,
        "idle_after": end_idle,
        "cooldown": cooldown,
        "cooldown_policy": {
            "temp_c": threshold_c,
            "samples": args.cooldown_samples,
            "interval_s": args.cooldown_interval,
            "timeout_s": args.cooldown_timeout,
            "gate": "temperature_only",
            "telemetry": ["utilisation_pct", "power_w", "memory_mib"],
        },
        "clock_lock": clock_lock,
        "power_limit": power_limit_info,
        "thermal_policy": {
            "warn_c": args.thermal_warn_c,
            "crit_c": args.thermal_crit_c,
            "crit_strikes": args.thermal_crit_strikes,
            "crit_window": args.thermal_crit_window,
            "crit_hits": args.thermal_crit_hits,
            "grace_s": args.thermal_grace_s,
            "cooldown": cooldown,
            "power_limit": power_limit_info,
            "clock_lock": clock_lock,
        },
        "thermal_events": thermal_events,
        "in_run": summary,
        "warning": warning,
    }

    try:
        out_path = write_record(args.out, record)
    except OSError as write_error:
        # Last-resort minimal record so the failure is still persisted even if
        # the full assembly could not be written.
        fallback = {
            "label": args.label,
            "command": command,
            "exit_code": exit_code,
            "warning": f"{warning} | record write failed: {write_error!r}",
            "in_run": None,
        }
        out_path = write_record(args.out, fallback)

    in_run = record["in_run"]
    print(
        "[Thermal] in-run peak "
        f"{in_run['peak_temp_c']} C | mean {in_run['mean_temp_c']} C | "
        f"peak power {in_run['peak_power_w']} W | samples {in_run['samples']} | "
        f"child exit {exit_code}",
        flush=True,
    )
    print(f"[Thermal] record: {out_path}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
