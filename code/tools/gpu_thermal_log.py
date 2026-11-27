"""Thermal sidecar for training runs.

The wrapper first waits for an idle GPU reading strictly below 55 C, checking
immediately and then once per minute. It launches the training command only after
that check passes, locks the SM clock at 1950 MHz, samples the GPU on a fixed
interval for the child's whole lifetime, releases the clock in ``finally``, and
writes a JSON record containing the cooldown, clock-lock state, peak, mean and
minimum values observed during the run plus the child's exit code.

Usage:
    python tools/gpu_thermal_log.py --out <record.json> -- <command ...>

Example:
    python tools/gpu_thermal_log.py \
        --out ../runs/tests/logs/TRAIN-07.thermal.json \
        -- python train.py --variant basic --seed 44 --epochs 30

Failure handling:
    * Cooldown fails closed: an invalid reading or a 60-minute timeout prevents
      the child from starting and returns exit code 125 with a JSON record.
    * If in-run nvidia-smi sampling fails, the record carries a warning only
      when the operator interrupted; the child's exit code remains authoritative.
    * The process exit code is the child's exit code, so a crash cannot be
      reported as a successful run by the wrapper.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

WINDOWS_SMI = Path(r"C:\Windows\System32\nvidia-smi.exe")
QUERY_FIELDS = "temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used"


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


def wait_for_cooldown(
    smi: str | None,
    threshold_c: float = 55.0,
    interval_s: float = 60.0,
    timeout_s: float = 3600.0,
    sampler=read_gpu,
    sleeper=time.sleep,
    clock=time.monotonic,
) -> dict[str, Any]:
    """Wait until the GPU is strictly below ``threshold_c``.

    The first reading is immediate. Further readings are separated by
    ``interval_s`` and no training child is launched by this function. Invalid
    readings and timeout are failures: thermal protection must fail closed.
    """
    if interval_s <= 0 or timeout_s < 0:
        raise ValueError("cooldown interval must be positive and timeout non-negative")
    started = clock()
    samples: list[dict[str, Any]] = []
    while True:
        elapsed = max(0.0, clock() - started)
        sample = sampler(smi)
        temperature = sample.get("temperature_c") if sample else None
        if temperature is None:
            raise RuntimeError("cooldown requires a valid GPU temperature reading")
        samples.append({"t_s": round(elapsed, 1), "temperature_c": temperature})
        print(f"[Thermal] cooldown check: {temperature} C at {elapsed:.1f} s", flush=True)
        if temperature < threshold_c:
            return {
                "threshold_c": threshold_c,
                "interval_s": interval_s,
                "timeout_s": timeout_s,
                "wait_s": round(elapsed, 1),
                "passed": True,
                "samples": samples,
            }
        if elapsed >= timeout_s:
            return {
                "threshold_c": threshold_c,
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


def summarise(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce the in-run samples to peak, mean and minimum values."""
    temps = [s["temperature_c"] for s in samples if s["temperature_c"] is not None]
    powers = [s["power_w"] for s in samples if s["power_w"] is not None]
    clocks = [s["clock_mhz"] for s in samples if s["clock_mhz"] is not None]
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Path of the JSON record to write")
    parser.add_argument("--interval", type=float, default=10.0,
                        help="Sampling interval in seconds (default: 10)")
    parser.add_argument("--label", default="", help="Human-readable run label")
    parser.add_argument("--cooldown-below", type=float, default=55.0,
                        help="Start only below this GPU temperature in C (default: 55)")
    parser.add_argument("--cooldown-interval", type=float, default=60.0,
                        help="Seconds between failed cooldown checks (default: 60)")
    parser.add_argument("--cooldown-timeout", type=float, default=3600.0,
                        help="Abort before training after this many seconds (default: 3600)")
    parser.add_argument("--lock-mhz", type=int, default=1950,
                        help="SM clock locked during training in MHz (default: 1950)")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="Command to run; prefix it with -- to separate it from flags")
    args = parser.parse_args()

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
            threshold_c=args.cooldown_below,
            interval_s=args.cooldown_interval,
            timeout_s=args.cooldown_timeout,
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
                "requested_mhz": args.lock_mhz,
                "acquired": False,
                "released": False,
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
                "requested_mhz": args.lock_mhz,
                "acquired": False,
                "released": False,
            },
            "in_run": summarise([]),
            "warning": "cooldown timed out; training child was not started",
        }
        out_path = write_record(args.out, record)
        print(f"[Thermal] {record['warning']} | record: {out_path}", flush=True)
        return 125

    start_idle = None
    end_idle = None
    started: float | None = None
    child = None
    during: list[dict[str, Any]] = []
    clock_locked = False
    clock_released = False
    exit_code = 125
    try:
        run_clock_command(smi, "-lgc", f"{args.lock_mhz},{args.lock_mhz}")
        clock_locked = True
        start_idle = read_gpu(smi)
        started = time.time()
        print("[Thermal] sampling started | "
              f"idle before launch: {start_idle}", flush=True)
        child = subprocess.Popen(command)
        while child.poll() is None:
            sample = read_gpu(smi)
            if sample is not None:
                sample["t_s"] = round(time.time() - started, 1)
                during.append(sample)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        if child is not None:
            child.terminate()
        warning = (warning + " | " if warning else "") + "interrupted by operator"
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        warning = (warning + " | " if warning else "") + str(error)
    finally:
        if child is not None:
            exit_code = child.wait()
        if clock_locked:
            try:
                run_clock_command(smi, "-rgc")
                clock_released = True
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                warning = (warning + " | " if warning else "") + f"clock release failed: {error}"
                if exit_code == 0:
                    exit_code = 125
        end_idle = read_gpu(smi)

    summary = summarise(during)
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
        "clock_lock": {
            "requested_mhz": args.lock_mhz,
            "acquired": clock_locked,
            "released": clock_released,
        },
        "in_run": summary,
        "warning": warning,
    }

    out_path = write_record(args.out, record)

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
