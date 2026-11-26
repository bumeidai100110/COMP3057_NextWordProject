"""Thermal sidecar for training runs.

The ledger needs the GPU temperature *while the job is running*, not the idle
reading taken after the process exits. This wrapper launches the training
command itself, samples the GPU on a fixed interval for the child's whole
lifetime, and writes a JSON record containing the peak, mean and minimum values
observed during the run plus the child's exit code.

Usage:
    python tools/gpu_thermal_log.py --out <record.json> -- <command ...>

Example:
    python tools/gpu_thermal_log.py \
        --out ../runs/tests/logs/TRAIN-07.thermal.json \
        -- python train.py --variant basic --seed 44 --epochs 30

Failure handling:
    * If nvidia-smi cannot be located or returns unparsable rows, the record
      carries a ``warning`` field and the child still runs normally.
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
    if smi is None:
        warning = "nvidia-smi not found; no thermal samples were collected"

    start_idle = read_gpu(smi)
    started = time.time()
    print("[Thermal] sampling started | "
          f"idle before launch: {start_idle}", flush=True)

    child = subprocess.Popen(command)
    during: list[dict[str, Any]] = []
    try:
        while child.poll() is None:
            sample = read_gpu(smi)
            if sample is not None:
                sample["t_s"] = round(time.time() - started, 1)
                during.append(sample)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        child.terminate()
        warning = (warning + " | " if warning else "") + "interrupted by operator"

    exit_code = child.wait()
    end_idle = read_gpu(smi)
    summary = summarise(during)

    record = {
        "label": args.label,
        "command": command,
        "exit_code": exit_code,
        "duration_s": round(time.time() - started, 1),
        "interval_s": args.interval,
        "started_at": datetime.fromtimestamp(started).astimezone().isoformat(timespec="minutes"),
        "idle_before": start_idle,
        "idle_after": end_idle,
        "in_run": summary,
        "warning": warning,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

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
