"""Per-arm preflight for the training queue.

Every arm is replayed with ``--dry-run``: the corpus gate, manifest path check,
frozen vocabulary load and 80/10/10 split all run for real, but no model is
built, no checkpoint is written and no code snapshot is taken.  An arm that
cannot even resolve its own arguments or its corpus is a failure we must learn
about now, not at three in the morning mid-queue.

Usage:
    python code/tools/preflight_queue.py [--only C0,C1] [--timeout 900]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_CODE_DIR = ROOT / "code"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.runtime_lock import cleanup_dry_run_processes, kill_process_tree  # noqa: E402

QUEUE_PATH = ROOT / "state" / "training_queue.json"
REPORT_PATH = ROOT / "state" / "preflight_v2.json"
PYTHON = Path(r"D:\Anything\python\python.exe")

_NEW_PROCESS_GROUP = (
    subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
)

FIELDS = ("train_tokens", "val_tokens", "test_id_tokens", "test_ood_tokens", "V")
PATTERNS = {field: re.compile(rf"\[DryRun\]\s+{field}:\s+(\d+)") for field in FIELDS}


def _arm_run_dir(arm: dict) -> Path | None:
    """Resolve the arm's run dir from its ``--output-dir`` / ``--results-dir``."""
    args = arm.get("args") or []
    for flag in ("--output-dir", "--results-dir"):
        if flag in args:
            value = args[args.index(flag) + 1]
            candidate = Path(value)
            if not candidate.is_absolute():
                candidate = ROOT / candidate
            return candidate.parent
    return None


def _terminate_tree(proc: subprocess.Popen, grace_s: float = 5.0) -> None:
    """Kill the whole replay subtree, then wait; force-kill if it survives."""
    # Why: taskkill /T walks every descendant; terminate() alone signals the
    # direct child and orphans grandchildren, and an orphaned replay is exactly
    # what later blocks the real launch.
    kill_process_tree(proc.pid)
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=grace_s)


def run_arm(arm: dict, timeout: int) -> dict:
    command = [str(PYTHON), str(ROOT / "code" / "train.py"), *arm["args"], "--dry-run"]
    started = time.time()
    proc: subprocess.Popen | None = None
    code: int | None = None
    stdout = ""
    stderr = ""
    spawn_error: str | None = None
    try:
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_NEW_PROCESS_GROUP,
        )
    except OSError as error:
        spawn_error = f"spawn failed: {error}"
    else:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            _terminate_tree(proc)
            try:
                stdout, stderr = proc.communicate()
            except (OSError, ValueError):
                stdout, stderr = "", ""
            code = 124
            stderr = f"timeout after {timeout}s"

    # A clean exit can still leave an orphaned grandchild behind; the residual
    # check runs against the real process enumeration, not the holder filter.
    cleanup = cleanup_dry_run_processes(_arm_run_dir(arm))
    residual = [str(record["pid"]) for record in cleanup["remaining"]]

    elapsed = round(time.time() - started, 4)
    numbers = {}
    for field, pattern in PATTERNS.items():
        match = pattern.search(stdout)
        numbers[field] = int(match.group(1)) if match else None

    report: dict = {
        "id": arm["id"],
        "status": arm["status"],
        "exit_code": code,
        "duration_s": elapsed,
        **numbers,
        "ok": code == 0 and all(numbers[field] is not None for field in FIELDS),
        "stderr_tail": stderr.strip().splitlines()[-6:] if stderr.strip() else [],
    }
    if residual:
        # A replay that survives cleanup must fail the preflight loudly rather
        # than be handed to the launcher as a clean gate.
        report["ok"] = False
        report["residual_pids"] = residual
        report["stderr_tail"] = [f"residual dry-run process(es) after cleanup: {residual}"]
    elif spawn_error is not None:
        report["ok"] = False
        report["stderr_tail"] = [spawn_error]
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="Comma separated arm ids.")
    parser.add_argument("--timeout", type=int, default=900)
    parsed = parser.parse_args()

    queue = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))["queue"]
    wanted = set(parsed.only.split(",")) if parsed.only else None
    arms = [
        arm for arm in queue
        if arm["status"] in ("pending", "gated") and (wanted is None or arm["id"] in wanted)
    ]

    results = []
    for arm in arms:
        if arm["status"] == "gated":
            results.append({
                "id": arm["id"], "status": "gated", "exit_code": None, "duration_s": 0.0,
                "ok": None, "skipped": "arm is gated; not preflighted",
                "train_tokens": None, "val_tokens": None, "test_id_tokens": None,
                "test_ood_tokens": None, "V": None, "stderr_tail": [],
            })
            print(f"{arm['id']:<7} gated    (skipped)")
            continue
        result = run_arm(arm, parsed.timeout)
        results.append(result)
        verdict = "OK  " if result["ok"] else "FAIL"
        print(
            f"{arm['id']:<7} {verdict} exit={result['exit_code']} {result['duration_s']:>8.4f}s "
            f"train={result['train_tokens']} val={result['val_tokens']} "
            f"test_id={result['test_id_tokens']} ood={result['test_ood_tokens']} V={result['V']}"
        )
        for line in result["stderr_tail"]:
            print(f"        {line}")

    REPORT_PATH.write_text(
        json.dumps({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "results": results},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    failed = [item["id"] for item in results if item["ok"] is False]
    print(f"[Info] report: {REPORT_PATH}")
    print(f"[Info] failed arms: {failed if failed else 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
