"""One-off state reset before C1_inter_甲 attempt02.

Supersedes the drained record, drops the zombie active pointer, returns the arm
to pending and files the launch-refusal halt note. Kept in the repo so the state
transition is reproducible; it is not part of the runtime pipeline.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\Desktop\作业\COMP3057\3057Project")
CONTROL = ROOT / "state" / "control"
QUEUE = ROOT / "state" / "training_queue.json"
AUDIT = ROOT / "state" / "audit.log"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def main() -> None:
    exit_file = CONTROL / "queue_exit.json"
    if exit_file.exists():
        superseded = CONTROL / "queue_exit.superseded-20261204T193931.json"
        shutil.move(str(exit_file), str(superseded))
        print(f"superseded queue_exit -> {superseded.name}")

    active = CONTROL / "active_run.json"
    if active.exists():
        doc = json.loads(active.read_text(encoding="utf-8"))
        active.unlink()
        print(f"dropped stale active_run arm={doc.get('arm_id')} pid={doc.get('supervisor_pid')}")

    doc = json.loads(QUEUE.read_text(encoding="utf-8"))
    for arm in doc["queue"]:
        if arm["id"] != "C1_inter_甲":
            continue
        arm["status"] = "pending"
        arm["note"] = (
            arm["note"]
            + " | attempt01 (2026-12-04 19:33:11-19:39:31) refused before launch:"
            " wrapper startup guard counted our own preflight --dry-run as a live"
            " holder (exit 2, zero training steps); relaunched as attempt02"
        )
        arm["attempt"] = 2
    QUEUE.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("C1_inter_甲 -> pending (attempt 2)")

    halt = {
        "kind": "launch_refused_stale_holder",
        "arm_id": "C1_inter_甲",
        "attempt": 1,
        "window": {"start": "2026-12-04T19:33:11+08:00", "end": "2026-12-04T19:39:31+08:00"},
        "silent_idle": "6min",
        "exit_code": 2,
        "training_steps": 0,
        "root_cause": (
            "preflight_arm ran train.py --dry-run for the same run_dir; the child outlived"
            " its parent and arch_arm.ps1 startup guard (runtime_lock.check_startup_blockers)"
            " reported it as 'an existing run holder', so the real launch refused with exit 2"
        ),
        "secondary_defects": [
            "launcher had no retry after a stale dry-run holder",
            "supervisor counted the FAILED arm as completed and wrote queue_drained",
        ],
        "evidence": [
            "runs/2026-12-03-corpus-v2/c1-inter-jia/wrapper.err.log",
            "runs/2026-12-03-corpus-v2/c1-inter-jia/thermal/thermal-attempt01.json",
            "state/control/queue_exit.superseded-20261204T193931.json",
        ],
        "fix_status": "in progress: dry-run tree cleanup, launch retry once, terminal-state accounting",
        "recorded_at": _now(),
    }
    halt_path = CONTROL / "pipeline_halt.launch-refused-stale-holder.json"
    halt_path.write_text(json.dumps(halt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"halt note -> {halt_path.name}")

    line = f"{_now()} source=organize_agent command=state-reset arm=C1_inter_甲 pid=-\n"
    with AUDIT.open("a", encoding="utf-8") as handle:
        handle.write(line)


if __name__ == "__main__":
    main()
