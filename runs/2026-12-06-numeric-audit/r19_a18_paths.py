"""Repoint A18 top-level output/results/snapshot paths to the renamed dir.

Only three top-level strings change:
- args[27] --output-dir
- args[29] --results-dir
- expected_snapshot

The frozen history[0] args are an audit record and stay untouched. Status,
exit_code, checkpoint and every other field are preserved. Backup before an
atomic tmp+replace write.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, UTC
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "state" / "training_queue.json"

A18 = "A18_tied256_interlyr_s42"
OLD_SEG = "a18-tied256-basic-interlyr-s42"
NEW_SEG = "a18-tied256-interlyr-s42"
PREFIX = (
    r"D:\Desktop\作业\COMP3057\3057Project\runs\2026-12-03-corpus-v2"
)
TARGETS = {
    "args[27]": PREFIX + "\\" + NEW_SEG + "\\checkpoints",
    "args[29]": PREFIX + "\\" + NEW_SEG + "\\results",
    "expected_snapshot": PREFIX + "\\" + NEW_SEG + "\\code_snapshot\\manifest.json",
}


def main() -> int:
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    arm = next(a for a in queue["queue"] if a["id"] == A18)

    if arm["status"] != "PAUSED" or arm["exit_code"] != 10:
        raise SystemExit(f"A18 status={arm['status']} exit={arm['exit_code']}; aborting")
    expected_ckpt = (
        "runs/2026-12-03-corpus-v2/" + NEW_SEG + "/checkpoints/epoch_04.pt"
    )
    if arm["checkpoint"] != expected_ckpt:
        raise SystemExit(f"A18 checkpoint={arm['checkpoint']}; aborting")

    old_snapshot = Path(TARGETS["expected_snapshot"].replace(NEW_SEG, OLD_SEG))
    if not old_snapshot.parent.parent.exists():
        raise SystemExit("Snapshot parent layout unexpected; aborting")
    new_snapshot = Path(TARGETS["expected_snapshot"])
    if not new_snapshot.exists():
        raise SystemExit(f"New snapshot missing: {new_snapshot}")

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    backup = QUEUE.with_name(f"{QUEUE.name}.r19-bak-{stamp}.json")
    backup.write_text(QUEUE.read_text(encoding="utf-8"), encoding="utf-8")

    prior = {
        "args[27]": arm["args"][27],
        "args[29]": arm["args"][29],
        "expected_snapshot": arm["expected_snapshot"],
    }
    arm["args"][27] = TARGETS["args[27]"]
    arm["args"][29] = TARGETS["args[29]"]
    arm["expected_snapshot"] = TARGETS["expected_snapshot"]

    arm["path_fix_trace"] = {
        "at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "changed": prior,
        "corrected_to": TARGETS,
        "reason": "R7 directory rename left the old basic-interlyr segment in "
                  "three top-level paths; repointed to the actual renamed dir. "
                  "Frozen history args were deliberately not rewritten.",
    }

    tmp = QUEUE.with_name(QUEUE.name + ".tmp")
    tmp.write_text(
        json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, QUEUE)

    post = next(a for a in json.loads(QUEUE.read_text(encoding="utf-8"))["queue"]
                if a["id"] == A18)
    assert post["args"][27] == TARGETS["args[27]"]
    assert post["args"][29] == TARGETS["args[29]"]
    assert post["expected_snapshot"] == TARGETS["expected_snapshot"]
    assert post["status"] == "PAUSED" and post["checkpoint"] == expected_ckpt
    assert OLD_SEG in post["history"][0]["args"][27]
    print(json.dumps({
        "ok": True,
        "backup": str(backup.relative_to(ROOT)),
        "prior": prior,
        "targets": TARGETS,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
