"""Sync A16 registry status from pending to done to match the closed queue arm.

Only the A16 registry entry changes: ``status`` pending->done, ``exit_code`` 0
added to match the done-arm schema, and a status trace note. Backup before an
atomic tmp+replace write; all other registry entries and the queue are untouched.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, UTC
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "state" / "arm_registry.json"

A16 = "A16_tied256_attn_s42"
QUEUE = ROOT / "state" / "training_queue.json"
EVIDENCE = (
    "runs/2026-12-03-corpus-v2/a16-tied256-attn-s42/supervisor.exit.txt"
    "#wrapper exit 0 (source: child); "
    "runs/2026-12-03-corpus-v2/a16-tied256-attn-s42/results/attn_metrics.json"
    "#variant=attn, best_val_loss=4.287563146075048; queue exit_code=0, "
    "checkpoint epoch_07.pt, best_epoch=7, early_stop_epoch=11"
)


def main() -> int:
    reg = json.loads(REG.read_text(encoding="utf-8"))
    arms = reg["arms"]
    entry = next(a for a in arms if a["id"] == A16)

    if entry.get("status") != "pending":
        raise SystemExit(f"A16 status={entry.get('status')} != pending; aborting")

    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    q16 = next(a for a in queue["queue"] if a["id"] == A16)
    if not (q16["status"] == "done" and q16["exit_code"] == 0):
        raise SystemExit(
            f"Queue A16 status={q16['status']} exit_code={q16['exit_code']}; "
            "not closed cleanly; aborting"
        )

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    backup = REG.with_name(f"arm_registry.json.r16-bak-{stamp}.json")
    backup.write_text(REG.read_text(encoding="utf-8"), encoding="utf-8")

    entry["status"] = "done"
    entry["exit_code"] = 0
    entry["note"] = (
        "status synced pending->done to match closed queue arm (queue done, "
        "exit 0, supervisor.exit.txt); " + EVIDENCE
    )

    tmp = REG.with_name(REG.name + ".tmp")
    tmp.write_text(
        json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, REG)

    reloaded = json.loads(REG.read_text(encoding="utf-8"))
    post = next(a for a in reloaded["arms"] if a["id"] == A16)
    assert post["status"] == "done" and post["exit_code"] == 0
    assert len(reloaded["arms"]) == len(arms)
    print(json.dumps({
        "ok": True,
        "a16_status": ["pending", "done"],
        "a16_exit_code": 0,
        "backup": str(backup.relative_to(ROOT)),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
