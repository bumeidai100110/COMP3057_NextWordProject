"""Correct the A15 done history row to the best-epoch snapshot, with trace.

The prior closure hook recorded the last-epoch snapshot (epoch_17.pt) instead
of the best-epoch snapshot. The top-level queue entry was already reconciled to
epoch_14.pt by ``reconcile_state.py --apply``; this aligns the single done
history row and keeps the prior value in a correction trace. No other arm is
touched. Atomic tmp+replace; no hand-edited JSON.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, UTC
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "state" / "training_queue.json"
ARM_ID = "A15_tied256_basic_s42"


def main() -> int:
    doc = json.loads(QUEUE.read_text(encoding="utf-8"))
    arm = next((a for a in doc["queue"] if a["id"] == ARM_ID), None)
    if arm is None:
        raise SystemExit(f"{ARM_ID} not found")

    target_ckpt = arm.get("checkpoint")
    best_epoch = arm.get("best_epoch")
    early_stop = arm.get("early_stop_epoch")
    rows = arm.setdefault("history", [])
    done_rows = [h for h in rows if h.get("status") == "done"]
    if len(done_rows) != 1:
        raise SystemExit(f"expected one done history row, found {len(done_rows)}")
    row = done_rows[0]

    prior_ckpt = row.get("checkpoint")
    if prior_ckpt != target_ckpt:
        row.setdefault("corrections", []).append({
            "at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
            "field": "checkpoint",
            "prior": prior_ckpt,
            "corrected_to": target_ckpt,
            "reason": "prior closure hook recorded the last-epoch snapshot "
                       "epoch_17.pt; corrected to the best-epoch snapshot "
                       "epoch_14.pt. Prior value retained in "
                       "runs/2026-12-06-numeric-audit/pre_r8_a15.json and the "
                       "r8 queue backup.",
        })
        row["checkpoint"] = target_ckpt
    row["best_epoch"] = best_epoch
    row["early_stop_epoch"] = early_stop

    tmp = QUEUE.with_name(QUEUE.name + ".tmp")
    tmp.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, QUEUE)

    reloaded = json.loads(QUEUE.read_text(encoding="utf-8"))
    arm2 = next(a for a in reloaded["queue"] if a["id"] == ARM_ID)
    row2 = next(h for h in arm2["history"] if h.get("status") == "done")
    print(json.dumps({
        "ok": True,
        "checkpoint": row2["checkpoint"],
        "best_epoch": row2["best_epoch"],
        "early_stop_epoch": row2["early_stop_epoch"],
        "corrections": row2.get("corrections"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
