"""Correct A18 queue early_stop_epoch from best_epoch 12 to stop epoch 16.

Same backfill convention as A16 (7->11) and A17 (13->17): the hook had copied
best_epoch; the arm ran 16 epochs and early-stopped at epoch 16 after four
consecutive non-improving epochs. Backup before an atomic tmp+replace write;
only this one field plus its trace change. A19 running and A13 FAILED are
guarded and never written.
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
A13 = "A13_tied256_lemmaform_s42"
A19 = "A19_untied256_basic_s42"
PRIOR_EARLY = 12
CORRECT_EARLY = 16
SOURCE = (
    "runs/2026-12-03-corpus-v2/a18-tied256-interlyr-s42/results/basic_history.json"
    "#16 rows; E12 best val_loss 4.321962, E13-E16 four consecutive "
    "non-improvements, early stop at epoch 16"
)


def main() -> int:
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    by_id = {a["id"]: a for a in queue["queue"]}
    a18, a13, a19 = by_id[A18], by_id[A13], by_id[A19]

    if a18["status"] != "done" or a18["exit_code"] != 0:
        raise SystemExit(f"A18 status={a18['status']} exit={a18['exit_code']}")
    if a18.get("early_stop_epoch") != PRIOR_EARLY:
        raise SystemExit(
            f"A18 early_stop_epoch={a18.get('early_stop_epoch')} != {PRIOR_EARLY}"
        )
    if a18.get("best_epoch") != 12:
        raise SystemExit(f"A18 best_epoch={a18.get('best_epoch')} != 12")
    if a13["status"] != "FAILED" or a13.get("early_stop_epoch") is not None:
        raise SystemExit("A13 guard mismatch; aborting")
    if a19["status"] != "running":
        raise SystemExit(f"A19 status={a19['status']}; aborting to protect live arm")

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    backup = QUEUE.with_name(f"{QUEUE.name}.r21-bak-{stamp}.json")
    backup.write_text(QUEUE.read_text(encoding="utf-8"), encoding="utf-8")

    a18["early_stop_epoch"] = CORRECT_EARLY
    a18["early_stop_epoch_trace"] = {
        "at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "field": "early_stop_epoch",
        "prior": PRIOR_EARLY,
        "corrected_to": CORRECT_EARLY,
        "reason": "Hook recorded best_epoch (12) as early_stop_epoch; the arm "
                  "ran 16 epochs and early-stopped at epoch 16 after four "
                  "consecutive non-improving epochs.",
        "source": SOURCE,
    }

    tmp = QUEUE.with_name(QUEUE.name + ".tmp")
    tmp.write_text(
        json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, QUEUE)

    post = next(a for a in json.loads(QUEUE.read_text(encoding="utf-8"))["queue"]
                if a["id"] == A18)
    assert post["early_stop_epoch"] == CORRECT_EARLY
    assert post["best_epoch"] == 12
    print(json.dumps({
        "ok": True,
        "a18_early_stop_epoch": [PRIOR_EARLY, CORRECT_EARLY],
        "backup": str(backup.relative_to(ROOT)),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
