"""Correct A16 early_stop_epoch from the best-epoch hook value to epoch 11.

Only the A16 top-level ``early_stop_epoch`` changes. Backup before an atomic
tmp+replace write; order, status, args, checkpoint, best_epoch and every other
entry are preserved. A15 is verified already correct and left untouched.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, UTC
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "state" / "training_queue.json"

A16 = "A16_tied256_attn_s42"
A15 = "A15_tied256_basic_s42"
PRIOR_EARLY = 7
CORRECT_EARLY = 11
SOURCE = (
    "runs/2026-12-03-corpus-v2/a16-tied256-attn-s42/results/attn_history.json"
    "#11 rows; E07 best val_loss 4.287563, E08-E11 four consecutive non-"
    "improvements, early stop at epoch 11"
)


def main() -> int:
    doc = json.loads(QUEUE.read_text(encoding="utf-8"))
    arms = doc["queue"]
    by_id = {a["id"]: a for a in arms}

    a16 = by_id[A16]
    if a16.get("early_stop_epoch") != PRIOR_EARLY:
        raise SystemExit(
            f"A16 early_stop_epoch={a16.get('early_stop_epoch')} != expected "
            f"{PRIOR_EARLY}; aborting"
        )
    if a16.get("best_epoch") != 7:
        raise SystemExit(f"A16 best_epoch={a16.get('best_epoch')} != 7")

    a15 = by_id[A15]
    if a15.get("early_stop_epoch") != 18:
        raise SystemExit(
            f"A15 early_stop_epoch={a15.get('early_stop_epoch')} != 18; "
            "review before continuing"
        )

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    backup = QUEUE.with_name(f"training_queue.json.r15-bak-{stamp}.json")
    backup.write_text(QUEUE.read_text(encoding="utf-8"), encoding="utf-8")

    a16["early_stop_epoch"] = CORRECT_EARLY
    a16["early_stop_epoch_trace"] = {
        "at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "field": "early_stop_epoch",
        "prior": PRIOR_EARLY,
        "corrected_to": CORRECT_EARLY,
        "reason": "Hook recorded best_epoch (7) as early_stop_epoch; the arm "
                  "ran 11 epochs and early-stopped at epoch 11 after four "
                  "consecutive non-improving epochs.",
        "source": SOURCE,
    }

    tmp = QUEUE.with_name(QUEUE.name + ".tmp")
    tmp.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, QUEUE)

    reloaded = json.loads(QUEUE.read_text(encoding="utf-8"))
    post = {a["id"]: a for a in reloaded["queue"]}
    assert post[A16]["early_stop_epoch"] == CORRECT_EARLY
    assert post[A16]["best_epoch"] == 7
    assert post[A15]["early_stop_epoch"] == 18
    assert len(reloaded["queue"]) == len(arms)
    print(json.dumps({
        "ok": True,
        "a16_early_stop_epoch": [PRIOR_EARLY, CORRECT_EARLY],
        "a15_early_stop_epoch": post[A15]["early_stop_epoch"],
        "backup": str(backup.relative_to(ROOT)),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
