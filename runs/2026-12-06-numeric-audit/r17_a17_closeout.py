"""Close out A17: fix queue early_stop_epoch and sync registry status.

Two targeted changes, each with its own backup and an atomic tmp+replace:

1. Queue ``A17_tied256_copy_s42``: ``early_stop_epoch`` 13 -> 17 (the hook had
   copied best_epoch=13). Trace recorded in ``early_stop_epoch_trace``.
2. Registry ``A17_tied256_copy_s42``: ``status`` pending -> done, ``exit_code``
   0 added to match the done-arm schema; trace note points to exit evidence.

Queue status/args/history/checkpoint/best_epoch and every other entry are
preserved. A18 (running) is read for safety but never written;
``serve.pid.json`` is untouched.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, UTC
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "state" / "training_queue.json"
REG = ROOT / "state" / "arm_registry.json"

A17 = "A17_tied256_copy_s42"
A18 = "A18_tied256_interlyr_s42"
PRIOR_EARLY = 13
CORRECT_EARLY = 17
EARLY_SOURCE = (
    "runs/2026-12-03-corpus-v2/a17-tied256-copy-s42/results/copy_history.json"
    "#17 rows; E13 best val_loss 4.299086, E14-E17 four consecutive "
    "non-improvements, early stop at epoch 17"
)
REG_SOURCE = (
    "runs/2026-12-03-corpus-v2/a17-tied256-copy-s42/supervisor.exit.txt"
    "#wrapper exit 0 (source: child); "
    "runs/2026-12-03-corpus-v2/a17-tied256-copy-s42/results/copy_metrics.json"
    "#variant=copy, best_val_loss=4.299085704197154; queue exit_code=0, "
    "checkpoint epoch_13.pt, best_epoch=13, early_stop_epoch=17"
)


def _atomic_write(path: Path, doc: dict) -> Path:
    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    backup = path.with_name(f"{path.name}.r17-bak-{stamp}.json")
    backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)
    return backup


def main() -> int:
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    q17 = next(a for a in queue["queue"] if a["id"] == A17)
    q18 = next(a for a in queue["queue"] if a["id"] == A18)
    if q18["status"] != "running":
        raise SystemExit(f"A18 status={q18['status']}; aborting to protect it")
    if q17["status"] != "done" or q17["exit_code"] != 0:
        raise SystemExit(
            f"Queue A17 status={q17['status']} exit={q17['exit_code']}; aborting"
        )
    if q17.get("early_stop_epoch") != PRIOR_EARLY:
        raise SystemExit(
            f"A17 early_stop_epoch={q17.get('early_stop_epoch')} != {PRIOR_EARLY}"
        )
    if q17.get("best_epoch") != 13:
        raise SystemExit(f"A17 best_epoch={q17.get('best_epoch')} != 13")

    q17["early_stop_epoch"] = CORRECT_EARLY
    q17["early_stop_epoch_trace"] = {
        "at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "field": "early_stop_epoch",
        "prior": PRIOR_EARLY,
        "corrected_to": CORRECT_EARLY,
        "reason": "Hook recorded best_epoch (13) as early_stop_epoch; the arm "
                  "ran 17 epochs and early-stopped at epoch 17 after four "
                  "consecutive non-improving epochs.",
        "source": EARLY_SOURCE,
    }
    q_backup = _atomic_write(QUEUE, queue)

    reg = json.loads(REG.read_text(encoding="utf-8"))
    r17 = next(a for a in reg["arms"] if a["id"] == A17)
    r18 = next(a for a in reg["arms"] if a["id"] == A18)
    if r18["status"] != "pending":
        raise SystemExit(f"Registry A18 status={r18['status']}; aborting")
    if r17.get("status") != "pending":
        raise SystemExit(f"A17 registry status={r17.get('status')} != pending")

    r17["status"] = "done"
    r17["exit_code"] = 0
    r17["note"] = (
        "status synced pending->done to match closed queue arm (queue done, "
        "exit 0, supervisor.exit.txt); " + REG_SOURCE
    )
    r_backup = _atomic_write(REG, reg)

    qpost = next(a for a in json.loads(QUEUE.read_text(encoding="utf-8"))["queue"]
                 if a["id"] == A17)
    rpost = next(a for a in json.loads(REG.read_text(encoding="utf-8"))["arms"]
                 if a["id"] == A17)
    assert qpost["early_stop_epoch"] == CORRECT_EARLY
    assert rpost["status"] == "done" and rpost["exit_code"] == 0
    print(json.dumps({
        "ok": True,
        "queue_early_stop_epoch": [PRIOR_EARLY, CORRECT_EARLY],
        "registry_status": ["pending", "done"],
        "queue_backup": str(q_backup.relative_to(ROOT)),
        "registry_backup": str(r_backup.relative_to(ROOT)),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
