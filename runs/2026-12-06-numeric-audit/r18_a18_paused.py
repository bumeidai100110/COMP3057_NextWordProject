"""Sync registry A18 from pending to PAUSED, matching the closed paused attempt.

Registry-only change. The reconciler's own paused record carries ``status``,
``exit_code``, ``paused_epoch`` and a PAUSED suffix on ``controlled_variable``;
this mirrors that schema so a later ``--apply`` makes no further change.

The queue file, ``state/control/stop_all.flag``, A13 and A19 entries are read
for safety but never written. No start/resume is triggered, no flag removed.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, UTC
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "state" / "arm_registry.json"
QUEUE = ROOT / "state" / "training_queue.json"

A18 = "A18_tied256_interlyr_s42"
EXIT_CODE = 10
PAUSED_EPOCH = 4
CHECKPOINT = "epoch_04.pt"
EVIDENCE = (
    "runs/2026-12-03-corpus-v2/a18-tied256-interlyr-s42/supervisor.exit.txt"
    "#wrapper exit 10 (source: child); "
    "runs/2026-12-03-corpus-v2/a18-tied256-interlyr-s42/thermal/finished.json"
    "#exit_code=10, finished_at=2026-12-07T16:11:13+08:00; "
    "runs/2026-12-03-corpus-v2/a18-tied256-interlyr-s42/results/basic_history.json"
    "#4 rows, E04 best val_loss 4.415007"
)


def main() -> int:
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    q18 = next(a for a in queue["queue"] if a["id"] == A18)
    if q18["status"] != "PAUSED" or q18["exit_code"] != EXIT_CODE:
        raise SystemExit(
            f"Queue A18 status={q18['status']} exit={q18['exit_code']}; aborting"
        )
    if q18.get("stopped_at_epoch") != PAUSED_EPOCH:
        raise SystemExit(
            f"Queue A18 stopped_at_epoch={q18.get('stopped_at_epoch')} != "
            f"{PAUSED_EPOCH}"
        )

    reg = json.loads(REG.read_text(encoding="utf-8"))
    r18 = next(a for a in reg["arms"] if a["id"] == A18)
    if r18.get("status") != "pending":
        raise SystemExit(f"Registry A18 status={r18.get('status')} != pending")
    for guard in ("A13_tied256_lemmaform_s42", "A19_untied256_basic_s42"):
        rg = next(a for a in reg["arms"] if a["id"] == guard)
        if rg["status"] != "pending":
            raise SystemExit(f"Guard {guard} moved: {rg['status']}; aborting")

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    backup = REG.with_name(f"{REG.name}.r18-bak-{stamp}.json")
    backup.write_text(REG.read_text(encoding="utf-8"), encoding="utf-8")

    base = re.sub(
        r"（(?:计划|用户暂停)，尚无目录）。?$", "", r18.get("controlled_variable") or ""
    ).strip()
    suffix = (
        f"当前 PAUSED 于 epoch {PAUSED_EPOCH:02d}（exit {EXIT_CODE}），"
        f"可从 {CHECKPOINT} 续跑"
    )
    r18["status"] = "PAUSED"
    r18["exit_code"] = EXIT_CODE
    r18["paused_epoch"] = PAUSED_EPOCH
    r18["controlled_variable"] = f"{base}；{suffix}" if base else suffix
    r18["note"] = (
        "status synced pending->PAUSED to match the closed paused attempt "
        "(queue PAUSED, exit 10, checkpoint epoch_04.pt, stopped_at_epoch 4); "
        "evidence: " + EVIDENCE
    )

    tmp = REG.with_name(REG.name + ".tmp")
    tmp.write_text(
        json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, REG)

    post = next(a for a in json.loads(REG.read_text(encoding="utf-8"))["arms"]
                if a["id"] == A18)
    assert post["status"] == "PAUSED"
    assert post["exit_code"] == EXIT_CODE
    assert post["paused_epoch"] == PAUSED_EPOCH
    print(json.dumps({
        "ok": True,
        "registry_status": ["pending", "PAUSED"],
        "exit_code": EXIT_CODE,
        "paused_epoch": PAUSED_EPOCH,
        "backup": str(backup.relative_to(ROOT)),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
