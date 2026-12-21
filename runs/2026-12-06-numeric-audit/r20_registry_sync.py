"""Sync two registry terminal states: A18 -> done, A13 -> FAILED.

Registry-only. Mirrors the reconciler's own closed-state schema:

- A18: status PAUSED -> done, exit_code 0, drop paused_epoch/resume_from,
  strip the reconciler PAUSED suffix from controlled_variable.
- A13: status pending -> FAILED, exit_code 1; note records the code bug.

A19 (running) is guarded and never written. Queue file, serve.pid.json and
all other registry entries are untouched.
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
A13 = "A13_tied256_lemmaform_s42"
A19 = "A19_untied256_basic_s42"

A18_EVIDENCE = (
    "runs/2026-12-03-corpus-v2/a18-tied256-interlyr-s42/supervisor.exit.txt"
    "#wrapper exit 0 (source: child); "
    "runs/2026-12-03-corpus-v2/a18-tied256-interlyr-s42/results/basic_metrics.json"
    "#variant=basic, best_val_loss=4.3219617768682586; "
    "runs/2026-12-03-corpus-v2/a18-tied256-interlyr-s42/results/basic_history.json"
    "#16 rows, best epoch 12; checkpoint epoch_12.pt"
)
A13_FAILURE = (
    "FAILED (exit 1, 0 training epochs, no checkpoint): code bug at "
    "code/nwlm/training.py:475 — the run manifest carried WindowsPath objects "
    "into save_json/json.dump, raising TypeError: Object of type WindowsPath "
    "is not JSON serializable. This is a code serialization defect, not a "
    "machine/thermal problem and not a configuration error. Reset/retry "
    "deferred to the GPU seat after A19."
)
A13_EVIDENCE = (
    "runs/2026-12-03-corpus-v2/a13-tied256-lemmaform-s42/supervisor.exit.txt"
    "#wrapper exit 1 (source: child); "
    "runs/2026-12-03-corpus-v2/a13-tied256-lemmaform-s42/wrapper.err.log"
    "#training.py:475 WindowsPath is not JSON serializable; "
    "runs/2026-12-03-corpus-v2/a13-tied256-lemmaform-s42/thermal/finished.json"
    "#exit_code=1, finished_at=2026-12-07T19:06:56+08:00"
)


def main() -> int:
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    q = {a["id"]: a for a in queue["queue"]}

    q18, q13, q19 = q[A18], q[A13], q[A19]
    if not (q18["status"] == "done" and q18["exit_code"] == 0):
        raise SystemExit(f"A18 queue={q18['status']} exit={q18['exit_code']}; aborting")
    if q18.get("best_epoch") != 12:
        raise SystemExit(f"A18 best_epoch={q18.get('best_epoch')}; aborting")
    if not (q13["status"] == "FAILED" and q13["exit_code"] == 1):
        raise SystemExit(f"A13 queue={q13['status']} exit={q13['exit_code']}; aborting")
    if q13.get("checkpoint") is not None or q13.get("best_epoch") is not None:
        raise SystemExit("A13 checkpoint/best_epoch unexpectedly present; aborting")
    if q19["status"] != "running":
        raise SystemExit(f"A19 queue={q19['status']}; aborting to protect live arm")

    reg = json.loads(REG.read_text(encoding="utf-8"))
    r = {a["id"]: a for a in reg["arms"]}
    r18, r13, r19 = r[A18], r[A13], r[A19]
    if r18.get("status") != "PAUSED":
        raise SystemExit(f"A18 registry={r18.get('status')} != PAUSED")
    if r13.get("status") != "pending":
        raise SystemExit(f"A13 registry={r13.get('status')} != pending")
    if r19.get("status") != "pending":
        raise SystemExit(f"A19 registry={r19['status']} moved; aborting")

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    backup = REG.with_name(f"{REG.name}.r20-bak-{stamp}.json")
    backup.write_text(REG.read_text(encoding="utf-8"), encoding="utf-8")

    # A18 -> done (reconciler closed-state cleanup).
    r18["status"] = "done"
    r18["exit_code"] = 0
    r18.pop("paused_epoch", None)
    r18.pop("resume_from", None)
    base = re.sub(r"；?当前 PAUSED.*$", "", r18.get("controlled_variable") or "")
    base = re.sub(r"（(?:计划|用户暂停)，尚无目录）。?$", "", base).strip()
    r18["controlled_variable"] = base
    r18["note"] = (r18.get("note", "") + " | " if r18.get("note") else "") + (
        "status synced PAUSED->done to match closed queue arm; evidence: "
        + A18_EVIDENCE
    )

    # A13 -> FAILED.
    r13["status"] = "FAILED"
    r13["exit_code"] = 1
    r13["note"] = (r13.get("note", "") + " | " if r13.get("note") else "") + (
        A13_FAILURE + " Evidence: " + A13_EVIDENCE
    )

    tmp = REG.with_name(REG.name + ".tmp")
    tmp.write_text(
        json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, REG)

    post = {a["id"]: a for a in json.loads(REG.read_text(encoding="utf-8"))["arms"]}
    assert post[A18]["status"] == "done" and post[A18]["exit_code"] == 0
    assert "paused_epoch" not in post[A18]
    assert post[A13]["status"] == "FAILED" and post[A13]["exit_code"] == 1
    assert post[A19]["status"] == "pending"
    print(json.dumps({
        "ok": True,
        "a18_status": ["PAUSED", "done"],
        "a13_status": ["pending", "FAILED"],
        "backup": str(backup.relative_to(ROOT)),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
