"""Atomically rename queue arm A18 to the compliant id and run directory.

Only the A18 entry's ``id`` and ``run_dir`` change. Every other queue entry
(including a live A15 running state) is re-read fresh and preserved byte-for-byte
at the dict level. The on-disk scratch directory is renamed to match; its
preflight record is kept. No training, no GPU.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "state" / "training_queue.json"
RUNS = ROOT / "runs" / "2026-12-03-corpus-v2"

OLD_ID = "A18_tied256_basic_interlyr_s42"
NEW_ID = "A18_tied256_interlyr_s42"
OLD_SEGMENT = "a18-tied256-basic-interlyr-s42"
NEW_SEGMENT = "a18-tied256-interlyr-s42"
OLD_DIR = RUNS / OLD_SEGMENT
NEW_DIR = RUNS / NEW_SEGMENT
REL_OLD_RUN_DIR = f"runs/2026-12-03-corpus-v2/{OLD_SEGMENT}"
REL_NEW_RUN_DIR = f"runs/2026-12-03-corpus-v2/{NEW_SEGMENT}"

KEEP_FIELDS = ("script", "args", "status", "lock_mhz", "attempt", "history",
               "expected_params", "expected_snapshot")


def main() -> int:
    # Re-read fresh: a concurrent supervisor may have updated A15 between the
    # earlier snapshot and this write; that update must survive the replace.
    doc = json.loads(QUEUE.read_text(encoding="utf-8"))
    pre_entries = copy.deepcopy(doc["queue"])
    pre_by_id = {arm["id"]: arm for arm in pre_entries}

    matches = [arm for arm in doc["queue"] if arm["id"] == OLD_ID]
    if len(matches) != 1:
        raise SystemExit(f"expected exactly one {OLD_ID}, found {len(matches)}")
    arm = matches[0]
    if arm["run_dir"] != REL_OLD_RUN_DIR:
        raise SystemExit(f"unexpected run_dir: {arm['run_dir']}")

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    backup = QUEUE.with_name(f"training_queue.json.rename-bak-{stamp}.json")
    backup.write_text(QUEUE.read_text(encoding="utf-8"), encoding="utf-8")

    old_keep = {field: copy.deepcopy(arm.get(field)) for field in KEEP_FIELDS}
    arm["id"] = NEW_ID
    arm["run_dir"] = REL_NEW_RUN_DIR

    tmp = QUEUE.with_name(QUEUE.name + ".tmp")
    tmp.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, QUEUE)

    # Reload and verify: slot order preserved, only A18 changed, keep-fields intact.
    reloaded = json.loads(QUEUE.read_text(encoding="utf-8"))
    post_entries = reloaded["queue"]
    if len(post_entries) != len(pre_entries):
        raise SystemExit("queue length changed")
    for pre, post in zip(pre_entries, post_entries):
        if pre["id"] == OLD_ID:
            if post["id"] != NEW_ID:
                raise SystemExit("rename did not land in queue")
        elif pre["id"] != post["id"]:
            raise SystemExit(f"queue order changed at {pre['id']}")
    post_by_id = {a["id"]: a for a in post_entries}

    if OLD_ID in post_by_id or NEW_ID not in post_by_id:
        raise SystemExit("rename did not land in queue")
    new_arm = post_by_id[NEW_ID]
    for field, value in old_keep.items():
        if new_arm.get(field) != value:
            raise SystemExit(f"A18 field {field} changed outside id/run_dir")

    for pre in pre_entries:
        if pre["id"] == OLD_ID:
            continue
        post = post_by_id[pre["id"]]
        if post != pre:
            raise SystemExit(f"non-target entry mutated: {pre['id']}")

    # Rename the on-disk scratch directory after the queue write succeeded.
    if not OLD_DIR.is_dir():
        raise SystemExit(f"old run dir missing: {OLD_DIR}")
    if NEW_DIR.exists():
        raise SystemExit(f"target dir already exists: {NEW_DIR}")
    OLD_DIR.rename(NEW_DIR)

    note = NEW_DIR / "results" / "RENAME_NOTE.md"
    note.write_text(
        "# A18 directory rename\n\n"
        f"- Old id: `{OLD_ID}`\n"
        f"- New id: `{NEW_ID}`\n"
        f"- Old path: `{OLD_DIR.relative_to(ROOT)}`\n"
        f"- New path: `{NEW_DIR.relative_to(ROOT)}`\n"
        f"- Renamed at: {datetime.now().astimezone().isoformat(timespec='seconds')}\n"
        "- Reason: old id/dir carried an extra `basic` segment and did not match "
        "the new naming spec.\n"
        "- No trace was deleted; the preflight record and checkpoints directory "
        "were retained in place.\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "ok": True,
        "old_id": OLD_ID,
        "new_id": NEW_ID,
        "old_dir": str(OLD_DIR.relative_to(ROOT)),
        "new_dir": str(NEW_DIR.relative_to(ROOT)),
        "backup": str(backup),
        "a15_status": post_by_id["A15_tied256_basic_s42"]["status"],
        "a12_status": post_by_id["A12_tied256_copyaux_s42"]["status"],
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
