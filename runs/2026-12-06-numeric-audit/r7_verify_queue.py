"""Verify the A18 rename: only id/run_dir changed; order and other entries kept."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "state" / "training_queue.json"
SNAP = ROOT / "runs" / "2026-12-06-numeric-audit" / "pre_r7_snapshot.json"

OLD_ID = "A18_tied256_basic_interlyr_s42"
NEW_ID = "A18_tied256_interlyr_s42"
KEEP_FIELDS = ("script", "args", "status", "lock_mhz", "attempt", "history",
               "expected_params", "expected_snapshot")


def main() -> int:
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    snap = json.loads(SNAP.read_text(encoding="utf-8"))
    pre_order = snap["queue_order"]
    post_order = [arm["id"] for arm in queue["queue"]]

    assert len(pre_order) == len(post_order), (len(pre_order), len(post_order))
    for i, (pre, post) in enumerate(zip(pre_order, post_order)):
        if pre == OLD_ID:
            assert post == NEW_ID, (i, post)
        else:
            assert pre == post, (i, pre, post)

    pre_map = {arm_id: snap[arm_id] for arm_id in pre_order if arm_id in snap}
    post_map = {arm["id"]: arm for arm in queue["queue"]}

    for pre_id, pre_entry in pre_map.items():
        post_id = NEW_ID if pre_id == OLD_ID else pre_id
        post_entry = post_map[post_id]
        if pre_id == OLD_ID:
            for field in KEEP_FIELDS:
                assert post_entry.get(field) == pre_entry.get(field), field
            assert post_entry["run_dir"].endswith("a18-tied256-interlyr-s42")
        else:
            assert post_entry == pre_entry, pre_id

    print(json.dumps({
        "ok": True,
        "a15_status": post_map["A15_tied256_basic_s42"]["status"],
        "a12_status": post_map["A12_tied256_copyaux_s42"]["status"],
        "order_preserved": True,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
