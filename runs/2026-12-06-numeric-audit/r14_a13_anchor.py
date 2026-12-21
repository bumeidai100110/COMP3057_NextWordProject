"""Backfill the A13 registry anchor to the measured v5 lemma-table value.

Atomic tmp+replace with a pre-write backup. Only the A13 entry's
params_anchor and its trace note change; queue args/status and every other
registry entry are untouched. No GPU, no training.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "state" / "arm_registry.json"

ARM_ID = "A13_tied256_lemmaform_s42"
OLD_ANCHOR = 15_034_043
NEW_ANCHOR = 15_008_684
UPDATE_NOTE = (
    "anchor updated for lemma table v5 (L=17,172, head rows 17,174); "
    "previous value 15,034,043 was based on superseded v4 table (L=17,251)"
)
ANCHOR_SOURCE = (
    "runs/2026-12-07-a13-micro-smoke/results/micro_smoke_report.json"
    "#observed_params=15008684; lemma_stats.json#lemma_label_size=17172,"
    "lemma_vocab_size=17174"
)


def main() -> int:
    doc = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entries = doc["arms"]
    match = [a for a in entries if a["id"] == ARM_ID]
    if len(match) != 1:
        raise SystemExit(f"expected one {ARM_ID}, found {len(match)}")
    arm = match[0]
    if arm["params_anchor"] != OLD_ANCHOR:
        raise SystemExit(
            f"unexpected current anchor {arm['params_anchor']} != {OLD_ANCHOR}"
        )

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    backup = REGISTRY.with_name(f"arm_registry.json.r14-bak-{stamp}.json")
    backup.write_text(REGISTRY.read_text(encoding="utf-8"), encoding="utf-8")

    prior_note = (arm.get("note") or "").rstrip()
    arm["params_anchor"] = NEW_ANCHOR
    arm["note"] = f"{prior_note} | {UPDATE_NOTE}" if prior_note else UPDATE_NOTE
    arm["anchor_source"] = ANCHOR_SOURCE

    tmp = REGISTRY.with_name(REGISTRY.name + ".tmp")
    tmp.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, REGISTRY)

    reloaded = json.loads(REGISTRY.read_text(encoding="utf-8"))
    by_id = {a["id"]: a for a in reloaded["arms"]}
    check = by_id[ARM_ID]
    assert check["params_anchor"] == NEW_ANCHOR
    assert UPDATE_NOTE in check["note"]
    assert len(reloaded["arms"]) == len(entries)
    for sibling in ("A17_tied256_copy_s42", "A18_tied256_interlyr_s42",
                    "A19_untied256_basic_s42"):
        assert sibling in by_id
    print(json.dumps({
        "ok": True,
        "arm_id": ARM_ID,
        "params_anchor": check["params_anchor"],
        "backup": str(backup.relative_to(ROOT)),
        "note": check["note"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
