"""Add A15-A19 registry entries with preflight-measured parameter anchors.

Read-only on training state except state/arm_registry.json. Anchors are read
from the preflight summary and cross-checked against the declared queue
expected_params before an atomic tmp+replace write. No training, no GPU.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "state" / "arm_registry.json"
QUEUE = ROOT / "state" / "training_queue.json"
PREFLIGHT = (
    ROOT
    / "runs"
    / "2026-12-03-corpus-v2"
    / "_preflight_a15_a19"
    / "preflight_summary.json"
)

# Declared design anchors from the task card; the script asserts the on-disk
# preflight summary and the queue expected_params agree before writing.
EXPECTED_ANCHORS = {
    "A15_tied256_basic_s42": 8_295_189,
    "A16_tied256_attn_s42": 9_150_741,
    "A17_tied256_copy_s42": 8_623_638,
    "A18_tied256_interlyr_s42": 8_426_262,
    "A19_untied256_basic_s42": 15_509_525,
}

ENTRIES = [
    {
        "id": "A15_tied256_basic_s42",
        "dir": "a15-tied256-basic-s42",
        "arch": "tied256",
        "mechanism": "base",
        "seed": 42,
        "controlled_variable": (
            "Basic tied 256-width LM, seed 42: no attention readout and no copy "
            "head; parity baseline under the A01 tied256 contract."
        ),
        "pillar": "baseline",
        "parent": "A01_tied256_base_s42",
    },
    {
        "id": "A16_tied256_attn_s42",
        "dir": "a16-tied256-attn-s42",
        "arch": "tied256",
        "mechanism": "attn",
        "seed": 42,
        "controlled_variable": (
            "Tied 256-width LM with dual-view attention readout, no copy head; "
            "parent A01."
        ),
        "pillar": "attention",
        "parent": "A01_tied256_base_s42",
    },
    {
        "id": "A17_tied256_copy_s42",
        "dir": "a17-tied256-copy-s42",
        "arch": "tied256",
        "mechanism": "copy",
        "seed": 42,
        "controlled_variable": (
            "Tied 256-width LM with a plain copy head, no attention readout; "
            "parent A01."
        ),
        "pillar": "copy",
        "parent": "A01_tied256_base_s42",
    },
    {
        "id": "A18_tied256_interlyr_s42",
        "dir": "a18-tied256-interlyr-s42",
        "arch": "tied256",
        "mechanism": "interlyr",
        "seed": 42,
        "controlled_variable": (
            "Basic (no attention readout, no copy head) plus interlayer "
            "layer-wise attention. This is basic + interlayer, NOT A07's "
            "both + interlayer; parent A01."
        ),
        "pillar": "interlayer",
        "parent": "A01_tied256_base_s42",
    },
    {
        "id": "A19_untied256_basic_s42",
        "dir": "a19-untied256-basic-s42",
        "arch": "untied256",
        "mechanism": "base",
        "seed": 42,
        "controlled_variable": (
            "Untied 256-width basic LM, seed 42, independent output "
            "parametrization; parent A02."
        ),
        "pillar": "baseline",
        "parent": "A02_untied256_base_s42",
    },
]


def main() -> int:
    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    measured = {arm["arm_id"]: arm["model_total"] for arm in preflight["arms"]}
    # The preflight record still carries the pre-rename A18 id; map it over.
    measured["A18_tied256_interlyr_s42"] = measured.pop(
        "A18_tied256_basic_interlyr_s42"
    )

    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    queue_by_id = {arm["id"]: arm for arm in queue["queue"]}
    # Queue still holds the pre-rename A18 id at this step.
    queue_by_id["A18_tied256_interlyr_s42"] = next(
        arm for arm in queue["queue"] if arm["id"] == "A18_tied256_basic_interlyr_s42"
    )

    for arm_id, anchor in EXPECTED_ANCHORS.items():
        if measured.get(arm_id) != anchor:
            raise SystemExit(f"preflight anchor mismatch {arm_id}: {measured.get(arm_id)} != {anchor}")
        q_expected = queue_by_id[arm_id].get("expected_params")
        if q_expected != anchor:
            raise SystemExit(f"queue expected_params mismatch {arm_id}: {q_expected} != {anchor}")

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    existing = {entry["id"] for entry in registry["arms"]}
    collisions = [entry["id"] for entry in ENTRIES if entry["id"] in existing]
    if collisions:
        raise SystemExit(f"registry already contains: {collisions}")

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    backup = REGISTRY.with_name(f"arm_registry.json.r7-bak-{stamp}.json")
    backup.write_text(REGISTRY.read_text(encoding="utf-8"), encoding="utf-8")

    for entry in ENTRIES:
        anchor = EXPECTED_ANCHORS[entry["id"]]
        registry["arms"].append(
            {
                **entry,
                "status": "pending",
                "params_anchor": anchor,
            }
        )

    tmp = REGISTRY.with_name(REGISTRY.name + ".tmp")
    tmp.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, REGISTRY)

    reloaded = json.loads(REGISTRY.read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in reloaded["arms"]}
    for entry in ENTRIES:
        got = by_id[entry["id"]]
        assert got["params_anchor"] == EXPECTED_ANCHORS[entry["id"]]
        assert got["dir"] == entry["dir"]
        assert got["parent"] == entry["parent"]
    print(json.dumps({"ok": True, "added": [e["id"] for e in ENTRIES], "backup": str(backup)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
