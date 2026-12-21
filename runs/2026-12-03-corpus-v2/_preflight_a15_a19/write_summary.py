"""Aggregate the A15-A19 preflight records into one evidence summary.

Reads records/<arm>.json produced by preflight_arm.py, recomputes the
parameter reconciliation identities against the measured totals, and writes
preflight_summary.json next to the scratch queue. No training arm is started
and no ledger entry is registered here.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
QUEUE = HERE / "scratch_queue.json"

TOTAL_RE = re.compile(r"total=(\d+)")
ANCHOR_RE = re.compile(r"anchor=(\d+)")
BREAKDOWN_RE = re.compile(r"breakdown=(\{.*?\})")

A01_BOTH_TIED = 9_479_190
A02_BOTH_UNTIED = 16_693_526
A07_INTERLYR = 9_610_263
EMBEDDING_256 = 7_214_336

ENV = {
    "gpu": {
        "sm_clock_mhz": 270,
        "mem_clock_mhz": 405,
        "temperature_c": 56.61,
        "memory_used_mib": 1740,
        "memory_total_mib": 12282,
        "power_draw_w": 7.58,
        "note": "idle; no GPU clock lock applied this round",
    },
    "d_free_gb": 19.30,
    "residual_python": [
        {
            "pid": 34612,
            "owner": "t26-code pytest",
            "command": "python -m pytest code/tests -q -p no:cacheprovider --junit-xml=...t26_r8_junit.xml",
            "action": "left running; not this round's preflight subprocess",
        },
        {
            "pid": 14852,
            "owner": "code-unit thermal-log test",
            "command": "gpu_thermal_log.py wrapper over a fake train under Temp; label PAUSE-METRICS-TEST",
            "action": "left running; writes only under %Temp%",
        },
        {
            "pid": 10716,
            "owner": "code-unit thermal-log test",
            "command": "fake_train.py companion of pid 14852 under %Temp%",
            "action": "left running",
        },
    ],
}


def parse_model(detail: str) -> dict:
    total = int(TOTAL_RE.search(detail).group(1)) if TOTAL_RE.search(detail) else None
    anchor = int(ANCHOR_RE.search(detail).group(1)) if ANCHOR_RE.search(detail) else None
    match = BREAKDOWN_RE.search(detail)
    breakdown = ast.literal_eval(match.group(1)) if match else {}
    return {"total": total, "anchor": anchor, "breakdown": breakdown}


def main() -> int:
    queue = {entry["id"]: entry for entry in json.loads(QUEUE.read_text(encoding="utf-8"))["queue"]}
    arms: list[dict] = []
    totals: dict[str, int] = {}

    for record_path in sorted(RECORDS.glob("*.json")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        entry = queue[record_path.stem]
        levels = {item["name"]: item for item in record["results"]}
        model = parse_model(levels["model"]["detail"]) if "model" in levels else {}
        totals[entry["id"]] = model.get("total")
        arms.append(
            {
                "arm_id": entry["id"],
                "run_dir": entry["run_dir"],
                "args": entry["args"],
                "expected_params_declared": entry.get("expected_params"),
                "overall": record["overall"],
                "levels": {
                    name: {"ok": item["ok"], "detail": item["detail"]}
                    for name, item in levels.items()
                },
                "model_total": model.get("total"),
                "model_anchor": model.get("anchor"),
                "breakdown": model.get("breakdown"),
                "resource_level_executed": "resource" in levels,
            }
        )

    a15 = totals["A15_tied256_basic_s42"]
    a16 = totals["A16_tied256_attn_s42"]
    a17 = totals["A17_tied256_copy_s42"]
    a18 = totals["A18_tied256_basic_interlyr_s42"]
    a19 = totals["A19_untied256_basic_s42"]

    reconciliation = {
        "i1_a16_plus_a17_minus_a15": {
            "expression": "A16 + A17 - A15",
            "value": a16 + a17 - a15,
            "expected": A01_BOTH_TIED,
            "holds": a16 + a17 - a15 == A01_BOTH_TIED,
        },
        "i2_a18_minus_a15": {
            "expression": "A18 - A15",
            "value": a18 - a15,
            "expected_interlayer_delta": A07_INTERLYR - A01_BOTH_TIED,
            "holds": a18 - a15 == A07_INTERLYR - A01_BOTH_TIED,
        },
        "i3_a19_minus_a15": {
            "expression": "A19 - A15",
            "value": a19 - a15,
            "expected_untied_output_matrix": EMBEDDING_256,
            "holds": a19 - a15 == EMBEDDING_256,
        },
        "a01_minus_a15": {
            "expression": "A01 - A15",
            "value": A01_BOTH_TIED - a15,
            "expected_readout_plus_copy": 855_552 + 328_449,
            "holds": A01_BOTH_TIED - a15 == 855_552 + 328_449,
        },
        "a02_minus_a01": {
            "expression": "A02 - A01",
            "value": A02_BOTH_UNTIED - A01_BOTH_TIED,
            "expected_untied_output_matrix": EMBEDDING_256,
            "holds": A02_BOTH_UNTIED - A01_BOTH_TIED == EMBEDDING_256,
        },
    }

    summary = {
        "round": "T-0028 preflight A15-A19, read-only; no training, no clock lock",
        "data_contract": {
            "subset_sha_prefix": "e8f8d36e",
            "manifest_sha_prefix": "521d0fbc",
            "vocab_size": 28181,
            "splits": {
                "train_tokens": 3_396_125,
                "val_tokens": 424_514,
                "test_id_tokens": 826_139,
                "test_ood_tokens": 554_267,
            },
            "parity_vs_a01": "ok for all five arms; 13 parity fields matched",
        },
        "arms": arms,
        "reconciliation": reconciliation,
        "expected_params_for_enqueue": {
            "A15_tied256_basic_s42": a15,
            "A16_tied256_attn_s42": a16,
            "A17_tied256_copy_s42": a17,
            "A18_tied256_basic_interlyr_s42": a18,
            "A19_untied256_basic_s42": a19,
            "note": "measured totals; do not reuse A01/A02 both-variant anchors",
        },
        "env": ENV,
    }

    out = HERE / "preflight_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
