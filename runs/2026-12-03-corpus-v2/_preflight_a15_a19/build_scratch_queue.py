"""Build a scratch queue file for the A15-A19 read-only preflight.

The state ledger must not be edited this round; this script writes a separate
queue JSON consumed through preflight_arm.py --queue-file. No training arm is
registered here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "code"))

from nwlm.config import PROJECT_ROOT  # noqa: E402

SUBSET = str(PROJECT_ROOT / "data/corpus/subsets/half_4245162_seed42.json")
MANIFEST = str(PROJECT_ROOT / "data/corpus/manifest_v2.json")
VOCAB = str(PROJECT_ROOT / "data/corpus/vocab_mf4.json")
ARM_BASE = PROJECT_ROOT / "runs/2026-12-03-corpus-v2"

# (arm_id, directory name, variant, extra flags, declared anchor or None)
ARMS = [
    ("A15_tied256_basic_s42", "a15-tied256-basic-s42", "basic", ["--tie-weights"], None),
    ("A16_tied256_attn_s42", "a16-tied256-attn-s42", "attn", ["--tie-weights"], None),
    ("A17_tied256_copy_s42", "a17-tied256-copy-s42", "copy", ["--tie-weights"], None),
    (
        "A18_tied256_basic_interlyr_s42",
        "a18-tied256-basic-interlyr-s42",
        "basic",
        ["--tie-weights", "--interlayer-attn"],
        None,
    ),
    (
        "A19_untied256_basic_s42",
        "a19-untied256-basic-s42",
        "basic",
        ["--embed-dim", "256"],
        15509525,
    ),
]


def build(
    arm_id: str,
    dir_name: str,
    variant: str,
    extra: list[str],
    expected_params: int | None,
) -> dict:
    run_dir = ARM_BASE / dir_name
    args = [
        "--variant", variant,
        "--seed", "42",
        "--early-stop-metric", "all",
        "--epochs", "30",
        "--num-workers", "0",
        "--hidden-dim", "256",
        "--context-len", "32",
        "--tied-output-init", "uniform_01",
    ] + extra + [
        "--subset-file", SUBSET,
        "--corpus-manifest", MANIFEST,
        "--vocab-file", VOCAB,
        "--min-freq", "4",
        "--output-dir", str(run_dir / "checkpoints"),
        "--results-dir", str(run_dir / "results"),
    ]
    entry: dict = {
        "id": arm_id,
        "script": "code/train.py",
        "run_dir": f"runs/2026-12-03-corpus-v2/{dir_name}",
        "args": args,
        "expected_snapshot": str(run_dir / "code_snapshot" / "manifest.json"),
        "status": "pending",
        "lock_mhz": 1900,
        "note": "Scratch entry for preflight only; not registered in state/training_queue.json.",
    }
    if expected_params is not None:
        entry["expected_params"] = expected_params
    return entry


def main() -> int:
    queue = {"version": 1, "queue": [build(*arm) for arm in ARMS]}
    out = Path(__file__).resolve().parent / "scratch_queue.json"
    out.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
