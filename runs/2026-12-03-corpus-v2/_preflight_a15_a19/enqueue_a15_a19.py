"""Enqueue A15-A19 ahead of A12 through the validated ``train_queue.enqueue``.

The training CLI args are copied verbatim from the preflight scratch queue
(already validated by the round-3 preflight). The ledger is written only by
``enqueue``: this driver never edits the JSON directly.

Note: the ``enqueue`` CLI subcommand's ``--args nargs="+"`` cannot parse nested
``--flag value`` tokens (argparse treats the first nested ``--variant`` as an
unknown option), so the same validated ``enqueue`` function is called in-process.
The reconstructed CLI argv is recorded alongside for provenance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "tools"))

import train_queue  # noqa: E402

ANCHORS = {
    "A15_tied256_basic_s42": 8_295_189,
    "A16_tied256_attn_s42": 9_150_741,
    "A17_tied256_copy_s42": 8_623_638,
    "A18_tied256_basic_interlyr_s42": 8_426_262,
    "A19_untied256_basic_s42": 15_509_525,
}
ANCHOR_BEFORE = "A12_tied256_copyaux_s42"
SCRATCH = HERE / "scratch_queue.json"
COMMANDS_OUT = HERE / "enqueue_commands.json"


def cli_argv(entry: dict, expected_params: int) -> list[str]:
    """Reconstruct the CLI argv the enqueue subcommand would take."""
    return [
        "python", "code/tools/train_queue.py", "enqueue",
        "--arm-id", entry["id"],
        "--script", entry["script"],
        "--run-dir", entry["run_dir"],
        "--args", *entry["args"],
        "--lock-mhz", "1900",
        "--expected-params", str(expected_params),
        "--expected-snapshot", entry["expected_snapshot"],
        "--before", ANCHOR_BEFORE,
    ]


def main() -> int:
    scratch = json.loads(SCRATCH.read_text(encoding="utf-8"))["queue"]
    wanted = list(ANCHORS)
    by_id = {entry["id"]: entry for entry in scratch}

    records: list[dict] = []
    for arm_id in wanted:
        entry = by_id[arm_id]
        expected_params = ANCHORS[arm_id]
        result = train_queue.enqueue(
            arm_id=arm_id,
            script=entry["script"],
            run_dir=entry["run_dir"],
            args=list(entry["args"]),
            lock_mhz=1900,
            expected_params=expected_params,
            expected_snapshot=entry["expected_snapshot"],
            before=ANCHOR_BEFORE,
        )
        records.append(
            {
                "arm_id": arm_id,
                "run_dir": entry["run_dir"],
                "expected_params": expected_params,
                "cli_argv": cli_argv(entry, expected_params),
                "enqueue_result": result,
            }
        )
        if not result.get("ok"):
            break

    COMMANDS_OUT.write_text(
        json.dumps({"commands": records}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps([{"arm": r["arm_id"], "ok": r["enqueue_result"].get("ok")} for r in records], ensure_ascii=False))
    return 0 if all(r["enqueue_result"].get("ok") for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
