"""Aggregate CLI rerun commands into commands_cli.json and sync per-run files.

Only updates the prompt_compare_commands.json files created by T-0028 round 1;
no other existing file is touched.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CLI = HERE / "cli_rerun"
V2 = REPO / "runs" / "2026-12-03-corpus-v2"

MAIN_ARMS = [
    "a01-tied256-base-s42", "a02-untied256-base-s42", "a03-untied128-base-s42",
    "a04-tied256-base-s43", "a05-tied256-copyembed-s42", "a07-tied256-interlyr-s42",
    "a08-tied256-interlyr-s43", "a11-tied256-copyctx-s42", "a14-tied256-copyctx-s43",
]
A06_LABEL = "a06-tied256-copyresid-s42__epoch08"
A06_DIR = "a06-tied256-copyresid-s42"


def render(argv: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)


def load_bundle(label: str) -> dict:
    return json.loads((CLI / f"{label}.json").read_text(encoding="utf-8"))


def main() -> None:
    per_arm: dict[str, list[dict]] = {}
    run_file_updates: dict[str, list[dict]] = {}

    for arm in MAIN_ARMS:
        bundle = load_bundle(arm)
        entries = []
        for cmd in bundle["commands"]:
            entries.append({
                "decoding": cmd["decoding"],
                "command": render(cmd["argv"]),
                "returncode": cmd["returncode"],
                "json": str(Path(cmd["argv"][-1]).relative_to(REPO)),
            })
        per_arm[arm] = entries
        run_file_updates[arm] = entries

    a06 = load_bundle(A06_LABEL)
    a06_entries = []
    for cmd in a06["commands"]:
        a06_entries.append({
            "decoding": cmd["decoding"],
            "command": render(cmd["argv"]),
            "returncode": cmd["returncode"],
            "json": str(Path(cmd["argv"][-1]).relative_to(REPO)),
            "provenance": a06["provenance"],
            "epoch_checkpoint": a06["epoch_checkpoint"],
            "derived_bundle": a06["checkpoint"],
        })
    per_arm[A06_LABEL] = a06_entries
    run_file_updates[A06_DIR] = a06_entries

    commands_doc = {
        "task": "T-0028 round 2 CLI rerun",
        "note": "All invocations ran through code/predict.py CLI with --json output. Greedy: max-len 30, temperature 0, top-k 0. Sampled: prompt 1, max-len 40, temperature 0.8, top-k 10, seed 1234.",
        "greedy_settings": {"temperature": 0.0, "top_k": 0, "max_len": 30},
        "sampled_settings": {"temperature": 0.8, "top_k": 10, "max_len": 40, "seed": 1234},
        "consistency_record": "runs/2026-12-06-prompt-compare/cli_rerun/consistency.json",
        "per_arm": per_arm,
    }
    (HERE / "commands_cli.json").write_text(
        json.dumps(commands_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for arm_dir, entries in run_file_updates.items():
        run_file = V2 / arm_dir / "prompt_compare_commands.json"
        existing = json.loads(run_file.read_text(encoding="utf-8")) if run_file.exists() else {"arm_id": arm_dir}
        existing["cli_rerun_commands"] = entries
        run_file.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SYNC] {run_file.relative_to(REPO)} entries={len(entries)}")

    print(f"[WROTE] {(HERE / 'commands_cli.json').relative_to(REPO)}")


if __name__ == "__main__":
    main()
