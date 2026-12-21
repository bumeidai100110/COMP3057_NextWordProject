"""Rewrite the training queue onto the v2 corpus contract.

The v1 queue carried a 23-id ``--extra-train-ids`` list per arm.  That list
defined the old 31-book contract and is now void: ten of its books sit on the
curated exclusion manifest, and it trained on 153, which is one of the two v2
test books.  Every arm now points at a frozen half-corpus subset file instead.

The rewrite is idempotent: any argument this tool manages is stripped before
the canonical block is appended, so running it twice yields the same queue.

Usage:
    python code/tools/rewrite_queue_v2.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE_PATH = ROOT / "state" / "training_queue.json"
BACKUP_PATH = ROOT / "state" / "training_queue_pre_v2_backup.json"

SUBSET_REL = "data/corpus/subsets/half_4245162_seed42.json"
MANIFEST_REL = "data/corpus/manifest_v2.json"
VOCAB_REL = "data/corpus/vocab_mf4.json"
MIN_FREQ = "4"
SUBSET_SEED = 42
RUN_ROOT_REL = Path("runs") / "2026-12-03-corpus-v2"

# Arguments the v1 queue used to describe its corpus.  All of them are replaced.
MANAGED = {
    "--extra-train-ids",
    "--extra-data-dir",
    "--subset-file",
    "--corpus-manifest",
    "--vocab-file",
    "--min-freq",
    "--output-dir",
    "--results-dir",
}

# Everything else is a model or optimisation knob and must survive untouched.
PRESERVED_ORDER = [
    "--variant",
    "--seed",
    "--early-stop-metric",
    "--epochs",
    "--num-workers",
]

SLUGS = {
    "C0": "c0-untied256",
    "C1": "c1-tied256",
    "T128": "t128-untied128",
    "S1a": "s1a-inter-serial",
    "S1b": "s1b-inter-resgate",
    "S2": "s2-copy-lemma",
    "S3": "s3-additive",
    "S4": "s4-stack",
    "seed43": "seed43",
}

GATED = {"S3": "Pillar c: additive output layer. GATED: P1 measured additive as a negative result (304.4356 -> 1347.1296, 4.4250x, CI not crossing 0); do not run without an explicit release decision."}

VOID_NOTE = (
    "VOID: this arm ran or was queued under the retired 31-book contract "
    "(23 extra ids, 31.7197% of the training stream drawn from the curated "
    "exclusion manifest, and book 153 in training). Its checkpoint and metrics "
    "are kept only as a historical record and must not enter any conclusion table."
)


def _is_flag(token: str) -> bool:
    return token.startswith("--")


def strip_managed(args: list[str]) -> dict[str, str | None]:
    """Return the unmanaged flags, dropping every managed flag.

    Boolean switches are stored with a ``None`` value: a flag is boolean when it
    is the last token or the next token is itself a flag.
    """
    kept: dict[str, str | None] = {}
    index = 0
    while index < len(args):
        flag = args[index]
        has_value = index + 1 < len(args) and not _is_flag(args[index + 1])
        value = args[index + 1] if has_value else None
        if flag not in MANAGED:
            kept[flag] = value
        index += 2 if has_value else 1
    return kept


def ordered_args(kept: dict[str, str | None], arm_id: str, slug: str) -> list[str]:
    args: list[str] = []

    def emit(flag: str) -> None:
        args.append(flag)
        if kept[flag] is not None:
            args.append(kept[flag])

    for flag in PRESERVED_ORDER:
        if flag in kept:
            emit(flag)
    for flag in sorted(flag for flag in kept if flag not in PRESERVED_ORDER):
        emit(flag)

    args += [
        "--subset-file", str(ROOT / SUBSET_REL),
        "--corpus-manifest", str(ROOT / MANIFEST_REL),
        "--vocab-file", str(ROOT / VOCAB_REL),
        "--min-freq", MIN_FREQ,
        "--output-dir", f"runs\\2026-12-03-corpus-v2\\{slug}\\checkpoints",
        "--results-dir", f"runs\\2026-12-03-corpus-v2\\{slug}\\results",
    ]
    return args


def rewrite_arm(arm: dict) -> dict:
    arm_id = arm["id"]
    slug = SLUGS[arm_id]
    kept = strip_managed(arm["args"])
    old_run_dir = arm.get("run_dir", "")

    history = arm.get("history")
    if history is None and old_run_dir.startswith("runs/2026-12-02-"):
        history = [
            {
                "run_dir": old_run_dir,
                "args": arm["args"],
                "status": arm.get("status"),
                "exit_code": arm.get("exit_code"),
                "metrics": arm.get("metrics"),
                "checkpoint": arm.get("checkpoint"),
                "completed_at": arm.get("completed_at"),
                "void_reason": (
                    "31-book contract: 31.7197% of the training stream came from the "
                    "curated exclusion manifest and book 153 (a v2 test book) was in "
                    "the training set"
                ),
            }
        ]

    new_run_dir = f"runs/2026-12-03-corpus-v2/{slug}"
    arm["args"] = ordered_args(kept, arm_id, slug)
    arm["run_dir"] = new_run_dir
    arm["expected_snapshot"] = f"runs\\2026-12-03-corpus-v2\\{slug}\\code_snapshot\\manifest.json"
    arm["status"] = "gated" if arm_id in GATED else "pending"

    for stale in ("abort_reason", "exit_code", "exit_source", "finished_json",
                  "metrics", "checkpoint", "completed_at"):
        arm.pop(stale, None)

    arm["note"] = (
        f"{arm.get('note', '').split(' | v2 corpus:')[0]} | v2 corpus: 38-book train pool, "
        "per-book 80/10/10, Test-ID over all 38, Test-OOD = 145/153, "
        f"subset={Path(SUBSET_REL).name} (subset_seed={SUBSET_SEED}, budget=4245162), "
        f"min_freq={MIN_FREQ}"
    )
    if history is not None:
        arm["history"] = history
        arm["result_note"] = VOID_NOTE
    if arm_id in GATED:
        arm["note"] = GATED[arm_id] + " | v2 corpus: subset-driven, not started"
    return arm


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parsed = parser.parse_args()

    queue = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    for rel in (SUBSET_REL, MANIFEST_REL, VOCAB_REL):
        if not (ROOT / rel).exists():
            raise SystemExit(f"[Error] required corpus artifact is missing: {rel}")

    subset = json.loads((ROOT / SUBSET_REL).read_text(encoding="utf-8"))
    if len(subset["ids"]) == 0:
        raise SystemExit("[Error] subset file carries no ids")

    queue["queue"] = [rewrite_arm(arm) for arm in queue["queue"]]

    if parsed.dry_run:
        print(json.dumps(queue, ensure_ascii=False, indent=2))
        return 0

    if not BACKUP_PATH.exists():
        shutil.copy2(QUEUE_PATH, BACKUP_PATH)
        print(f"[Info] v1 queue backed up to {BACKUP_PATH}")

    QUEUE_PATH.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for arm in queue["queue"]:
        print(f"{arm['id']:<7} {arm['status']:<8} {arm['run_dir']}")
    print(f"[Info] subset ids: {len(subset['ids'])}, tokens_total: {subset['tokens_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
