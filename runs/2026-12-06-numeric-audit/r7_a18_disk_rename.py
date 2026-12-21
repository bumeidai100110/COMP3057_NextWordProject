"""Rename the A18 scratch directory to match the compliant queue run_dir.

Queue entry was already rewritten by r7_a18_rename.py. This step only moves the
on-disk directory and drops a rename note beside the retained preflight record.
No trace is deleted.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "2026-12-03-corpus-v2"
OLD_DIR = RUNS / "a18-tied256-basic-interlyr-s42"
NEW_DIR = RUNS / "a18-tied256-interlyr-s42"
OLD_ID = "A18_tied256_basic_interlyr_s42"
NEW_ID = "A18_tied256_interlyr_s42"


def main() -> int:
    if not OLD_DIR.is_dir():
        raise SystemExit(f"old run dir missing: {OLD_DIR}")
    if NEW_DIR.exists():
        raise SystemExit(f"target dir already exists: {NEW_DIR}")

    OLD_DIR.rename(NEW_DIR)

    results = NEW_DIR / "results"
    results.mkdir(parents=True, exist_ok=True)
    note = results / "RENAME_NOTE.md"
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

    kept = sorted(p.name for p in results.iterdir())
    print({
        "ok": True,
        "old_dir": str(OLD_DIR.relative_to(ROOT)),
        "new_dir": str(NEW_DIR.relative_to(ROOT)),
        "results_entries": kept,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
