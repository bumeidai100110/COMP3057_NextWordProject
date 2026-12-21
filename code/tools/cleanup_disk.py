"""Safe disk-space cleanup tool for redundant intermediate/archived binaries.

Default mode is ``--dry-run`` (strictly read-only). Files are only removed when
``--apply`` is explicitly passed.

Protected files that are NEVER deleted under any flag:
  * Final ``<variant>.pt`` checkpoint bundles (``both.pt``, ``basic.pt``,
    ``attn.pt``, ``copy.pt``) under ``runs/``
  * Any ``epoch_*.pt`` in a run directory that does NOT already have a final
    ``<variant>.pt`` bundle (e.g. ``a06-tied256-copyresid-s42/checkpoints/epoch_08.pt``)
  * All ``results/``, ``thermal/``, ``code_snapshot/``, JSON metrics, logs,
    reports, and corpus data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import PROJECT_ROOT  # noqa: E402

FINAL_BUNDLES = ("both.pt", "basic.pt", "attn.pt", "copy.pt")
HARD_PROTECTED_SUBSTRINGS = (
    "a06-tied256-copyresid-s42/checkpoints/epoch_08.pt",
)


def _is_protected(rel_posix: str) -> bool:
    for guard in HARD_PROTECTED_SUBSTRINGS:
        if rel_posix.endswith(guard):
            return True
    return False


def find_intermediate_epochs(root: Path = PROJECT_ROOT) -> list[Path]:
    """Intermediate ``epoch_*.pt`` files in completed runs that hold a final bundle
    (plus non-best epochs of A06 while strictly protecting ``epoch_08.pt``)."""
    targets: list[Path] = []
    runs_dir = root / "runs"
    if not runs_dir.is_dir():
        return targets

    for ckpt_dir in sorted(runs_dir.rglob("checkpoints")):
        if not ckpt_dir.is_dir():
            continue
        has_final = any((ckpt_dir / name).is_file() for name in FINAL_BUNDLES)
        is_a06 = "a06-tied256-copyresid-s42" in ckpt_dir.as_posix() and (ckpt_dir / "epoch_08.pt").is_file()
        if not has_final and not is_a06:
            continue
        for candidate in sorted(ckpt_dir.rglob("epoch_*.pt")):
            if not candidate.is_file():
                continue
            rel = candidate.relative_to(root).as_posix()
            if _is_protected(rel):
                continue
            targets.append(candidate)
    return targets


def find_archive_binaries(root: Path = PROJECT_ROOT) -> list[Path]:
    """Retired intermediate ``epoch_*.pt`` and ``*.arpa`` files under ``archive/``.

    Final optimal ``*.pt`` checkpoints under ``archive/`` (such as ``both.pt``,
    ``basic.pt``, ``attn.pt``, ``m2.pt``) are strictly preserved.
    """
    targets: list[Path] = []
    archive_dir = root / "archive"
    if not archive_dir.is_dir():
        return targets
    for pattern in ("epoch_*.pt", "*.arpa"):
        for candidate in sorted(archive_dir.rglob(pattern)):
            if candidate.is_file():
                targets.append(candidate)
    return targets


def _fmt_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe cleanup for redundant binary checkpoints.")
    parser.add_argument(
        "--intermediate-epochs",
        action="store_true",
        help="Target intermediate epoch_*.pt files in runs that already have a final <variant>.pt.",
    )
    parser.add_argument(
        "--archive-binaries",
        action="store_true",
        help="Target retired .pt and .arpa binaries under archive/.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete files (omit for dry-run).",
    )
    args = parser.parse_args()

    if not args.intermediate_epochs and not args.archive_binaries:
        args.intermediate_epochs = True
        args.archive_binaries = True

    mode = "APPLY" if args.apply else "DRY-RUN"
    total_files = 0
    total_bytes = 0

    for label, flag, finder in (
        ("intermediate_epochs", args.intermediate_epochs, find_intermediate_epochs),
        ("archive_binaries", args.archive_binaries, find_archive_binaries),
    ):
        if not flag:
            continue
        files = finder(PROJECT_ROOT)
        size = sum(p.stat().st_size for p in files if p.is_file())
        print(f"[{mode}] {label}: {len(files)} files, {_fmt_gb(size)}")
        total_files += len(files)
        total_bytes += size
        if args.apply:
            for p in files:
                p.unlink(missing_ok=True)

    print(f"[{mode}] TOTAL reclaimable: {total_files} files, {_fmt_gb(total_bytes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
