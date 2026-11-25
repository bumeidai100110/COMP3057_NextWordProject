"""Filesystem anchors for the standalone audit scripts.

These tools must keep working without torch, so this module deliberately
imports nothing from nwlm.
"""

from __future__ import annotations

from pathlib import Path

# code/tools/_paths.py -> parents[2] == repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BOOKS_DIR = PROJECT_ROOT / "data" / "books"
CANDIDATES_DIR = PROJECT_ROOT / "data" / "candidates"


def book_path(book_id: int) -> Path:
    """Resolve a book file: primary corpus first, then the candidate pool."""
    for folder in (BOOKS_DIR, CANDIDATES_DIR):
        path = folder / f"pg{book_id}.txt"
        if path.exists():
            return path
    return BOOKS_DIR / f"pg{book_id}.txt"
