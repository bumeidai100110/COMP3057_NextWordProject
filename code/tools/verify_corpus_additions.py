"""Verify newly downloaded books: source markers, metadata lines and token counts."""

from __future__ import annotations

import re
from pathlib import Path

from _paths import book_path

NEW_IDS = [145, 6688, 4276, 969, 599, 583]
START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[.,!?;:\"'()\-]", re.IGNORECASE)
PUNCT = set(".,!?;:\"'()-")


def main() -> None:
    print(f"{'id':>6} {'KB':>7} {'start':>6} {'end':>5} {'tokens':>10} {'punct%':>7} {'nonascii%':>10} title")
    for book_id in NEW_IDS:
        path = book_path(book_id)
        if not path.exists():
            print(f"{book_id:>6} MISSING")
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        has_start = bool(START_RE.search(raw))
        has_end = bool(END_RE.search(raw))
        title_line = ""
        for line in raw.splitlines()[:120]:
            stripped = line.strip()
            if stripped.startswith("Title:") or stripped.startswith("Author:"):
                title_line += stripped + " | "
            if stripped.startswith("Title:") and not title_line.count("Author:"):
                continue
        tokens = TOKEN_RE.findall(raw)
        nonascii = sum(1 for ch in raw if ord(ch) > 127) / max(len(raw), 1)
        punct = sum(1 for t in tokens if t.lower() in PUNCT)
        print(
            f"{book_id:>6} {path.stat().st_size // 1024:>7} {str(has_start):>6} {str(has_end):>5} "
            f"{len(tokens):>10,} {100 * punct / max(len(tokens), 1):>6.1f}% {100 * nonascii:>9.2f}% "
            f"{title_line[:70]}"
        )


if __name__ == "__main__":
    main()
