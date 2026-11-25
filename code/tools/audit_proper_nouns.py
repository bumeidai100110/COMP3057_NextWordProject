"""Audit the proper-noun heuristic used for the M2 evaluation subset."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from _paths import book_path

BOOK_IDS = [1342, 161, 158, 141, 121, 1260, 768, 550, 105, 1400]
START_RE = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
END_RE = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[.,!?;:\"'()\-]", re.IGNORECASE)


def clean(raw_text: str) -> str:
    start = START_RE.search(raw_text)
    text = raw_text[start.end():] if start else raw_text
    end = END_RE.search(text)
    if end:
        text = text[: end.start()]
    text = re.sub(r"\[Illustration:[^\]]*\]", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = text.replace("\ufeff", "").replace("\r", "")
    for old, new in {
        "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
        "\u2013": " - ", "\u2014": " - ", "\u2026": "...",
    }.items():
        text = text.replace(old, new)
    return text


def main() -> None:
    capital = Counter()
    lower_occurrence = Counter()

    for book_id in BOOK_IDS:
        path = book_path(book_id)
        if not path.exists():
            continue
        cased = TOKEN_RE.findall(clean(path.read_text(encoding="utf-8", errors="replace")))
        for index, token in enumerate(cased):
            low = token.lower()
            if len(token) < 2 or not token[0].isupper():
                lower_occurrence[low] += 1
                continue
            if index and cased[index - 1] in {".", "!", "?"}:
                continue
            if token.isupper():
                continue
            capital[low] += 1

    always = {w for w in capital if lower_occurrence[w] == 0}
    mostly = {w for w in capital if capital[w] / (capital[w] + lower_occurrence[w]) >= 0.9}
    any_cap = set(capital)

    print(f"types capitalised mid-sentence at least once : {len(any_cap):,}  (current heuristic)")
    print(f"types capitalised >=90% of occurrences      : {len(mostly):,}")
    print(f"types never seen lowercase                   : {len(always):,}")

    print("\nsample flagged by the current heuristic but clearly common words:")
    common = sorted(w for w in any_cap if lower_occurrence[w] > 50)[:15]
    print("  " + ", ".join(common))

    print("\nsample of types kept by the >=90% rule:")
    kept = sorted(w for w in mostly if w not in {"the", "and", "a"})
    print("  " + ", ".join(kept[:25]))


if __name__ == "__main__":
    main()
