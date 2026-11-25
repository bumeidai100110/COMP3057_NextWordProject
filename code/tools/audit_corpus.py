"""Corpus audit: token composition, window length in words, and punctuation targets.

Mirrors the cleaning and tokenisation of nwlm/data.py without importing torch.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path

from _paths import book_path

START_RE = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
END_RE = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[.,!?;:\"'()\-]", re.IGNORECASE)
PUNCT = set(".,!?;:\"'()-")

BOOK_IDS = [1342, 161, 158, 141, 121, 1260, 768, 550, 105, 1400]
CONTEXT_LEN = 32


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
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokens_of(path: Path) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(clean(path.read_text(encoding="utf-8", errors="replace")))]


def main() -> None:
    all_tokens: list[str] = []
    print(f"{'book':>6} {'tokens':>9} {'punct%':>7} {'words/win':>9} {'win<20w%':>9}")
    window_word_counts = []
    for book_id in BOOK_IDS:
        path = book_path(book_id)
        if not path.exists():
            print(f"{book_id:>6} missing")
            continue
        toks = tokens_of(path)
        all_tokens.extend(toks)
        punct = sum(1 for t in toks if t in PUNCT)
        words_per_window = []
        for i in range(len(toks) - CONTEXT_LEN):
            window = toks[i : i + CONTEXT_LEN]
            words_per_window.append(sum(1 for t in window if t not in PUNCT))
        window_word_counts.extend(words_per_window)
        below = 100 * sum(1 for w in words_per_window if w < 20) / max(len(words_per_window), 1)
        print(
            f"{book_id:>6} {len(toks):>9,} {100 * punct / len(toks):>6.1f}% "
            f"{statistics.mean(words_per_window):>9.2f} {below:>8.2f}%"
        )

    total = len(all_tokens)
    punct_total = sum(1 for t in all_tokens if t in PUNCT)
    print(f"\nTOTAL tokens {total:,} | punctuation tokens {punct_total:,} ({100 * punct_total / total:.2f}%)")
    print(f"alphabetic/numeric tokens {total - punct_total:,}")

    q = statistics.quantiles(window_word_counts, n=100)
    print(f"words per {CONTEXT_LEN}-token window: mean {statistics.mean(window_word_counts):.2f}, "
          f"p5 {q[4]:.0f}, p50 {q[49]:.0f}, p95 {q[94]:.0f}, min {min(window_word_counts)}")
    below20 = 100 * sum(1 for w in window_word_counts if w < 20) / len(window_word_counts)
    print(f"windows with fewer than 20 words: {below20:.2f}%")

    targets = [all_tokens[i] for i in range(CONTEXT_LEN, len(all_tokens))]
    punct_targets = sum(1 for t in targets if t in PUNCT)
    print(f"targets that are punctuation: {punct_targets:,} / {len(targets):,} "
          f"({100 * punct_targets / len(targets):.2f}%)")

    print(f"\n{'tokens of context':>18} {'words':>7} {'p5 words':>9} {'<20 words':>10}")
    for lens in (24, 26, 28, 30, 32, 36, 40):
        counts = []
        for i in range(len(all_tokens) - lens):
            window = all_tokens[i : i + lens]
            counts.append(sum(1 for t in window if t not in PUNCT))
        qq = statistics.quantiles(counts, n=100)
        below = 100 * sum(1 for w in counts if w < 20) / len(counts)
        print(f"{lens:>18} {statistics.mean(counts):>7.2f} {qq[4]:>9.0f} {below:>9.2f}%")


if __name__ == "__main__":
    main()
