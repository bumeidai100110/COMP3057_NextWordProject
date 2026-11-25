"""Measure the effect of adding six novels to the training corpus.

Reports corpus size, vocabulary growth, OOV rates on the existing evaluation
splits, and per-book lexical distance to the current vocabulary.
"""

from __future__ import annotations

import re
from collections import Counter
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

BASE_TRAIN = [1342, 161, 158, 141, 121, 1260, 768, 550]
OOD = [105, 1400]
CANDIDATES = {
    145: ("Middlemarch", "George Eliot"),
    6688: ("The Mill on the Floss", "George Eliot"),
    4276: ("North and South", "Elizabeth Gaskell"),
    969: ("The Tenant of Wildfell Hall", "Anne Bronte"),
    599: ("Vanity Fair", "Thackeray"),
    583: ("The Woman in White", "Wilkie Collins"),
}
MIN_FREQ = 3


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


_cache: dict[int, list[str]] = {}


def tokens_of(book_id: int) -> list[str]:
    if book_id not in _cache:
        raw = book_path(book_id).read_text(encoding="utf-8", errors="replace")
        _cache[book_id] = [t.lower() for t in TOKEN_RE.findall(clean(raw))]
    return _cache[book_id]


def slices(book_id: int) -> tuple[list[str], list[str], list[str]]:
    toks = tokens_of(book_id)
    n = len(toks)
    return toks[: int(n * 0.8)], toks[int(n * 0.8): int(n * 0.9)], toks[int(n * 0.9):]


def build_vocab(train_tokens: list[str]) -> set[str]:
    counts = Counter(train_tokens)
    return {"<pad>", "<unk>"} | {w for w, c in counts.items() if c >= MIN_FREQ}


def oov_rate(tokens: list[str], vocab: set[str]) -> tuple[int, float]:
    oov = sum(1 for t in tokens if t not in vocab)
    return oov, oov / max(len(tokens), 1)


def main() -> None:
    base_train = [t for b in BASE_TRAIN for t in slices(b)[0]]
    base_vocab = build_vocab(base_train)

    print("current corpus")
    print(f"  train tokens {len(base_train):,}   vocabulary (min_freq={MIN_FREQ}) {len(base_vocab):,}")
    val = [t for b in BASE_TRAIN for t in slices(b)[1]]
    tid = [t for b in BASE_TRAIN for t in slices(b)[2]]
    ood = [t for b in OOD for t in tokens_of(b)]
    for name, split in (("val", val), ("test_id", tid), ("test_ood", ood)):
        oov, rate = oov_rate(split, base_vocab)
        print(f"  {name:>8}: {len(split):>9,} tokens, OOV {oov:>7,} ({100 * rate:.2f}%)")

    print("\ncandidate books: lexical distance to the current training vocabulary")
    print(f"{'id':>6} {'book':<26} {'tokens':>9} {'token OOV%':>11} {'new types':>10}")
    new_tokens_total = 0
    for book_id, (title, author) in CANDIDATES.items():
        train_slice = slices(book_id)[0]
        new_tokens_total += len(train_slice)
        types = set(train_slice)
        new_types = len(types - base_vocab)
        oov, rate = oov_rate(train_slice, base_vocab)
        print(f"{book_id:>6} {title:<26} {len(train_slice):>9,} {100 * rate:>10.2f}% {new_types:>10,}")

    expanded_train = base_train + [t for book_id in CANDIDATES for t in slices(book_id)[0]]
    expanded_vocab = build_vocab(expanded_train)
    print("\nexpanded corpus (all six added to training)")
    print(f"  train tokens {len(expanded_train):,} (+{len(expanded_train) - len(base_train):,}, "
          f"{100 * (len(expanded_train) / len(base_train) - 1):.1f}% larger)")
    print(f"  vocabulary {len(expanded_vocab):,} (+{len(expanded_vocab) - len(base_vocab):,} types)")
    for name, split in (("val", val), ("test_id", tid), ("test_ood", ood)):
        oov, rate = oov_rate(split, expanded_vocab)
        base_oov, base_rate = oov_rate(split, base_vocab)
        print(f"  {name:>8}: OOV {100 * rate:.2f}% (was {100 * base_rate:.2f}%)")

    print("\nkey/value 4-gram overlap with existing training text (style proximity)")
    base_grams: set[tuple[str, ...]] = set()
    for book_id in BASE_TRAIN:
        stream = slices(book_id)[0]
        for i in range(len(stream) - 4):
            base_grams.add(tuple(stream[i:i + 4]))
    print(f"  reference 4-gram inventory: {len(base_grams):,}")
    for book_id, (title, _author) in CANDIDATES.items():
        stream = slices(book_id)[0]
        grams = {tuple(stream[i:i + 4]) for i in range(len(stream) - 4)}
        overlap = len(grams & base_grams) / max(len(grams), 1)
        print(f"  {title:<26} {100 * overlap:5.2f}% of its 4-grams also occur in the current corpus")


if __name__ == "__main__":
    main()
