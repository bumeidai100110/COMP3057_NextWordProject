"""Fail-closed held-out separation guard for the eight-book data pipeline.

The vocabulary and every morphology table built from it must be derived only
from the eight base training books. Books 105 (Persuasion) and 1400 (Great
Expectations) are fixed test-OOD material and must never enter the training
token stream, the validation split or the Test-ID split.

This module is the builder-side counterpart of the scanner guard in
:mod:`nwlm.vocab_scan`: it checks the segment book ids that actually fed the
Stage-1 vocabulary, and it can scan a token stream for distinctive held-out
tokens. Any violation raises :class:`HeldOutLeakError`, and the message names
the offending book id.
"""

from __future__ import annotations

from collections import Counter

from .config import BOOK_BY_ID, TEST_BOOKS, TRAIN_BOOKS, Book
from .data import read_cleaned_book, tokenize

HELD_OUT_IDS: frozenset[int] = frozenset(book.book_id for book in TEST_BOOKS)
TRAIN_IDS: frozenset[int] = frozenset(book.book_id for book in TRAIN_BOOKS)


class HeldOutLeakError(RuntimeError):
    """Raised when a held-out book reaches the training / counting stream."""


def verify_roles() -> None:
    """Fail closed if a held-out book is not registered as ``test``."""
    for book_id in sorted(HELD_OUT_IDS):
        book = BOOK_BY_ID.get(book_id)
        if book is None:
            raise HeldOutLeakError(f"held-out book pg{book_id}.txt is not registered in BOOKS")
        if book.role != "test":
            raise HeldOutLeakError(
                f"held-out book pg{book_id}.txt has role={book.role!r}; expected 'test'"
            )
    train_roles = {book.book_id: book.role for book in TRAIN_BOOKS}
    for book_id in HELD_OUT_IDS:
        if book_id in train_roles:
            raise HeldOutLeakError(f"held-out book pg{book_id}.txt is listed as train")


def verify_train_segments(segments: list) -> None:
    """Reject any segment whose book id is a held-out test book."""
    for segment in segments:
        if segment.book_id in HELD_OUT_IDS:
            raise HeldOutLeakError(
                f"held-out book pg{segment.book_id}.txt reached the training stream"
            )


def _held_out_distinctive_tokens(data_dir) -> dict[int, set[str]]:
    """Tokens that occur in a held-out book but in no base training book."""
    train_text: list[str] = []
    for book in TRAIN_BOOKS:
        train_text.extend(tokenize(read_cleaned_book(book, data_dir)))
    train_counter = Counter(train_text)
    distinctive: dict[int, set[str]] = {}
    for book in TEST_BOOKS:
        held_tokens = tokenize(read_cleaned_book(book, data_dir))
        distinctive[book.book_id] = {
            token for token in held_tokens if train_counter[token] == 0
        }
    return distinctive


def scan_token_stream(train_tokens: list[str], data_dir) -> None:
    """Reject a training stream that contains held-out distinctive tokens.

    A token counts as leaked when it appears in the training stream but is
    absent from every base training book yet present in a held-out book. The
    error message names the held-out book id.
    """
    distinctive = _held_out_distinctive_tokens(data_dir)
    stream = set(train_tokens)
    for book_id, tokens in distinctive.items():
        leaked = sorted(stream & tokens)
        if leaked:
            raise HeldOutLeakError(
                f"held-out book pg{book_id}.txt tokens leaked into the training "
                f"stream: {leaked[:10]}"
            )
