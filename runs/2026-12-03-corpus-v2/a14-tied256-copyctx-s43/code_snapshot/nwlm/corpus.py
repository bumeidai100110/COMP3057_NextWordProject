"""v2 corpus model: manifest-driven book registry and on-demand reading.

The 40-book manifest is the single source of truth. Books are grouped into the
``train`` pool (role=train, 38 books) and the ``test`` pool (role=test, 2
books). Every file path is resolved from the manifest ``path`` field, which is a
repository-root-relative posix path; the pipeline no longer assumes base books
live under ``data/books`` and extra books under ``data/candidates/_cache``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT


@dataclass(frozen=True)
class CorpusBook:
    """One entry in the v2 manifest."""

    ebook_id: int
    text_id: str
    title: str
    author: str
    role: str
    tier: str
    tokens: int
    bytes_size: int
    sha256: str
    rel_path: str

    def resolved_path(self, root: Path) -> Path:
        """Resolve the manifest-relative path against the corpus root."""
        return root / self.rel_path


class Corpus:
    """Loaded manifest: grouped books, lookup by id, and lazy book reading."""

    def __init__(
        self,
        manifest: dict[str, Any],
        root: Path,
        manifest_sha256: str,
    ) -> None:
        self._manifest = manifest
        self.root = root
        self.manifest_sha256 = manifest_sha256

        books: list[CorpusBook] = []
        for entry in manifest["books"]:
            books.append(
                CorpusBook(
                    ebook_id=int(entry["ebook_id"]),
                    text_id=str(entry.get("text_id", "")),
                    title=str(entry.get("title", "")),
                    author=str(entry.get("author", "")),
                    role=str(entry["role"]),
                    tier=str(entry.get("tier", "")),
                    tokens=int(entry.get("tokens", 0) or 0),
                    bytes_size=int(entry.get("bytes", 0) or 0),
                    sha256=str(entry.get("sha256", "")),
                    rel_path=str(entry["path"]),
                )
            )
        self._books = tuple(books)
        self._by_id = {book.ebook_id: book for book in books}
        self.train_books = tuple(book for book in books if book.role == "train")
        self.test_books = tuple(book for book in books if book.role == "test")

    @classmethod
    def load(
        cls,
        manifest_path: str | Path,
        root: Path | None = None,
    ) -> Corpus:
        """Read the manifest JSON and record its sha256 for later verification."""
        path = Path(manifest_path)
        raw_bytes = path.read_bytes()
        manifest = json.loads(raw_bytes.decode("utf-8"))
        digest = hashlib.sha256(raw_bytes).hexdigest()
        return cls(manifest, root if root is not None else PROJECT_ROOT, digest)

    @property
    def books(self) -> tuple[CorpusBook, ...]:
        return self._books

    def book(self, ebook_id: int) -> CorpusBook:
        return self._by_id[ebook_id]

    def get(self, ebook_id: int) -> CorpusBook | None:
        return self._by_id.get(ebook_id)

    def read_tokens(self, book: CorpusBook) -> list[str]:
        """Read, clean and tokenize one book on demand."""
        # Local import keeps module-level imports acyclic: data.py imports this
        # module, while the text helpers live in data.py.
        from .data import clean_gutenberg_text, tokenize

        raw = book.resolved_path(self.root).read_text(encoding="utf-8", errors="replace")
        return tokenize(clean_gutenberg_text(raw))
