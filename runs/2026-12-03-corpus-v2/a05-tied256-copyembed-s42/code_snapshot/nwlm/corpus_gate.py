"""Fail-closed corpus gate for the v2 40-book manifest.

The gate sits in front of the training launcher. It validates the selected
extra training ids against the corpus manifest, checks that every selected
book lives under the directory the current pipeline can resolve, verifies the
implemented corpus contract, and reports author overlap between test and
training books (recording only, never blocking).

The gate fails closed: a manifest that cannot be read or parsed produces a
blocker rather than a silent pass.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT

#: Default location of the v2 corpus manifest. The file may be absent while
#: the corpus rebuild is in progress; development-time tests inject a
#: temporary manifest instead of relying on this constant.
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "corpus" / "manifest_v2.json"

#: Environment variable that overrides the default manifest path. Tests use it
#: to point the gate at a temporary manifest without touching the default
#: repository location.
MANIFEST_ENV_VAR = "COMP3057_CORPUS_MANIFEST"

EXPECTED_BOOK_COUNT = 40
REQUIRED_BOOK_FIELDS = ("ebook_id", "role", "path")

OVERLAP_NOTE = (
    "test books share authors with the training set by design; "
    "this measures unseen books, not unseen authors"
)

#: Human-readable explanation attached to a contract mismatch. The v2 contract
#: is not implemented by the current pipeline yet.
V2_NOT_IMPLEMENTED_NOTE = (
    "v2 not yet implemented: the vocabulary must be built from all 38 "
    "training books, each split 80/10/10, and Test-ID must cover all 38 books"
)


class CorpusGateError(Exception):
    """Raised when the manifest or subset payload cannot be used.

    Expected: a readable, schema-conformant manifest / subset file.
    Actual: missing file, malformed JSON, or a structure that fails validation.
    Next step: fix the corpus manifest or subset file before launching.
    """


def _resolve_manifest_path(manifest_path: str | Path | None) -> Path:
    """Resolve the manifest path, honouring the test-injection env var."""
    if manifest_path is not None:
        return Path(manifest_path)
    env_value = os.environ.get(MANIFEST_ENV_VAR)
    if env_value:
        return Path(env_value)
    return DEFAULT_MANIFEST


def _is_positive_int(value: Any) -> bool:
    """True for a real positive integer (booleans are rejected explicitly)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def load_manifest(path: str | Path | None = None) -> dict[str, Any]:
    """Read the v2 manifest and validate its structure.

    Validation: ``books`` exists as a list, it holds exactly 40 entries, ids
    are unique, and every entry carries ``ebook_id`` / ``role`` / ``path``.
    A missing file, corrupt JSON or a schema mismatch raises
    :class:`CorpusGateError`; the gate never returns an empty manifest silently.
    """
    manifest_path = _resolve_manifest_path(path)
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except OSError as error:
        raise CorpusGateError(f"manifest unreadable: {manifest_path}: {error}") from error

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as error:
        raise CorpusGateError(f"manifest JSON corrupt: {manifest_path}: {error}") from error

    if not isinstance(payload, dict):
        raise CorpusGateError("manifest top level must be a JSON object")

    books = payload.get("books")
    if not isinstance(books, list):
        raise CorpusGateError("manifest missing a `books` list")
    if len(books) != EXPECTED_BOOK_COUNT:
        raise CorpusGateError(
            f"manifest must list exactly {EXPECTED_BOOK_COUNT} books, found {len(books)}"
        )

    seen_ids: set[int] = set()
    for index, book in enumerate(books):
        if not isinstance(book, dict):
            raise CorpusGateError(f"book entry #{index} is not a JSON object")
        for field in REQUIRED_BOOK_FIELDS:
            if field not in book or book[field] in (None, ""):
                raise CorpusGateError(f"book entry #{index} is missing field `{field}`")
        ebook_id = book["ebook_id"]
        if not _is_positive_int(ebook_id):
            raise CorpusGateError(f"book entry #{index} has non-integer ebook_id={ebook_id!r}")
        if ebook_id in seen_ids:
            raise CorpusGateError(f"duplicate ebook_id {ebook_id}")
        seen_ids.add(ebook_id)

    return payload


def _manifest_by_id(manifest: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(book["ebook_id"]): book for book in manifest["books"]}


def check_training_ids(ids: list[Any], manifest_path: str | Path | None = None) -> list[str]:
    """Return blockers for the selected training ids; an empty list means pass.

    Rules:
      a. Fail closed: if the manifest cannot be loaded, one blocker is returned
         instead of skipping the check.
      b. Every id must be listed in the manifest's 40 books; unknown ids are
         named explicitly.
      c. Every listed id must have role ``train``; a ``test`` book is blocked
         with its id, title, author and reason.
      d. Non-positive / non-integer ids are blocked with the raw value named.

    An empty selection (the canonical v1 eight-book run) passes without
    touching the v2 manifest, so the legacy path is unaffected by whether the
    rebuild artefact exists yet.
    """
    if not ids:
        return []

    try:
        manifest = load_manifest(manifest_path)
    except CorpusGateError as error:
        return [f"corpus gate fail-closed: manifest could not be loaded: {error}"]

    by_id = _manifest_by_id(manifest)
    blockers: list[str] = []

    for raw in ids:
        if isinstance(raw, bool) or not isinstance(raw, int):
            blockers.append(f"invalid training id {raw!r}: expected a positive integer")
            continue
        if raw <= 0:
            blockers.append(f"invalid training id {raw}: id must be a positive integer")
            continue
        if raw not in by_id:
            blockers.append(f"training id {raw} is not listed in the corpus manifest")
            continue

        book = by_id[raw]
        role = str(book.get("role", ""))
        if role == "test":
            blockers.append(
                f"training id {raw} is a test book "
                f"({book.get('title', '?')} by {book.get('author', '?')}): "
                "test books must not enter the training set"
            )
        elif role != "train":
            blockers.append(f"training id {raw} has unexpected role {role!r}; expected `train`")

    return blockers


def load_subset(path: str | Path) -> dict[str, Any]:
    """Read a subset JSON and validate its ``ids`` schema.

    ``ids`` must be a non-empty list of unique positive integers. A missing
    ``manifest_sha256`` field is a warning only, not a blocker. The whole
    payload is returned; ``ids`` is normalised to integers in place.
    """
    subset_path = Path(path)
    try:
        payload = json.loads(subset_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise CorpusGateError(f"subset file unreadable: {subset_path}: {error}") from error
    except json.JSONDecodeError as error:
        raise CorpusGateError(f"subset JSON corrupt: {subset_path}: {error}") from error

    if not isinstance(payload, dict):
        raise CorpusGateError("subset top level must be a JSON object")

    ids = payload.get("ids")
    if not isinstance(ids, list) or not ids:
        raise CorpusGateError("subset `ids` must be a non-empty list")

    normalized: list[int] = []
    for raw in ids:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise CorpusGateError(f"subset id {raw!r} is not an integer")
        if raw <= 0:
            raise CorpusGateError(f"subset id {raw} must be a positive integer")
        normalized.append(raw)

    if len(set(normalized)) != len(normalized):
        raise CorpusGateError("subset `ids` contains duplicates")

    if "manifest_sha256" not in payload:
        print(
            f"[Warn] subset {subset_path.name} has no manifest_sha256; "
            "manifest integrity cannot be verified",
            file=sys.stderr,
        )

    payload["ids"] = normalized
    return payload


def author_overlap_report(
    ids: list[Any], manifest_path: str | Path | None = None
) -> dict[str, Any]:
    """Report authors shared between test books and the selected training set.

    Recording only: this function never blocks. Only authors who appear on a
    test book and on a book selected into the training set are listed.
    """
    selected = {raw for raw in ids if _is_positive_int(raw)}

    try:
        manifest = load_manifest(manifest_path)
    except CorpusGateError as error:
        return {
            "test_authors": [],
            "overlap": [],
            "note": f"{OVERLAP_NOTE}; manifest unavailable: {error}",
        }

    test_by_author: dict[str, list[int]] = {}
    train_by_author: dict[str, list[dict[str, Any]]] = {}
    for book in manifest["books"]:
        author = str(book.get("author", ""))
        ebook_id = int(book["ebook_id"])
        if book.get("role") == "test":
            test_by_author.setdefault(author, []).append(ebook_id)
        elif book.get("role") == "train":
            train_by_author.setdefault(author, []).append(book)

    overlap: list[dict[str, Any]] = []
    for author, test_ids in sorted(test_by_author.items()):
        train_entries = [
            book for book in train_by_author.get(author, []) if int(book["ebook_id"]) in selected
        ]
        if not train_entries:
            continue
        overlap.append(
            {
                "author": author,
                "test_ids": sorted(test_ids),
                "train_ids": sorted(int(book["ebook_id"]) for book in train_entries),
                "train_tokens": sum(int(book.get("tokens", 0) or 0) for book in train_entries),
            }
        )

    return {
        "test_authors": sorted(test_by_author),
        "overlap": overlap,
        "note": OVERLAP_NOTE,
    }


def check_extra_paths_resolvable(
    ids: list[Any],
    extra_dir: str | Path | None,
    fallback_dir: str | Path,
    manifest_path: str | Path | None = None,
) -> list[str]:
    """Block selected books whose manifest path sits outside the resolvable dir.

    The current pipeline only looks for ``pg<id>.txt`` under
    ``extra_data_dir`` (falling back to ``data_dir``). A book recorded under
    another directory cannot be resolved by this pipeline yet, so it is
    refused here instead of failing later with a ``DataError``.
    """
    if not ids:
        return []

    try:
        manifest = load_manifest(manifest_path)
    except CorpusGateError as error:
        return [f"corpus gate fail-closed: manifest could not be loaded: {error}"]

    by_id = _manifest_by_id(manifest)
    effective_dir = Path(extra_dir) if extra_dir is not None else Path(fallback_dir)
    with contextlib.suppress(OSError):
        effective_dir = effective_dir.resolve()

    blockers: list[str] = []
    for raw in ids:
        if not _is_positive_int(raw) or raw not in by_id:
            # Unknown / malformed ids are reported by check_training_ids.
            continue
        book = by_id[raw]
        rel_path = str(book.get("path", ""))
        book_path = PROJECT_ROOT / rel_path if rel_path else effective_dir / f"pg{raw}.txt"
        try:
            resolved = book_path.resolve()
            resolved.relative_to(effective_dir)
        except (ValueError, OSError):
            blockers.append(
                f"training id {raw} file {rel_path or book_path.as_posix()} is not "
                f"under the extra data directory {effective_dir.as_posix()}; the "
                "current corpus pipeline cannot resolve this book: pipeline "
                "refactor required"
            )
    return blockers


def check_manifest_paths_exist(
    ids: list[Any],
    manifest_path: str | Path | None = None,
) -> list[str]:
    """v2 path resolution: every selected id exists and its manifest file exists.

    Unlike :func:`check_extra_paths_resolvable`, the v2 arm resolves books
    solely from the manifest ``path`` field (repo-relative posix path); there
    is no ``extra_data_dir`` fallback. A selected book whose recorded file is
    missing or empty is blocked fail-closed. Unknown / malformed ids are
    reported by :func:`check_training_ids` and are skipped here.
    """
    if not ids:
        return []

    try:
        manifest = load_manifest(manifest_path)
    except CorpusGateError as error:
        return [f"corpus gate fail-closed: manifest could not be loaded: {error}"]

    by_id = _manifest_by_id(manifest)
    blockers: list[str] = []
    for raw in ids:
        if not _is_positive_int(raw) or raw not in by_id:
            continue
        rel_path = str(by_id[raw].get("path", ""))
        book_path = PROJECT_ROOT / rel_path if rel_path else PROJECT_ROOT / f"pg{raw}.txt"
        if not book_path.exists() or book_path.stat().st_size == 0:
            blockers.append(
                f"training id {raw} manifest file {rel_path or book_path.as_posix()} "
                "is missing or empty; the v2 pipeline cannot resolve this book"
            )
    return blockers


def check_corpus_contract(required: str = "v2") -> list[str]:
    """Block when the implemented pipeline contract differs from ``required``.

    The implemented contract is read from ``nwlm.data.CORPUS_CONTRACT``. A
    subset-driven v2 launch is refused when the declared contract does not
    match; this check must not silently pass.
    """
    try:
        from . import data as data_module

        current = getattr(data_module, "CORPUS_CONTRACT", None)
    except ImportError as error:
        return [f"corpus contract fail-closed: cannot import nwlm.data: {error}"]

    if current == required:
        return []

    return [
        f"corpus contract mismatch: current={current!r}, required={required!r}. "
        f"{V2_NOT_IMPLEMENTED_NOTE}."
    ]
