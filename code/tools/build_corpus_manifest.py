"""Rebuild the v2 corpus manifest for the 40-book contract.

The v2 pool is the union of the 38 books listed in
``data/candidates/curated_38.json`` (``train``) and its two ``held_out``
books (105, 1400). Within this pool:

* role ``test``: ebook ids 145 and 153; every other book is role ``train``.
* tier ``base``: the ten books registered in ``code/nwlm/config.py``
  ``BOOKS`` (eight base training books plus 105 and 1400), stored under
  ``data/books/``.
* tier ``extra``: the remaining 30 books, stored under
  ``data/candidates/_cache/``.

Token counts reuse the exact cleaner and tokeniser of ``nwlm.data`` so the
numbers match the training pipeline:

* ``clean_gutenberg_text`` strips the Gutenberg header/footer, illustration
  blocks and normalises quotes, dashes and ellipsis.
* ``tokenize`` applies ``TOKEN_RE`` and lowercases every alphabetic match.

The script fails closed: any count mismatch against ``curated_38.json``,
duplicate id, missing file, or sha256/bytes reconciliation error aborts
before the manifest is written.

Usage:
    python code/tools/build_corpus_manifest.py
    python code/tools/build_corpus_manifest.py --out data/corpus/manifest_v2.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from nwlm.config import BOOK_BY_ID  # noqa: E402
from nwlm.data import clean_gutenberg_text, tokenize  # noqa: E402

CURATED_PATH = ROOT / "data" / "candidates" / "curated_38.json"
CONFIG_PATH = ROOT / "code" / "nwlm" / "config.py"
STYLE_CENTER_PATH = ROOT / "runs" / "2026-12-03-corpus-redesign" / "style_center.json"
DEFAULT_OUT = ROOT / "data" / "corpus" / "manifest_v2.json"

BOOKS_DIR = ROOT / "data" / "books"
CACHE_DIR = ROOT / "data" / "candidates" / "_cache"

TEST_IDS = {145, 153}
SCHEMA_VERSION = "2.0"
HONG_KONG_TZ = timezone(timedelta(hours=8))


def sha256_file(path: Path) -> str:
    """Stream the file in 64 KiB chunks and return the sha256 hexdigest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_tokens(path: Path) -> int:
    """Recompute the full-book token count with the nwlm pipeline."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    return len(tokenize(clean_gutenberg_text(raw)))


def rel_posix(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def now_stamp() -> str:
    return datetime.now(HONG_KONG_TZ).isoformat(timespec="seconds")


def source_record(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"source file missing: {rel_posix(path)}")
    return {"path": rel_posix(path), "sha256": sha256_file(path)}


def build_manifest() -> dict:
    curated = json.loads(CURATED_PATH.read_text(encoding="utf-8"))
    token_convention = curated["token_convention"]

    curated_by_id: dict[int, dict] = {}
    for entry in list(curated["train"]) + list(curated["held_out"]):
        curated_by_id[int(entry["ebook_id"])] = entry

    if len(curated_by_id) != 40:
        raise ValueError(
            f"expected 40 books in curated_38, found {len(curated_by_id)}"
        )

    books: list[dict] = []
    mismatches: list[dict] = []

    for ebook_id in sorted(curated_by_id):
        entry = curated_by_id[ebook_id]
        registry = BOOK_BY_ID.get(ebook_id)

        tier = "base" if registry is not None else "extra"
        role = "test" if ebook_id in TEST_IDS else "train"

        if tier == "base":
            path = BOOKS_DIR / f"pg{ebook_id}.txt"
        else:
            path = CACHE_DIR / f"pg{ebook_id}.txt"

        if not path.exists():
            raise FileNotFoundError(
                f"book pg{ebook_id}.txt not found at {rel_posix(path)}"
            )

        tokens = count_tokens(path)
        curated_tokens = int(entry["tokens"])
        if tokens != curated_tokens:
            mismatches.append(
                {
                    "ebook_id": ebook_id,
                    "curated_tokens": curated_tokens,
                    "recomputed_tokens": tokens,
                    "path": rel_posix(path),
                }
            )

        title = str(entry.get("title") or (registry.title if registry else "unknown"))
        author = str(entry.get("author") or (registry.author if registry else "unknown"))

        books.append(
            {
                "ebook_id": ebook_id,
                "text_id": f"pg{ebook_id}",
                "title": title,
                "author": author,
                "role": role,
                "tier": tier,
                "tokens": tokens,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "path": rel_posix(path),
            }
        )

    if mismatches:
        raise ValueError(
            "token count mismatch against curated_38.json: "
            + json.dumps(mismatches, ensure_ascii=False, indent=2)
        )

    # ---- self-checks: fail closed before writing anything -------------------
    ids = [book["ebook_id"] for book in books]
    if len(books) != 40:
        raise ValueError(f"books count {len(books)} != 40")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate ebook ids: {[i for i in ids if ids.count(i) > 1]}")

    train_books = [b for b in books if b["role"] == "train"]
    test_books = [b for b in books if b["role"] == "test"]
    if len(train_books) != 38:
        raise ValueError(f"train books {len(train_books)} != 38")
    if len(test_books) != 2:
        raise ValueError(f"test books {len(test_books)} != 2")
    if {b["ebook_id"] for b in test_books} != TEST_IDS:
        raise ValueError(f"test ids {sorted(b['ebook_id'] for b in test_books)} != {sorted(TEST_IDS)}")

    train_tokens_total = sum(b["tokens"] for b in train_books)
    test_tokens_total = sum(b["tokens"] for b in test_books)
    total_tokens = sum(b["tokens"] for b in books)

    if train_tokens_total != sum(b["tokens"] for b in train_books):
        raise ValueError("train token total does not reconcile")
    if total_tokens != train_tokens_total + test_tokens_total:
        raise ValueError("total token count does not reconcile to train + test")

    for book in books:
        resolved = ROOT / book["path"]
        if not resolved.exists():
            raise ValueError(f"recorded path missing on disk: {book['path']}")
        if sha256_file(resolved) != book["sha256"]:
            raise ValueError(f"sha256 mismatch for {book['path']}")
        if resolved.stat().st_size != book["bytes"]:
            raise ValueError(f"bytes mismatch for {book['path']}")

    counts = {
        "total_books": 40,
        "train_books": len(train_books),
        "test_books": len(test_books),
        "train_tokens_total": train_tokens_total,
        "test_tokens_total": test_tokens_total,
        "total_tokens": total_tokens,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_stamp(),
        "token_convention": token_convention,
        "sources": {
            "curated_38": source_record(CURATED_PATH),
            "config": source_record(CONFIG_PATH),
            "style_center": source_record(STYLE_CENTER_PATH),
        },
        "counts": counts,
        "books": books,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="manifest output path")
    args = parser.parse_args()

    manifest = build_manifest()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    counts = manifest["counts"]
    print(
        f"[manifest] {counts['total_books']} books | train={counts['train_books']} "
        f"({counts['train_tokens_total']:,} tokens) | test={counts['test_books']} "
        f"({counts['test_tokens_total']:,} tokens) | total={counts['total_tokens']:,} tokens"
    )
    print(f"[manifest] written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
