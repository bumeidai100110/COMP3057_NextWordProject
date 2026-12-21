"""Token-budget corpus auditor and deterministic ladder selector (PROTO-11).

Data-side tool only: it audits the local Gutenberg pool, reproduces the two
existing B3 arm totals against the training stream, and produces per-budget
selection manifests measured in training-stream tokens. It never starts
training, touches the GPU, or writes under ``data/``.

Token counting reuses the exact cleaner and tokeniser of ``nwlm.data`` so the
numbers match what the training pipeline counts:

* clean: ``clean_gutenberg_text`` strips the Gutenberg header/footer, the
  illustration blocks and normalises quotes/dashes/ellipsis.
* token: ``tokenize`` applies ``TOKEN_RE`` and lowercases every match.
* train slice: like ``_extra_train_segments`` and the base split, only the
  first ``TRAIN_RATIO`` (0.8) of a book's tokens enter the training stream.

Usage:
    python code/tools/token_budget_select.py audit
    python code/tools/token_budget_select.py selfcheck
    python code/tools/token_budget_select.py select
    python code/tools/token_budget_select.py all
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from nwlm.data import clean_gutenberg_text, tokenize, PUNCT_TOKENS  # noqa: E402
from nwlm.config import BOOK_BY_ID  # noqa: E402

BOOKS_DIR = ROOT / "data" / "books"
CACHE_DIR = ROOT / "data" / "candidates" / "_cache"
CAND_ROOT = ROOT / "data" / "candidates"
MANIFEST_CSV = CAND_ROOT / "manifest.csv"
SELECTION_JSON = CAND_ROOT / "selection.json"
DEFAULT_RUN_DIR = ROOT / "runs" / "2026-12-02-token-ladder"

BASE_EIGHT_IDS = [1342, 161, 158, 141, 121, 1260, 768, 550]
TEST_IDS = [105, 1400]

TRAIN_RATIO = 0.8
TOLERANCE_PCT = 3.0
SEED = 20261202
PER_AUTHOR_CAP = 4
BUDGETS = [4_500_000, 6_200_000, 8_100_000, 11_000_000]
SCHEMA_VERSION = 1

# Extra id lists taken verbatim from runs/tests/TEST_LOG.md TRAIN-25 / TRAIN-27
# (the --extra-train-ids arguments), used only by the self-check gate.
ARM20_IDS = [
    969, 2432, 766, 1366, 2664, 4537, 145, 1709, 4412, 432, 946, 219,
    28629, 1424, 120, 27, 82, 1438, 599, 2860,
]
ARM40_IDS = ARM20_IDS + [
    821, 3067, 507, 4301, 4434, 2870, 63569, 720, 29890, 421,
    110, 1606, 1895, 7467, 3166, 917, 57685, 7469, 4313, 4470,
]
ARM20_TARGET = 4_512_115
ARM40_TARGET = 8_096_150

PG_FILE_RE = re.compile(r"^pg(\d+)\.txt$")
NON_BOOK_NAMES = {"fetch.log", "fetch2.log", "GUTINDEX.ALL"}
NEAR_DUP_PREFIX_TOKENS = 200
SHINGLE_SIZE = 5
NEAR_DUP_JACCARD = 0.90


# --------------------------------------------------------------------------- io helpers


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata() -> tuple[dict[int, dict[str, str]], dict[int, dict[str, str]]]:
    """Merge manifest.csv (primary) and selection.json (fallback) metadata."""
    manifest: dict[int, dict[str, str]] = {}
    if MANIFEST_CSV.exists():
        with MANIFEST_CSV.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    manifest[int(row["ebook_id"])] = row
                except (KeyError, ValueError):
                    continue
    selection: dict[int, dict[str, str]] = {}
    if SELECTION_JSON.exists():
        payload = json.loads(SELECTION_JSON.read_text(encoding="utf-8"))
        for entry in payload.get("books", []):
            selection[int(entry["ebook_id"])] = entry
    return manifest, selection


def resolve_meta(ebook_id: int | None, manifest: dict, selection: dict) -> tuple[str, str, str | None]:
    if ebook_id is None:
        return "unknown", "unknown", None
    row = manifest.get(ebook_id) or {}
    entry = selection.get(ebook_id) or {}
    registry = BOOK_BY_ID.get(ebook_id)
    author = row.get("author") or entry.get("author") or (registry.author if registry else "unknown")
    title = row.get("title") or entry.get("title") or (registry.title if registry else "unknown")
    status = row.get("status")
    return author, title, status


def token_metrics(path: Path) -> dict[str, int]:
    """Return full-token, non-punctuation word and train-slice counts."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    tokens = tokenize(clean_gutenberg_text(raw))
    words = sum(1 for token in tokens if token not in PUNCT_TOKENS)
    train_tokens = int(len(tokens) * TRAIN_RATIO)
    return {"tokens_full": len(tokens), "words": words, "train_tokens": train_tokens}


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def now_stamp() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="minutes")


# --------------------------------------------------------------------------- audit


def scan_pool() -> dict:
    manifest, selection = load_metadata()
    files: list[dict] = []

    def add_file(path: Path, source_dir: str, classification: str) -> dict:
        match = PG_FILE_RE.match(path.name)
        ebook_id = int(match.group(1)) if match else None
        author, title, status = resolve_meta(ebook_id, manifest, selection)
        record: dict = {
            "ebook_id": ebook_id,
            "filename": path.name,
            "path": rel(path),
            "source_dir": source_dir,
            "classification": classification,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "author": author,
            "title": title,
            "manifest_status": status,
        }
        if classification not in ("non_book",):
            record.update(token_metrics(path))
        else:
            record.update({"tokens_full": 0, "words": 0, "train_tokens": 0})
        files.append(record)
        return record

    # data/books/*.txt
    for path in sorted(BOOKS_DIR.glob("*.txt")):
        match = PG_FILE_RE.match(path.name)
        ebook_id = int(match.group(1)) if match else None
        if ebook_id in TEST_IDS:
            add_file(path, "data/books", "test_book")
        else:
            add_file(path, "data/books", "book")

    # data/candidates/_cache/*  : pg*.txt books, probe file, non-book files.
    for path in sorted(CACHE_DIR.iterdir()):
        if not path.is_file():
            continue
        if PG_FILE_RE.match(path.name):
            add_file(path, "data/candidates/_cache", "book")
        elif path.name == "probe_121121.txt":
            add_file(path, "data/candidates/_cache", "probe")
        else:
            add_file(path, "data/candidates/_cache", "non_book")

    # data/candidates root pg*.txt are untouched copies, never part of the pool.
    for path in sorted(CAND_ROOT.glob("pg*.txt")):
        add_file(path, "data/candidates", "root_copy")

    # Exact duplicates by sha256 across every scanned file.
    by_hash: dict[str, list[dict]] = {}
    for record in files:
        by_hash.setdefault(record["sha256"], []).append(record)
    exact_groups = [
        {"sha256": digest, "members": [r["path"] for r in members]}
        for digest, members in sorted(by_hash.items())
        if len(members) > 1
    ]
    exact_paths = {path for group in exact_groups for path in group["members"]}

    # Near duplicates: equal first-N-token prefix plus high shingle Jaccard.
    book_records = [r for r in files if r["classification"] in ("book", "probe")]
    fingerprints: dict[int, list[str]] = {}
    for record in book_records:
        raw = (ROOT / record["path"]).read_text(encoding="utf-8", errors="replace")
        tokens = tokenize(clean_gutenberg_text(raw))
        fingerprints[record["path"]] = tokens

    def shingles(tokens: list[str]) -> set[tuple[str, ...]]:
        return {tuple(tokens[i : i + SHINGLE_SIZE]) for i in range(len(tokens) - SHINGLE_SIZE + 1)}

    near_groups: list[dict] = []
    used: set[str] = set()
    for i, left in enumerate(book_records):
        if left["path"] in used:
            continue
        left_tokens = fingerprints[left["path"]]
        for right in book_records[i + 1 :]:
            if right["path"] in used:
                continue
            right_tokens = fingerprints[right["path"]]
            prefix = 0
            for a, b in zip(left_tokens, right_tokens):
                if a != b:
                    break
                prefix += 1
            if prefix < NEAR_DUP_PREFIX_TOKENS:
                continue
            left_sh = shingles(left_tokens)
            right_sh = shingles(right_tokens)
            union = left_sh | right_sh
            jaccard = len(left_sh & right_sh) / len(union) if union else 0.0
            if jaccard < NEAR_DUP_JACCARD:
                continue
            group = {
                "members": [left["path"], right["path"]],
                "evidence": {
                    "shared_prefix_tokens": prefix,
                    "prefix_fingerprint": " ".join(left_tokens[:NEAR_DUP_PREFIX_TOKENS]),
                    "shingle_size": SHINGLE_SIZE,
                    "shingle_jaccard": round(jaccard, 4),
                    "tokens_full": {
                        left["path"]: left["tokens_full"],
                        right["path"]: right["tokens_full"],
                    },
                },
            }
            near_groups.append(group)
            used.update((left["path"], right["path"]))
            break

    near_paths = {path for group in near_groups for path in group["members"]}

    # Root copy comparison against the same-named cache counterpart.
    root_copies: list[dict] = []
    cache_by_name = {r["filename"]: r for r in files if r["source_dir"] == "data/candidates/_cache"}
    for record in files:
        if record["classification"] != "root_copy":
            continue
        counterpart = cache_by_name.get(record["filename"])
        entry = {
            "filename": record["filename"],
            "root_path": record["path"],
            "root_sha256": record["sha256"],
            "counterpart_cache_path": counterpart["path"] if counterpart else None,
            "counterpart_sha256": counterpart["sha256"] if counterpart else None,
            "sha256_match": (
                bool(counterpart) and counterpart["sha256"] == record["sha256"]
            ),
        }
        root_copies.append(entry)

    # Eligible pool: cache books, excluding test ids, exact/near duplicates and
    # the probe. Root copies and non-book files are never eligible.
    excluded_near = near_paths - {group["members"][0] for group in near_groups}
    eligible = [
        r
        for r in files
        if r["source_dir"] == "data/candidates/_cache"
        and r["classification"] == "book"
        and r["ebook_id"] not in TEST_IDS
        and r["path"] not in exact_paths
        and r["path"] not in near_paths
    ]

    base_total = sum(
        r["train_tokens"] for r in files if r["ebook_id"] in BASE_EIGHT_IDS
    )
    eligible_extra_train = sum(r["train_tokens"] for r in eligible)

    counts = {
        "scanned_files": len(files),
        "book_files": sum(1 for r in files if r["classification"] == "book"),
        "test_books": sum(1 for r in files if r["classification"] == "test_book"),
        "non_book_files": sum(1 for r in files if r["classification"] == "non_book"),
        "root_copy_files": sum(1 for r in files if r["classification"] == "root_copy"),
        "probe_files": sum(1 for r in files if r["classification"] == "probe"),
        "exact_duplicate_groups": len(exact_groups),
        "near_duplicate_groups": len(near_groups),
        "eligible_extra_books": len(eligible),
    }
    totals = {
        "base_eight_train_slice_tokens": base_total,
        "eligible_extra_full_tokens": sum(r["tokens_full"] for r in eligible),
        "eligible_extra_words": sum(r["words"] for r in eligible),
        "eligible_extra_train_slice_tokens": eligible_extra_train,
        "train_stream_ceiling_tokens": base_total + eligible_extra_train,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_stamp(),
        "pool_scan": {
            "books_dir": "data/books",
            "cache_dir": "data/candidates/_cache",
            "candidates_root": "data/candidates",
        },
        "counts": counts,
        "totals": totals,
        "files": files,
        "non_book_files": [
            {"filename": r["filename"], "path": r["path"], "size_bytes": r["size_bytes"]}
            for r in files
            if r["classification"] == "non_book"
        ],
        "root_copies": root_copies,
        "duplicates": {
            "exact_groups": exact_groups,
            "near_groups": near_groups,
        },
        "eligible_extra_ids": [r["ebook_id"] for r in sorted(eligible, key=lambda x: x["ebook_id"])],
        "excluded_near_duplicate_paths": sorted(excluded_near),
    }


# --------------------------------------------------------------------------- self check


def self_check(audit: dict | None = None) -> dict:
    """Reproduce the two existing arm train-stream totals from disk."""
    base_total = 0
    for bid in BASE_EIGHT_IDS:
        base_total += token_metrics(BOOKS_DIR / f"pg{bid}.txt")["train_tokens"]

    results: dict = {"base_eight_train_slice_tokens": base_total, "arms": []}
    for name, ids, target in (("20-book", ARM20_IDS, ARM20_TARGET), ("40-book", ARM40_IDS, ARM40_TARGET)):
        extra = 0
        missing: list[int] = []
        for bid in ids:
            path = CACHE_DIR / f"pg{bid}.txt"
            if not path.exists():
                missing.append(bid)
                continue
            extra += token_metrics(path)["train_tokens"]
        total = base_total + extra
        residual = total - target
        pct = abs(residual) / target * 100
        entry = {
            "arm": name,
            "extra_books": len(ids),
            "extra_train_tokens": extra,
            "train_stream_tokens": total,
            "target_tokens": target,
            "residual": residual,
            "residual_pct": round(pct, 4),
            "missing": missing,
            "within_tolerance": pct <= 0.1,
        }
        results["arms"].append(entry)
        print(
            f"[SelfCheck] {name}: extra={extra:,} stream={total:,} target={target:,} "
            f"residual={residual} ({pct:.4f}%) "
            f"{'PASS' if entry['within_tolerance'] else 'FAIL'}"
        )
    results["all_pass"] = all(a["within_tolerance"] and not a["missing"] for a in results["arms"])
    return results


# --------------------------------------------------------------------------- selection


def select_budget(audit: dict, budget: int) -> dict:
    eligible = [
        r for r in audit["files"]
        if r["source_dir"] == "data/candidates/_cache"
        and r["classification"] == "book"
        and r["ebook_id"] not in TEST_IDS
        and r["path"] not in {p for g in audit["duplicates"]["exact_groups"] for p in g["members"]}
        and r["path"] not in {p for g in audit["duplicates"]["near_groups"] for p in g["members"]}
    ]
    eligible = sorted(eligible, key=lambda r: r["ebook_id"])

    rng = random.Random(SEED)
    shuffled = list(eligible)
    rng.shuffle(shuffled)

    base_records = [r for r in audit["files"] if r["ebook_id"] in BASE_EIGHT_IDS]
    base_records = sorted(base_records, key=lambda r: BASE_EIGHT_IDS.index(r["ebook_id"]))
    base_train = sum(r["train_tokens"] for r in base_records)

    upper = budget * (1 + TOLERANCE_PCT / 100)
    lower = budget * (1 - TOLERANCE_PCT / 100)

    picked: list[dict] = []
    author_count: dict[str, int] = {}
    for record in shuffled:
        author = record["author"]
        if author != "unknown" and author_count.get(author, 0) >= PER_AUTHOR_CAP:
            continue
        prospective = base_train + sum(r["train_tokens"] for r in picked) + record["train_tokens"]
        if prospective > upper:
            continue
        picked.append(record)
        if author != "unknown":
            author_count[author] = author_count.get(author, 0) + 1

    total_tokens = base_train + sum(r["train_tokens"] for r in picked)
    achievable = total_tokens >= lower

    books: list[dict] = []
    cumulative = 0
    for record in base_records:
        cumulative += record["train_tokens"]
        books.append({
            "ebook_id": record["ebook_id"],
            "path": record["path"],
            "source_dir": record["source_dir"],
            "sha256": record["sha256"],
            "author": record["author"],
            "title": record["title"],
            "words": record["words"],
            "tokens": record["train_tokens"],
            "cumulative_tokens": cumulative,
            "in_base_eight": True,
        })
    for record in picked:
        cumulative += record["train_tokens"]
        books.append({
            "ebook_id": record["ebook_id"],
            "path": record["path"],
            "source_dir": record["source_dir"],
            "sha256": record["sha256"],
            "author": record["author"],
            "title": record["title"],
            "words": record["words"],
            "tokens": record["train_tokens"],
            "cumulative_tokens": cumulative,
            "in_base_eight": False,
        })

    author_distribution: dict[str, int] = {}
    for record in picked:
        author_distribution[record["author"]] = author_distribution.get(record["author"], 0) + 1

    excluded = {
        "test_books": TEST_IDS,
        "duplicates": {
            "exact_groups": audit["duplicates"]["exact_groups"],
            "near_groups": audit["duplicates"]["near_groups"],
            "root_copies": [c["root_path"] for c in audit["root_copies"]],
        },
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "budget_tokens": budget,
        "tolerance_pct": TOLERANCE_PCT,
        "seed": SEED,
        "per_author_cap": PER_AUTHOR_CAP,
        "generated_at": now_stamp(),
        "achievable": achievable,
        "base_eight_tokens": base_train,
        "total_tokens": total_tokens,
        "book_count": len(books),
        "extra_book_count": len(picked),
        "author_distribution": dict(sorted(author_distribution.items())),
        "books": books,
        "excluded": excluded,
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "selfcheck", "select", "all"])
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    audit: dict | None = None

    if args.command in ("audit", "all"):
        audit = scan_pool()
        write_json(run_dir / "library_audit.json", audit)
        print(
            f"[Audit] scanned={audit['counts']['scanned_files']} "
            f"books={audit['counts']['book_files']} eligible_extra={audit['counts']['eligible_extra_books']} "
            f"ceiling={audit['totals']['train_stream_ceiling_tokens']:,} tokens"
        )

    if args.command in ("selfcheck", "all"):
        check = self_check(audit)
        if args.command == "all":
            assert audit is not None
            audit["self_check"] = check
            write_json(run_dir / "library_audit.json", audit)
        if not check["all_pass"]:
            print("[SelfCheck] FAIL: arm totals outside the 0.1% gate")
            return 1

    if args.command in ("select", "all"):
        if audit is None:
            audit = scan_pool()
        selections = {}
        for budget in BUDGETS:
            selection = select_budget(audit, budget)
            name = f"selection_{budget}.json"
            write_json(run_dir / name, selection)
            selections[budget] = selection
            print(
                f"[Select] budget={budget:,} achievable={selection['achievable']} "
                f"books={selection['book_count']} extra={selection['extra_book_count']} "
                f"total={selection['total_tokens']:,} tokens"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
