"""Check that the B3 candidates match the shape of the ten books in data/books.

The point is not "is this a book" - the fetch step already proved that - but
"would this change the corpus for a reason other than its content". So the same
measurements are taken from both sets and put side by side: encoding, line
endings, the Gutenberg wrapper, punctuation share, non-ASCII share, chapter
markers, and a fingerprint of the opening tokens to catch a book that is already
in the corpus under a different id.

Usage:
    python code/tools/check_candidate_format.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from nwlm.data import clean_gutenberg_text, tokenize  # noqa: E402

MANIFEST = ROOT / "data" / "candidates" / "manifest.csv"
SELECTION = ROOT / "data" / "candidates" / "selection.json"
CACHE = ROOT / "data" / "candidates" / "_cache"
BOOKS = ROOT / "data" / "books"
PUNCT = set(".,;:!?\"'()[]-")

CHAPTER = re.compile(r"^\s*(CHAPTER|Chapter|BOOK|Book|PART|Part)\b", re.M)
HEADER = re.compile(r"^(Title|Author|Language):\s*(.+)$", re.M)


def measure(raw: bytes) -> dict:
    text = raw.decode("utf-8", errors="replace")
    cleaned = clean_gutenberg_text(text)
    tokens = tokenize(cleaned)
    head = "\n".join(tokens[:400])
    return {
        "bytes": len(raw),
        "bom": raw[:3] == b"\xef\xbb\xbf",
        "crlf_lines": raw.count(b"\r\n"),
        "lf_only": raw.count(b"\n") - raw.count(b"\r\n"),
        "header_fields": len(HEADER.findall(text[:6000])),
        "tokens": len(tokens),
        "types": len({token.lower() for token in tokens}),
        "punct_share": round(sum(1 for t in tokens if t in PUNCT) / max(len(tokens), 1), 4),
        "non_ascii_share": round(sum(1 for ch in cleaned if ord(ch) > 127) / max(len(cleaned), 1), 4),
        "chapter_markers": len(CHAPTER.findall(cleaned)),
        "fingerprint": hashlib.sha256(head.encode("utf-8")).hexdigest()[:16],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare candidates with the corpus")
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--selection", default=str(SELECTION))
    parser.add_argument("--out", default=str(ROOT / "data" / "candidates" / "format_check.json"))
    args = parser.parse_args()

    selected = {row["ebook_id"] for row in json.loads(Path(args.selection).read_text(encoding="utf-8"))["books"]}

    corpus = {}
    for path in sorted(BOOKS.glob("pg*.txt")):
        corpus[path.stem] = measure(path.read_bytes())

    candidates = {}
    with Path(args.manifest).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "ok":
                continue
            path = CACHE / f"pg{row['ebook_id']}.txt"
            if not path.exists():
                continue
            row_stats = measure(path.read_bytes())
            row_stats["author"] = row["author"]
            row_stats["title"] = row["title"]
            row_stats["selected"] = int(row["ebook_id"]) in selected
            candidates[row["ebook_id"]] = row_stats

    def summarise(group: dict) -> dict:
        shares = [stats["punct_share"] for stats in group.values()]
        non_ascii = [stats["non_ascii_share"] for stats in group.values()]
        return {
            "books": len(group),
            "tokens_mean": round(sum(s["tokens"] for s in group.values()) / max(len(group), 1), 1),
            "punct_share_mean": round(sum(shares) / max(len(shares), 1), 4),
            "punct_share_min": min(shares) if shares else None,
            "punct_share_max": max(shares) if shares else None,
            "non_ascii_share_max": max(non_ascii) if non_ascii else None,
            "bom_count": sum(1 for s in group.values() if s["bom"]),
            "crlf_books": sum(1 for s in group.values() if s["crlf_lines"]),
            "with_header_metadata": sum(1 for s in group.values() if s["header_fields"] >= 2),
            "chapter_markers_mean": round(sum(s["chapter_markers"] for s in group.values()) / max(len(group), 1), 1),
        }

    chosen = {k: v for k, v in candidates.items() if v["selected"]}
    report = {
        "corpus": summarise(corpus),
        "candidates_all": summarise(candidates),
        "candidates_selected": summarise(chosen),
        "duplicates_within_candidates": [],
        "duplicates_against_corpus": [],
        "books": {"corpus": corpus, "candidates": candidates},
    }

    fingerprints: dict[str, list[str]] = {}
    for key, stats in chosen.items():
        fingerprints.setdefault(stats["fingerprint"], []).append(key)
    report["duplicates_within_candidates"] = [keys for keys in fingerprints.values() if len(keys) > 1]

    corpus_fingerprints = {stats["fingerprint"]: name for name, stats in corpus.items()}
    report["duplicates_against_corpus"] = [
        {"candidate": key, "corpus_book": corpus_fingerprints[stats["fingerprint"]]}
        for key, stats in chosen.items()
        if stats["fingerprint"] in corpus_fingerprints
    ]

    out = Path(args.out)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for name, block in (("corpus (10 books)", report["corpus"]), ("candidates, selected 40", report["candidates_selected"])):
        print(f"\n{name}")
        for key, value in block.items():
            print(f"  {key:24s} {value}")

    print(f"\n[Duplicate fingerprint within candidates] {len(report['duplicates_within_candidates'])}")
    print(f"[Duplicate fingerprint against corpus] {len(report['duplicates_against_corpus'])}")
    print(f"[Save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
