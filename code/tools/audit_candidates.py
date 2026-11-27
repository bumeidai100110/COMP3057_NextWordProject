"""Audit the downloaded B3 candidates against the format contract.

For every row that passed the fetch-time checks, this cleans the book with the
existing cleaner, tokenises it with the existing tokenizer and reports the
numbers the batch needs to decide whether adding it is worth it: token count,
word/punctuation split, non-ASCII share and unique word types.

Usage:
    python code/tools/audit_candidates.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from nwlm.data import clean_gutenberg_text, tokenize  # noqa: E402

MANIFEST = ROOT / "data" / "candidates" / "manifest.csv"
CACHE = ROOT / "data" / "candidates" / "_cache"
PUNCT = set(".,;:!?\"'()[]-")


def measure(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_gutenberg_text(raw)
    tokens = tokenize(cleaned)
    punct = sum(1 for token in tokens if token in PUNCT)
    non_ascii = sum(1 for ch in cleaned if ord(ch) > 127)
    return {
        "tokens": len(tokens),
        "types": len({token.lower() for token in tokens}),
        "punct_share": round(punct / max(len(tokens), 1), 4),
        "non_ascii_share": round(non_ascii / max(len(cleaned), 1), 4),
        "chars": len(cleaned),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit fetched B3 candidates")
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--target", type=int, default=40)
    parser.add_argument("--per-author-cap", type=int, default=4)
    args = parser.parse_args()

    with Path(args.manifest).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    total_tokens = 0
    kept = 0
    for row in rows:
        if row.get("status") != "ok":
            continue
        path = CACHE / f"pg{row['ebook_id']}.txt"
        if not path.exists():
            continue
        stats = measure(path)
        row.update(
            {
                "tokens": stats["tokens"],
                "types": stats["types"],
                "punct_share": stats["punct_share"],
                "non_ascii_share": stats["non_ascii_share"],
            }
        )
        total_tokens += stats["tokens"]
        kept += 1
        print(
            f"  {row['ebook_id']:>6} {stats['tokens']:>8,} tokens "
            f"punct {stats['punct_share']:.4f} nonascii {stats['non_ascii_share']:.4f} "
            f"{row['title'][:44]}"
        )

    with Path(args.manifest).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Selection: round robin over authors, capped per author, so the addition is
    # spread across registers instead of being one author's collected works.
    eligible = [row for row in rows if row.get("status") == "ok" and row.get("tokens")]
    order = sorted(eligible, key=lambda row: (row["author"], int(row["ebook_id"])))
    picked: list[dict] = []
    while len(picked) < args.target:
        progressed = False
        for author in sorted({row["author"] for row in order}):
            if len(picked) >= args.target:
                break
            taken = sum(1 for row in picked if row["author"] == author)
            if taken >= args.per_author_cap:
                continue
            for row in order:
                if row["author"] == author and row not in picked:
                    picked.append(row)
                    progressed = True
                    break
        if not progressed:
            break

    summary = {
        "candidates_ok": len(eligible),
        "selected": len(picked),
        "per_author_cap": args.per_author_cap,
        "tokens_selected": sum(int(row["tokens"]) for row in picked),
        "tokens_all_ok": sum(int(row["tokens"]) for row in eligible),
        "authors": len({row["author"] for row in picked}),
        "books": [
            {
                "ebook_id": int(row["ebook_id"]),
                "author": row["author"],
                "title": row["title"],
                "tokens": int(row["tokens"]),
                "sha256": row["sha256"],
                "url": row["url"],
            }
            for row in picked
        ],
    }
    out = Path(args.manifest).with_name("selection.json")
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"[Audit] {kept} books | {total_tokens:,} tokens | mean {total_tokens / max(kept, 1):,.0f}")
    print(
        f"[Select] {len(picked)} books from {len({row['author'] for row in picked})} authors | "
        f"{summary['tokens_selected']:,} tokens | cap {args.per_author_cap}/author"
    )
    print(f"[Save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
