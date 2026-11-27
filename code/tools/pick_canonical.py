"""Select B3 candidates by canonical title, resolved against the Gutenberg index.

Why titles instead of scraping for "anything by this author": the index carries
translations ("Ylpeys ja ennakkoluulo"), volume fragments ("Alice, or the
Mysteries, Book 9") and non-fiction under the same surnames. Matching a known
English title to an index row keeps the choice deterministic, and the id always
comes from the index -- the title list only decides *which* works are wanted,
never what their ids are.

Every candidate is verified after download against the file's own Title and
Author header, so a wrong id is caught rather than trusted.

Usage:
    python code/tools/pick_canonical.py --per-author-cap 4 --out data/candidates/manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

INDEX_PATH = Path(__file__).resolve().parents[2] / "data" / "candidates" / "_cache" / "GUTINDEX.ALL"
MANIFEST_PATH = Path(__file__).resolve().parents[2] / "data" / "candidates" / "manifest.csv"

EXISTING_IDS = {105, 121, 141, 158, 161, 550, 768, 1260, 1342, 1400}

# Titles of English novels by the authors already in data/books/ and their
# contemporaries. Anything not present in the index is simply skipped.
CATALOGUE: dict[str, list[str]] = {
    "Jane Austen": ["Mansfield Park", "Northanger Abbey", "Lady Susan", "The Watsons"],
    "Charles Dickens": [
        "Oliver Twist", "Bleak House", "Nicholas Nickleby", "The Pickwick Papers",
        "David Copperfield", "Hard Times", "Little Dorrit", "Dombey and Son",
        "Martin Chuzzlewit", "Barnaby Rudge", "The Old Curiosity Shop",
    ],
    "George Eliot": [
        "Middlemarch", "Adam Bede", "The Mill on the Floss", "Daniel Deronda",
        "Romola", "Felix Holt, the Radical", "Silas Marner",
    ],
    "Elizabeth Gaskell": [
        "North and South", "Mary Barton", "Cranford", "Wives and Daughters",
        "Ruth", "Sylvia's Lovers",
    ],
    "Anthony Trollope": [
        "Barchester Towers", "Framley Parsonage", "The Small House at Allington",
        "Phineas Finn", "The Eustace Diamonds", "The Way We Live Now",
        "Orley Farm", "He Knew He Was Right", "Doctor Thorne", "The Last Chronicle of Barset",
    ],
    "Charlotte Bronte": ["Shirley", "Villette", "The Professor"],
    "Anne Bronte": ["Agnes Grey", "The Tenant of Wildfell Hall"],
    "Thomas Hardy": [
        "Tess of the d'Urbervilles", "Jude the Obscure", "Far from the Madding Crowd",
        "The Woodlanders", "The Mayor of Casterbridge", "The Return of the Native",
        "Desperate Remedies", "The Hand of Ethelberta",
    ],
    "Wilkie Collins": [
        "The Woman in White", "The Moonstone", "No Name", "Armadale",
        "The Dead Secret", "Hide and Seek", "The Frozen Deep",
    ],
    "William Makepeace Thackeray": [
        "Vanity Fair", "Pendennis", "The History of Henry Esmond", "The Newcomes",
    ],
    "Walter Scott": [
        "Ivanhoe", "Waverley", "Rob Roy", "The Heart of Midlothian", "Old Mortality",
        "Guy Mannering", "The Antiquary", "The Bride of Lammermoor", "Kenilworth",
        "The Talisman", "Quentin Durward",
    ],
    "George Meredith": ["The Ordeal of Richard Feverel", "Evan Harrington", "Diana of the Crossways"],
    "Henry James": [
        "The Portrait of a Lady", "Washington Square", "The Ambassadors",
        "The Bostonians", "What Maisie Knew", "The Wings of the Dove",
    ],
    "Robert Louis Stevenson": ["Treasure Island", "Kidnapped", "The Master of Ballantrae", "Catriona"],
    "Joseph Conrad": [
        "Heart of Darkness", "Lord Jim", "Nostromo", "The Secret Agent",
        "Under Western Eyes", "Typhoon", "Almayer's Folly",
    ],
    "George Gissing": ["New Grub Street", "The Odd Women", "Born in Exile", "The Nether World"],
    "Maria Edgeworth": ["Castle Rackrent", "The Absentee", "Belinda", "Ormond"],
    "Frances Burney": ["Evelina", "Cecilia", "Camilla"],
    "Charlotte Mary Yonge": ["The Heir of Redclyffe", "The Daisy Chain", "Heartsease"],
    "Margaret Oliphant": ["Miss Marjoribanks", "The Doctor's Family", "Phoebe Junior"],
    "Charles Reade": ["The Cloister and the Hearth", "Hard Cash", "Griffith Gaunt"],
    "Edward Bulwer Lytton": ["The Last Days of Pompeii", "Eugene Aram", "Zanoni", "Paul Clifford"],
}

ROW = re.compile(r"^(?P<head>[^\[\]]{5,240}?)\s{2,}(?P<id>\d{2,6})\s*$")
SPLIT = re.compile(r",\s*by\s+|\s+by\s+", re.I)
VOLUME = re.compile(r"\b(vol|volume|part|pt)\.?\s*[0-9ivx]+", re.I)


def normalise(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    text = text.replace("?", "e")
    text = re.sub(r"[^a-z0-9 ]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def load_rows(path: Path) -> list[tuple[int, str, str]]:
    rows: list[tuple[int, str, str]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = ROW.match(line)
        if not match:
            continue
        parts = SPLIT.split(match.group("head"), maxsplit=1)
        if len(parts) != 2:
            continue
        title, author = parts[0].strip(), parts[1].strip()
        if not title or len(author) > 70 or any(ch.isdigit() for ch in author):
            continue
        rows.append((int(match.group("id")), title, author))
    return rows


def select(rows, cap: int) -> list[dict]:
    # One row per (author, normalised title), preferring the lowest id: the
    # low ids are the original postings, later ones are re-uploads and
    # fragments of the same text.
    best: dict[tuple[str, str], tuple[int, str]] = {}
    for ebook_id, title, author in rows:
        if ebook_id in EXISTING_IDS or VOLUME.search(title):
            continue
        author_key = normalise(author)
        for name, titles in CATALOGUE.items():
            if normalise(name) not in author_key:
                continue
            title_key = normalise(title)
            for wanted in titles:
                wanted_key = normalise(wanted)
                if title_key.startswith(wanted_key):
                    key = (name, wanted_key)
                    if key not in best or ebook_id < best[key][0]:
                        best[key] = (ebook_id, title)
    chosen: list[dict] = []
    while True:
        progressed = False
        for name in CATALOGUE:
            if sum(1 for row in chosen if row["author"] == name) >= cap:
                continue
            for key, (ebook_id, title) in sorted(best.items()):
                if key[0] != name or any(row["ebook_id"] == ebook_id for row in chosen):
                    continue
                chosen.append({"ebook_id": ebook_id, "title": title, "author": name})
                progressed = True
                break
        if not progressed:
            break
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description="Select B3 candidates by canonical title")
    parser.add_argument("--per-author-cap", type=int, default=4)
    parser.add_argument("--index", default=str(INDEX_PATH))
    parser.add_argument("--out", default=str(MANIFEST_PATH))
    args = parser.parse_args()

    chosen = select(load_rows(Path(args.index)), args.per_author_cap)
    print(f"[Pick] selected {len(chosen)} canonical novels")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["ebook_id", "author", "title", "url", "bytes", "sha256", "tokens", "language", "status"]
        )
        for row in chosen:
            writer.writerow(
                [
                    row["ebook_id"],
                    row["author"],
                    row["title"],
                    f"https://gutenberg.pglaf.org/cache/epub/{row['ebook_id']}/pg{row['ebook_id']}.txt",
                    "",
                    "",
                    "",
                    "",
                    "pending",
                ]
            )
    for row in chosen:
        print(f"  {row['ebook_id']:>6}  {row['author']:<30} {row['title'][:60]}")
    print(f"[Save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
