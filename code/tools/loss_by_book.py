"""Split word-target loss dumps by book so one blended figure cannot hide a book.

``dump_token_losses.py`` stores one row per target with the book it came from. The
evaluator only reports a single blended number per split, which is why Persuasion
and Great Expectations currently appear as one Test-OOD figure. This tool reads the
same dumps and reports each book separately, plus the delta of the delivered variant
against each control book by book.

Only the loss of the correct target is persisted, so this tool reports perplexity and
word counts. Top-1 and top-5 need the prediction ranks, which the dumps do not carry;
those stay at split level and are not approximated here.

Usage:
    python code/tools/loss_by_book.py --dumps-dir runs/X/token_losses --split test_ood \
        --variants basic attn copy both \
        --titles-json runs/2026-11-24-four-variant/results/comparison.json \
        --candidate both --output runs/X/results/ood_by_book.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-book word-target perplexity from loss dumps.")
    parser.add_argument("--dumps-dir", required=True, help="Directory holding <variant>_<split>.npz.")
    parser.add_argument("--split", choices=["test_id", "test_ood", "val"], required=True)
    parser.add_argument("--variants", nargs="+", default=["basic", "attn", "copy", "both"])
    parser.add_argument("--candidate", default="both", help="Variant whose delta is reported per book.")
    parser.add_argument("--titles-json", default=None, help="Comparison JSON carrying data.books metadata.")
    parser.add_argument("--output", required=True, help="Destination JSON.")
    return parser.parse_args()


def ppl(mean_loss: float) -> float:
    """Perplexity from a mean negative log-likelihood, capped like the evaluator."""
    return float(np.exp(min(mean_loss, 20.0)))


def load_words(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        mask = payload["is_word"].astype(bool)
        return (
            payload["loss"].astype(np.float64)[mask],
            payload["book_id"].astype(np.int64)[mask],
            payload["target"].astype(np.int64)[mask],
        )


def book_metadata(path: str | None) -> dict[int, dict[str, str]]:
    """Read book_id -> title/author/role from a comparison JSON, if one is given."""
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    books = payload.get("both", {}).get("data", {}).get("books", [])
    return {
        int(book["book_id"]): {"title": book.get("title", ""), "author": book.get("author", "")}
        for book in books
    }


def main() -> int:
    args = parse_args()
    dumps = Path(args.dumps_dir)
    titles = book_metadata(args.titles_json)

    losses: dict[str, np.ndarray] = {}
    book_ids: dict[str, np.ndarray] = {}
    targets: dict[str, np.ndarray] = {}
    for variant in args.variants:
        path = dumps / f"{variant}_{args.split}.npz"
        if not path.exists():
            raise SystemExit(f"[FAIL] missing dump: {path.as_posix()}")
        loss, book, target = load_words(path)
        losses[variant], book_ids[variant], targets[variant] = loss, book, target

    reference = args.variants[0]
    for variant in args.variants[1:]:
        if losses[variant].size != losses[reference].size:
            raise SystemExit(
                f"[FAIL] row count differs: {variant} {losses[variant].size} "
                f"vs {reference} {losses[reference].size}"
            )
        if not np.array_equal(targets[variant], targets[reference]):
            raise SystemExit(f"[FAIL] {variant} does not align with {reference}")
        if not np.array_equal(book_ids[variant], book_ids[reference]):
            raise SystemExit(f"[FAIL] {variant} book ids do not align with {reference}")

    order = np.unique(book_ids[reference])
    rows: list[dict[str, object]] = []
    for book in order:
        mask = book_ids[reference] == book
        row: dict[str, object] = {
            "book_id": int(book),
            "title": titles.get(int(book), {}).get("title", ""),
            "author": titles.get(int(book), {}).get("author", ""),
            "word_targets": int(mask.sum()),
            "variants": {},
        }
        for variant in args.variants:
            mean_loss = float(losses[variant][mask].mean())
            row["variants"][variant] = {
                "mean_loss": round(mean_loss, 4),
                "perplexity": round(ppl(mean_loss), 4),
            }
        candidate_ppl = float(row["variants"][args.candidate]["perplexity"])
        for variant in args.variants:
            if variant == args.candidate:
                continue
            base = float(row["variants"][variant]["perplexity"])
            row["variants"][variant]["delta_vs_candidate_pct"] = round(
                (candidate_ppl - base) / base * 100.0, 4
            )
        rows.append(row)

    total_words = int(sum(int(row["word_targets"]) for row in rows))
    candidate_words = int(losses[args.candidate].size)
    if total_words != candidate_words:
        raise SystemExit(f"[FAIL] per-book words {total_words} do not sum to {candidate_words}")
    mean_across_books = float(
        np.mean([float(row["variants"][args.candidate]["perplexity"]) for row in rows])
    )
    merged = ppl(float(losses[args.candidate].mean()))

    report = {
        "metric": "word_target perplexity, per book",
        "split": args.split,
        "candidate": args.candidate,
        "note": (
            "Perplexity is computed from the persisted target losses. Top-1 and top-5 are not "
            "reported per book because the dumps do not store prediction ranks; do not read a "
            "per-book accuracy into this table."
        ),
        "books": rows,
        "merged": {
            "word_targets": candidate_words,
            "perplexity": round(merged, 4),
        },
        "book_mean_of_perplexity": round(mean_across_books, 4),
        "reading": (
            "book_mean_of_perplexity averages each book's own perplexity and is not the merged "
            "figure; the merged value weights books by their word count."
        ),
        "inputs": {
            "dumps_dir": dumps.as_posix(),
            "titles_json": args.titles_json or "",
        },
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ByBook] split {args.split}, candidate {args.candidate}, merged ppl {merged:.4f}")
    for row in rows:
        print(
            f"[ByBook] pg{row['book_id']} {row['word_targets']:>7,} words  "
            + "  ".join(
                f"{variant} {row['variants'][variant]['perplexity']:.4f}"
                for variant in args.variants
            )
        )
    print(f"[Save] {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
