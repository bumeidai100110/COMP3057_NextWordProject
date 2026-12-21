"""Deterministic whole-book subset sampler for the v2 corpus manifest.

Selects a whole-book subset of the ``role=train`` books whose total token
count is as close as possible to the requested budget. Books are taken or
left whole: no book is split, truncated or partially included.

Determinism contract
---------------------
The same ``--seed`` must reproduce byte-identical selection ids and token
totals on every run:

* the candidate list is held in ebook_id sorted order; no dict insertion
  order, filesystem order or wall-clock time is consulted;
* every random draw comes from a private ``random.Random`` instance seeded
  from the command-line seed and a fixed restart index;
* local improvement scans iterate sorted lists and break ties by the same
  fixed rule, so there is no hidden iteration-order dependence.

Algorithm
---------
1. Parse the manifest and keep the 38 ``train`` books.
2. Multi-restart seeded greedy: each restart draws a fresh shuffled order from
   ``Random(seed * 1_000_003 + restart_index)`` and packs books while the
   prospective total stays at or below the budget. Restart 0 is a fixed
   best-fit-decreasing baseline (no randomness).
3. Deterministic local improvement on every restart result:
   * 1-for-1 swap: remove one selected book, add one unselected book;
   * 1-for-2 swap: remove one selected, add two unselected;
   * 2-for-1 swap: remove two selected, add one unselected.
   A move is accepted only when it strictly lowers ``abs(total - budget)``;
   among equal moves the scan picks the one that leaves the higher total
   tokens. Improvement repeats until no move lowers the residual.
4. Across all restarts the history best is retained, ranked by
   ``(abs(delta), -tokens_total)``.

With 38 candidates the pair/triple swap scans are bounded (38^2 and 38^3),
and the restart count is fixed, so the search terminates deterministically.

Usage:
    python code/tools/sample_half_corpus.py --seed 42
    python code/tools/sample_half_corpus.py --seed 42 --budget 4245162
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "data" / "corpus" / "manifest_v2.json"
DEFAULT_SUBSETS_DIR = ROOT / "data" / "corpus" / "subsets"

SEED_MULTIPLIER = 1_000_003
N_RESTARTS = 16
SCHEMA_VERSION = "1.0"
HONG_KONG_TZ = timezone(timedelta(hours=8))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_stamp() -> str:
    return datetime.now(HONG_KONG_TZ).isoformat(timespec="seconds")


def load_train_books(manifest_path: Path) -> list[dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    books = [b for b in manifest["books"] if b["role"] == "train"]
    books.sort(key=lambda b: b["ebook_id"])
    if len(books) != 38:
        raise ValueError(f"expected 38 train books, found {len(books)}")
    return books


def greedy_under_budget(
    candidates: list[dict], budget: int, rng: random.Random | None
) -> tuple[set[int], int]:
    """Pack books in the given order while the prospective total fits budget."""
    order = list(candidates)
    if rng is not None:
        rng.shuffle(order)
    selected: set[int] = set()
    total = 0
    for book in order:
        tokens = book["tokens"]
        if total + tokens <= budget:
            selected.add(book["ebook_id"])
            total += tokens
    return selected, total


def improve(
    selected: set[int],
    total: int,
    candidates: list[dict],
    budget: int,
) -> tuple[set[int], int]:
    """Exhaustive deterministic swap local search until no improvement."""
    tokens_by_id = {b["ebook_id"]: b["tokens"] for b in candidates}
    selected = set(selected)

    def residual(value: int) -> int:
        return abs(value - budget)

    improved = True
    while improved:
        improved = False
        selected_ids = sorted(selected)
        unselected_ids = sorted(
            b["ebook_id"] for b in candidates if b["ebook_id"] not in selected
        )

        best_key: tuple[int, int] | None = None
        best_move: tuple[set[int], set[int], int] | None = None

        def consider(remove: set[int], add: set[int], cand_total: int) -> None:
            nonlocal best_key, best_move
            key = (residual(cand_total), -cand_total)
            if best_key is None or key < best_key:
                best_key = key
                best_move = (remove, add, cand_total)

        # 1-for-1 swaps.
        for s in selected_ids:
            for u in unselected_ids:
                cand_total = total - tokens_by_id[s] + tokens_by_id[u]
                if residual(cand_total) < residual(total):
                    consider({s}, {u}, cand_total)

        # 1-for-2 swaps: drop one selected, add two unselected.
        for s in selected_ids:
            for index, u1 in enumerate(unselected_ids):
                for u2 in unselected_ids[index + 1 :]:
                    cand_total = (
                        total - tokens_by_id[s] + tokens_by_id[u1] + tokens_by_id[u2]
                    )
                    if residual(cand_total) < residual(total):
                        consider({s}, {u1, u2}, cand_total)

        # 2-for-1 swaps: drop two selected, add one unselected.
        for index, s1 in enumerate(selected_ids):
            for s2 in selected_ids[index + 1 :]:
                for u in unselected_ids:
                    cand_total = (
                        total - tokens_by_id[s1] - tokens_by_id[s2] + tokens_by_id[u]
                    )
                    if residual(cand_total) < residual(total):
                        consider({s1, s2}, {u}, cand_total)

        if best_move is not None:
            remove, add, total = best_move
            selected -= remove
            selected |= add
            improved = True

    return selected, total


def select_subset(
    candidates: list[dict], budget: int, seed: int
) -> tuple[set[int], int]:
    best_ids: set[int] = set()
    best_total = -1
    best_key: tuple[int, int] | None = None

    for restart in range(N_RESTARTS):
        if restart == 0:
            # Fixed best-fit-decreasing baseline: no random draw.
            rng = None
            ordered = sorted(candidates, key=lambda b: -b["tokens"])
            selected, total = greedy_under_budget(ordered, budget, None)
        else:
            rng = random.Random(seed * SEED_MULTIPLIER + restart)
            selected, total = greedy_under_budget(candidates, budget, rng)

        selected, total = improve(selected, total, candidates, budget)
        key = (abs(total - budget), -total)
        if best_key is None or key < best_key:
            best_key = key
            best_ids, best_total = selected, total

    return best_ids, best_total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=4_245_162)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    candidates = load_train_books(manifest_path)

    selected_ids, total = select_subset(candidates, args.budget, args.seed)
    selected_ids = sorted(selected_ids)

    books_out = [
        {
            "ebook_id": book["ebook_id"],
            "tokens": book["tokens"],
            "title": book["title"],
        }
        for book in candidates
        if book["ebook_id"] in set(selected_ids)
    ]
    books_out.sort(key=lambda b: b["ebook_id"])

    delta = total - args.budget
    delta_pct = round(delta / args.budget * 100, 4)

    out_path = (
        Path(args.out)
        if args.out
        else DEFAULT_SUBSETS_DIR
        / f"half_{args.budget}_seed{args.seed}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "seed": args.seed,
        "budget": args.budget,
        "algorithm": (
            "multi-restart seeded greedy (16 restarts; restart 0 fixed "
            "best-fit-decreasing) followed by deterministic 1-for-1, 1-for-2 "
            "and 2-for-1 swap local improvement; history best retained by "
            "(abs(delta), -tokens_total)"
        ),
        "manifest_sha256": sha256_file(manifest_path),
        "ids": selected_ids,
        "books": books_out,
        "tokens_total": total,
        "delta": delta,
        "delta_pct": delta_pct,
        "generated_at": now_stamp(),
    }

    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"[subset] books={len(selected_ids)} tokens={total:,} "
        f"budget={args.budget:,} delta={delta} delta_pct={delta_pct:.4f}%"
    )
    print(f"[subset] written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
