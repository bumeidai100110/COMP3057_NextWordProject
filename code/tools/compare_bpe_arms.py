"""Compare the two piece-level arms with the word-level reference.

Reads the three metrics records and prints one table, so the ledger row and the
decision record quote the same arithmetic instead of re-deriving it. The deltas
are computed here and never typed by hand.

Usage:
    python code/tools/compare_bpe_arms.py \
        --output runs/2026-11-27-b4/results/bpe_comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ARMS = {
    "bpe_16k": ROOT / "runs" / "2026-11-27-b4-bpe" / "results" / "bpe_metrics.json",
    "bpe_3k": ROOT / "runs" / "2026-11-27-b4-bpe3k" / "results" / "bpe_metrics.json",
    "attn": ROOT / "runs" / "2026-11-24-four-variant" / "results" / "attn_metrics.json",
}


def word_target_ppl(block: dict) -> float:
    """The headline is the word-target subset, not the all-target perplexity."""
    if "subsets" in block:
        return block["subsets"]["word_target"]["perplexity"]
    return block["word_ppl"]


def load(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    if "test_id" in record and "bpe" in record:
        return {
            "test_id_ppl": word_target_ppl(record["test_id"]),
            "test_ood_ppl": word_target_ppl(record["test_ood"]),
            "parameters": record.get("parameters"),
            "expansion": record["bpe"]["expansion_ratio"],
            "words_per_window": record["bpe"]["words_in_context"],
            "vocabulary": record["bpe"]["vocab_size"],
        }
    return {
        "test_id_ppl": word_target_ppl(record["test_id"]),
        "test_ood_ppl": word_target_ppl(record["test_ood"]),
        "parameters": record.get("parameters"),
        "expansion": 1.0,
        "words_per_window": 32.0,
        "vocabulary": record.get("data", {}).get("vocab_size"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare the B4 arms")
    parser.add_argument("--output", default=str(ROOT / "runs" / "2026-11-27-b4" / "results" / "bpe_comparison.json"))
    args = parser.parse_args()

    table = {name: load(path) for name, path in ARMS.items()}
    base = table["attn"]
    for name in ("bpe_16k", "bpe_3k"):
        row = table[name]
        row["delta_id_pct"] = round((row["test_id_ppl"] / base["test_id_ppl"] - 1) * 100, 4)
        row["delta_ood_pct"] = round((row["test_ood_ppl"] / base["test_ood_ppl"] - 1) * 100, 4)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    header = f"{'arm':>10} {'vocab':>8} {'expansion':>10} {'words/win':>10} {'ID ppl':>10} {'OOD ppl':>10} {'params':>12}"
    print(header)
    for name, row in table.items():
        print(
            f"{name:>10} {row['vocabulary']:>8} {row['expansion']:>10.4f} {row['words_per_window']:>10.1f} "
            f"{row['test_id_ppl']:>10.4f} {row['test_ood_ppl']:>10.4f} {row['parameters']:>12,}"
        )
    for name in ("bpe_16k", "bpe_3k"):
        print(
            f"{name} vs attn: Test-ID {table[name]['delta_id_pct']:+.4f}% | "
            f"Test-OOD {table[name]['delta_ood_pct']:+.4f}%"
        )
    print(f"[Save] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
