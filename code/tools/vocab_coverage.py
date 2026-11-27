"""How much of the vocabulary is actually well seen, and what the tokeniser does.

Two things are reported:
  1. the type-side distribution of training frequency, so "how many words sit
     above 100 occurrences" is answered by the corpus itself rather than by a
     guess;
  2. the tokeniser's treatment of the three cases that decide the label space:
     case, possessives and hyphenated compounds.

Usage:
    python code/tools/vocab_coverage.py --output runs/2026-11-27-b0/results/vocab_coverage.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from nwlm.config import Config  # noqa: E402
from nwlm.data import prepare_data, tokenize_with_proper_flags  # noqa: E402

BUCKETS = [
    ("seen 1-3", 1, 3),
    ("seen 4-10", 4, 10),
    ("seen 11-30", 11, 30),
    ("seen 31-100", 31, 100),
    ("seen 101-1000", 101, 1000),
    ("seen 1001+", 1001, 10**9),
]

SAMPLES = [
    "London is a city. He said, \"Don't go.\"",
    "He wrote well-known books in London's East End.",
    "In 1811, 5 ships arrived at St. Mary's.",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Vocabulary coverage report")
    parser.add_argument("--output", default=str(ROOT / "runs" / "2026-11-27-b0" / "results" / "vocab_coverage.json"))
    args = parser.parse_args()

    cfg = Config()
    bundle = prepare_data(cfg, download=False, verbose=False)
    counts = bundle.vocab.token_counts.numpy()
    types = len(bundle.vocab.itos) - 2  # exclude pad and unk

    rows = []
    for name, low, high in BUCKETS:
        mask = (counts >= low) & (counts <= high)
        rows.append(
            {
                "bucket": name,
                "types": int(mask.sum()),
                "type_share": round(float(mask.sum()) / max(types, 1), 4),
                "tokens": int(counts[mask].sum()),
                "token_share": round(float(counts[mask].sum()) / max(float(counts.sum()), 1), 4),
            }
        )

    sorted_counts = sorted(int(c) for c in counts if c > 0)
    cumulative = 0
    total_tokens = sum(sorted_counts)
    coverage = {}
    for target in (0.5, 0.8, 0.9, 0.95):
        cumulative = 0
        for index, count in enumerate(reversed(sorted_counts), start=1):
            cumulative += count
            if cumulative / total_tokens >= target:
                coverage[f"top_types_for_{int(target * 100)}pct_tokens"] = index
                break

    samples = []
    for text in SAMPLES:
        tokens, flags = tokenize_with_proper_flags(text)
        samples.append({"text": text, "tokens": tokens, "proper_flags": [bool(f) for f in flags]})

    summary = {
        "types_in_vocabulary": types,
        "training_tokens": int(counts.sum()),
        "types_with_count_above_100": int((counts > 100).sum()),
        "tokens_with_count_above_100": int(counts[counts > 100].sum()),
        "token_share_above_100": round(float(counts[counts > 100].sum()) / max(float(counts.sum()), 1), 4),
        "buckets": rows,
        "coverage": coverage,
        "tokeniser_samples": samples,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"vocabulary types {types:,} | training tokens {summary['training_tokens']:,}")
    print(f"types above 100 occurrences: {summary['types_with_count_above_100']:,} "
          f"covering {summary['token_share_above_100']:.4f} of tokens")
    print(f"{'bucket':>14} {'types':>8} {'type share':>11} {'tokens':>10} {'token share':>12}")
    for row in rows:
        print(
            f"{row['bucket']:>14} {row['types']:>8,} {row['type_share']:>11.4f} "
            f"{row['tokens']:>10,} {row['token_share']:>12.4f}"
        )
    print("coverage", coverage)
    for sample in samples:
        print("sample:", sample["tokens"])
    print(f"[Save] {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
