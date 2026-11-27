"""Break the Test-ID loss down by how often the target word was seen in training.

The point is a frequency curve, not another headline number: it says what the
model can do with a word it saw once, three times, a hundred times, which is the
honest answer to "how much repetition is enough". Unknown targets are their own
bucket, because they are the case no amount of training can fix.

Usage:
    python code/tools/analyze_loss_by_frequency.py \
        --dump runs/2026-11-27-b0/token_losses/attn_test_id.npz \
        --output runs/2026-11-27-b0/results/loss_by_frequency.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from nwlm.config import Config  # noqa: E402
from nwlm.data import UNK_ID, prepare_data  # noqa: E402

BUCKETS = [
    ("unknown", 0, 0),
    ("seen 1-3", 1, 3),
    ("seen 4-10", 4, 10),
    ("seen 11-30", 11, 30),
    ("seen 31-100", 31, 100),
    ("seen 101-1000", 101, 1000),
    ("seen 1001+", 1001, 10**9),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Loss by training frequency bucket")
    parser.add_argument("--dump", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-ratio-only", action="store_true")
    args = parser.parse_args()

    cfg = Config()
    bundle = prepare_data(cfg, download=False, verbose=False)
    counts = bundle.vocab.token_counts.numpy()

    data = np.load(args.dump, allow_pickle=True)
    loss = data["loss"].astype(np.float64)
    target = data["target"].astype(np.int64)
    is_word = data["is_word"].astype(bool)

    keep = is_word & (target != 0)
    loss = loss[keep]
    target = target[keep]
    target_counts = np.where(target >= len(counts), 0, counts[np.clip(target, 0, len(counts) - 1)])
    target_counts = np.where(target == UNK_ID, 0, target_counts)

    total = float(loss.sum())
    n = int(loss.size)
    rows = []
    for name, low, high in BUCKETS:
        mask = (target_counts >= low) & (target_counts <= high)
        if not mask.any():
            rows.append({"bucket": name, "tokens": 0})
            continue
        bucket_loss = loss[mask]
        rows.append(
            {
                "bucket": name,
                "tokens": int(mask.sum()),
                "token_share": round(float(mask.sum()) / n, 4),
                "mean_nats": round(float(bucket_loss.mean()), 4),
                "ppl": round(math.exp(min(float(bucket_loss.mean()), 20.0)), 4),
                "loss_share": round(float(bucket_loss.sum()) / total, 4),
            }
        )

    summary = {
        "dump": str(args.dump),
        "word_targets": n,
        "word_ppl": round(math.exp(min(total / n, 20.0)), 4),
        "unknown_targets": int((target == UNK_ID).sum()),
        "unknown_share": round(float((target == UNK_ID).mean()), 4),
        "buckets": rows,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"word targets {n:,} | word ppl {summary['word_ppl']} | unknown {summary['unknown_share']:.4%}")
    print(f"{'bucket':>14} {'tokens':>8} {'share':>7} {'nats':>7} {'ppl':>9} {'loss share':>10}")
    for row in rows:
        if not row["tokens"]:
            print(f"{row['bucket']:>14} {0:>8}")
            continue
        print(
            f"{row['bucket']:>14} {row['tokens']:>8,} {row['token_share']:>7.4f} "
            f"{row['mean_nats']:>7.4f} {row['ppl']:>9.2f} {row['loss_share']:>10.4f}"
        )
    print(f"[Save] {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
