"""Read-only audit: split the 40-book arm history into first leg vs resumed leg.

The thermal record (thermal-full-run.txt) starts at the 05:50 resumed leg and
does NOT cover the 05:27 first attempt. History `seconds` for epoch 01 belongs
to that first leg; epochs 02-30 belong to the resumed leg. This script only
reads artifacts and prints reconciled timing; it writes nothing to the repo.
"""

import json
import os
import statistics

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HIST = os.path.join(
    REPO, r"runs\2026-11-29-b3-40books\results\both_history.json"
)
TOTAL_DURATION_S = 21792.0  # thermal-full-run.txt, Total duration
BATCHES_PER_EPOCH = 63240
TRAIN_TOKENS = 8096150


def main():
    with open(HIST, encoding="utf-8") as f:
        history = json.load(f)
    seconds = [r["seconds"] for r in history]

    first = seconds[0]
    rest = seconds[1:]
    rest_sum = sum(rest)
    rest_mean = statistics.mean(rest)

    print(f"epochs recorded: {len(seconds)}")
    print(f"epoch 01 seconds (first leg): {first:.4f}")
    print(f"resumed-leg epochs: {len(rest)}")
    print(f"resumed-leg sum seconds: {rest_sum:.4f}")
    print(f"resumed-leg mean seconds/epoch: {rest_mean:.4f}")
    print(f"resumed-leg mean min/epoch: {rest_mean / 60:.4f}")
    print(f"thermal total duration: {TOTAL_DURATION_S:.4f}")
    print(f"residual (total - resumed sum): {TOTAL_DURATION_S - rest_sum:.4f}")
    print(f"s/batch (resumed leg): {rest_mean / BATCHES_PER_EPOCH:.4f}")
    print(f"batch/s (resumed leg): {BATCHES_PER_EPOCH / rest_mean:.4f}")
    print(f"token/s (resumed leg): {TRAIN_TOKENS / rest_mean:.4f}")
    print(f"total history sum (all 30): {sum(seconds):.4f}")


if __name__ == "__main__":
    main()
