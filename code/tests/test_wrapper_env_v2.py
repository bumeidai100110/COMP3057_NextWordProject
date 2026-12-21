"""Wrapper plumbing for the v2 corpus contract.

Two regressions are pinned here:

1. ``arch_arm.ps1`` used to require ``COMP3057_IDS``. A v2 arm carries no extra
   id list at all - it selects its corpus through ``--subset-file`` - so an
   empty id list must be legal while the subset flags travel through the extras.
2. The wrapper used to hard-code ``--seed 42``. The 43 seed arm therefore ran on
   seed 42 and was silently identical to every other arm. The seed must now be
   forwarded from the queue.
"""

from __future__ import annotations

import unittest
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
TOOLS_ROOT = CODE_ROOT / "tools"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from tools.train_queue import _split_args, _wrapper_env  # noqa: E402

V2_ARGS = [
    "--variant", "both",
    "--seed", "43",
    "--early-stop-metric", "all",
    "--epochs", "30",
    "--num-workers", "0",
    "--subset-file", r"D:\repo\data\corpus\subsets\half_seed42.json",
    "--corpus-manifest", r"D:\repo\data\corpus\manifest_v2.json",
    "--vocab-file", r"D:\repo\data\corpus\vocab_mf4.json",
    "--min-freq", "4",
    "--output-dir", r"runs\x\checkpoints",
    "--results-dir", r"runs\x\results",
]

V1_ARGS = [
    "--variant", "both",
    "--seed", "42",
    "--extra-train-ids", "82,153,219",
    "--extra-data-dir", r"D:\repo\data\candidates\_cache",
    "--embed-dim", "256",
]


class SplitArgsTests(unittest.TestCase):
    def test_v2_arm_carries_no_extra_ids(self) -> None:
        ids, seed, _variant, extras = _split_args(V2_ARGS)
        self.assertEqual(ids, "")
        self.assertEqual(seed, "43")
        self.assertIn("--subset-file", extras)
        self.assertIn(r"D:\repo\data\corpus\manifest_v2.json", extras)
        self.assertIn("--min-freq", extras)

    def test_v2_seed_survives_into_the_wrapper_env(self) -> None:
        env = _wrapper_env({"id": "seed43", "run_dir": "runs/x", "args": V2_ARGS})
        self.assertEqual(env["COMP3057_SEED"], "43")
        self.assertEqual(env["COMP3057_IDS"], "")
        self.assertIn("--subset-file", env["COMP3057_EXTRA"])

    def test_v1_arm_still_keeps_its_extra_ids(self) -> None:
        ids, seed, _variant, extras = _split_args(V1_ARGS)
        self.assertEqual(ids, "82,153,219")
        self.assertEqual(seed, "42")
        self.assertNotIn("--extra-train-ids", extras)
        self.assertNotIn("--extra-data-dir", extras)
        self.assertIn("--embed-dim", extras)

    def test_output_and_results_dirs_are_left_to_the_wrapper(self) -> None:
        _ids, _seed, _variant, extras = _split_args(V2_ARGS)
        self.assertNotIn("--output-dir", extras)
        self.assertNotIn("--results-dir", extras)


if __name__ == "__main__":
    unittest.main()
