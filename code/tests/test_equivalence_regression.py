"""Equivalence regression guard (written, NOT executed this audit window).

The audit boundary forbids launching any real-corpus training run here. This
test is therefore skipped until the next training window, when it must be run
for real.

Procedure once executed:
  1. Fix seed (42) and dataloader order exactly as the recorded untied arm.
  2. Rebuild the untied baseline configuration, run one epoch on the same
     corpus, and record validation loss / word-target perplexity.
  3. Compare against the recorded same-epoch value for that arm. The rerun is
     accepted when the validation metric sits within 2 standard deviations of
     the recorded value; a larger disagreement means the untied baseline
     numerics drifted and no arm comparison is valid until it is explained.

The mirror image of this test guards the tied architecture once the A1
re-run completes.
"""

from __future__ import annotations

import unittest

import pytest

CODE_DIR = __import__("pathlib").Path(__file__).resolve().parents[1]


@pytest.mark.skip(reason="Pending next training window: real 1-epoch rerun, not run in audit 03.")
class UntiedEquivalenceRegression(unittest.TestCase):
    def test_untied_one_epoch_matches_recorded_arm_within_two_sd(self) -> None:
        raise AssertionError(
            "Equivalence regression has not been executed; see module docstring."
        )


if __name__ == "__main__":
    unittest.main()
