"""Tests for the smoke / trial directory guard."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
_TEST_DIR = Path(__file__).resolve().parent
if str(_TEST_DIR) not in sys.path:
    sys.path.insert(0, str(_TEST_DIR))

from nwlm.config import PROJECT_ROOT  # noqa: E402
from smoke_dirs import assert_smoke_dir_outside_runs  # noqa: E402


class SmokeDirGuardTests(unittest.TestCase):
    def test_runs_subtree_is_rejected(self) -> None:
        inside = PROJECT_ROOT / "runs" / "smoke" / "probe"
        with self.assertRaises(AssertionError):
            assert_smoke_dir_outside_runs(inside)

    def test_runs_root_is_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            assert_smoke_dir_outside_runs(PROJECT_ROOT / "runs")

    def test_temp_dir_path_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolved = assert_smoke_dir_outside_runs(Path(tmp) / "probe")
            self.assertTrue(resolved.is_absolute())

    def test_repo_path_outside_temp_is_rejected(self) -> None:
        with self.assertRaises(AssertionError):
            assert_smoke_dir_outside_runs(PROJECT_ROOT / "data")


if __name__ == "__main__":
    unittest.main()
