"""Holder-detection discipline for the startup mutex.

A real ``train.py`` process blocks a second launch; pytest stubs under a temp
directory and scripts whose basename merely contains ``train`` must not.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm import runtime_lock  # noqa: E402


class HolderDetectionTests(unittest.TestCase):
    def test_real_train_py_is_holder(self) -> None:
        cmd = (
            'D:\\Anything\\python\\python.exe code\\train.py '
            '--variant basic --seed 42 '
            '--output-dir runs/arm/checkpoints --results-dir runs/arm/results'
        )
        self.assertTrue(runtime_lock._is_train_holder(cmd))

    def test_temp_fixture_stub_is_not_holder(self) -> None:
        cmd = (
            'D:\\Anything\\python\\python.exe '
            'C:\\Users\\ROG\\AppData\\Local\\Temp\\tmp9embzf1_\\stub_child.py '
            'code\\train.py --variant both'
        )
        self.assertFalse(runtime_lock._is_train_holder(cmd))

    def test_fake_train_named_script_is_not_holder(self) -> None:
        cmd = 'python.exe C:\\repo\\fake_train.py --variant both'
        self.assertFalse(runtime_lock._is_train_holder(cmd))

    def test_supervisor_wrapper_is_not_holder(self) -> None:
        cmd = (
            'python.exe code\\tools\\gpu_thermal_log.py --label X -- '
            'python.exe code\\train.py --variant both'
        )
        self.assertFalse(runtime_lock._is_train_holder(cmd))

    def test_dry_run_replay_is_not_holder(self) -> None:
        cmd = 'python.exe code\\train.py --dry-run --variant both'
        self.assertFalse(runtime_lock._is_train_holder(cmd))

    def test_smoke_test_run_is_not_holder(self) -> None:
        cmd = 'python.exe code\\train.py --smoke-test --variant both'
        self.assertFalse(runtime_lock._is_train_holder(cmd))

    def test_plain_train_py_without_exclusion_flag_is_holder(self) -> None:
        cmd = 'python.exe code\\train.py --variant both --seed 42'
        self.assertTrue(runtime_lock._is_train_holder(cmd))


if __name__ == "__main__":
    unittest.main()
