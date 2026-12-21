"""Tests for the keep-awake companion's execution-state flags and release."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
for path in (_CODE_DIR, _TOOLS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import keep_awake  # noqa: E402

ZH_HOLDER = """DISPLAY:
[PROCESS] \\Device\\HarddiskVolume5\\Anything\\python.exe

SYSTEM:
[PROCESS] \\Device\\HarddiskVolume5\\Anything\\python.exe

AWAYMODE:
无。

执行:
无。
"""

ZH_EMPTY = """DISPLAY:
无。

SYSTEM:
无。
"""

EN_EMPTY = """DISPLAY:
None.

SYSTEM:
None.
"""


class KeepAwakeFlagsTests(unittest.TestCase):
    def test_hold_flag_keeps_system_and_display_required(self) -> None:
        flags = keep_awake._AWAKE_FLAGS
        self.assertEqual(
            flags,
            keep_awake.ES_CONTINUOUS
            | keep_awake.ES_SYSTEM_REQUIRED
            | keep_awake.ES_DISPLAY_REQUIRED,
        )
        self.assertTrue(flags & keep_awake.ES_SYSTEM_REQUIRED)
        self.assertTrue(flags & keep_awake.ES_DISPLAY_REQUIRED)

    def test_hold_and_release_clear_both_required_bits(self) -> None:
        kernel32 = mock.Mock()
        fake_ctypes = mock.Mock(windll=mock.Mock(kernel32=kernel32))

        def stop_after_first_sleep(_seconds: float) -> None:
            keep_awake._STOP = True

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "keep_awake.log"
            requests_dir = Path(tmp) / "requests"
            requests_dir.mkdir(parents=True, exist_ok=True)
            patches = (
                mock.patch.object(keep_awake, "ctypes", fake_ctypes),
                mock.patch.object(keep_awake.signal, "signal"),
                mock.patch.object(keep_awake.time, "sleep", side_effect=stop_after_first_sleep),
                mock.patch.object(
                    keep_awake, "dump_requests", return_value=requests_dir / "x.txt"
                ),
            )
            for patcher in patches:
                patcher.start()
                self.addCleanup(patcher.stop)

            keep_awake._STOP = False
            argv = [
                "keep_awake.py",
                "--log",
                str(log),
                "--requests-dir",
                str(requests_dir),
                "--interval",
                "0",
            ]
            with mock.patch.object(sys, "argv", argv):
                exit_code = keep_awake.main()

        self.assertEqual(exit_code, 0)
        calls = kernel32.SetThreadExecutionState.call_args_list
        self.assertTrue(calls)
        hold = calls[0].args[0]
        self.assertEqual(
            hold,
            keep_awake.ES_CONTINUOUS
            | keep_awake.ES_SYSTEM_REQUIRED
            | keep_awake.ES_DISPLAY_REQUIRED,
        )
        # The hold is re-asserted on the main thread every cycle, not set once.
        self.assertGreaterEqual(len(calls), 2)
        release = calls[-1].args[0]
        self.assertEqual(release, keep_awake.ES_CONTINUOUS)
        self.assertFalse(release & keep_awake.ES_SYSTEM_REQUIRED)
        self.assertFalse(release & keep_awake.ES_DISPLAY_REQUIRED)


class RequestsParserTests(unittest.TestCase):
    def test_zh_python_holder_detected(self) -> None:
        found, _ = keep_awake.display_holder_present(ZH_HOLDER)
        self.assertTrue(found)

    def test_zh_empty_section_has_no_holder(self) -> None:
        found, excerpt = keep_awake.display_holder_present(ZH_EMPTY)
        self.assertFalse(found)
        self.assertIn("无。", excerpt)

    def test_en_empty_section_has_no_holder(self) -> None:
        found, excerpt = keep_awake.display_holder_present(EN_EMPTY)
        self.assertFalse(found)
        self.assertIn("None.", excerpt)


class ViolationExitTests(unittest.TestCase):
    def test_missing_holder_exits_nonzero_and_writes_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "keep_awake.log"
            requests_dir = Path(tmp) / "requests"
            patches = (
                mock.patch.object(keep_awake.signal, "signal"),
                mock.patch.object(keep_awake.time, "sleep", side_effect=lambda _s: None),
                mock.patch.object(
                    keep_awake, "_read_requests_text", return_value=EN_EMPTY
                ),
            )
            for patcher in patches:
                patcher.start()
                self.addCleanup(patcher.stop)

            keep_awake._STOP = False
            argv = [
                "keep_awake.py",
                "--log",
                str(log),
                "--requests-dir",
                str(requests_dir),
                "--interval",
                "0",
                "--initial-grace",
                "0",
                "--assert-interval",
                "0",
            ]
            with mock.patch.object(sys, "argv", argv):
                exit_code = keep_awake.main()

            self.assertEqual(exit_code, keep_awake.VIOLATION_EXIT_CODE)
            marker = requests_dir / keep_awake.VIOLATION_MARKER
            self.assertTrue(marker.is_file())
            payload = json.loads(marker.read_text(encoding="utf-8"))
            self.assertIn("DISPLAY", payload["reason"])
            log_text = log.read_text(encoding="utf-8")
            self.assertIn("keep_awake-violation", log_text)


if __name__ == "__main__":
    unittest.main()
