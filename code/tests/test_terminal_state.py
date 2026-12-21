"""Tests for the terminal-state derivation module.

Fixtures live in a temporary directory; no real ``runs/`` directory is read or
written, no training process starts, and no GPU is touched.
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import terminal_state  # noqa: E402


class DeriveTerminalStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_marker(self, text: str) -> None:
        (self.root / "supervisor.exit.txt").write_text(text, encoding="utf-8")

    def _write_finished(self, exit_code: int, finished_at: str = "2026-12-06T03:23:22+08:00") -> None:
        thermal = self.root / "thermal"
        thermal.mkdir(parents=True, exist_ok=True)
        payload = {
            "exit_code": exit_code,
            "finished_at": finished_at,
            "clock_released": True,
            "warning": "",
        }
        (thermal / "finished.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def _set_mtime(self, rel: str, when: datetime.datetime) -> None:
        ts = when.timestamp()
        os.utime(self.root / rel, (ts, ts))

    def _write_history(self, epochs: list[int]) -> None:
        results = self.root / "results"
        results.mkdir(parents=True, exist_ok=True)
        history = [{"epoch": epoch, "val_loss": 4.5} for epoch in epochs]
        (results / "both_history.json").write_text(
            json.dumps(history), encoding="utf-8"
        )

    def test_done_when_exit_code_is_zero(self) -> None:
        self._write_marker("wrapper exit 0 (source: child)")
        self._write_finished(0)
        self._write_history([1, 2])

        result = terminal_state.derive(self.root)

        self.assertEqual(result["status"], terminal_state.STATUS_DONE)
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["exit_source"], "child")
        self.assertIsNone(result["pause_increment"])
        self.assertIsNone(result["stopped_at_epoch"])
        self.assertTrue(result["evidence"])

    def test_paused_exit_10_records_epochs_and_stays_resumable(self) -> None:
        self._write_marker("wrapper exit 10 (source: child)")
        self._write_finished(10)
        self._write_history([1, 2])

        result = terminal_state.derive(self.root)

        self.assertEqual(result["status"], terminal_state.STATUS_PAUSED)
        self.assertEqual(result["exit_code"], 10)
        self.assertEqual(result["exit_source"], "child")
        self.assertEqual(result["pause_increment"], 1)
        self.assertEqual(result["stopped_at_epoch"], 2)
        self.assertNotIn(result["status"], ("aborted", "failed"))
        self.assertTrue(any("completed epoch" in e for e in result["evidence"]))

    def test_other_nonzero_exit_is_failed(self) -> None:
        self._write_marker("wrapper exit 1 (source: child)")
        self._write_finished(1)

        result = terminal_state.derive(self.root)

        self.assertEqual(result["status"], terminal_state.STATUS_FAILED)
        self.assertEqual(result["exit_code"], 1)
        self.assertIsNone(result["pause_increment"])
        self.assertIsNone(result["stopped_at_epoch"])

    def test_unknown_without_any_terminal_evidence(self) -> None:
        result = terminal_state.derive(self.root)

        self.assertEqual(result["status"], terminal_state.STATUS_UNKNOWN)
        self.assertIsNone(result["exit_code"])
        self.assertIsNone(result["exit_source"])
        self.assertIsNone(result["pause_increment"])
        self.assertIsNone(result["stopped_at_epoch"])
        self.assertTrue(any("no parseable terminal evidence" in e for e in result["evidence"]))

    def test_exit_code_disagreement_is_unknown_and_names_both(self) -> None:
        self._write_marker("wrapper exit 10 (source: child)")
        self._write_finished(7)

        result = terminal_state.derive(self.root)

        self.assertEqual(result["status"], terminal_state.STATUS_UNKNOWN)
        self.assertIsNone(result["exit_code"])
        self.assertIsNone(result["pause_increment"])
        disagreement = next(e for e in result["evidence"] if "disagreement" in e)
        self.assertIn("10", disagreement)
        self.assertIn("7", disagreement)

    def test_paused_without_history_has_null_epoch(self) -> None:
        self._write_marker("wrapper exit 10 (source: child)")
        self._write_finished(10)

        result = terminal_state.derive(self.root)

        self.assertEqual(result["status"], terminal_state.STATUS_PAUSED)
        self.assertEqual(result["pause_increment"], 1)
        self.assertIsNone(result["stopped_at_epoch"])


    LAUNCHED_AT = "2026-12-06T12:10:57+08:00"
    OLD_STAMP = datetime.datetime.fromisoformat("2026-12-06T03:23:22+08:00")

    def test_stale_marker_before_launch_is_ignored_and_running(self) -> None:
        self._write_marker("wrapper exit 10 (source: child)")
        self._write_finished(10)
        self._set_mtime("supervisor.exit.txt", self.OLD_STAMP)
        self._set_mtime("thermal/finished.json", self.OLD_STAMP)

        result = terminal_state.derive(self.root, launched_at=self.LAUNCHED_AT)

        self.assertEqual(result["status"], terminal_state.STATUS_RUNNING)
        self.assertIsNone(result["exit_code"])
        self.assertIsNone(result["pause_increment"])
        self.assertIsNone(result["stopped_at_epoch"])
        self.assertTrue(
            any("predates launched_at, ignored" in e for e in result["evidence"])
        )
        self.assertTrue(any(self.LAUNCHED_AT in e for e in result["evidence"]))

    def test_fresh_marker_after_launch_keeps_paused(self) -> None:
        fresh = datetime.datetime.fromisoformat(self.LAUNCHED_AT) + datetime.timedelta(
            minutes=5
        )
        self._write_marker("wrapper exit 10 (source: child)")
        self._write_finished(10, finished_at=fresh.isoformat())
        self._set_mtime("supervisor.exit.txt", fresh)
        self._set_mtime("thermal/finished.json", fresh)

        result = terminal_state.derive(self.root, launched_at=self.LAUNCHED_AT)

        self.assertEqual(result["status"], terminal_state.STATUS_PAUSED)
        self.assertEqual(result["exit_code"], 10)
        self.assertEqual(result["exit_source"], "child")
        self.assertEqual(result["pause_increment"], 1)

    def test_launched_at_none_keeps_plain_derivation(self) -> None:
        self._write_marker("wrapper exit 10 (source: child)")
        self._write_finished(10)

        result = terminal_state.derive(self.root)

        self.assertEqual(result["status"], terminal_state.STATUS_PAUSED)
        self.assertTrue(any("launched_at=None" in e for e in result["evidence"]))

    def test_mtime_finished_at_conflict_uses_earlier_stamp(self) -> None:
        self._write_finished(10, finished_at="2026-12-06T12:30:00+08:00")
        self._set_mtime("thermal/finished.json", self.OLD_STAMP)

        result = terminal_state.derive(self.root, launched_at=self.LAUNCHED_AT)

        self.assertEqual(result["status"], terminal_state.STATUS_RUNNING)
        conflict = next(e for e in result["evidence"] if "disagree on freshness" in e)
        self.assertIn("03:23:22", conflict)
        self.assertIn("12:30:00", conflict)
        self.assertTrue(
            any("predates launched_at, ignored" in e for e in result["evidence"])
        )


if __name__ == "__main__":
    unittest.main()
