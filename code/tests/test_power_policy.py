"""Tests for the Windows standby-idle probe and the standby event counter."""

from __future__ import annotations

import datetime
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
for path in (_CODE_DIR, _TOOLS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import power_policy  # noqa: E402
import standby_events  # noqa: E402

#: Actual powercfg block shape on a localized host: the min/max/increment lines
#: precede the two current-index lines and must not be mistaken for them.
POWERCFG_RAW = """电源方案 GUID: 64a64f24-65b9-4b56-befd-5ec1eaced9b3  (Silent)
  子组 GUID: 238c9fa8-0aad-41ed-83f4-97be242c8f20  (睡眠)
    电源设置 GUID: 29f6c1db-86da-48c5-9fdb-f2b67b1f44da  (在此时间后睡眠)
      最小可能的设置: 0x00000000
      最大可能的设置: 0xffffffff
      可能的设置增量: 0x00000001
    当前交流电源设置索引: 0x00000000
    当前直流电源设置索引: 0x00000000
"""

POWERCFG_RAW_ENABLED = POWERCFG_RAW.replace(
    "当前交流电源设置索引: 0x00000000", "当前交流电源设置索引: 0x0000012c"
).replace(
    "当前直流电源设置索引: 0x00000000", "当前直流电源设置索引: 0x000000b4"
)


class PowercfgParseTests(unittest.TestCase):
    def test_ignores_min_max_increment_lines(self):
        self.assertEqual(power_policy._powercfg_timeouts(POWERCFG_RAW), (0, 0))

    def test_reads_nonzero_timeouts(self):
        self.assertEqual(
            power_policy._powercfg_timeouts(POWERCFG_RAW_ENABLED), (300, 180)
        )

    def test_short_output_returns_none(self):
        self.assertIsNone(power_policy._powercfg_timeouts("0x00000000"))

    def test_non_utf8_powercfg_bytes_decode_without_raise(self):
        # A detached CP936 console emits GBK bytes; 0xB5/0xBD are not valid
        # UTF-8. The reader must decode with errors="replace" and still extract
        # the hex current-index payload instead of crashing the reader thread.
        stdout = (
            "label \xb5\xbd current ac 0x00000000\n"
            "current dc 0x0000012c\n"
        ).encode("latin-1")
        completed = subprocess.CompletedProcess([], 0, stdout=stdout, stderr=b"")
        with mock.patch.object(power_policy.subprocess, "run", return_value=completed):
            text = power_policy._powercfg_text("subgroup", "setting")
        self.assertIsInstance(text, str)
        self.assertEqual(power_policy._powercfg_timeouts(text), (0, 300))


class CheckStandbyTests(unittest.TestCase):
    def test_non_windows_skips_ok(self):
        with mock.patch.object(power_policy, "is_windows", return_value=False):
            ok, detail = power_policy.check_standby_disabled()
        self.assertTrue(ok)
        self.assertIn("skipped", detail)

    def test_disabled_passes(self):
        policy = power_policy.SleepPolicy(0, 0, "test", "")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_standby_idle", return_value=policy)
        ):
            ok, detail = power_policy.check_standby_disabled()
        self.assertTrue(ok)
        self.assertIn("disabled", detail)

    def test_enabled_fails(self):
        policy = power_policy.SleepPolicy(300, 180, "test", "")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_standby_idle", return_value=policy)
        ):
            ok, detail = power_policy.check_standby_disabled()
        self.assertFalse(ok)
        self.assertIn("Modern Standby", detail)

    def test_probe_error_fails_closed(self):
        boom = mock.patch.object(
            power_policy, "probe_standby_idle", side_effect=RuntimeError("boom")
        )
        with mock.patch.object(power_policy, "is_windows", return_value=True), boom:
            ok, detail = power_policy.check_standby_disabled()
        self.assertFalse(ok)
        self.assertIn("boom", detail)


class CheckDisplayTests(unittest.TestCase):
    def test_non_windows_skips_ok(self):
        with mock.patch.object(power_policy, "is_windows", return_value=False):
            ok, detail = power_policy.check_display_on_required()
        self.assertTrue(ok)
        self.assertIn("skipped", detail)

    def test_disabled_passes(self):
        policy = power_policy.SleepPolicy(0, 0, "test", "", label="videoidle")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_display_idle", return_value=policy)
        ):
            ok, detail = power_policy.check_display_on_required()
        self.assertTrue(ok)
        self.assertIn("videoidle", detail)

    def test_enabled_fails(self):
        policy = power_policy.SleepPolicy(300, 180, "test", "", label="videoidle")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_display_idle", return_value=policy)
        ):
            ok, detail = power_policy.check_display_on_required()
        self.assertFalse(ok)
        self.assertIn("VIDEOIDLE", detail)
        self.assertIn("ac=300s", detail)
        self.assertIn("dc=180s", detail)

    def test_probe_error_fails_closed(self):
        boom = mock.patch.object(
            power_policy, "probe_display_idle", side_effect=RuntimeError("boom")
        )
        with mock.patch.object(power_policy, "is_windows", return_value=True), boom:
            ok, detail = power_policy.check_display_on_required()
        self.assertFalse(ok)
        self.assertIn("boom", detail)


class CheckScreensaverTests(unittest.TestCase):
    def test_active_nonzero_fails(self):
        policy = power_policy.ScreensaverPolicy(1, 60, "test")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_screensaver", return_value=policy)
        ):
            ok, detail = power_policy.check_screensaver_disabled()
        self.assertFalse(ok)
        self.assertIn("active=1", detail)
        self.assertIn("timeout=60s", detail)

    def test_disabled_passes(self):
        policy = power_policy.ScreensaverPolicy(0, 0, "test")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_screensaver", return_value=policy)
        ):
            ok, detail = power_policy.check_screensaver_disabled()
        self.assertTrue(ok)
        self.assertIn("disabled", detail)

    def test_probe_error_fails_closed(self):
        boom = mock.patch.object(
            power_policy, "probe_screensaver", side_effect=RuntimeError("boom")
        )
        with mock.patch.object(power_policy, "is_windows", return_value=True), boom:
            ok, detail = power_policy.check_screensaver_disabled()
        self.assertFalse(ok)
        self.assertIn("boom", detail)


class CheckLidTests(unittest.TestCase):
    def test_lid_ac_enabled_fails(self):
        policy = power_policy.SleepPolicy(1, 0, "test", "", label="lidaction")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_lid_action", return_value=policy)
        ):
            ok, detail = power_policy.check_lid_action_none()
        self.assertFalse(ok)
        self.assertIn("ac=1s", detail)
        self.assertIn("LIDACTION", detail)

    def test_lid_dc_enabled_fails(self):
        policy = power_policy.SleepPolicy(0, 2, "test", "", label="lidaction")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_lid_action", return_value=policy)
        ):
            ok, detail = power_policy.check_lid_action_none()
        self.assertFalse(ok)
        self.assertIn("dc=2s", detail)

    def test_lid_disabled_passes(self):
        policy = power_policy.SleepPolicy(0, 0, "test", "", label="lidaction")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_lid_action", return_value=policy)
        ):
            ok, detail = power_policy.check_lid_action_none()
        self.assertTrue(ok)
        self.assertIn("lidaction=disabled", detail)


class LidMismatchTests(unittest.TestCase):
    def _strict_patches(self, raw: str):
        return (
            mock.patch.object(power_policy, "is_windows", return_value=True),
            mock.patch.object(power_policy, "_powercfg_text", return_value=raw),
            mock.patch.object(power_policy, "_active_scheme_guid", return_value="guid"),
            mock.patch.object(power_policy, "_registry_timeouts", return_value=(0, 0)),
        )

    def test_registry_powercfg_mismatch_raises(self):
        patches = self._strict_patches(POWERCFG_RAW_ENABLED)
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        with self.assertRaises(RuntimeError):
            power_policy.probe_lid_action()

    def test_unparsable_powercfg_strict_raises(self):
        patches = self._strict_patches("garbage without hex indexes")
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        with self.assertRaises(RuntimeError):
            power_policy.probe_lid_action()


class CheckHibernateTests(unittest.TestCase):
    def test_enabled_fails(self):
        policy = power_policy.SleepPolicy(300, 180, "test", "", label="hibernateidle")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_hibernate_idle", return_value=policy)
        ):
            ok, detail = power_policy.check_hibernate_idle_disabled()
        self.assertFalse(ok)
        self.assertIn("ac=300s", detail)
        self.assertIn("dc=180s", detail)

    def test_disabled_passes(self):
        policy = power_policy.SleepPolicy(0, 0, "test", "", label="hibernateidle")
        with mock.patch.object(power_policy, "is_windows", return_value=True), (
            mock.patch.object(power_policy, "probe_hibernate_idle", return_value=policy)
        ):
            ok, detail = power_policy.check_hibernate_idle_disabled()
        self.assertTrue(ok)
        self.assertIn("hibernateidle=disabled", detail)


class DisplayMismatchTests(unittest.TestCase):
    def test_registry_powercfg_mismatch_raises(self):
        patches = (
            mock.patch.object(power_policy, "is_windows", return_value=True),
            mock.patch.object(power_policy, "_powercfg_text", return_value=POWERCFG_RAW_ENABLED),
            mock.patch.object(power_policy, "_active_scheme_guid", return_value="guid"),
            mock.patch.object(power_policy, "_registry_timeouts", return_value=(0, 0)),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        with self.assertRaises(RuntimeError):
            power_policy.probe_display_idle()


class MismatchTests(unittest.TestCase):
    def test_registry_powercfg_mismatch_raises(self):
        patches = (
            mock.patch.object(power_policy, "is_windows", return_value=True),
            mock.patch.object(power_policy, "_powercfg_text", return_value=POWERCFG_RAW_ENABLED),
            mock.patch.object(power_policy, "_active_scheme_guid", return_value="guid"),
            mock.patch.object(power_policy, "_registry_timeouts", return_value=(0, 0)),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        with self.assertRaises(RuntimeError):
            power_policy.probe_standby_idle()


class StandbyCounterTests(unittest.TestCase):
    def test_count_reads_last_numeric_line(self):
        completed = mock.Mock(stdout="noise\n0\n", stderr="")
        with mock.patch.object(standby_events.subprocess, "run", return_value=completed):
            count = standby_events.count_events(
                datetime.datetime(2026, 12, 4, 15, 53),
                datetime.datetime(2026, 12, 4, 16, 30),
            )
        self.assertEqual(count, 0)

    def test_count_returns_zero_without_numeric_output(self):
        completed = mock.Mock(stdout="", stderr="no events")
        with mock.patch.object(standby_events.subprocess, "run", return_value=completed):
            self.assertEqual(
                standby_events.count_events(
                    datetime.datetime(2026, 12, 4, 15, 0),
                    datetime.datetime(2026, 12, 4, 16, 0),
                ),
                0,
            )

    def test_window_report_fields(self):
        with mock.patch.object(standby_events, "count_events", side_effect=[42, 41]):
            report = standby_events.window_report(
                datetime.datetime(2026, 12, 4, 15, 53),
                datetime.datetime(2026, 12, 4, 16, 10),
            )
        self.assertEqual(report["standby_events"], 42)
        self.assertEqual(report["standby_resumes"], 41)
        self.assertEqual(report["standby_open_at_end"], 1)


if __name__ == "__main__":
    unittest.main()
