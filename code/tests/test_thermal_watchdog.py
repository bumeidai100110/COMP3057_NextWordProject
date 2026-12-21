"""Tests for the in-run tiered thermal watchdog in gpu_thermal_log.

Covers the required negative and positive cases:

  * three consecutive CRIT readings trigger a graceful stop, write the
    epoch-boundary sentinel, terminate after the grace window, and release the
    clock via ``-rgc``;
  * a single CRIT that then falls back does NOT trigger (debounce);
  * the WARN tier records a state but does not intervene;
  * the strike counter resets after a recovery reading;
  * tier classification respects the configured boundaries.

No GPU or real corpus is touched; the child process is a fake and the sampler
is injected.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import gpu_thermal_log  # noqa: E402


def _args(**overrides: object) -> Namespace:
    base = {
        "thermal_warn_c": 78.0,
        "thermal_crit_c": 83.0,
        "thermal_crit_strikes": 3,
        "thermal_crit_window": 6,
        "thermal_crit_hits": 3,
        "thermal_grace_s": 0.2,
        "interval": 0.01,
        "train_log": "",
    }
    base.update(overrides)
    return Namespace(**base)  # type: ignore[arg-type]


class FakeChild:
    """Minimal stand-in for a subprocess.Popen training child."""

    def __init__(self) -> None:
        self.pid = 12345
        self.terminated = False
        self.polls = 0

    def poll(self):
        self.polls += 1
        return None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self) -> int:
        return 0


class ClassificationTests(unittest.TestCase):
    def test_tier_boundaries(self) -> None:
        self.assertEqual(gpu_thermal_log.classify_temperature(77.0, 78.0, 83.0), "ok")
        self.assertEqual(gpu_thermal_log.classify_temperature(78.0, 78.0, 83.0), "warn")
        self.assertEqual(gpu_thermal_log.classify_temperature(82.9, 78.0, 83.0), "warn")
        self.assertEqual(gpu_thermal_log.classify_temperature(83.0, 78.0, 83.0), "crit")
        self.assertEqual(gpu_thermal_log.classify_temperature(None, 78.0, 83.0), "unknown")

    def test_strike_counter_resets_on_recovery(self) -> None:
        state, strikes, action = gpu_thermal_log.thermal_step(
            {"temperature_c": 84.0}, 0, 78.0, 83.0, 3
        )
        self.assertEqual((state, strikes, action), ("crit", 1, "crit-strike"))
        state, strikes, action = gpu_thermal_log.thermal_step(
            {"temperature_c": 70.0}, strikes, 78.0, 83.0, 3
        )
        self.assertEqual((state, strikes, action), ("ok", 0, "none"))

    def test_graceful_stop_after_third_consecutive_crit(self) -> None:
        strikes = 0
        for _ in range(2):
            _, strikes, action = gpu_thermal_log.thermal_step(
                {"temperature_c": 84.0}, strikes, 78.0, 83.0, 3
            )
            self.assertEqual(action, "crit-strike")
        _, strikes, action = gpu_thermal_log.thermal_step(
            {"temperature_c": 84.0}, strikes, 78.0, 83.0, 3
        )
        self.assertEqual(action, "graceful-stop")


class WatchdogLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.sentinel_dir = self.tmp / "thermal"
        self.sentinel_dir.mkdir()
        self.audit_dir = self.tmp / "logs"
        self.patches = [
            mock.patch.object(gpu_thermal_log, "AUDIT_DIR", self.audit_dir),
            mock.patch.object(gpu_thermal_log, "THERMAL_SENTINEL", self.tmp / "stop.flag"),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in self.patches:
            patch.stop()
        self._tmp.cleanup()

    def test_three_crit_triggers_graceful_stop_then_terminate(self) -> None:
        child = FakeChild()
        sample = {"temperature_c": 84.0, "power_w": 70.0, "clock_mhz": 1950.0}

        def fake_smi(_smi):
            return sample

        with mock.patch.object(gpu_thermal_log, "read_gpu", side_effect=fake_smi):
            events, grace = gpu_thermal_log._watch_child(
                child, None, _args(), self.sentinel_dir, 0.0, []
            )

        self.assertTrue(grace)
        # Sentinel written before any forced kill.
        self.assertTrue(self.tmp.joinpath("stop.flag").exists())
        # Child did not exit inside the grace window, so it was terminated.
        self.assertTrue(child.terminated)
        self.assertTrue(any(e["state"] == "terminated" for e in events))

        # Clock release evidence: the main finally calls release_clock -> -rgc.
        with mock.patch.object(gpu_thermal_log, "run_clock_command") as runner:
            gpu_thermal_log.release_clock(None)
            runner.assert_called_once_with(None, "-rgc")

    def test_single_crit_then_recovery_does_not_trigger(self) -> None:
        child = FakeChild()
        readings = iter([84.0, 70.0, 70.0])

        def fake_smi(_smi):
            return {"temperature_c": next(readings), "power_w": 20.0, "clock_mhz": 300.0}

        # Exit the loop after the third poll so the debounce path is exercised.
        original_poll = child.poll
        polls = {"n": 0}

        def flaky_poll():
            polls["n"] += 1
            return 0 if polls["n"] >= 3 else None

        child.poll = flaky_poll

        with mock.patch.object(gpu_thermal_log, "read_gpu", side_effect=fake_smi):
            events, grace = gpu_thermal_log._watch_child(
                child, None, _args(), self.sentinel_dir, 0.0, []
            )

        self.assertFalse(grace)
        self.assertFalse(self.tmp.joinpath("stop.flag").exists())
        self.assertFalse(child.terminated)
        self.assertFalse(any(e["state"] == "terminated" for e in events))

    def test_warn_tier_does_not_intervene(self) -> None:
        child = FakeChild()
        readings = iter([78.0, 79.0])

        def fake_smi(_smi):
            return {"temperature_c": next(readings), "power_w": 20.0, "clock_mhz": 300.0}

        polls = {"n": 0}

        def flaky_poll():
            polls["n"] += 1
            return 0 if polls["n"] >= 2 else None

        child.poll = flaky_poll

        with mock.patch.object(gpu_thermal_log, "read_gpu", side_effect=fake_smi):
            events, grace = gpu_thermal_log._watch_child(
                child, None, _args(), self.sentinel_dir, 0.0, []
            )

        self.assertFalse(grace)
        self.assertFalse(child.terminated)
        self.assertTrue(any(e["state"] == "warn" for e in events))

    def test_audit_line_records_readings(self) -> None:
        gpu_thermal_log.audit_thermal(
            "warn", {"temperature_c": 78.0, "power_w": 30.0, "clock_mhz": 1950.0}, ""
        )
        log = next(self.audit_dir.glob("thermal-*.txt"))
        line = log.read_text(encoding="utf-8").strip()
        self.assertIn("action=warn", line)
        self.assertIn("temp_c=78.0", line)
        self.assertIn("clock_mhz=1950.0", line)


if __name__ == "__main__":
    unittest.main()
