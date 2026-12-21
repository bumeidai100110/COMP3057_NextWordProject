"""Unit tests for the training thermal wrapper; no GPU or training required."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "gpu_thermal_log.py"
SPEC = importlib.util.spec_from_file_location("gpu_thermal_log", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
thermal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(thermal)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _ready_sample(temp: float = 50.0, util: float = 0.0, mem: float = 100.0,
                  power: float = 10.0) -> dict:
    return {
        "temperature_c": temp,
        "utilisation_pct": util,
        "memory_mib": mem,
        "power_w": power,
        "clock_mhz": 1900,
    }


class CooldownTests(unittest.TestCase):
    def run_sequence(self, samples, timeout=3600.0, required=3):
        clock = FakeClock()
        readings = iter(samples)

        def sample(_smi):
            return next(readings, None)

        result = thermal.wait_for_cooldown(
            "fake-smi",
            threshold_c=55.0,
            interval_s=60.0,
            timeout_s=timeout,
            sampler=sample,
            sleeper=clock.sleep,
            clock=clock.monotonic,
            required_samples=required,
        )
        return result, clock

    def test_immediate_pass_on_three_consecutive_cool_samples(self):
        result, clock = self.run_sequence([_ready_sample(), _ready_sample(), _ready_sample()])
        self.assertTrue(result["passed"])
        self.assertEqual(result["wait_s"], 120.0)
        self.assertEqual(clock.sleeps, [60.0, 60.0])

    def test_exact_threshold_waits_until_three_consecutive_cool(self):
        result, clock = self.run_sequence(
            [_ready_sample(55.0), _ready_sample(54.9), _ready_sample(54.9), _ready_sample(54.9)]
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["wait_s"], 180.0)
        self.assertEqual(clock.sleeps, [60.0, 60.0, 60.0])
        self.assertEqual(
            [sample["t_s"] for sample in result["samples"]], [0.0, 60.0, 120.0, 180.0]
        )

    def test_timeout_returns_closed_without_success(self):
        result, clock = self.run_sequence([_ready_sample(70.0)], timeout=120.0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["wait_s"], 120.0)
        self.assertEqual(len(result["samples"]), 3)
        self.assertEqual(clock.sleeps, [60.0, 60.0])

    def test_high_utilisation_does_not_block_cooldown(self):
        result, _ = self.run_sequence(
            [_ready_sample(50.0, util=90.0), _ready_sample(50.0, util=90.0),
             _ready_sample(50.0, util=90.0)]
        )
        self.assertTrue(result["passed"])

    def test_high_memory_does_not_block_cooldown(self):
        result, _ = self.run_sequence(
            [_ready_sample(50.0, mem=2000.0), _ready_sample(50.0, mem=2000.0),
             _ready_sample(50.0, mem=2000.0)]
        )
        self.assertTrue(result["passed"])

    def test_high_power_draw_does_not_block_cooldown(self):
        result, _ = self.run_sequence(
            [_ready_sample(50.0, power=70.0), _ready_sample(50.0, power=70.0),
             _ready_sample(50.0, power=70.0)]
        )
        self.assertTrue(result["passed"])

    def test_two_consecutive_cool_samples_are_not_enough(self):
        result, _ = self.run_sequence(
            [_ready_sample(), _ready_sample()], timeout=60.0, required=3
        )
        self.assertFalse(result["passed"])

    def test_invalid_temperature_resets_counter_and_does_not_raise(self):
        samples = [_ready_sample(), _ready_sample(), None, _ready_sample(),
                   _ready_sample(), _ready_sample()]
        result, _ = self.run_sequence(samples)
        self.assertTrue(result["passed"])
        self.assertIsNone(result["samples"][2]["sample"]["temperature_c"])
        self.assertFalse(result["samples"][2]["ready"])
        # The None sample broke the consecutive run: the pass needs the third
        # cool sample after it, not the second.
        self.assertEqual(len(result["samples"]), 6)

    def test_warm_temperature_keeps_waiting_despite_clean_telemetry(self):
        result, _ = self.run_sequence(
            [_ready_sample(70.0, util=0.0, mem=100.0, power=7.5)], timeout=60.0
        )
        self.assertFalse(result["passed"])
        self.assertFalse(result["samples"][0]["ready"])

    def test_main_does_not_start_child_after_timeout(self):
        cooldown = {
            "threshold_c": 55.0,
            "interval_s": 60.0,
            "timeout_s": 3600.0,
            "wait_s": 3600.0,
            "passed": False,
            "samples": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "cooldown.json"
            argv = [
                str(MODULE_PATH),
                "--out",
                str(output),
                "--",
                "fake-training-command",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(thermal, "resolve_nvidia_smi", return_value="fake-smi"),
                patch.object(thermal, "wait_for_cooldown", return_value=cooldown),
                patch.object(thermal, "run_clock_command") as clock_command,
                patch.object(thermal.subprocess, "Popen") as popen,
            ):
                exit_code = thermal.main()
            self.assertEqual(exit_code, 125)
            popen.assert_not_called()
            clock_command.assert_not_called()
            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(record["exit_code"], 125)
            self.assertFalse(record["cooldown"]["passed"])
            self.assertIn("not started", record["warning"])

    def test_unlocked_record_issues_no_clock_command(self):
        cooldown = {"passed": True, "wait_s": 0.0, "samples": []}

        class Child:
            def poll(self):
                return 7

            def wait(self):
                return 7

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "clock.json"
            argv = [
                str(MODULE_PATH),
                "--out",
                str(output),
                "--",
                "fake-training-command",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(thermal, "resolve_nvidia_smi", return_value="fake-smi"),
                patch.object(thermal, "wait_for_cooldown", return_value=cooldown),
                patch.object(thermal, "read_gpu", return_value={"temperature_c": 50.0}),
                patch.object(thermal, "read_power_limit", return_value={
                    "requested_w": 175.0, "current_w": None, "limit_w": None,
                    "delta_pct": None,
                    "within_tolerance": None, "status": "unknown",
                    "source": thermal.POWER_LIMIT_SOURCE, "sampled_at": None,
                }),
                patch.object(thermal, "run_clock_command") as clock_command,
                patch.object(thermal.subprocess, "Popen", return_value=Child()),
            ):
                exit_code = thermal.main()
            self.assertEqual(exit_code, 7)
            clock_command.assert_not_called()
            record = json.loads(output.read_text(encoding="utf-8"))
            lock = record["clock_lock"]
            self.assertFalse(lock["enabled"])
            self.assertIsNone(lock["requested_mhz"])
            self.assertIsNone(lock["acquired"])
            self.assertIsNone(lock["released"])
            self.assertEqual(lock["ladder"], thermal.LOCK_LADDER_RETIRED)


if __name__ == "__main__":
    unittest.main()
