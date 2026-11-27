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


class CooldownTests(unittest.TestCase):
    def run_sequence(self, temperatures, timeout=3600.0):
        clock = FakeClock()
        readings = iter(temperatures)

        def sample(_smi):
            return {"temperature_c": next(readings)}

        result = thermal.wait_for_cooldown(
            "fake-smi",
            threshold_c=55.0,
            interval_s=60.0,
            timeout_s=timeout,
            sampler=sample,
            sleeper=clock.sleep,
            clock=clock.monotonic,
        )
        return result, clock

    def test_immediate_pass_below_threshold(self):
        result, clock = self.run_sequence([54.9])
        self.assertTrue(result["passed"])
        self.assertEqual(result["wait_s"], 0.0)
        self.assertEqual(clock.sleeps, [])

    def test_exact_threshold_waits_and_polls_every_minute(self):
        result, clock = self.run_sequence([55.0, 55.0, 54.9])
        self.assertTrue(result["passed"])
        self.assertEqual(result["wait_s"], 120.0)
        self.assertEqual(clock.sleeps, [60.0, 60.0])
        self.assertEqual(
            [sample["t_s"] for sample in result["samples"]], [0.0, 60.0, 120.0]
        )

    def test_timeout_returns_closed_without_success(self):
        clock = FakeClock()

        def hot(_smi):
            return {"temperature_c": 70.0}

        result = thermal.wait_for_cooldown(
            "fake-smi",
            threshold_c=55.0,
            interval_s=60.0,
            timeout_s=120.0,
            sampler=hot,
            sleeper=clock.sleep,
            clock=clock.monotonic,
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["wait_s"], 120.0)
        self.assertEqual(len(result["samples"]), 3)
        self.assertEqual(clock.sleeps, [60.0, 60.0])

    def test_invalid_temperature_fails_closed(self):
        with self.assertRaises(RuntimeError):
            thermal.wait_for_cooldown(
                None,
                sampler=lambda _smi: None,
                sleeper=lambda _seconds: None,
            )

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

    def test_child_failure_still_releases_clock(self):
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
                patch.object(thermal, "run_clock_command") as clock_command,
                patch.object(thermal.subprocess, "Popen", return_value=Child()),
            ):
                exit_code = thermal.main()
            self.assertEqual(exit_code, 7)
            self.assertEqual(
                [call.args[1:] for call in clock_command.call_args_list],
                [("-lgc", "1950,1950"), ("-rgc",)],
            )
            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(record["clock_lock"]["acquired"])
            self.assertTrue(record["clock_lock"]["released"])


if __name__ == "__main__":
    unittest.main()
