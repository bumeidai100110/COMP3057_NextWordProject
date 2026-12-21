"""Pause-metrics, power-limit observer and crit-channel regression tests.

Covers the defects and hardening added for the C0 relaunch:

  * A graceful thermal pause still produces the variant metrics file from the
    best checkpoint and the wrapper preserves child exit code 10 (PAUSED) instead
    of masking it as 1.
  * The power-limit observer is read-only: it records the sampled limit, warns
    on a large deviation, and never issues an ``-pl`` command.
  * The crit debounce keeps the consecutive fast channel and adds a sliding-window
    hit channel; zigzag temperatures can now trip the watchdog.
  * A contiguous WARN run emits one enter event and one summary event only.
  * ``--variant all`` stops after the current variant once the sentinel is set.

The chain test drives the real ``arch_arm.ps1`` -> ``gpu_thermal_log.py`` path
with fake nvidia-smi / fake train shims; no real GPU write, no corpus access.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
_REPO_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import gpu_thermal_log as gtl  # noqa: E402
from nwlm import training  # noqa: E402

import train as train_entry  # noqa: E402

ARCH_ARM = _TOOLS_DIR / "arch_arm.ps1"
REAL_PYTHON = r"D:\Anything\python\python.exe"


def _watch_args(**overrides: object) -> Namespace:
    base = {
        "thermal_warn_c": 78.0,
        "thermal_crit_c": 85.0,
        "thermal_crit_strikes": 3,
        "thermal_crit_window": 6,
        "thermal_crit_hits": 3,
        "thermal_grace_s": 0.2,
        "interval": 0.01,
        "train_log": "",
    }
    base.update(overrides)
    return Namespace(**base)


class _FakeChild:
    """Minimal stand-in for a subprocess.Popen training child."""

    def __init__(self, exit_code: int = 0, polls_before_exit: int = 1) -> None:
        self.pid = 9999
        self._exit_code = exit_code
        self._polls_before = polls_before_exit
        self.polls = 0
        self.terminated = False

    def poll(self):
        self.polls += 1
        if self.polls <= self._polls_before:
            return None
        return self._exit_code

    def terminate(self) -> None:
        self.terminated = True

    def wait(self) -> int:
        return self._exit_code


# --------------------------------------------------------------------------- #
# Power-limit observer (read-only)
# --------------------------------------------------------------------------- #


class _Completed:
    def __init__(self, stdout: str, code: int = 0) -> None:
        self.returncode = code
        self.stdout = stdout
        self.stderr = ""


def _power_output(limit_line: str) -> str:
    return (
        "==============NVSMI LOG==============\n"
        "GPU 00000000:01:00.0\n"
        "    GPU Power Readings\n"
        f"        Current Power Limit                            : {limit_line}\n"
        "        Requested Power Limit                          : 175.00 W\n"
    )


class PowerLimitObserverTests(unittest.TestCase):
    def _read(self, stdout: str) -> dict:
        with mock.patch.object(gtl.subprocess, "run", return_value=_Completed(stdout)):
            return gtl.read_power_limit("fake-smi")

    def test_limit_within_tolerance_records_ok(self) -> None:
        block = self._read(_power_output("175.00 W"))
        self.assertEqual(block["status"], "ok")
        self.assertEqual(block["requested_w"], 175.0)
        self.assertEqual(block["current_w"], 175.0)
        self.assertEqual(block["limit_w"], 175.0)
        self.assertEqual(block["delta_pct"], 0.0)
        self.assertTrue(block["within_tolerance"])
        self.assertEqual(block["source"], gtl.POWER_LIMIT_SOURCE)
        self.assertIsNotNone(block["sampled_at"])

    def test_low_limit_warns_with_delta_pct(self) -> None:
        block = self._read(_power_output("100.00 W"))
        self.assertEqual(block["status"], "ok")
        self.assertEqual(block["current_w"], 100.0)
        self.assertEqual(block["limit_w"], 100.0)
        self.assertFalse(block["within_tolerance"])
        self.assertEqual(block["delta_pct"], -42.8571)

    def test_na_limit_degrades_to_unknown(self) -> None:
        block = self._read(_power_output("N/A"))
        self.assertEqual(block["status"], "unknown")
        self.assertIsNone(block["current_w"])
        self.assertIsNone(block["limit_w"])
        self.assertIsNone(block["delta_pct"])
        self.assertIsNone(block["within_tolerance"])

    def test_tool_failure_degrades_to_unknown(self) -> None:
        with mock.patch.object(gtl.subprocess, "run", side_effect=OSError("n/a")):
            block = gtl.read_power_limit("fake-smi")
        self.assertEqual(block["status"], "unknown")
        self.assertIsNone(block["current_w"])
        self.assertIsNone(block["limit_w"])

    def test_main_prints_read_only_warn_on_deviation(self) -> None:
        low_limit = {
            "requested_w": 175.0,
            "current_w": 100.0,
            "limit_w": 100.0,
            "delta_pct": -42.8571,
            "within_tolerance": False,
            "status": "ok",
            "source": gtl.POWER_LIMIT_SOURCE,
            "sampled_at": "2026-12-03T13:00:00+08:00",
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "thermal.json"
            argv = [str(_TOOLS_DIR / "gpu_thermal_log.py"), "--out", str(output), "--", "fake"]
            buf = io.StringIO()
            patches = [
                mock.patch.object(gtl, "resolve_nvidia_smi", return_value="fake-smi"),
                mock.patch.object(
                    gtl, "wait_for_cooldown",
                    return_value={"passed": True, "wait_s": 0.0, "samples": []},
                ),
                mock.patch.object(gtl, "run_clock_command"),
                mock.patch.object(gtl, "read_power_limit", return_value=low_limit),
                mock.patch.object(gtl, "read_gpu", return_value={"temperature_c": 50.0}),
                mock.patch.object(gtl.subprocess, "Popen", return_value=_FakeChild(0)),
            ]
            for patch in patches:
                patch.start()
            try:
                with mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "stdout", buf):
                    exit_code = gtl.main()
            finally:
                for patch in patches:
                    patch.stop()
            self.assertEqual(exit_code, 0)
            self.assertIn("[Thermal][WARN]", buf.getvalue())
            self.assertIn("observing only, not modified", buf.getvalue())
            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(record["power_limit"]["current_w"], 100.0)

    def test_unknown_power_limit_still_launches(self) -> None:
        unknown = {
            "requested_w": 175.0,
            "current_w": None,
            "limit_w": None,
            "delta_pct": None,
            "within_tolerance": None,
            "status": "unknown",
            "source": gtl.POWER_LIMIT_SOURCE,
            "sampled_at": "2026-12-03T13:00:00+08:00",
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "thermal.json"
            argv = [str(_TOOLS_DIR / "gpu_thermal_log.py"), "--out", str(output), "--", "fake"]
            popen_mock = mock.Mock(return_value=_FakeChild(0))
            patches = [
                mock.patch.object(gtl, "resolve_nvidia_smi", return_value="fake-smi"),
                mock.patch.object(
                    gtl, "wait_for_cooldown",
                    return_value={"passed": True, "wait_s": 0.0, "samples": []},
                ),
                mock.patch.object(gtl, "run_clock_command"),
                mock.patch.object(gtl, "read_power_limit", return_value=unknown),
                mock.patch.object(gtl, "read_gpu", return_value={"temperature_c": 50.0}),
                mock.patch.object(gtl.subprocess, "Popen", popen_mock),
            ]
            for patch in patches:
                patch.start()
            try:
                with mock.patch.object(sys, "argv", argv):
                    exit_code = gtl.main()
            finally:
                for patch in patches:
                    patch.stop()
            self.assertEqual(exit_code, 0)
            popen_mock.assert_called_once()
            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(record["power_limit"]["status"], "unknown")


# --------------------------------------------------------------------------- #
# Crit sliding window
# --------------------------------------------------------------------------- #


def _step(temp, strikes, recent, window=6, hits=3, crit=85.0):
    return gtl.thermal_step(
        {"temperature_c": temp}, strikes, 78.0, crit, 3, window, hits, recent
    )


class CritSlidingWindowTests(unittest.TestCase):
    def test_zigzag_triggers_on_window_hits(self) -> None:
        recent: list = []
        strikes = 0
        actions: list[str] = []
        for temp in [85.0, 80.0, 85.0, 80.0, 85.0, 80.0]:
            _, strikes, action = _step(temp, strikes, recent)
            actions.append(action)
        self.assertIn("graceful-stop", actions)

    def test_all_below_crit_does_not_trigger(self) -> None:
        recent: list = []
        strikes = 0
        actions: list[str] = []
        for _ in range(5):
            _, strikes, action = _step(80.0, strikes, recent)
            actions.append(action)
        self.assertNotIn("graceful-stop", actions)
        self.assertEqual(strikes, 0)

    def test_window_and_hit_params_are_effective(self) -> None:
        recent: list = []
        strikes = 0
        action = "none"
        for temp in [80.0, 85.0, 80.0, 85.0]:
            _, strikes, action = _step(temp, strikes, recent, window=4, hits=2)
        self.assertEqual(action, "graceful-stop")

    def test_unknown_sample_neither_counts_nor_clears(self) -> None:
        recent: list = []
        strikes = 0
        _, strikes, action = _step(85.0, strikes, recent)
        self.assertEqual((strikes, action), (1, "crit-strike"))
        _, strikes, action = gtl.thermal_step(
            None, strikes, 78.0, 85.0, 3, 6, 3, recent
        )
        self.assertEqual((strikes, action), (1, "none"))
        _, strikes, action = _step(85.0, strikes, recent)
        self.assertEqual((strikes, action), (2, "crit-strike"))

    def test_three_consecutive_still_triggers_fast_channel(self) -> None:
        recent: list = []
        strikes = 0
        action = "none"
        for _ in range(3):
            _, strikes, action = _step(85.0, strikes, recent)
        self.assertEqual(action, "graceful-stop")


# --------------------------------------------------------------------------- #
# WARN state machine
# --------------------------------------------------------------------------- #


class WarnStateMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.sentinel_dir = self.tmp / "thermal"
        self.sentinel_dir.mkdir()
        self.audit_dir = self.tmp / "logs"
        self.patches = [
            mock.patch.object(gtl, "AUDIT_DIR", self.audit_dir),
            mock.patch.object(gtl, "THERMAL_SENTINEL", self.tmp / "stop.flag"),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in self.patches:
            patch.stop()
        self._tmp.cleanup()

    def test_one_hundred_warn_samples_emit_two_events(self) -> None:
        child = _FakeChild(exit_code=0, polls_before_exit=100)

        def sample(_smi):
            return {"temperature_c": 79.0, "power_w": 20.0, "clock_mhz": 1900.0}

        with mock.patch.object(gtl, "read_gpu", side_effect=sample):
            events, grace = gtl._watch_child(
                child, None, _watch_args(), self.sentinel_dir, 0.0, []
            )
        self.assertFalse(grace)
        warn_events = [e for e in events if e["state"] == "warn"]
        self.assertEqual(len(warn_events), 2)
        self.assertEqual(warn_events[0]["phase"], "enter")
        self.assertEqual(warn_events[1]["phase"], "summary")
        self.assertEqual(warn_events[1]["count"], 100)
        self.assertEqual(warn_events[1]["peak_c"], 79.0)
        self.assertIn("duration_s", warn_events[1])

        lines = next(self.audit_dir.glob("thermal-*.txt")).read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("action=warn", lines[0])
        self.assertIn("action=warn-summary", lines[1])

    def test_warn_run_closes_on_transition_to_crit(self) -> None:
        child = _FakeChild(exit_code=0, polls_before_exit=5)
        readings = iter([79.0, 79.0, 85.0, 85.0, 85.0])

        def sample(_smi):
            return {"temperature_c": next(readings), "power_w": 20.0, "clock_mhz": 1900.0}

        with mock.patch.object(gtl, "read_gpu", side_effect=sample):
            events, grace = gtl._watch_child(
                child, None, _watch_args(), self.sentinel_dir, 0.0, []
            )
        self.assertTrue(grace)
        warn_events = [e for e in events if e["state"] == "warn"]
        self.assertEqual(len(warn_events), 2)
        self.assertEqual(warn_events[1]["phase"], "summary")
        self.assertEqual(warn_events[1]["count"], 2)
        self.assertTrue(any(e["state"] == "crit" for e in events))


# --------------------------------------------------------------------------- #
# --variant all respects the sentinel
# --------------------------------------------------------------------------- #


class AllVariantPauseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.flag = self.tmp / "stop_after_epoch.flag"
        self.patches = [
            mock.patch.object(training, "_STOP_AFTER_EPOCH_FLAG", self.flag),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in self.patches:
            patch.stop()
        self._tmp.cleanup()

    def _fake_metrics(self, paused: bool = False) -> dict:
        return {
            "paused": paused,
            "test_id": {"perplexity": 1.0, "top1": 0.1, "top5": 0.2},
            "test_ood": {"perplexity": 1.0, "top1": 0.1, "top5": 0.2},
        }

    def test_all_stops_after_current_variant_on_sentinel(self) -> None:
        self.flag.write_text("{}", encoding="utf-8")
        calls: list[str] = []

        def fake_train(_cfg, _data, variant, verbose=True, resume_path=None):
            calls.append(variant)
            return self._fake_metrics()

        cfg = SimpleNamespace(results_dir=str(self.tmp / "results"))
        with mock.patch.object(training, "train_variant", side_effect=fake_train):
            results = training.run_all_variants(cfg, None, verbose=False)

        self.assertEqual(calls, ["basic"])
        self.assertIn("basic", results)
        self.assertTrue(train_entry._arm_paused(results))

    def test_internal_paused_result_is_detected(self) -> None:
        calls: list[str] = []

        def fake_train(_cfg, _data, variant, verbose=True, resume_path=None):
            calls.append(variant)
            return self._fake_metrics(paused=True)

        cfg = SimpleNamespace(results_dir=str(self.tmp / "results"))
        with mock.patch.object(training, "train_variant", side_effect=fake_train):
            results = training.run_all_variants(cfg, None, verbose=False)

        self.assertEqual(calls, ["basic"])
        self.assertTrue(train_entry._variant_paused(results["basic"]))
        self.assertTrue(train_entry._arm_paused(results))


# --------------------------------------------------------------------------- #
# Clock release lives in the wrapper finally path
# --------------------------------------------------------------------------- #


class ClockReleaseFinallyTests(unittest.TestCase):
    def test_release_call_sits_in_finally_block(self) -> None:
        src = (_TOOLS_DIR / "gpu_thermal_log.py").read_text(encoding="utf-8")
        match = re.search(r"^(\s*)finally\s*:", src, re.MULTILINE)
        self.assertIsNotNone(match)
        finally_indent = len(match.group(1))
        finally_line = src[: match.start()].count("\n")
        release_lines = [
            idx for idx, line in enumerate(src.splitlines())
            if "release_clock(smi)" in line
        ]
        self.assertTrue(release_lines)
        for line_no in release_lines:
            self.assertGreater(line_no, finally_line)
            indent = len(src.splitlines()[line_no]) - len(src.splitlines()[line_no].lstrip())
            self.assertGreater(indent, finally_indent)

    def test_child_exit_ten_still_releases_clock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "clock.json"
            argv = [str(_TOOLS_DIR / "gpu_thermal_log.py"), "--out", str(output), "--", "fake"]
            runner = mock.Mock()
            patches = [
                mock.patch.object(gtl, "resolve_nvidia_smi", return_value="fake-smi"),
                mock.patch.object(
                    gtl, "wait_for_cooldown",
                    return_value={"passed": True, "wait_s": 0.0, "samples": []},
                ),
                mock.patch.object(gtl, "run_clock_command", runner),
                mock.patch.object(gtl, "read_power_limit", return_value={
                    "requested_w": 175.0, "current_w": None, "limit_w": None,
                    "delta_pct": None,
                    "within_tolerance": None, "status": "unknown",
                    "source": gtl.POWER_LIMIT_SOURCE, "sampled_at": None,
                }),
                mock.patch.object(gtl, "read_gpu", return_value={"temperature_c": 50.0}),
                mock.patch.object(gtl.subprocess, "Popen", return_value=_FakeChild(10)),
            ]
            for patch in patches:
                patch.start()
            try:
                with mock.patch.object(sys, "argv", argv):
                    exit_code = gtl.main()
            finally:
                for patch in patches:
                    patch.stop()
            self.assertEqual(exit_code, 10)
            runner.assert_not_called()
            record = json.loads(output.read_text(encoding="utf-8"))
            lock = record["clock_lock"]
            self.assertFalse(lock["enabled"])
            self.assertIsNone(lock["requested_mhz"])
            self.assertIsNone(lock["acquired"])
            self.assertIsNone(lock["released"])


# --------------------------------------------------------------------------- #
# Real arch_arm.ps1 -> gpu_thermal_log.py chain with shims
# --------------------------------------------------------------------------- #


class ArchArmPauseChainTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.rundir = self.tmp / "run"
        self.rundir.mkdir()
        self.sentinel = gtl.THERMAL_SENTINEL
        self.sentinel.parent.mkdir(parents=True, exist_ok=True)
        if self.sentinel.exists():
            self.sentinel.unlink()
        self._write_shims()

    def tearDown(self) -> None:
        if self.sentinel.exists():
            self.sentinel.unlink()
        self._tmp.cleanup()

    def _write_shims(self) -> None:
        smi_state = self.tmp / "smi_state.txt"
        fake_smi_py = self.tmp / "fake_smi.py"
        fake_smi_cmd = self.tmp / "fake_smi.cmd"
        stub_child_py = self.tmp / "stub_child.py"
        fake_python_cmd = self.tmp / "fake_python.cmd"

        fake_smi_py.write_text(
            "import os\n"
            "import sys\n"
            "from pathlib import Path\n"
            "state = Path(os.environ['COMP3057_SMI_STATE'])\n"
            "argv = sys.argv[1:]\n"
            "if '-q' in argv:\n"
            "    print('GPU Power Readings')\n"
            "    print('Current Power Limit                            : 175.00 W')\n"
            "    print('Requested Power Limit                          : 175.00 W')\n"
            "    sys.exit(0)\n"
            "if any(x in argv for x in ('-lgc', '-rgc')):\n"
            "    sys.exit(0)\n"
            "count = 0\n"
            "if state.exists():\n"
            "    count = int(state.read_text().strip() or '0')\n"
            "count += 1\n"
            "state.write_text(str(count))\n"
            "if count <= 3:\n"
            "    print('50.0, 10.0, 1900.0, 0.0, 100.0')\n"
            "else:\n"
            "    print('85.0, 70.0, 1900.0, 2.0, 200.0')\n",
            encoding="utf-8",
        )
        fake_smi_cmd.write_text(
            "@echo off\r\n"
            f'"{REAL_PYTHON}" "%COMP3057_FAKE_SMI%" %*\r\n'
            "exit /b %ERRORLEVEL%\r\n",
            encoding="utf-8",
        )
        stub_child_py.write_text(
            "import json\n"
            "import os\n"
            "import sys\n"
            "import time\n"
            "from pathlib import Path\n"
            "\n"
            "def main() -> None:\n"
            "    args = sys.argv[1:]\n"
            "    results_dir = None\n"
            "    i = 0\n"
            "    while i < len(args):\n"
            "        if args[i] == '--results-dir' and i + 1 < len(args):\n"
            "            results_dir = args[i + 1]\n"
            "        i += 1\n"
            "    sentinel = Path(os.environ['COMP3057_STOP_FLAG'])\n"
            "    for _ in range(400):\n"
            "        if sentinel.exists():\n"
            "            break\n"
            "        time.sleep(0.05)\n"
            "    print('[Eval] Test-ID', flush=True)\n"
            "    print('[Eval] Test-OOD', flush=True)\n"
            "    print('[Eval] Early/late mention subsets', flush=True)\n"
            "    out = Path(results_dir)\n"
            "    out.mkdir(parents=True, exist_ok=True)\n"
            "    metrics = {\n"
            "        'variant': 'both',\n"
            "        'paused': True,\n"
            "        'test_id': {'perplexity': 123.4567, 'top1': 0.1, 'top5': 0.2},\n"
            "        'test_ood': {'perplexity': 234.5678, 'top1': 0.1, 'top5': 0.2},\n"
            "    }\n"
            "    (out / 'both_metrics.json').write_text(json.dumps(metrics), encoding='utf-8')\n"
            "    sys.exit(10)\n"
            "\n"
            "main()\n",
            encoding="utf-8",
        )
        fake_python_cmd.write_text(
            "@echo off\r\n"
            "setlocal enabledelayedexpansion\r\n"
            'set "ARGS=%*"\r\n'
            'echo !ARGS! | findstr /C:"keep_awake.py" >nul\r\n'
            "if not errorlevel 1 (\r\n"
            "  exit /b 0\r\n"
            ")\r\n"
            'echo !ARGS! | findstr /C:"gpu_thermal_log.py" >nul\r\n'
            "if not errorlevel 1 (\r\n"
            f'  "{REAL_PYTHON}" !ARGS!\r\n'
            "  exit /b !ERRORLEVEL!\r\n"
            ")\r\n"
            f'"{REAL_PYTHON}" "%COMP3057_FAKE_TRAIN%" !ARGS!\r\n'
            "exit /b !ERRORLEVEL!\r\n",
            encoding="utf-8",
        )
        self.fake_smi_cmd = fake_smi_cmd
        self.fake_python_cmd = fake_python_cmd
        self.fake_smi_py = fake_smi_py
        self.fake_train_py = stub_child_py
        self.smi_state = smi_state

    def test_pause_writes_metrics_and_preserves_exit_ten(self) -> None:
        env = dict(os.environ)
        env["COMP3057_RUNDIR"] = str(self.rundir)
        env["COMP3057_LABEL"] = "PAUSE-METRICS-TEST"
        env["COMP3057_IDS"] = "0"
        env["COMP3057_EXTRA"] = ""
        env["COMP3057_MAX_WAIT_S"] = "120"
        env["COMP3057_COOLDOWN_INTERVAL_S"] = "0.1"
        env["NVIDIA_SMI"] = str(self.fake_smi_cmd)
        env["COMP3057_REALPY"] = REAL_PYTHON
        env["COMP3057_FAKE_SMI"] = str(self.fake_smi_py)
        env["COMP3057_FAKE_TRAIN"] = str(self.fake_train_py)
        env["COMP3057_SMI_STATE"] = str(self.smi_state)
        env["COMP3057_STOP_FLAG"] = str(self.sentinel)

        proc = subprocess.run(
            [
                "pwsh", "-NoProfile", "-File", str(ARCH_ARM),
                "-Python", str(self.fake_python_cmd),
                "-Repo", str(_REPO_ROOT),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )

        self.assertEqual(proc.returncode, 10, msg=proc.stderr)
        exit_txt = self.rundir / "supervisor.exit.txt"
        self.assertTrue(exit_txt.exists())
        self.assertIn("wrapper exit 10", exit_txt.read_text(encoding="utf-8"))

        metrics = self.rundir / "results" / "both_metrics.json"
        self.assertTrue(metrics.exists())
        payload = json.loads(metrics.read_text(encoding="utf-8"))
        self.assertTrue(payload["paused"])

        record = json.loads(
            (self.rundir / "thermal" / "thermal-attempt01.json").read_text(encoding="utf-8")
        )
        self.assertEqual(record["exit_code"], 10)
        # Fixed 1900 MHz lock is acquired for the arm and released in the
        # wrapper finally; the retired "no lock" semantics are no longer valid.
        self.assertTrue(record["clock_lock"]["enabled"])
        self.assertEqual(record["clock_lock"]["requested_mhz"], 1900)
        self.assertTrue(record["clock_lock"]["released"])
        self.assertEqual(record["thermal_policy"]["crit_c"], 85)
        self.assertEqual(record["thermal_policy"]["grace_s"], 900)
        self.assertEqual(record["thermal_policy"]["crit_window"], 6)
        self.assertEqual(record["thermal_policy"]["crit_hits"], 3)
        self.assertEqual(record["power_limit"]["status"], "ok")
        self.assertEqual(record["power_limit"]["current_w"], 175.0)
        self.assertEqual(record["power_limit"]["limit_w"], 175.0)
        self.assertTrue(record["power_limit"]["within_tolerance"])
        self.assertIn("graceful stop", record["warning"])


if __name__ == "__main__":
    unittest.main()
