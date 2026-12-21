"""P0 regression tests: thermal watchdog None-sample safety and arm cleanup.

Covers the two fixed defects:

  * The watchdog survives consecutive ``read_gpu`` failures: an unknown sample
    is recorded as a visible trace, never clears the consecutive CRIT strike
    counter, and the child's exit code is preserved in the written record.
  * An unexpected exception in the wrapper still produces a thermal record
    carrying the error in ``warning`` and exits non-zero instead of masquerading
    as a clean run.
  * ``arch_arm.ps1`` stops its keep-awake companion on every path: immediate
    wrapper exit, wrapper hang against the bounded wait, and script failure.
  * ``arch_arm.ps1`` reports a clean child exit 0 as 0 rather than masking it
    as 125, and records which source the supervisor exit code came from.

No real GPU query write, no training child, no corpus access. The Python shims
are fake interpreters; the only long-running stand-in is a ``ping`` loop.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import gpu_thermal_log  # noqa: E402

ARCH_ARM = _TOOLS_DIR / "arch_arm.ps1"


class FakeChild:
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


def _run_main(
    tmp: Path,
    child: FakeChild,
    *,
    read_gpu_side_effect=None,
    watch_child_side_effect=None,
):
    """Drive ``main()`` with patched cooldown, clock lock and Popen."""
    output = tmp / "thermal.json"
    argv = [
        str(_TOOLS_DIR / "gpu_thermal_log.py"),
        "--out",
        str(output),
        "--",
        "fake-training-command",
    ]
    patches = [
        mock.patch.object(gpu_thermal_log, "resolve_nvidia_smi", return_value="fake-smi"),
        mock.patch.object(
            gpu_thermal_log,
            "wait_for_cooldown",
            return_value={"passed": True, "wait_s": 0.0, "samples": []},
        ),
        mock.patch.object(gpu_thermal_log, "run_clock_command"),
        mock.patch.object(
            gpu_thermal_log,
            "read_power_limit",
            return_value={
                "requested_w": gpu_thermal_log.EXPECTED_POWER_LIMIT_W,
                "current_w": None,
                "limit_w": None,
                "delta_pct": None,
                "within_tolerance": None,
                "status": "unknown",
                "source": gpu_thermal_log.POWER_LIMIT_SOURCE,
                "sampled_at": None,
            },
        ),
        mock.patch.object(gpu_thermal_log.subprocess, "Popen", return_value=child),
    ]
    if read_gpu_side_effect is None:
        patches.append(
            mock.patch.object(
                gpu_thermal_log, "read_gpu", return_value={"temperature_c": 50.0}
            )
        )
    else:
        patches.append(
            mock.patch.object(
                gpu_thermal_log, "read_gpu", side_effect=read_gpu_side_effect
            )
        )
    if watch_child_side_effect is not None:
        patches.append(
            mock.patch.object(
                gpu_thermal_log, "_watch_child", side_effect=watch_child_side_effect
            )
        )
    for patch in patches:
        patch.start()
    try:
        with mock.patch.object(sys, "argv", argv):
            exit_code = gpu_thermal_log.main()
    finally:
        for patch in patches:
            patch.stop()
    record = json.loads(output.read_text(encoding="utf-8"))
    return exit_code, record


class WatchdogNoneTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_five_none_samples_loop_survives_and_record_keeps_code(self) -> None:
        child = FakeChild(exit_code=7, polls_before_exit=5)
        exit_code, record = _run_main(
            self.tmp, child, read_gpu_side_effect=lambda _smi: None
        )

        # Child exit code passes through untouched.
        self.assertEqual(exit_code, 7)
        self.assertEqual(record["exit_code"], 7)
        # Five visible unknown traces survived into the record events.
        unknown_events = [e for e in record["thermal_events"] if e["state"] == "unknown"]
        self.assertEqual(len(unknown_events), 5)
        self.assertEqual(record["in_run"]["samples"], 5)
        self.assertIsNone(record["in_run"]["peak_temp_c"])

    def test_unknown_sample_does_not_reset_crit_strikes(self) -> None:
        strikes = 0
        state, strikes, action = gpu_thermal_log.thermal_step(
            {"temperature_c": 84.0}, strikes, 78.0, 83.0, 3
        )
        self.assertEqual((state, strikes, action), ("crit", 1, "crit-strike"))
        state, strikes, action = gpu_thermal_log.thermal_step(
            {"temperature_c": 84.0}, strikes, 78.0, 83.0, 3
        )
        self.assertEqual((state, strikes, action), ("crit", 2, "crit-strike"))

        # Unknown reading: neither accumulates nor clears the counter.
        state, strikes, action = gpu_thermal_log.thermal_step(
            None, strikes, 78.0, 83.0, 3
        )
        self.assertEqual((state, strikes, action), ("unknown", 2, "none"))
        # A dict carrying a None temperature behaves identically.
        state, strikes, action = gpu_thermal_log.thermal_step(
            {"temperature_c": None}, strikes, 78.0, 83.0, 3
        )
        self.assertEqual((state, strikes, action), ("unknown", 2, "none"))

        # Third consecutive CRIT after the unknown still trips graceful stop.
        state, strikes, action = gpu_thermal_log.thermal_step(
            {"temperature_c": 84.0}, strikes, 78.0, 83.0, 3
        )
        self.assertEqual((state, strikes, action), ("crit", 3, "graceful-stop"))

    def test_unexpected_exception_writes_record_with_warning(self) -> None:
        child = FakeChild(exit_code=0)

        def boom(_child, *_args, **_kwargs):
            raise RuntimeError("boom")

        exit_code, record = _run_main(
            self.tmp, child, watch_child_side_effect=boom
        )

        # Wrapper failure must not masquerade as a clean zero exit.
        self.assertNotEqual(exit_code, 0)
        self.assertTrue((self.tmp / "thermal.json").exists())
        self.assertIn("boom", record["warning"])
        self.assertNotEqual(record["exit_code"], 0)

    def test_all_none_samples_child_exit_zero_preserved(self) -> None:
        child = FakeChild(exit_code=0, polls_before_exit=3)
        exit_code, record = _run_main(
            self.tmp, child, read_gpu_side_effect=lambda _smi: None
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(record["exit_code"], 0)
        self.assertTrue((self.tmp / "thermal.json").exists())
        self.assertEqual(record["in_run"]["samples"], 3)


def _write_shim(directory: Path, hang: bool, exit_code: int = 7) -> Path:
    """Fake interpreter: keep-awake branch blocks; wrapper branch exits or hangs."""
    shim = directory / "fake_python.cmd"
    hang_flag = "1" if hang else "0"
    content = (
        "@echo off\r\n"
        "setlocal\r\n"
        'cd /d "%TEMP%"\r\n'
        'set "ARGS=%*"\r\n'
        'echo %ARGS% | findstr /C:"keep_awake.py" >nul\r\n'
        "if not errorlevel 1 (\r\n"
        "  ping -n 60 127.0.0.1 >nul\r\n"
        "  exit /b 0\r\n"
        ")\r\n"
        f'if "{hang_flag}"=="1" (\r\n'
        "  ping -n 60 127.0.0.1 >nul\r\n"
        "  exit /b 0\r\n"
        ")\r\n"
        f"exit /b {exit_code}\r\n"
    )
    shim.write_text(content, encoding="utf-8")
    return shim


def _residual_pids(marker_dir: str) -> list[str]:
    """Return PIDs of leftover keep-awake stand-ins under the temp run dir.

    The match requires both the ``keep_awake.py`` token and the temp directory
    path, so unrelated python processes on the machine are never swept. The
    querying shell itself is excluded by PID.
    """
    ps = (
        "Get-CimInstance Win32_Process | "
        f"Where-Object {{ $_.ProcessId -ne $PID -and "
        f"$_.CommandLine -like '*keep_awake.py*' -and "
        f"$_.CommandLine -like '*{marker_dir}*' }} | "
        "Select-Object -ExpandProperty ProcessId"
    )
    out = subprocess.run(
        ["pwsh", "-NoProfile", "-Command", ps],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _run_arch_arm(tmp: Path, shim: Path, max_wait: str | None, hang: bool):
    rundir = tmp / "run"
    rundir.mkdir()
    env = dict(os.environ)
    env["COMP3057_RUNDIR"] = str(rundir)
    env["COMP3057_LABEL"] = "P0-TEST"
    env["COMP3057_IDS"] = "0"
    env["COMP3057_EXTRA"] = ""
    env["COMP3057_FAKE_HANG"] = "1" if hang else "0"
    if max_wait is not None:
        env["COMP3057_MAX_WAIT_S"] = max_wait
    proc = subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-File",
            str(ARCH_ARM),
            "-Python",
            str(shim),
            "-Repo",
            str(tmp),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    return proc, rundir


class ArchArmCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        # Sweep anything still referencing this temp run directory.
        marker = str(self.tmp)
        for pid in _residual_pids(marker):
            subprocess.run(
                ["pwsh", "-NoProfile", "-Command",
                 f"Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue"],
                capture_output=True,
                text=True,
                timeout=15,
            )
        self._tmp.cleanup()

    def test_shim_exits_seven_no_residual_keep_awake(self) -> None:
        shim = _write_shim(self.tmp, hang=False)
        proc, rundir = _run_arch_arm(self.tmp, shim, max_wait=None, hang=False)

        self.assertEqual(proc.returncode, 7, msg=proc.stderr)
        exit_txt = rundir / "supervisor.exit.txt"
        self.assertTrue(exit_txt.exists())
        self.assertIn("7", exit_txt.read_text(encoding="utf-8"))
        ka_dir = rundir / "keep_awake"
        self.assertEqual(_residual_pids(str(ka_dir)), [])

    def test_shim_exits_zero_not_masked_as_125(self) -> None:
        # Regression: a real clean run (child exit 0) used to be recorded as
        # wrapper exit 125 when the live handle could not report an ExitCode.
        shim = _write_shim(self.tmp, hang=False, exit_code=0)
        proc, rundir = _run_arch_arm(self.tmp, shim, max_wait=None, hang=False)

        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        exit_txt = rundir / "supervisor.exit.txt"
        self.assertTrue(exit_txt.exists())
        text = exit_txt.read_text(encoding="utf-8")
        self.assertIn("wrapper exit 0", text)
        self.assertIn("source: child", text)
        self.assertNotIn("source: unknown", text)
        ka_dir = rundir / "keep_awake"
        self.assertEqual(_residual_pids(str(ka_dir)), [])

    def test_shim_hits_wait_bound_no_residual_keep_awake(self) -> None:
        shim = _write_shim(self.tmp, hang=True)
        proc, rundir = _run_arch_arm(self.tmp, shim, max_wait="3", hang=True)

        # 124 is the bounded-wait timeout code; the wrapper was torn down.
        self.assertEqual(proc.returncode, 124, msg=proc.stderr)
        ka_dir = rundir / "keep_awake"
        self.assertEqual(_residual_pids(str(ka_dir)), [])

    def test_stop_process_lives_in_finally_block(self) -> None:
        text = ARCH_ARM.read_text(encoding="utf-8")
        self.assertIn("COMP3057_MAX_WAIT_S", text)
        # Brace-match the ``finally`` block and require the cleanup call to
        # live inside it, so a later edit cannot move it back out. Match the
        # statement keyword only, not the word "finally" in comments.
        match = re.search(r"^\s*\}\s*finally\s*\{", text, re.MULTILINE)
        self.assertIsNotNone(match)
        brace = match.end() - 1
        depth = 0
        end = brace
        for idx in range(brace, len(text)):
            if text[idx] == "{":
                depth += 1
            elif text[idx] == "}":
                depth -= 1
                if depth == 0:
                    end = idx
                    break
        finally_block = text[brace:end]
        self.assertIn("Stop-Process", finally_block)
        self.assertIn("SilentlyContinue", finally_block)


if __name__ == "__main__":
    unittest.main()
