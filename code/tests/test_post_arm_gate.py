"""Tests for the post-arm preparation gate.

Every subprocess call, the queue back end and the arm spec parser are mocked.
No training starts, no real run_dir is touched, no ``runs/`` entry is written
and the pytest cache provider stays disabled.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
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

import post_arm_gate as gate  # noqa: E402
import train_queue  # noqa: E402

PREV = "A03_untied128_base_s42"
NEXT = "A04_tied256_base_s43"


def _proc(ok: bool, code: int = 0) -> dict:
    return {
        "ok": ok,
        "exit_code": code,
        "command": None,
        "stdout_tail": [],
        "stderr_tail": [],
        "duration_s": 0.0,
    }


class GateFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "repo"
        (self.root / "state" / "gates").mkdir(parents=True)
        self.queue_file = self.tmp / "queue.json"
        self.expected_params = 9479190

        self._spec_patch = mock.patch.object(gate, "_parse_arm_spec", side_effect=self._fake_spec)
        self._spec_patch.start()
        self._start_patch = mock.patch.object(train_queue, "start")
        self.start_mock = self._start_patch.start()
        self._sub_patch = mock.patch.object(gate, "_run_subprocess")
        self.sub_mock = self._sub_patch.start()

    def tearDown(self) -> None:
        self._sub_patch.stop()
        self._start_patch.stop()
        self._spec_patch.stop()
        self._tmp.cleanup()

    # -- helpers -----------------------------------------------------------

    def _fake_spec(self, arm: dict) -> tuple[mock.Mock, None]:
        return mock.Mock(expected_params=self.expected_params), None

    def _write_queue(self, prev_dir: str = "runs/prev", next_dir: str = "runs/next") -> None:
        doc = {
            "version": 1,
            "queue": [
                {"id": PREV, "run_dir": prev_dir, "args": ["--seed", "42"], "status": "done"},
                {"id": NEXT, "run_dir": next_dir, "args": ["--seed", "43"], "status": "pending"},
            ],
        }
        self.queue_file.write_text(json.dumps(doc), encoding="utf-8")

    def _write_metrics(
        self,
        run_dir: str = "runs/prev",
        loss: float = 4.2602,
        params: int = 9479190,
        with_tests: bool = True,
    ) -> None:
        run_path = self.root / run_dir
        (run_path / "results").mkdir(parents=True, exist_ok=True)
        metrics: dict = {"parameters": params, "best_val_loss": loss}
        if with_tests:
            metrics["test_id"] = {"subsets": {"word_target": {"perplexity": 89.7}}}
            metrics["test_ood"] = {"subsets": {"word_target": {"perplexity": 98.6}}}
        (run_path / "results" / "both_metrics.json").write_text(
            json.dumps(metrics), encoding="utf-8"
        )

    def _run(self, apply: bool = False) -> dict:
        return gate.run_gate(
            PREV,
            NEXT,
            apply=apply,
            queue_file=str(self.queue_file),
            root=self.root,
        )

    def _result_file(self) -> Path:
        return self.root / "state" / "gates" / f"{PREV}__{NEXT}.json"

    def _read_result_file(self) -> dict:
        return json.loads(self._result_file().read_text(encoding="utf-8"))

    def _calls_with(self, needle: str) -> list:
        return [call for call in self.sub_mock.call_args_list if needle in call.args[0]]


class BranchClassificationTests(GateFixture):
    def test_branch_boundaries_and_middle(self) -> None:
        above = gate.T128_VAL_PPL_ABOVE_C0
        below = gate.T128_VAL_PPL_AT_OR_BELOW_C1
        cases = [
            # C0 boundary: equal stays in the middle band, above goes to branch A.
            (above, "tie_holds_width_matters"),
            (above + 1e-6, "tie_holds_under_more_params"),
            (above - 1e-6, "tie_holds_width_matters"),
            # C1 boundary: equal drops to the downgrade branch, above stays middle.
            (below, "c1_conclusion_downgraded"),
            (below + 1e-6, "tie_holds_width_matters"),
            (below - 1e-6, "c1_conclusion_downgraded"),
            # Clear-cut values.
            (80.0, "tie_holds_under_more_params"),
            (73.0, "tie_holds_width_matters"),
            (60.0, "c1_conclusion_downgraded"),
        ]
        for ppl, expected_branch in cases:
            decision = gate.classify_branch(ppl)
            self.assertEqual(decision["branch"], expected_branch)
            self.assertEqual(decision["code_change"], "none")
            self.assertTrue(decision["proceed_ok"])

    def test_report_action_only_on_downgrade(self) -> None:
        above = gate.T128_VAL_PPL_ABOVE_C0
        below = gate.T128_VAL_PPL_AT_OR_BELOW_C1
        self.assertIsNone(gate.classify_branch(above + 1.0)["report_action"])
        self.assertIsNone(gate.classify_branch(73.0)["report_action"])
        downgrade = gate.classify_branch(below)
        self.assertIsNotNone(downgrade["report_action"])
        self.assertEqual(downgrade["report_action"]["level"], "required")


class HardGateTests(GateFixture):
    def test_missing_metrics_holds_without_downstream_steps(self) -> None:
        self._write_queue()
        result = self._run()

        self.assertEqual(result["verdict"], gate.VERDICT_HOLD)
        self.assertFalse(result["hard_gate"]["ok"])
        self.sub_mock.assert_not_called()
        self.start_mock.assert_not_called()

    def test_nan_loss_holds(self) -> None:
        self._write_queue()
        self._write_metrics(loss=float("nan"))
        result = self._run()

        self.assertEqual(result["verdict"], gate.VERDICT_HOLD)
        self.assertTrue(any("not finite" in p for p in result["hard_gate"]["problems"]))
        self.sub_mock.assert_not_called()
        self.start_mock.assert_not_called()

    def test_inf_loss_holds(self) -> None:
        self._write_queue()
        self._write_metrics(loss=float("inf"))
        result = self._run()

        self.assertEqual(result["verdict"], gate.VERDICT_HOLD)
        self.sub_mock.assert_not_called()
        self.start_mock.assert_not_called()

    def test_parameter_anchor_mismatch_holds(self) -> None:
        self._write_queue()
        self._write_metrics(params=12659734)  # does not match spec.expected_params
        result = self._run()

        self.assertEqual(result["verdict"], gate.VERDICT_HOLD)
        self.assertTrue(any("anchor mismatch" in p for p in result["hard_gate"]["problems"]))
        self.sub_mock.assert_not_called()
        self.start_mock.assert_not_called()

    def test_missing_run_dir_holds(self) -> None:
        self._write_queue(prev_dir="runs/ghost")
        result = self._run()

        self.assertEqual(result["verdict"], gate.VERDICT_HOLD)
        self.sub_mock.assert_not_called()
        self.start_mock.assert_not_called()


class StageFlowTests(GateFixture):
    def test_pytest_failure_rolls_back_without_preflight(self) -> None:
        self._write_queue()
        self._write_metrics()

        def fake_sub(cmd, cwd, timeout=gate.SUBPROCESS_TIMEOUT_S):
            if "pytest" in cmd:
                return _proc(False, code=1)
            return _proc(True)

        self.sub_mock.side_effect = fake_sub
        result = self._run()

        self.assertEqual(result["verdict"], gate.VERDICT_TEST_FAILED)
        self.assertFalse(result["pytest"]["ok"])
        self.assertEqual(self._calls_with("preflight_arm.py"), [])
        self.assertIsNone(result["preflight"])
        self.start_mock.assert_not_called()

    def test_preflight_failure_does_not_launch(self) -> None:
        self._write_queue()
        self._write_metrics()

        def fake_sub(cmd, cwd, timeout=gate.SUBPROCESS_TIMEOUT_S):
            if "pytest" in cmd:
                return _proc(True)
            return _proc(False, code=2)

        self.sub_mock.side_effect = fake_sub
        result = self._run()

        self.assertEqual(result["verdict"], gate.VERDICT_PREFLIGHT_FAILED)
        self.assertFalse(result["preflight"]["ok"])
        self.assertEqual(result["preflight"]["exit_code"], 2)
        self.start_mock.assert_not_called()
        self.assertFalse(result["would_launch"])

    def test_dry_run_green_does_not_start(self) -> None:
        self._write_queue()
        self._write_metrics()
        self.sub_mock.return_value = _proc(True)

        result = self._run(apply=False)

        self.assertEqual(result["verdict"], gate.VERDICT_CLEARED)
        self.assertTrue(result["would_launch"])
        self.assertFalse(result["launched"])
        self.start_mock.assert_not_called()
        self.assertEqual(result["mode"], "dry_run")

    def test_apply_green_starts_queue_once(self) -> None:
        self._write_queue()
        self._write_metrics()
        self.sub_mock.return_value = _proc(True)
        self.start_mock.return_value = {"ok": True, "arm_id": NEXT, "pid": 12345}

        result = self._run(apply=True)

        self.assertEqual(result["verdict"], gate.VERDICT_LAUNCHED)
        self.assertTrue(result["launched"])
        self.start_mock.assert_called_once_with(source="gate")
        self.assertEqual(result["mode"], "apply")

    def test_apply_refusal_is_recorded(self) -> None:
        self._write_queue()
        self._write_metrics()
        self.sub_mock.return_value = _proc(True)
        self.start_mock.return_value = {"ok": False, "reason": "queue empty: no resumable arm"}

        result = self._run(apply=True)

        self.assertEqual(result["verdict"], gate.VERDICT_LAUNCH_REFUSED)
        self.assertFalse(result["launched"])
        self.assertIn("queue empty", result["refused_reason"])

    def test_result_file_carries_required_fields(self) -> None:
        self._write_queue()
        self._write_metrics(loss=4.3380705)  # exp -> 76.5597, branch A
        self.sub_mock.return_value = _proc(True)

        self._run()
        persisted = self._read_result_file()

        required = {
            "prev",
            "next",
            "branch",
            "prev_best_val_ppl",
            "thresholds",
            "code_change",
            "report_action",
            "hard_gate",
            "pytest",
            "preflight",
            "verdict",
            "would_launch",
            "launched",
            "refused_reason",
            "generated_at",
        }
        self.assertTrue(required.issubset(persisted.keys()))
        self.assertEqual(persisted["branch"], "tie_holds_under_more_params")
        self.assertEqual(persisted["code_change"], "none")
        self.assertTrue(math.isfinite(persisted["prev_best_val_ppl"]))


class PendingAndMechanismTests(GateFixture):
    def _write_queue_mechanism(self) -> None:
        doc = {
            "version": 1,
            "queue": [
                {
                    "id": "A04_tied256_base_s43",
                    "run_dir": "runs/prev",
                    "args": ["--seed", "43"],
                    "status": "done",
                },
                {"id": NEXT, "run_dir": "runs/next", "args": ["--seed", "43"], "status": "pending"},
            ],
        }
        self.queue_file.write_text(json.dumps(doc), encoding="utf-8")

    def test_prev_running_is_pending_exit2(self) -> None:
        doc = {
            "version": 1,
            "queue": [
                {"id": PREV, "run_dir": "runs/prev", "args": ["--seed", "42"], "status": "running"},
                {"id": NEXT, "run_dir": "runs/next", "args": ["--seed", "43"], "status": "pending"},
            ],
        }
        self.queue_file.write_text(json.dumps(doc), encoding="utf-8")
        with (
            mock.patch.object(
                train_queue,
                "load_active",
                return_value={"arm_id": PREV, "supervisor_pid": 15456},
            ),
            mock.patch.object(train_queue, "_alive", return_value=True),
        ):
            result = self._run()

        self.assertEqual(result["verdict"], gate.VERDICT_PENDING)
        self.assertEqual(gate._EXIT_BY_VERDICT[result["verdict"]], gate.EXIT_HOLD)
        self.sub_mock.assert_not_called()
        self.start_mock.assert_not_called()

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gate._print_human(result)
        self.assertIn(f"[gate] prev={PREV} still running; wait", buf.getvalue())

    def test_anchor_mismatch_marks_stop_condition_2(self) -> None:
        self._write_queue()
        self._write_metrics(params=12659734)
        result = self._run()

        self.assertEqual(result["verdict"], gate.VERDICT_HOLD)
        self.assertEqual(result["stop_condition"], 2)
        self.sub_mock.assert_not_called()

    def test_mechanism_arm_harm_holds_stop3(self) -> None:
        self._write_queue_mechanism()
        self._write_metrics(loss=math.log(74.37))

        result = gate.run_gate(
            "A04_tied256_base_s43",
            NEXT,
            apply=False,
            queue_file=str(self.queue_file),
            root=self.root,
        )

        self.assertEqual(result["branch"], "mechanism_arm")
        self.assertEqual(result["verdict"], gate.VERDICT_HOLD)
        self.assertEqual(result["stop_condition"], 3)
        self.sub_mock.assert_not_called()
        self.start_mock.assert_not_called()

    def test_mechanism_arm_within_ceiling_continues(self) -> None:
        self._write_queue_mechanism()
        self._write_metrics(loss=math.log(74.36))
        self.sub_mock.return_value = _proc(True)

        result = gate.run_gate(
            "A04_tied256_base_s43",
            NEXT,
            apply=False,
            queue_file=str(self.queue_file),
            root=self.root,
        )

        self.assertEqual(result["branch"], "mechanism_arm")
        self.assertEqual(result["verdict"], gate.VERDICT_CLEARED)
        self.assertIsNone(result["stop_condition"])
        preflight_calls = [
            call
            for call in self.sub_mock.call_args_list
            if "preflight_arm.py" in " ".join(call.args[0])
        ]
        self.assertTrue(preflight_calls)


class TerminalEvidenceTests(GateFixture):
    """The prev arm must be judged finished from disk, not from log freshness.

    A supervisor digest can omit ``status``; when that happened the gate fell
    through to the one-hour freshness test and kept reporting a finished arm as
    running, idling the queue for 35 minutes.
    """

    def _arm_without_status(self, run_dir: str = "runs/prev") -> dict:
        doc = {
            "version": 1,
            "queue": [
                {"id": PREV, "run_dir": run_dir, "args": ["--seed", "42"]},
                {"id": NEXT, "run_dir": "runs/next", "args": ["--seed", "43"], "status": "pending"},
            ],
        }
        self.queue_file.write_text(json.dumps(doc), encoding="utf-8")
        return doc

    def _write_thermal_markers(self) -> None:
        thermal = self.root / "runs" / "prev" / "thermal"
        thermal.mkdir(parents=True, exist_ok=True)
        (thermal / "started.json").write_text(
            json.dumps({"started_at": "2026-12-04T17:33:08+08:00"}), encoding="utf-8"
        )
        (thermal / "finished.json").write_text(
            json.dumps({"exit_code": 0, "finished_at": "2026-12-04T18:57:46+08:00"}),
            encoding="utf-8",
        )

    def test_finished_marker_beats_fresh_log(self) -> None:
        self._arm_without_status()
        self._write_metrics()
        self._write_thermal_markers()
        # A log touched a minute ago is not proof of a live process.
        (self.root / "runs" / "prev" / "training.log").write_text("epoch 1\n", encoding="utf-8")
        self.sub_mock.return_value = _proc(True)

        with (
            mock.patch.object(train_queue, "load_active", return_value=None),
            mock.patch.object(train_queue, "_alive", return_value=False),
            mock.patch.object(train_queue, "_fresh_evidence", return_value=True),
        ):
            result = self._run()

        self.assertTrue(result["hard_gate"]["terminal"])
        self.assertFalse(result["hard_gate"]["running"])
        self.assertIn("finished.json", result["hard_gate"]["terminal_source"])
        self.assertEqual(result["verdict"], gate.VERDICT_CLEARED)

    def test_dead_pid_without_terminal_marker_is_not_running(self) -> None:
        self._arm_without_status()
        self._write_metrics()
        self.sub_mock.return_value = _proc(True)

        with (
            mock.patch.object(train_queue, "load_active", return_value=None),
            mock.patch.object(train_queue, "_alive", return_value=False),
            mock.patch.object(train_queue, "_fresh_evidence", return_value=False),
        ):
            result = self._run()

        self.assertFalse(result["hard_gate"]["terminal"])
        self.assertFalse(result["hard_gate"]["running"])
        self.assertEqual(result["verdict"], gate.VERDICT_CLEARED)

    def test_fresh_log_alone_is_grace_only(self) -> None:
        self._arm_without_status()
        self._write_metrics()
        self.sub_mock.return_value = _proc(True)

        with (
            mock.patch.object(train_queue, "load_active", return_value=None),
            mock.patch.object(train_queue, "_alive", return_value=False),
            mock.patch.object(train_queue, "_fresh_evidence", return_value=True),
        ):
            result = self._run()

        self.assertFalse(result["hard_gate"]["terminal"])
        self.assertTrue(result["hard_gate"]["running"])
        self.assertEqual(result["verdict"], gate.VERDICT_PENDING)

    def test_wrapper_exit10_counts_as_terminal(self) -> None:
        self._arm_without_status()
        self._write_metrics()
        (self.root / "runs" / "prev" / "supervisor.exit.txt").write_text(
            "wrapper exit 10 (source: child)\n", encoding="utf-8"
        )
        self.sub_mock.return_value = _proc(True)

        with (
            mock.patch.object(train_queue, "load_active", return_value=None),
            mock.patch.object(train_queue, "_alive", return_value=False),
            mock.patch.object(train_queue, "_fresh_evidence", return_value=True),
        ):
            result = self._run()

        self.assertTrue(result["hard_gate"]["terminal"])
        self.assertIn("10", result["hard_gate"]["terminal_source"])


class LaunchBindingTests(GateFixture):
    """The --apply launch must bind to the arm declared by ``--next``.

    The queue start boundary is mocked; neither test starts a training process
    or touches a real run directory.
    """

    OTHER = "A14_tied256_copyctx_s43"

    def _write_queue_mismatch(self) -> None:
        doc = {
            "version": 1,
            "queue": [
                {"id": PREV, "run_dir": "runs/prev", "args": ["--seed", "42"], "status": "done"},
                {"id": self.OTHER, "run_dir": "runs/other", "args": ["--seed", "43"], "status": "pending"},
                {"id": NEXT, "run_dir": "runs/next", "args": ["--seed", "43"], "status": "pending"},
            ],
        }
        self.queue_file.write_text(json.dumps(doc), encoding="utf-8")

    def test_apply_head_mismatch_refuses_without_start(self) -> None:
        self._write_queue_mismatch()
        self._write_metrics()
        self.sub_mock.return_value = _proc(True)
        before = self.queue_file.read_bytes()

        result = self._run(apply=True)

        self.assertEqual(result["verdict"], gate.VERDICT_HEAD_MISMATCH)
        self.assertNotEqual(gate._EXIT_BY_VERDICT[result["verdict"]], gate.EXIT_OK)
        self.assertFalse(result["launched"])
        self.assertTrue(result["would_launch"])
        self.start_mock.assert_not_called()
        self.assertEqual(result["launch"]["queue_head"], self.OTHER)
        self.assertEqual(result["launch"]["declared_next"], NEXT)
        self.assertEqual(self.queue_file.read_bytes(), before)

        persisted = self._read_result_file()
        self.assertEqual(persisted["verdict"], gate.VERDICT_HEAD_MISMATCH)
        self.assertEqual(persisted["launch"]["queue_head"], self.OTHER)
        self.assertEqual(persisted["launch"]["declared_next"], NEXT)

    def test_apply_head_matches_starts_queue_once(self) -> None:
        self._write_queue()
        self._write_metrics()
        self.sub_mock.return_value = _proc(True)
        self.start_mock.return_value = {"ok": True, "arm_id": NEXT, "pid": 12345}

        result = self._run(apply=True)

        self.assertEqual(result["verdict"], gate.VERDICT_LAUNCHED)
        self.assertTrue(result["launched"])
        self.start_mock.assert_called_once_with(source="gate")
        self.assertEqual(result["launch"]["arm_id"], NEXT)


if __name__ == "__main__":
    unittest.main()
