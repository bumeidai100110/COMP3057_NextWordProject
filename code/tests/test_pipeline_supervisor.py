"""Tests for the unattended pipeline supervisor and its stop conditions.

No training starts, no GPU is touched, and no real process is probed. The gate
runner, launcher, standby window reporter and sleeper are stubbed; all state
is redirected into a temporary directory. pytest runs with
``-p no:cacheprovider``.
"""

from __future__ import annotations

import datetime
import json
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

import pipeline_stops  # noqa: E402
import pipeline_supervisor as ps  # noqa: E402
import train_queue  # noqa: E402

PREV = "seed43"
NEXT = "C1_copy_embed"


def _cleared() -> dict:
    return {"verdict": ps.post_arm_gate.VERDICT_CLEARED, "launched": False, "launch": None}


def _launched() -> dict:
    return {
        "verdict": ps.post_arm_gate.VERDICT_LAUNCHED,
        "launched": True,
        "launch": {"ok": True, "pid": 999},
    }


def _hold() -> dict:
    return {"verdict": ps.post_arm_gate.VERDICT_HOLD, "launched": False, "refused_reason": "x"}


def _test_red() -> dict:
    return {"verdict": ps.post_arm_gate.VERDICT_TEST_FAILED, "launched": False}


class SupervisorFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp

        self.patches = [
            mock.patch.object(ps, "QUEUE_FILE", self.tmp / "queue.json"),
            mock.patch.object(ps, "CONTROL_DIR", self.tmp / "control"),
            mock.patch.object(ps, "HEARTBEAT_FILE", self.tmp / "control" / "heartbeat.json"),
            mock.patch.object(ps, "HALT_FILE", self.tmp / "control" / "halt.json"),
            mock.patch.object(ps, "AUDIT_LOG", self.tmp / "audit.log"),
            mock.patch.object(ps, "COOLDOWN_FILE", self.tmp / "control" / "cooldown.json"),
            mock.patch.object(ps, "RESULTS_MD", self.tmp / "report" / "ARM_RESULTS.md"),
            mock.patch.object(ps, "QUEUE_EXIT_FILE", self.tmp / "control" / "queue_exit.json"),
            mock.patch.object(train_queue, "ACTIVE_FILE", self.tmp / "control" / "active.json"),
            mock.patch.object(train_queue, "QUEUE_FILE", self.tmp / "queue.json"),
            mock.patch.object(train_queue, "_fresh_evidence", return_value=False),
            mock.patch.object(train_queue, "_evidence_pid", return_value=None),
            mock.patch.object(train_queue.thermal_state, "STATE_DIR", self.tmp / "thermal"),
        ]
        self.alive = False
        self.exit_code = 0
        self.patches.append(
            mock.patch.object(train_queue, "_alive", side_effect=lambda: self.alive)
        )
        self.patches.append(
            mock.patch.object(
                train_queue, "_read_exit_code", side_effect=lambda *a, **k: self.exit_code
            )
        )
        for patch in self.patches:
            patch.start()

        self.gate_calls: list[tuple[str, str, bool]] = []
        self.launch_calls: list[tuple[str, bool]] = []
        self.standby_report = {"standby_events": 0, "standby_resumes": 0, "standby_open_at_end": 0}

        def gate_runner(prev: str, nxt: str, apply: bool) -> dict:
            self.gate_calls.append((prev, nxt, apply))
            return self.gate_result

        def launcher(arm_id: str, resumed: bool) -> dict:
            self.launch_calls.append((arm_id, resumed))
            return {"ok": True, "pid": 999}

        def reporter(start: datetime.datetime, end: datetime.datetime) -> dict:
            return dict(self.standby_report)

        self.gate_result = _cleared()
        self.supervisor = ps.PipelineSupervisor(
            [PREV, NEXT],
            dry_run=False,
            root=self.root,
            gate_runner=gate_runner,
            launcher=launcher,
            window_reporter=reporter,
            sleeper=lambda _s: None,
        )

    def tearDown(self) -> None:
        for patch in self.patches:
            patch.stop()
        self._tmp.cleanup()

    # -- helpers -----------------------------------------------------------

    def _arm(self, arm_id: str, status: str, tied: bool = True) -> dict:
        run_dir = f"run-{arm_id}"
        args = [
            "--variant",
            "both",
            "--seed",
            "42",
            "--hidden-dim",
            "256",
            "--embed-dim",
            "256",
            "--vocab-file",
            str(self.tmp / "vocab.json"),
            "--corpus-manifest",
            str(self.tmp / "manifest.json"),
            "--output-dir",
            str(self.root / run_dir / "checkpoints"),
            "--results-dir",
            str(self.root / run_dir / "results"),
        ]
        if tied:
            args.append("--tie-weights")
        return {"id": arm_id, "run_dir": run_dir, "args": args, "status": status}

    def _write_queue(self, arms: list[dict]) -> None:
        self.supervisor.queue_file.write_text(
            json.dumps({"version": 1, "queue": arms}), encoding="utf-8"
        )

    def _write_metrics(
        self,
        arm_id: str,
        loss: float = 4.2602,
        params: int = 9479190,
        ppl: float | None = None,
    ) -> None:
        run_dir = self.root / f"run-{arm_id}"
        (run_dir / "results").mkdir(parents=True, exist_ok=True)
        metrics: dict = {
            "parameters": params,
            "best_val_loss": loss,
            "test_id": {"n": 1},
            "test_ood": {"n": 1},
        }
        if ppl is not None:
            metrics["best_val_ppl"] = ppl
        (run_dir / "results" / "both_metrics.json").write_text(
            json.dumps(metrics), encoding="utf-8"
        )

    def _write_started(self, arm_id: str, when: datetime.datetime) -> None:
        run_dir = self.root / f"run-{arm_id}"
        (run_dir / "thermal").mkdir(parents=True, exist_ok=True)
        (run_dir / "thermal" / "started.json").write_text(
            json.dumps({"started_at": when.isoformat()}), encoding="utf-8"
        )

    def _read_heartbeat(self) -> dict:
        return json.loads(ps.HEARTBEAT_FILE.read_text(encoding="utf-8"))

    def _read_halt(self) -> dict:
        return json.loads(ps.HALT_FILE.read_text(encoding="utf-8"))


class HappyPathTests(SupervisorFixture):
    def test_exit0_launches_next_pending(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "done")])
        self._write_metrics(PREV)
        self._write_metrics(NEXT)

        code = self.supervisor.run()

        self.assertEqual(code, 0)
        self.assertEqual(self.gate_calls, [(PREV, NEXT, True)])
        self.assertEqual(self.launch_calls, [(NEXT, False)])
        heartbeat = self._read_heartbeat()
        self.assertEqual(heartbeat["phase"], ps.NEXT)
        self.assertEqual(heartbeat["chain"], [PREV, NEXT])

    def test_dry_run_live_arm_does_not_launch(self) -> None:
        self._write_queue([self._arm(PREV, "running"), self._arm(NEXT, "pending")])
        self.alive = True

        supervisor = ps.PipelineSupervisor(
            [PREV, NEXT],
            dry_run=True,
            root=self.root,
            gate_runner=lambda *_a: _cleared(),
            launcher=lambda *_a: {"ok": True},
            window_reporter=lambda *_a: self.standby_report,
            sleeper=lambda _s: None,
        )
        code = supervisor.run()

        self.assertEqual(code, 0)
        self.assertEqual(self.gate_calls, [])
        self.assertEqual(self.launch_calls, [])

    def test_cooldown_phase_is_not_idle(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "done")])
        self._write_metrics(PREV)
        self._write_metrics(NEXT)
        cooldown = {
            "next_arm": NEXT,
            "started_at": datetime.datetime.now().astimezone().isoformat(),
            "resume_at": None,
            "seconds": 600,
        }
        ps.COOLDOWN_FILE.parent.mkdir(parents=True, exist_ok=True)
        ps.COOLDOWN_FILE.write_text(json.dumps(cooldown), encoding="utf-8")

        phases: list[str] = []
        original_write = self.supervisor._write_heartbeat

        def spy_write(phase: str, arm: str | None) -> None:
            phases.append(phase)
            original_write(phase, arm)

        self.supervisor._write_heartbeat = spy_write
        code = self.supervisor.run()

        self.assertEqual(code, 0)
        self.assertIn(ps.COOLDOWN, phases)
        self.assertNotIn("idle", phases)

    def test_standby_annotation_attached_without_halt(self) -> None:
        self.standby_report = {"standby_events": 3, "standby_resumes": 3, "standby_open_at_end": 0}
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "done")])
        self._write_metrics(PREV)
        self._write_metrics(NEXT)
        self._write_started(PREV, datetime.datetime.now().astimezone())

        code = self.supervisor.run()

        self.assertEqual(code, 0)
        self.assertFalse(ps.HALT_FILE.exists())
        block = self.supervisor.arms[0]
        self.assertEqual(block["arm_id"], PREV)
        self.assertEqual(block["standby_events"], 3)
        self.assertEqual(
            block["standby_warning"],
            "epoch timing inflated by S0 standby; not a throughput datum",
        )
        for key in (
            "arm_id",
            "exit_code",
            "started_at",
            "ended_at",
            "seconds",
            "standby_events",
            "best_val_ppl",
        ):
            self.assertIn(key, block)
        self.assertIn("standby=3", ps.AUDIT_LOG.read_text(encoding="utf-8"))
        heartbeat = self._read_heartbeat()
        self.assertEqual(heartbeat["arms"][0]["standby_events"], 3)


class QueueDrainTests(SupervisorFixture):
    def test_tail_arm_records_block_and_drains(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "done")])
        self._write_metrics(PREV)
        self._write_metrics(NEXT)

        code = self.supervisor.run()

        self.assertEqual(code, 0)
        exit_doc = json.loads(ps.QUEUE_EXIT_FILE.read_text(encoding="utf-8"))
        self.assertEqual(exit_doc["reason"], "queue_drained")
        self.assertEqual(exit_doc["arms_completed"], [PREV, NEXT])
        self.assertEqual(len(self.supervisor.arms), 2)
        self.assertIn("queue-drained", ps.AUDIT_LOG.read_text(encoding="utf-8"))

    def test_second_run_drains_without_new_wait(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "done")])
        self._write_metrics(PREV)
        self._write_metrics(NEXT)

        first = self.supervisor.run()
        self.assertEqual(first, 0)
        gate_calls_after_first = len(self.gate_calls)

        second = self.supervisor.run()

        self.assertEqual(second, 0)
        self.assertEqual(len(self.gate_calls), gate_calls_after_first)
        exit_doc = json.loads(ps.QUEUE_EXIT_FILE.read_text(encoding="utf-8"))
        self.assertEqual(exit_doc["reason"], "queue_drained")
        self.assertEqual(exit_doc["arms_completed"], [PREV, NEXT])


class GateAndCrashTests(SupervisorFixture):
    def test_gate_hold_twice_halts_condition5(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "pending")])
        self._write_metrics(PREV)
        self.gate_result = _hold()

        code = self.supervisor.run()

        self.assertEqual(code, pipeline_stops.HALT_EXIT_CODE)
        self.assertEqual(len(self.gate_calls), 2)
        self.assertEqual(self.launch_calls, [])
        halt = self._read_halt()
        self.assertEqual(halt["code"], 5)
        self.assertEqual(halt["arm_id"], NEXT)

    def test_gate_hold_once_then_clear_releases_arm(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "done")])
        self._write_metrics(PREV)
        self._write_metrics(NEXT)
        self.gate_result = _hold()

        calls = {"n": 0}

        def gate_runner(prev: str, nxt: str, apply: bool) -> dict:
            calls["n"] += 1
            self.gate_calls.append((prev, nxt, apply))
            return _hold() if calls["n"] == 1 else _cleared()

        self.supervisor._gate_runner = gate_runner
        code = self.supervisor.run()

        self.assertEqual(code, 0)
        self.assertEqual(self.launch_calls, [(NEXT, False)])

    def test_gate_pending_is_waiting_not_hold(self) -> None:
        # A pending gate means the previous arm is still training; counting it
        # as a hold burned the condition-5 budget and halted a live chain.
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "done")])
        self._write_metrics(PREV)
        self._write_metrics(NEXT)

        calls = {"n": 0}

        def gate_runner(prev: str, nxt: str, apply: bool) -> dict:
            calls["n"] += 1
            self.gate_calls.append((prev, nxt, apply))
            if calls["n"] <= 3:
                return {"verdict": ps.post_arm_gate.VERDICT_PENDING}
            return _cleared()

        self.supervisor._gate_runner = gate_runner
        code = self.supervisor.run()

        self.assertEqual(code, 0)
        self.assertEqual(self.gate_calls, [(PREV, NEXT, True)] * 4)
        self.assertEqual(self.launch_calls, [(NEXT, False)])
        self.assertEqual(self.supervisor.counters["gate_holds"], 0)
        self.assertFalse((self.tmp / "control" / "halt.json").exists())

    def test_crash_selfheal_then_second_failure_halt1(self) -> None:
        self._write_queue([self._arm(PREV, "FAILED"), self._arm(NEXT, "pending")])
        self._write_metrics(PREV, loss=4.5)
        self.exit_code = 1

        code = self.supervisor.run()

        self.assertEqual(code, pipeline_stops.HALT_EXIT_CODE)
        self.assertEqual(self.launch_calls, [(PREV, True)])
        halt = self._read_halt()
        self.assertEqual(halt["code"], 1)
        self.assertEqual(halt["evidence"], 1.0)

    def test_test_red_once_retries_second_red_halt(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "pending")])
        self._write_metrics(PREV)
        self.gate_result = _test_red()

        code = self.supervisor.run()

        self.assertEqual(code, pipeline_stops.HALT_EXIT_CODE)
        self.assertEqual(len(self.gate_calls), 2)
        halt = self._read_halt()
        self.assertEqual(halt["code"], 1)


class FailedArmTests(SupervisorFixture):
    def test_failed_arm_halts_without_drain(self) -> None:
        # A FAILED arm that never ran a single step must not be counted as
        # completed, must not write the drain record, and halts condition 1.
        self._write_queue([self._arm(PREV, "FAILED"), self._arm(NEXT, "pending")])
        self._write_metrics(PREV, loss=4.5)
        self.exit_code = 2

        code = self.supervisor.run()

        self.assertEqual(code, pipeline_stops.HALT_EXIT_CODE)
        self.assertEqual(self.gate_calls, [])
        self.assertEqual(self.launch_calls, [(PREV, True)])
        halt = self._read_halt()
        self.assertEqual(halt["code"], 1)
        self.assertEqual(halt["arm_id"], PREV)
        self.assertNotIn(PREV, self.supervisor.completed_arms)
        self.assertFalse(ps.QUEUE_EXIT_FILE.exists())
        audit = ps.AUDIT_LOG.read_text(encoding="utf-8")
        self.assertIn("command=arm_failed", audit)
        self.assertNotIn("queue-drained", audit)

    def test_screen_guard_marker_halts_before_gate(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "pending")])
        self._write_metrics(PREV)
        marker = self.root / f"run-{PREV}" / "keep_awake" / "keep_awake-violation.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(
                {
                    "at": "2026-12-05T18:10:00+08:00",
                    "pid": 13024,
                    "reason": "no DISPLAY holder in powercfg /requests",
                    "requests_excerpt": "DISPLAY:\nNone.",
                }
            ),
            encoding="utf-8",
        )

        code = self.supervisor.run()

        self.assertEqual(code, pipeline_stops.HALT_EXIT_CODE)
        self.assertEqual(self.gate_calls, [])
        self.assertEqual(self.launch_calls, [])
        halt = self._read_halt()
        self.assertEqual(halt["code"], 1)
        self.assertEqual(halt["arm_id"], PREV)
        self.assertIn(ps.SCREEN_GUARD_STATUS, halt["reason"])
        audit = ps.AUDIT_LOG.read_text(encoding="utf-8")
        self.assertIn("command=screen-guard-failed", audit)

    def test_failed_arm_selfheals_to_done_and_continues(self) -> None:
        self._write_queue([self._arm(PREV, "FAILED"), self._arm(NEXT, "done")])
        self._write_metrics(PREV)
        self._write_metrics(NEXT)
        self.exit_code = 0

        def launcher(arm_id: str, resumed: bool) -> dict:
            self.launch_calls.append((arm_id, resumed))
            if resumed:
                doc = json.loads(self.supervisor.queue_file.read_text(encoding="utf-8"))
                for arm in doc["queue"]:
                    if arm["id"] == arm_id:
                        arm["status"] = "done"
                self.supervisor.queue_file.write_text(
                    json.dumps(doc, ensure_ascii=False), encoding="utf-8"
                )
            return {"ok": True, "pid": 999}

        self.supervisor._launcher = launcher

        code = self.supervisor.run()

        self.assertEqual(code, 0)
        self.assertFalse(ps.HALT_FILE.exists())
        self.assertIn(PREV, self.supervisor.completed_arms)
        self.assertEqual(self.gate_calls, [(PREV, NEXT, True)])
        self.assertEqual(self.launch_calls, [(PREV, True), (NEXT, False)])
        audit = ps.AUDIT_LOG.read_text(encoding="utf-8")
        self.assertNotIn("command=arm_failed", audit)

    def test_all_done_chain_drains_with_done_only_completed(self) -> None:
        arm_a, arm_b, arm_c = "arm_a", "arm_b", "arm_c"
        self._write_queue(
            [self._arm(arm_a, "done"), self._arm(arm_b, "done"), self._arm(arm_c, "done")]
        )
        self._write_metrics(arm_a)
        self._write_metrics(arm_b)
        self._write_metrics(arm_c)

        gate_calls: list[tuple[str, str, bool]] = []

        def gate_runner(prev: str, nxt: str, apply: bool) -> dict:
            gate_calls.append((prev, nxt, apply))
            return _cleared()

        def launcher(arm_id: str, resumed: bool) -> dict:
            return {"ok": True, "pid": 999}

        supervisor = ps.PipelineSupervisor(
            [arm_a, arm_b, arm_c],
            dry_run=False,
            root=self.root,
            gate_runner=gate_runner,
            launcher=launcher,
            window_reporter=lambda *_a: self.standby_report,
            sleeper=lambda _s: None,
        )

        code = supervisor.run()

        self.assertEqual(code, 0)
        self.assertFalse(ps.HALT_FILE.exists())
        exit_doc = json.loads(ps.QUEUE_EXIT_FILE.read_text(encoding="utf-8"))
        self.assertEqual(exit_doc["reason"], "queue_drained")
        self.assertEqual(exit_doc["arms_completed"], [arm_a, arm_b, arm_c])
        self.assertEqual(supervisor.completed_arms, [arm_a, arm_b, arm_c])
        self.assertIn("queue-drained", ps.AUDIT_LOG.read_text(encoding="utf-8"))


class StopConditionUnitTests(SupervisorFixture):
    def test_condition3_boundary_values(self) -> None:
        ceiling = pipeline_stops.MECHANISM_HARM_PPL_CEILING
        self.assertEqual(ceiling, 74.3652)
        self.assertIsNone(pipeline_stops.eval_mechanism_harm(arm_id="x", tied=True, ppl=74.3652))
        hit = pipeline_stops.eval_mechanism_harm(arm_id="x", tied=True, ppl=74.3653)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.code, 3)

    def test_condition5_disk_threshold(self) -> None:
        floor = pipeline_stops.MIN_FREE_DISK_BYTES
        below = pipeline_stops.eval_resource(
            arm_id="x", free_bytes=floor - 1, lease_failures=0, gate_holds=0
        )
        self.assertIsNotNone(below)
        self.assertEqual(below.code, 5)
        above = pipeline_stops.eval_resource(
            arm_id="x", free_bytes=floor, lease_failures=0, gate_holds=0
        )
        self.assertIsNone(above)

    def test_condition4_thermal_chain_states(self) -> None:
        clean = {"count": 1, "escalation": {"halted": False, "derated_to": None}}
        self.assertIsNone(pipeline_stops.eval_thermal_chain(arm_id="x", ladder={}, incidents=clean))
        halted = {
            "count": 4,
            "escalation": {"halted": True, "halt_reason": "spent"},
        }
        hit = pipeline_stops.eval_thermal_chain(arm_id="x", ladder={}, incidents=halted)
        self.assertEqual(hit.code, 4)
        derated = {
            "count": 4,
            "escalation": {"halted": False, "derated_to": 1800},
        }
        hit2 = pipeline_stops.eval_thermal_chain(arm_id="x", ladder={}, incidents=derated)
        self.assertEqual(hit2.code, 4)

    def test_condition6_conclusion_reversal(self) -> None:
        self.assertIsNone(
            pipeline_stops.eval_conclusion_reversal(arm_id="x", tied_ppl=70.8, untied_ppl=76.2)
        )
        hit = pipeline_stops.eval_conclusion_reversal(arm_id="x", tied_ppl=76.2, untied_ppl=70.8)
        self.assertEqual(hit.code, 6)

    def test_condition2_anchor_and_identity(self) -> None:
        mismatch = pipeline_stops.eval_anchor_and_identity(
            arm_id="x",
            expected_params=9479190,
            recorded_params=12659734,
            identity_max_abs_diff=None,
            tie_identity_ok=None,
        )
        self.assertEqual(mismatch.code, 2)
        identity = pipeline_stops.eval_anchor_and_identity(
            arm_id="x",
            expected_params=None,
            recorded_params=None,
            identity_max_abs_diff=2e-5,
            tie_identity_ok=None,
        )
        self.assertEqual(identity.code, 2)
        tie = pipeline_stops.eval_anchor_and_identity(
            arm_id="x",
            expected_params=None,
            recorded_params=None,
            identity_max_abs_diff=None,
            tie_identity_ok=False,
        )
        self.assertEqual(tie.code, 2)

    def test_condition1_nan_metrics(self) -> None:
        metrics = {"best_val_loss": float("nan")}
        hit = pipeline_stops.eval_nan_inf_or_crash(
            arm_id="x", metrics=metrics, exit_code=None, crash_attempts=0
        )
        self.assertEqual(hit.code, 1)

    def test_condition1_crash_after_one_self_heal(self) -> None:
        first = pipeline_stops.eval_nan_inf_or_crash(
            arm_id="x", metrics=None, exit_code=1, crash_attempts=1
        )
        self.assertIsNone(first)
        second = pipeline_stops.eval_nan_inf_or_crash(
            arm_id="x", metrics=None, exit_code=1, crash_attempts=2
        )
        self.assertEqual(second.code, 1)


class ResultsMarkdownTests(SupervisorFixture):
    def _rich_metrics(self) -> dict:
        return {
            "variant": "both",
            "parameters": 9479190,
            "best_val_loss": 4.2602,
            "best_val_metric": "all",
            "test_id": {
                "perplexity": 89.7428,
                "top1": 0.2426,
                "subsets": {"word_target": {"perplexity": 151.7408}},
            },
            "test_ood": {
                "perplexity": 120.1,
                "top1": 0.2,
                "subsets": {"word_target": {"perplexity": 160.2}},
            },
        }

    def test_section_written_with_all_fields(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "done")])
        metrics = self._rich_metrics()
        run_dir = self.root / f"run-{PREV}"
        (run_dir / "results").mkdir(parents=True, exist_ok=True)
        (run_dir / "results" / "both_metrics.json").write_text(
            json.dumps(metrics), encoding="utf-8"
        )
        (run_dir / "results" / "both_history.json").write_text(
            json.dumps(
                [
                    {"epoch": 1, "val_loss": 4.5, "val_word_loss": 5.0},
                    {"epoch": 3, "val_loss": 4.26, "val_word_loss": 4.8},
                ]
            ),
            encoding="utf-8",
        )
        self._write_metrics(NEXT)

        code = self.supervisor.run()

        self.assertEqual(code, 0)
        text = ps.RESULTS_MD.read_text(encoding="utf-8")
        self.assertIn(f"## {PREV}", text)
        sections = self.supervisor._parse_results_md(text)
        row = sections[PREV]
        self.assertEqual(len(ps.RESULT_FIELD_ORDER), 21)
        self.assertEqual(list(ps.RESULT_FIELD_ORDER), list(row.keys()))
        self.assertEqual(row["status"], "done")
        self.assertEqual(row["params"], "9479190")
        self.assertEqual(row["expected_params"], "9479190")
        self.assertEqual(row["best_epoch"], "3")
        self.assertEqual(row["test_id_ppl"], "89.7428")
        self.assertEqual(row["test_id_top1"], "0.2426")
        self.assertEqual(row["test_id_word_ppl"], "151.7408")
        self.assertEqual(row["test_ood_ppl"], "120.1000")
        self.assertEqual(row["seed"], "42")
        self.assertEqual(row["resumed"], "false")
        self.assertEqual(row["lock_mhz"], "1900")
        self.assertEqual(row["note"], "null")

    def test_second_record_updates_same_section(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "pending")])
        self._write_metrics(PREV)
        evidence = ps.ArmEvidence(True, "done", 0, None, None, "test")

        self.supervisor._record_arm_block(PREV, evidence)
        self.supervisor._record_arm_block(PREV, evidence)

        text = ps.RESULTS_MD.read_text(encoding="utf-8")
        self.assertEqual(text.count(f"## {PREV}"), 1)
        sections = self.supervisor._parse_results_md(text)
        row = sections[PREV]
        self.assertEqual(row["attempt"], "2")
        self.assertIn("attempts=2", row["note"])

    def test_anchor_mismatch_recorded_in_note(self) -> None:
        self._write_queue([self._arm(PREV, "done"), self._arm(NEXT, "pending")])
        run_dir = self.root / f"run-{PREV}"
        (run_dir / "results").mkdir(parents=True, exist_ok=True)
        metrics = {
            "parameters": 12659734,
            "best_val_loss": 4.26,
            "test_id": {},
            "test_ood": {},
        }
        (run_dir / "results" / "both_metrics.json").write_text(
            json.dumps(metrics), encoding="utf-8"
        )
        evidence = ps.ArmEvidence(True, "done", 0, metrics, None, "test")

        self.supervisor._record_arm_block(PREV, evidence)

        row = self.supervisor._parse_results_md(ps.RESULTS_MD.read_text(encoding="utf-8"))[PREV]
        self.assertIn("ANCHOR_MISMATCH expected=9479190 actual=12659734", row["note"])


if __name__ == "__main__":
    unittest.main()
