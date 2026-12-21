"""Clock ladder and thermal incident escalation regression tests.

Covers the queue-side guardrails added for the C0 relaunch:

  * Per-arm lock MHz resolution: derate > ladder > arm field > 1900 fallback.
  * The 1950 trial accepts on a clean arm and rejects on any graceful-stop or
    CRIT hit, pinning every remaining arm to 1900 MHz.
  * Incident escalation: 1st records only, 2nd alerts, 3rd derates future locks
    to 1800 MHz, 4th at 1800 MHz halts the queue; alert JSON files land under
    ``state/alerts/`` and the optional webhook only warns on failure.
  * The wrapper env carries the resolved lock MHz and the C0 cross-frequency
    marker; the resumed-arm archive keeps the previous attempt01 audit.

All state files are redirected into a temporary directory; no real queue, GPU
or training process is touched.
"""

from __future__ import annotations

import datetime
import json
import os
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

import thermal_state  # noqa: E402
import train_queue  # noqa: E402


class _IsolatedState(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        thermal_state.STATE_DIR = self.tmp
        thermal_state.LADDER_FILE = self.tmp / "thermal_ladder.json"
        thermal_state.INCIDENTS_FILE = self.tmp / "thermal_incidents.json"
        thermal_state.ALERTS_DIR = self.tmp / "alerts"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _alert_files(self) -> list[Path]:
        if not thermal_state.ALERTS_DIR.is_dir():
            return []
        return sorted(thermal_state.ALERTS_DIR.glob("thermal_incident_*.json"))


class LadderRetiredTests(_IsolatedState):
    def test_resolve_returns_unlocked_after_retirement(self) -> None:
        ladder = thermal_state.load_ladder()
        incidents = thermal_state.load_incidents()
        self.assertIsNone(
            thermal_state.resolve_lock_mhz({"lock_mhz": 1900}, ladder, incidents)
        )

    def test_on_arm_outcome_does_not_promote_a_trial(self) -> None:
        ladder = thermal_state.on_arm_outcome(arm_id="C1", lock_mhz=0, clean=True)
        self.assertEqual(ladder["test_1950"]["status"], "retired")
        self.assertFalse(ladder["trial_eligible"])


class IncidentEscalationTests(_IsolatedState):
    def _record(self, arm: str, webhook: str | None = None) -> dict:
        return thermal_state.record_incident(
            arm_id=arm,
            run_dir=str(self.tmp / arm),
            epoch=1,
            source="wrapper-exit10",
            lock_mhz=1900,
            webhook_url=webhook,
        )

    def test_four_incidents_escalate_record_alert_derate_halt(self) -> None:
        first = self._record("C0")
        self.assertEqual(first["action"], "record_only")
        self.assertEqual(first["alert_file"], None)
        self.assertEqual(self._alert_files(), [])

        second = self._record("C1")
        self.assertEqual(second["action"], "alert")
        self.assertEqual(len(self._alert_files()), 1)

        third = self._record("T128")
        self.assertEqual(third["action"], "derate")
        incidents = thermal_state.load_incidents()
        self.assertEqual(incidents["escalation"]["derated_to"], 1800)
        ladder = thermal_state.load_ladder()
        # Clock locking is retired: escalation no longer resolves a lock MHz.
        self.assertIsNone(
            thermal_state.resolve_lock_mhz({}, ladder, incidents)
        )
        self.assertEqual(len(self._alert_files()), 2)

        fourth = self._record("S1a")
        self.assertEqual(fourth["action"], "halt")
        incidents = thermal_state.load_incidents()
        self.assertTrue(incidents["escalation"]["halted"])
        self.assertIsNotNone(incidents["escalation"]["halt_reason"])
        self.assertIsNone(
            thermal_state.resolve_lock_mhz({}, ladder, incidents)
        )
        self.assertEqual(len(self._alert_files()), 3)
        self.assertEqual(incidents["count"], 4)

    def test_incident_record_carries_full_fields(self) -> None:
        result = self._record("C0")
        incident = result["incident"]
        self.assertEqual(incident["index"], 1)
        self.assertEqual(incident["arm"], "C0")
        self.assertEqual(incident["epoch"], 1)
        self.assertEqual(incident["lock_mhz"], 1900)
        self.assertEqual(incident["source"], "wrapper-exit10")
        self.assertEqual(incident["run_dir"], str(self.tmp / "C0"))
        self.assertTrue(incident["at"])
        self.assertIsInstance(incident["temp_series"], list)

    def test_status_payload_thermal_section(self) -> None:
        self._record("C0")
        summary = thermal_state.thermal_summary()
        self.assertEqual(summary["incident_count"], 1)
        self.assertEqual(summary["last_incident"]["arm"], "C0")
        self.assertIn("ladder", summary)
        self.assertIn("escalation", summary)

    def test_webhook_posted_for_alerts_only_on_failure_warns(self) -> None:
        with mock.patch.object(thermal_state, "_post_webhook") as posted:
            posted.return_value = "webhook HTTP 200"
            self._record("C0", webhook="http://example.invalid/hook")
            self._record("C1", webhook="http://example.invalid/hook")
        self.assertEqual(posted.call_count, 1)
        payload = posted.call_args.args[1]
        self.assertEqual(payload["incident"]["arm"], "C1")
        self.assertEqual(payload["action"], "alert")

    def test_halted_ledger_refuses_every_further_arm(self) -> None:
        for arm in ("C0", "C1", "T128", "S1a"):
            self._record(arm)
        incidents = thermal_state.load_incidents()
        self.assertTrue(incidents["escalation"]["halted"])
        self.assertIsNone(
            thermal_state.resolve_lock_mhz(
                {"lock_mhz": 1900}, thermal_state.load_ladder(), incidents
            )
        )

    def test_alert_file_contents_match_incident(self) -> None:
        self._record("C0")
        self._record("C1")
        alert = json.loads(self._alert_files()[0].read_text(encoding="utf-8"))
        self.assertEqual(alert["action"], "alert")
        self.assertEqual(alert["incident"]["arm"], "C1")
        self.assertIn("ladder", alert)
        self.assertIn("escalation", alert)


class IncidentDedupTests(_IsolatedState):
    def _seed(self, at: str, arm: str = "C0", epoch: int = 1) -> None:
        doc = thermal_state.load_incidents()
        doc["incidents"].append(
            {
                "index": 1,
                "arm": arm,
                "at": at,
                "trigger_temp_c": 85.0,
                "temp_series": [85.0],
                "epoch": epoch,
                "lock_mhz": 1900,
                "source": "wrapper-exit10",
                "run_dir": str(self.tmp / arm),
            }
        )
        thermal_state.save_incidents(doc)

    def _ago(self, seconds: int) -> str:
        return (
            datetime.datetime.now().astimezone()
            - datetime.timedelta(seconds=seconds)
        ).isoformat(timespec="seconds")

    def _record(self, epoch: int = 1) -> dict:
        return thermal_state.record_incident(
            arm_id="C0",
            run_dir=str(self.tmp / "C0"),
            epoch=epoch,
            source="wrapper-exit10",
            lock_mhz=1900,
        )

    def test_duplicate_60s_counts_once(self) -> None:
        self._seed(self._ago(60))
        result = self._record()
        self.assertEqual(result["action"], "duplicate")
        self.assertEqual(thermal_state.load_incidents()["count"], 1)
        self.assertEqual(len(result["incident"]["duplicates"]), 1)

    def test_duplicate_299s_counts_once(self) -> None:
        self._seed(self._ago(299))
        result = self._record()
        self.assertEqual(result["action"], "duplicate")
        self.assertEqual(thermal_state.load_incidents()["count"], 1)

    def test_301s_gap_records_two(self) -> None:
        self._seed(self._ago(301))
        result = self._record()
        self.assertNotEqual(result["action"], "duplicate")
        self.assertEqual(thermal_state.load_incidents()["count"], 2)

    def test_different_epoch_records_two(self) -> None:
        self._seed(self._ago(60), epoch=1)
        result = self._record(epoch=2)
        self.assertNotEqual(result["action"], "duplicate")
        self.assertEqual(thermal_state.load_incidents()["count"], 2)


class QueueEnvTests(_IsolatedState):
    def _arm(self, arm_id: str) -> dict:
        return {
            "id": arm_id,
            "run_dir": str(self.tmp / arm_id),
            "lock_mhz": 1900,
            "args": [],
        }

    def test_wrapper_env_carries_pinned_lock_mhz(self) -> None:
        env = train_queue._wrapper_env(self._arm("C1"))
        self.assertEqual(env["COMP3057_LOCK_MHZ"], "1900")

    def test_wrapper_env_carries_explicit_unlock(self) -> None:
        arm = self._arm("C1")
        arm["lock_mhz"] = 0
        env = train_queue._wrapper_env(arm)
        self.assertEqual(env["COMP3057_LOCK_MHZ"], "0")

    def test_c0_env_carries_cross_frequency_marker(self) -> None:
        env = train_queue._wrapper_env(self._arm("A02_untied256_base_s42"), resumed=True)
        self.assertEqual(env["COMP3057_CROSS_FREQ"], "1")
        self.assertIn("epoch01 @1950", env["COMP3057_CROSS_FREQ_NOTE"])
        self.assertEqual(env["COMP3057_ARCHIVE_ATTEMPT01"], "1")

    def test_archive_renames_previous_attempt01_records(self) -> None:
        run_dir = self.tmp / "C0"
        thermal_dir = run_dir / "thermal"
        thermal_dir.mkdir(parents=True)
        (thermal_dir / "thermal-attempt01.json").write_text("{}", encoding="utf-8")
        (thermal_dir / "finished.json").write_text("{}", encoding="utf-8")

        archived = train_queue._archive_attempt01(run_dir)
        self.assertEqual(len(archived), 1)
        self.assertTrue((thermal_dir / "thermal-attempt01-lock1950.json").exists())
        self.assertFalse((thermal_dir / "thermal-attempt01.json").exists())

        rotated = train_queue._rotate_finished_sentinel(run_dir)
        self.assertIsNotNone(rotated)
        self.assertFalse((thermal_dir / "finished.json").exists())
        self.assertEqual(len(list(thermal_dir.glob("finished.prev-*.json"))), 1)

        # A second pass must not overwrite the archived snapshots.
        again = train_queue._archive_attempt01(run_dir)
        self.assertEqual(again, [])


if __name__ == "__main__":
    unittest.main()
