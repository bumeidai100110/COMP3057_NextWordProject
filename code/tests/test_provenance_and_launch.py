"""Audit-03 provenance and launch-hardening tests.

Covers: snapshot round-trip and tamper detection, negative out-of-tree path
refusal, retention classification, lifecycle sentinel fingerprinting, and the
static job-detachment contract. All CPU, no training, no GPU.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm import provenance  # noqa: E402
from nwlm.config import Config  # noqa: E402

sys.path.insert(0, str(_CODE_DIR / "tools"))
import gpu_thermal_log  # noqa: E402


class SnapshotTests(unittest.TestCase):
    def test_snapshot_round_trip_verifies_against_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs" / "demo"
            provenance.collect_snapshot(run_dir, command_line=["python", "train.py"])
            ok, reasons = provenance.verify_snapshot(run_dir)
            self.assertTrue(ok, reasons)
            manifest = json.loads((run_dir / "code_snapshot" / "manifest.json").read_text())
            self.assertIn("git_commit", manifest)
            self.assertIn("toolchain", manifest)
            self.assertIn("command_line", manifest)
            self.assertTrue(manifest["files"])

    def test_tampered_snapshot_fails_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs" / "demo"
            provenance.collect_snapshot(run_dir)
            snapshot_dir = run_dir / "code_snapshot"
            one_file = next((snapshot_dir / "nwlm").glob("*.py"))
            one_file.write_text("# tampered\n", encoding="utf-8")
            ok, reasons = provenance.verify_snapshot(run_dir)
            self.assertFalse(ok)
            self.assertTrue(any("hash" in reason for reason in reasons))

    def test_missing_manifest_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs" / "empty"
            ok, reasons = provenance.verify_snapshot(run_dir)
            self.assertFalse(ok)
            self.assertTrue(any("missing" in reason for reason in reasons))


class PathContainmentTests(unittest.TestCase):
    def test_outside_tree_path_is_rejected(self):
        outside = Path(r"C:\comp3057cc\fake-data")
        self.assertIsNone(provenance.resolve_in_tree(outside))
        cfg = Config(data_dir=outside)
        violations = provenance.config_paths_outside_tree(cfg)
        self.assertTrue(any("data_dir" in item for item in violations))

    def test_inside_tree_path_passes(self):
        inside = provenance.REPO_ROOT / "data" / "books"
        self.assertEqual(provenance.resolve_in_tree(inside), inside.resolve())
        cfg = Config(data_dir=inside)
        self.assertEqual(provenance.config_paths_outside_tree(cfg), [])


class RetentionTests(unittest.TestCase):
    def test_verified_snapshot_is_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs" / "ok"
            provenance.collect_snapshot(run_dir)
            self.assertEqual(provenance.retention_status(run_dir), "VERIFIED")

    def test_no_snapshot_no_commit_is_untraceable(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs" / "ghost"
            run_dir.mkdir(parents=True)
            self.assertEqual(provenance.retention_status(run_dir), "UNTRACEABLE")

    def test_recorded_commit_without_snapshot_is_unretained(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs" / "commit-only"
            (run_dir / "results").mkdir(parents=True)
            (run_dir / "results" / "both_metrics.json").write_text(
                json.dumps({"git_commit": "93998d6"}), encoding="utf-8"
            )
            self.assertEqual(provenance.retention_status(run_dir), "UNRETAINED")


class GateTests(unittest.TestCase):
    def test_gate_passes_with_valid_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for name in ("run-a", "run-b"):
                run_dir = Path(tmp) / name
                provenance.collect_snapshot(run_dir)
                runs.append(run_dir)
            with mock.patch.object(provenance, "recent_runs", return_value=runs):
                report = provenance.provenance_gate(limit=2)
            self.assertTrue(report["snapshot_check"]["runs"][0]["passes"])

    def test_gate_fails_when_snapshot_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good"
            provenance.collect_snapshot(good)
            ghost = Path(tmp) / "ghost"
            ghost.mkdir()
            with mock.patch.object(provenance, "recent_runs", return_value=[good, ghost]):
                report = provenance.provenance_gate(limit=2)
            self.assertFalse(report["passes"])

    def test_gate_surfaces_retention_audit_crosscheck(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "good"
            provenance.collect_snapshot(run_dir)
            audit_path = Path(tmp) / "CODE_RETENTION_AUDIT.md"
            audit_path.write_text(
                "| Run | Retention |\n|---|---|\n"
                "| 2026-12-02-arch-a1-tie | UNTRACEABLE |\n",
                encoding="utf-8",
            )
            with mock.patch.object(provenance, "RETENTION_AUDIT", audit_path):
                report = provenance.provenance_gate(limit=1)
            crosscheck = report["retention_audit"]
            self.assertTrue(crosscheck["present"])
            self.assertEqual(
                crosscheck["entries"]["2026-12-02-arch-a1-tie"], "UNTRACEABLE"
            )

    def test_gate_reports_audit_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "good"
            provenance.collect_snapshot(run_dir)
            missing = Path(tmp) / "no-audit.md"
            with mock.patch.object(provenance, "RETENTION_AUDIT", missing):
                report = provenance.provenance_gate(limit=1)
            self.assertFalse(report["retention_audit"]["present"])
            self.assertEqual(report["retention_audit"]["entries"], {})


class SentinelTests(unittest.TestCase):
    def test_not_started(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(gpu_thermal_log.classify_run(Path(tmp)), "NOT_STARTED")

    def test_orphaned_when_started_without_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            gpu_thermal_log.write_sentinel(Path(tmp), "started.json", {"command": ["x"]})
            self.assertEqual(gpu_thermal_log.classify_run(Path(tmp)), "ORPHANED")

    def test_finished_after_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            gpu_thermal_log.write_sentinel(Path(tmp), "started.json", {"command": ["x"]})
            gpu_thermal_log.write_sentinel(Path(tmp), "finished.json", {"exit_code": 0})
            self.assertEqual(gpu_thermal_log.classify_run(Path(tmp)), "FINISHED")


class JobDetachmentStaticTests(unittest.TestCase):
    def test_launcher_declares_breakaway_flag_and_channel(self):
        source = (_CODE_DIR / "tools" / "b3_launch_detached.py").read_text(encoding="utf-8")
        self.assertIn("CREATE_BREAKAWAY_FROM_JOB", source)
        self.assertIn("--detach-job", source)
        self.assertIn("JOB_DETACH_CHANNEL", source)
        # The default path must keep the documented historical flags; breakaway
        # is opt-in, so comparability with prior arms is not silently changed.
        self.assertIn("CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP", source)


if __name__ == "__main__":
    unittest.main()
