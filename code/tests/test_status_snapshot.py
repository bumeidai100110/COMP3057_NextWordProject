"""Tests for the T-0029 status snapshot renderer.

Covers the lifecycle derivation ladder (done / running / aborted / paused /
unknown), gate record validity, the launch-head / next-pending split, partial
eval marking, the snapshot assembly drift translation, and the ``--verify``
mismatch path. No GPU is probed and no real state file is written; reconciler
rules are exercised through a stub that mirrors the ``reconcile_state``
read-only surface used by ``status_snapshot``.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
for _path in (str(_CODE_DIR), str(_TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import status_snapshot as ss  # noqa: E402


def _terminal(status: str, exit_code: int | None = None,
              exit_source: str | None = None,
              stopped_at_epoch: int | None = None) -> dict[str, object]:
    return {"status": status, "exit_code": exit_code, "exit_source": exit_source,
            "stopped_at_epoch": stopped_at_epoch, "evidence": []}


def _evidence(terminal: dict[str, object] | None = None) -> dict[str, object]:
    return {"terminal": terminal, "has_metrics": False, "checkpoint_count": 0,
            "dir": "runs/v2/x-arm"}


def _touch(run_dir: Path, name: str, payload: object) -> None:
    path = run_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


class LifecycleDerivationTests(unittest.TestCase):
    """The done / running / aborted / paused / unknown ladder."""

    def test_done_terminal_maps_to_done(self) -> None:
        with self._run_dir() as run_dir:
            _touch(run_dir, "thermal/finished.json", {"exit_code": 0})
            status = ss.derive_lifecycle(_evidence(_terminal("done", 0, "child")), run_dir)
            self.assertEqual(status, "done")

    def test_running_terminal_maps_to_running(self) -> None:
        with self._run_dir() as run_dir:
            status = ss.derive_lifecycle(_evidence(_terminal("running")), run_dir)
            self.assertEqual(status, "running")

    def test_started_without_terminal_is_running(self) -> None:
        with self._run_dir() as run_dir:
            _touch(run_dir, "thermal/started.json", {"label": "X"})
            status = ss.derive_lifecycle(_evidence(_terminal("unknown")), run_dir)
            self.assertEqual(status, "running")

    def test_failed_terminal_maps_to_aborted(self) -> None:
        with self._run_dir() as run_dir:
            status = ss.derive_lifecycle(_evidence(_terminal("failed", 1, "child")), run_dir)
            self.assertEqual(status, "aborted")

    def test_paused_terminal_is_paused_not_aborted(self) -> None:
        with self._run_dir() as run_dir:
            status = ss.derive_lifecycle(
                _evidence(_terminal("paused", 10, "child", 2)), run_dir)
            self.assertEqual(status, "paused")

    def test_no_terminal_or_started_record_is_unknown(self) -> None:
        with self._run_dir() as run_dir:
            status = ss.derive_lifecycle(_evidence(_terminal("unknown")), run_dir)
            self.assertEqual(status, "unknown")

    def _run_dir(self):
        class _Ctx:
            def __enter__(self_inner) -> Path:
                self_inner.tmp = tempfile.TemporaryDirectory()
                return Path(self_inner.tmp.name)

            def __exit__(self_inner, *exc: object) -> None:
                self_inner.tmp.cleanup()

        return _Ctx()


class GateValidityTests(unittest.TestCase):
    """A launched verdict must match the arm the launch block started."""

    def test_launch_arm_matches_next_is_valid(self) -> None:
        record = {"verdict": "launched", "next": "B", "launch": {"arm_id": "B"}}
        gate = ss.evaluate_gate(record, correction_present=False)
        self.assertTrue(gate["valid"])
        self.assertEqual(gate["kind"], "apply")
        self.assertIn("matches", gate["note"])

    def test_launch_arm_mismatch_is_invalid(self) -> None:
        record = {
            "verdict": "launched",
            "next": "A08_tied256_interlyr_s43",
            "launch": {"arm_id": "A14_tied256_copyctx_s43"},
        }
        gate = ss.evaluate_gate(record, correction_present=True)
        self.assertFalse(gate["valid"])
        self.assertIn("A14_tied256_copyctx_s43", gate["note"])
        self.assertIn("A08_tied256_interlyr_s43", gate["note"])
        self.assertIn("CORRECTION", gate["note"])

    def test_non_launch_verdict_is_valid(self) -> None:
        record = {"verdict": "preflight_failed", "next": "B", "launch": None}
        gate = ss.evaluate_gate(record, correction_present=False)
        self.assertTrue(gate["valid"])

    def test_dry_run_record_is_not_applied(self) -> None:
        record = {"verdict": "cleared", "mode": "dry_run", "launched": False,
                  "would_launch": True, "next": "A12", "launch": None}
        gate = ss.evaluate_gate(record, correction_present=False,
                                file_name="A07__A08-dryrun-20261206T135721.json")
        self.assertTrue(gate["valid"])
        self.assertEqual(gate["kind"], "dry_run")
        self.assertEqual(gate["note_key"], "gate_note_dry_run")
        self.assertFalse(gate["launched"])

    def test_pre_dryrun_backup_is_not_a_verdict(self) -> None:
        record = {"verdict": "cleared", "mode": "dry_run", "launched": False}
        gate = ss.evaluate_gate(record, correction_present=False,
                                file_name="x-pre-dryrun-20261206T135710.json")
        self.assertTrue(gate["valid"])
        self.assertEqual(gate["kind"], "backup")
        self.assertEqual(gate["note_key"], "gate_note_backup")


def _head_report(queue_doc: dict[str, object], active: object = None) -> dict[str, object]:
    queue = queue_doc.get("queue", [])
    head = next((a for a in queue if a["status"] in {"pending", "ABORTED", "PAUSED"}), None)
    pending = next((a for a in queue if a["status"] == "pending"), None)
    return {
        "launch_head": ({"arm_id": head["id"], "status": head["status"],
                         "startable": head["status"] == "pending", "reason": "stub"}
                        if head else None),
        "next_pending": ({"arm_id": pending["id"], "blocked_by": None}
                         if pending else None),
    }


def _fake_reconcile(rows: list[dict[str, object]]) -> SimpleNamespace:
    return SimpleNamespace(
        QUEUE_PRESERVE={"superseded", "blocked", "gated", "PAUSED", "ABORTED", "FAILED"},
        REGISTRY_PRESERVE={"parked_by_user"},
        LIFECYCLE_QUEUE={"pending", "running", "done", "eval_pending"},
        EVAL_PENDING="eval_pending",
        collect=lambda _queue, _registry: rows,
        head_report=_head_report,
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _base_root(root: Path) -> None:
    _write_json(root / "state" / "training_queue.json", {"queue": []})
    _write_json(root / "state" / "arm_registry.json", {"arms": []})


def _gpu_info() -> dict[str, object]:
    return {"gpu_name": "test-gpu", "mem_total_mib": 12282, "clock_mhz": 1905,
            "temp_c": 82.0, "power_w": 80.0, "util_pct": 74, "locked": False}


class SnapshotAssemblyTests(unittest.TestCase):
    def test_drift_is_translated_from_reconciler_rows(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _base_root(root)
            rows = [{
                "arm_id": "X_arm", "dir": "x-arm",
                "evidence": _evidence(_terminal("unknown")),
                "queue_status": "running", "registry_status": None,
                "expected_queue_status": "eval_pending",
                "expected_registry_status": "planned",
                "drifts": [{"source": "queue", "recorded": "running",
                            "expected": "eval_pending"}],
            }]
            snap = ss.build_snapshot(root, _fake_reconcile(rows), gpu_info=_gpu_info())
            self.assertEqual(snap["drift"][0]["kind"], "queue_status")
            self.assertEqual(snap["drift"][0]["claimed"], "running")
            self.assertEqual(snap["drift"][0]["derived"], "eval_pending")
            self.assertEqual(snap["arms"][0]["id"], "X_arm")
            for field in ("val_loss", "id_ppl", "ood_ppl", "id_top1", "ood_top1"):
                self.assertEqual(snap["arms"][0][field], "unknown")

    def test_paused_queue_item_records_terminal_fields(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write_json(root / "state" / "training_queue.json", {
                "queue": [{"id": "X_arm", "status": "PAUSED",
                           "run_dir": "runs/v2/x-arm", "pause_count": 1,
                           "paused_epoch": 2,
                           "resume_from": "runs/v2/x-arm/checkpoints/epoch_02.pt"}]
            })
            _write_json(root / "state" / "arm_registry.json", {"arms": []})
            run_dir = root / "runs" / "2026-12-03-corpus-v2" / "x-arm"
            run_dir.mkdir(parents=True)
            rows = [{
                "arm_id": "X_arm", "dir": "x-arm",
                "evidence": _evidence(_terminal("paused", 10, "child", 2)),
                "queue_status": "PAUSED", "registry_status": None,
                "expected_queue_status": "eval_pending",
                "expected_registry_status": "planned", "drifts": [],
            }]
            snap = ss.build_snapshot(root, _fake_reconcile(rows), gpu_info=_gpu_info())
            item = snap["queue"]["items"][0]
            self.assertEqual(item["exit_code"], 10)
            self.assertEqual(item["exit_source"], "child")
            self.assertEqual(item["paused_epoch"], 2)
            self.assertEqual(item["stopped_at_epoch"], 2)
            self.assertEqual(item["resume_from"],
                             "runs/v2/x-arm/checkpoints/epoch_02.pt")
            self.assertEqual(snap["arms"][0]["status"], "paused")

    def test_partial_eval_marker_flags_figures(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _base_root(root)
            run_dir = root / "runs" / "2026-12-03-corpus-v2" / "x-arm"
            _touch(run_dir, "results/partial_eval.json", {
                "epochs_completed": 2, "epochs_planned": 30,
                "stop_reason": "paused", "exit_code": 10, "exit_source": "child",
                "keys_that_are_partial": ["best_val_loss", "test_id.perplexity"],
            })
            rows = [{
                "arm_id": "X_arm", "dir": "x-arm",
                "evidence": _evidence(_terminal("paused", 10, "child", 2)),
                "queue_status": "PAUSED", "registry_status": None,
                "expected_queue_status": "eval_pending",
                "expected_registry_status": "planned", "drifts": [],
            }]
            snap = ss.build_snapshot(root, _fake_reconcile(rows), gpu_info=_gpu_info())
            arm = snap["arms"][0]
            self.assertTrue(arm["partial"])
            self.assertEqual(arm["epochs_completed"], 2)
            self.assertEqual(arm["epochs_planned"], 30)
            self.assertEqual(arm["stop_reason"], "paused")
            self.assertIn("partial_eval.json#keys_that_are_partial", arm["source"])

    def test_superseded_partial_marker_is_not_partial(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _base_root(root)
            run_dir = root / "runs" / "2026-12-03-corpus-v2" / "x-arm"
            _touch(run_dir, "results/partial_eval.json", {
                "epochs_completed": 2, "epochs_planned": 30,
                "stop_reason": "paused",
                "superseded_by": "results/both_metrics.json",
                "superseded_at": "2026-12-06T13:36:37+08:00",
                "keys_that_are_partial": ["best_val_loss"],
            })
            rows = [{
                "arm_id": "X_arm", "dir": "x-arm",
                "evidence": _evidence(_terminal("done", 0, "child")),
                "queue_status": "done", "registry_status": None,
                "expected_queue_status": "done",
                "expected_registry_status": "planned", "drifts": [],
            }]
            snap = ss.build_snapshot(root, _fake_reconcile(rows), gpu_info=_gpu_info())
            arm = snap["arms"][0]
            self.assertFalse(arm["partial"])
            self.assertNotIn("partial_eval.json#keys_that_are_partial", arm["source"])

    def test_stale_active_record_keeps_pending_arm_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write_json(root / "state" / "training_queue.json", {
                "queue": [{"id": "A08_tied256_interlyr_s43", "status": "done"},
                          {"id": "A12_tied256_copyctx_s44", "status": "pending"}]
            })
            _write_json(root / "state" / "arm_registry.json", {"arms": []})
            _write_json(root / "state" / "control" / "active_run.json", {
                "arm": "A08_tied256_interlyr_s43", "supervisor_pid": 12272,
                "started_at": "2026-12-06T12:10:57+08:00",
            })
            rows = [{
                "arm_id": "A08_tied256_interlyr_s43", "dir": "x-arm",
                "evidence": _evidence(_terminal("done", 0, "child")),
                "queue_status": "done", "registry_status": None,
                "expected_queue_status": "done",
                "expected_registry_status": "planned", "drifts": [],
            }]
            snap = ss.build_snapshot(root, _fake_reconcile(rows), gpu_info=_gpu_info())
            self.assertTrue(snap["active_record"]["stale"])
            self.assertEqual(snap["active_record"]["pid"], 12272)
            self.assertFalse(snap["queue"]["launch_head"]["startable"])
            self.assertTrue(snap["queue"]["next_pending"]["blocked_by"])

    def test_head_split_passthrough(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write_json(root / "state" / "training_queue.json", {
                "queue": [
                    {"id": "A08", "status": "PAUSED"},
                    {"id": "A12", "status": "pending"},
                ]
            })
            _write_json(root / "state" / "arm_registry.json", {"arms": []})
            rows: list[dict[str, object]] = []
            snap = ss.build_snapshot(root, _fake_reconcile(rows), gpu_info=_gpu_info())
            self.assertEqual(snap["queue"]["launch_head"]["arm_id"], "A08")
            self.assertFalse(snap["queue"]["launch_head"]["startable"])
            self.assertEqual(snap["queue"]["next_pending"]["arm_id"], "A12")

    def test_missing_metrics_are_unknown_never_zero(self) -> None:
        metrics = {"best_val_loss": 4.25, "test_id": {"perplexity": 90.4, "top1": 0.24},
                   "test_ood": {"perplexity": 99.3, "top1": 0.23}}
        figures, source = ss._metrics_figures(metrics)
        self.assertEqual(figures["val_loss"], 4.25)
        self.assertEqual(figures["id_ppl"], 90.4)
        self.assertIn("both_metrics.json#best_val_loss", source)
        empty, empty_source = ss._metrics_figures({})
        for value in empty.values():
            self.assertEqual(value, "unknown")
        self.assertIn("missing", empty_source)


class VerifyMismatchTests(unittest.TestCase):
    def _rows(self) -> list[dict[str, object]]:
        return [{
            "arm_id": "X_arm", "dir": "x-arm",
            "evidence": _evidence(_terminal("done", 0, "child")),
            "queue_status": "done", "registry_status": None,
            "expected_queue_status": "done",
            "expected_registry_status": "planned", "drifts": [],
        }]

    def test_identical_snapshots_have_no_diff(self) -> None:
        snap = _minimal_snapshot()
        self.assertEqual(ss.compare_snapshots(snap, snap), [])

    def test_perturbed_arm_figure_is_detected(self) -> None:
        fresh = _minimal_snapshot()
        stored = json.loads(json.dumps(fresh))
        stored["arms"][0]["id_ppl"] = "999.0000"
        diffs = ss.compare_snapshots(fresh, stored)
        self.assertTrue(any("arms" in d for d in diffs))

    def test_run_verify_reports_page_and_snapshot_drift(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _base_root(root)
            rows = self._rows()
            snap = ss.build_snapshot(root, _fake_reconcile(rows), gpu_info=_gpu_info())
            snap_file = root / "state" / "status_snapshot.json"
            dash_file = root / "report" / "dashboard.html"
            ss.write_outputs(snap, [], snap_file, dash_file)

            self.assertEqual(ss.run_verify(root, _fake_reconcile(rows),
                                          snap_file, dash_file,
                                          gpu_info=_gpu_info()), [])

            stored = json.loads(snap_file.read_text(encoding="utf-8"))
            stored["arms"][0]["ood_ppl"] = "1.0000"
            snap_file.write_text(json.dumps(stored), encoding="utf-8")
            diffs = ss.run_verify(root, _fake_reconcile(rows), snap_file,
                                  dash_file, gpu_info=_gpu_info())
            self.assertTrue(diffs)

    def test_page_snapshot_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _base_root(root)
            rows = self._rows()
            snap = ss.build_snapshot(root, _fake_reconcile(rows), gpu_info=_gpu_info())
            dash_file = root / "report" / "dashboard.html"
            dash_file.parent.mkdir(parents=True)
            dash_file.write_text(ss.render_html(snap, []), encoding="utf-8")
            page = ss.extract_page_snapshot(dash_file)
            self.assertIsNotNone(page)
            self.assertEqual(page["arms"][0]["id"], "X_arm")


class ComparisonTableTests(unittest.TestCase):
    """Conclusion table: derived figures, rank medians, seed-baseline deltas."""

    def _write_metrics(self, run_dir: Path, ppl_id: float, ppl_ood: float,
                       loss: float) -> None:
        metrics = {
            "parameters": 9479190,
            "best_val_loss": loss,
            "test_id": {"perplexity": ppl_id, "top1": 0.24, "top5": 0.47},
            "test_ood": {"perplexity": ppl_ood, "top1": 0.23, "top5": 0.46},
        }
        _touch(run_dir, "results/both_metrics.json", metrics)

    def _write_rank(self, run_dir: Path, median_id: float, median_ood: float) -> None:
        records = [
            {"split": "id", "denominator": "overall", "median": median_id},
            {"split": "ood", "denominator": "overall", "median": median_ood},
        ]
        _touch(run_dir, "results/rank_stats.json", {"records": records})

    def test_row_derives_val_ppl_and_reads_rank_medians(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run_dir = Path(raw) / "x-arm"
            self._write_metrics(run_dir, 50.0, 60.0, 4.0)
            self._write_rank(run_dir, 6.0, 7.0)
            row = ss._comparison_row("X_arm", run_dir, {})
            self.assertEqual(row["params_anchor"], 9479190)
            self.assertAlmostEqual(row["val_ppl"], math.exp(4.0), places=6)
            self.assertTrue(row["val_ppl_derived"])
            self.assertEqual(row["median_id"], 6.0)
            self.assertEqual(row["median_ood"], 7.0)
            self.assertFalse(row["rank_missing"])
            self.assertIn("results/both_metrics.json#parameters", row["source"])
            self.assertIn("results/rank_stats.json", row["source"])

    def test_missing_bundle_is_flagged_not_failed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run_dir = Path(raw) / "x-arm"
            self._write_metrics(run_dir, 50.0, 60.0, 4.0)
            self._write_rank(run_dir, 6.0, 7.0)
            row = ss._comparison_row("X_arm", run_dir, {})
            self.assertTrue(row["bundle_missing"])
            self.assertEqual(row["bundle"], "missing")
            self.assertEqual(row["prompt_participation"], "skipped_no_bundle")
            # Real metrics still render; the missing bundle is not a failed arm.
            self.assertEqual(row["id_ppl"], 50.0)
            self.assertNotIn(row["status"], ("failed", "aborted"))

    def test_present_bundle_participates(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run_dir = Path(raw) / "x-arm"
            self._write_metrics(run_dir, 50.0, 60.0, 4.0)
            (run_dir / "checkpoints").mkdir(parents=True)
            (run_dir / "checkpoints" / "both.pt").write_bytes(b"x")
            row = ss._comparison_row("X_arm", run_dir, {})
            self.assertFalse(row["bundle_missing"])
            self.assertEqual(row["bundle"], "present")
            self.assertEqual(row["prompt_participation"], "participated")

    def test_deltas_against_same_seed_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            runs = root / "runs" / "v2"
            spec = {
                "A01_tied256_base_s42": ("a01", 89.742806521837, 98.6211520147203, 4.2602),
                "A11_tied256_copyctx_s42": ("a11", 89.81759894973646, 97.37730390520036, 4.2612),
                "A04_tied256_base_s43": ("a04", 89.99829402952446, 98.24802991457344, 4.2619),
                "A14_tied256_copyctx_s43": ("a14", 90.4118133896976, 99.3417313840298, 4.2586),
                "A08_tied256_interlyr_s43": ("a08", 90.76515690279858, 100.21901828050567, 4.2563),
            }
            rows = []
            registry: dict[str, object] = {}
            mech = {"A11_tied256_copyctx_s42": "copyctx",
                    "A14_tied256_copyctx_s43": "copyctx",
                    "A08_tied256_interlyr_s43": "interlyr"}
            for arm_id, (dirname, id_ppl, ood_ppl, loss) in spec.items():
                d = runs / dirname
                self._write_metrics(d, id_ppl, ood_ppl, loss)
                self._write_rank(d, 6.0, 7.0)
                rows.append({"arm_id": arm_id, "dir": dirname})
                registry[arm_id] = {"arch": "tied256",
                                    "mechanism": mech.get(arm_id, "base"), "seed": 42}

            comp = ss._build_comparison(rows, registry, runs)
            by_id = {r["id"]: r for r in comp["main"]}
            a11 = by_id["A11_tied256_copyctx_s42"]
            a14 = by_id["A14_tied256_copyctx_s43"]
            a08 = by_id["A08_tied256_interlyr_s43"]
            self.assertEqual(a11["baseline_id"], "A01_tied256_base_s42")
            self.assertEqual(a14["baseline_id"], "A04_tied256_base_s43")
            self.assertEqual(a08["baseline_id"], "A04_tied256_base_s43")
            self.assertEqual(round(a11["delta_id_ppl"], 4), 0.0748)
            self.assertEqual(round(a11["delta_ood_ppl"], 4), -1.2438)
            self.assertEqual(round(a14["delta_id_ppl"], 4), 0.4135)
            self.assertEqual(round(a14["delta_ood_ppl"], 4), 1.0937)
            self.assertEqual(round(a08["delta_id_ppl"], 4), 0.7669)
            self.assertEqual(round(a08["delta_ood_ppl"], 4), 1.9710)
            self.assertEqual(by_id["A01_tied256_base_s42"]["delta_id_ppl"], ss.UNKNOWN)

    def test_repro_class_from_arch_mechanism(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            run_dir = Path(raw) / "x"
            self._write_metrics(run_dir, 50.0, 60.0, 4.0)
            cases = [
                ({"arch": "tied256", "mechanism": "base"}, "stable"),
                ({"arch": "tied256", "mechanism": "interlyr"}, "non_reproduced"),
                ({"arch": "tied256", "mechanism": "copyctx"}, "non_reproduced"),
                ({"arch": "tied256", "mechanism": "copyembed"}, "single"),
            ]
            for reg, expected in cases:
                row = ss._comparison_row("X", run_dir, {"X": reg})
                self.assertEqual(row["repro"], expected)

    def test_anomaly_note_recomputed_from_main_rows(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            runs = Path(raw) / "runs"
            spec = {
                "A01_tied256_base_s42": ("a01", 89.74, 98.62, 4.2602),
                "A04_tied256_base_s43": ("a04", 89.99, 98.24, 4.2619),
                "A07_tied256_interlyr_s42": ("a07", 89.50, 97.90, 4.2540),
                "A08_tied256_interlyr_s43": ("a08", 90.7652, 100.2190, 4.2563),
            }
            rows = []
            registry: dict[str, object] = {}
            mech = {"A07_tied256_interlyr_s42": "interlyr",
                    "A08_tied256_interlyr_s43": "interlyr"}
            for arm_id, (dirname, id_ppl, ood_ppl, loss) in spec.items():
                d = runs / dirname
                self._write_metrics(d, id_ppl, ood_ppl, loss)
                rows.append({"arm_id": arm_id, "dir": dirname})
                registry[arm_id] = {"arch": "tied256",
                                    "mechanism": mech.get(arm_id, "base")}
            comp = ss._build_comparison(rows, registry, runs)
            an = comp["anomaly"]
            self.assertIsNotNone(an)
            self.assertEqual(an["arm"], "A08_tied256_interlyr_s43")
            self.assertEqual(an["rank_val"], 2)
            self.assertEqual(an["lowest"], "A07_tied256_interlyr_s42")
            self.assertEqual(an["baseline"], "A04_tied256_base_s43")
            self.assertEqual(an["rank_id"], 1)

    def test_archived_attempts_are_listed_with_reason_key(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            runs = Path(raw) / "runs"
            (runs / "a11-tied256-copyctx-s42.attempt01-polluted").mkdir(parents=True)
            (runs / "a11-tied256-copyctx-s42.attempt02-nullarm").mkdir(parents=True)
            comp = ss._build_comparison([], {}, runs)
            keys = {a["reason_key"] for a in comp["archived"]}
            self.assertIn("archive_attempt01", keys)
            self.assertIn("archive_attempt02", keys)

    def test_locale_table_is_keyed_by_english(self) -> None:
        self.assertIsInstance(ss.UI_TEXT_ZH, dict)
        self.assertTrue(ss.UI_TEXT_ZH)
        for key, value in ss.UI_TEXT_ZH.items():
            self.assertIsInstance(key, str)
            self.assertIsInstance(value, str)
        html = ss.render_html(_minimal_snapshot(), [])
        self.assertIn('id="locale"', html)
        self.assertIn("status_paused", html)


def _minimal_snapshot() -> dict[str, object]:
    return {
        "generated_at": "2026-12-06T03:00:00+08:00",
        "host": {"gpu_name": "test-gpu", "mem_total_mib": 12282, "clock_mhz": 1,
                 "temp_c": 1, "power_w": 1, "util_pct": 1, "locked": False},
        "queue": {"launch_head": None, "next_pending": None, "items": []},
        "arms": [{"id": "X_arm", "status": "done", "val_loss": 1.0,
                  "id_ppl": 2.0, "ood_ppl": 3.0, "id_top1": 0.1,
                  "ood_top1": 0.1, "source": "both_metrics.json",
                  "partial": False, "epochs_completed": "unknown",
                  "epochs_planned": "unknown", "stop_reason": "unknown",
                  "partial_keys": []}],
        "gates": [],
        "drift": [],
    }


if __name__ == "__main__":
    unittest.main()
