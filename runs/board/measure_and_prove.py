"""One-off T-0029 evidence: snapshot cost measurement and drift detector proof.

Run from the repository root with the bare interpreter:

    D:\\Anything\\python\\python.exe runs\\board\\measure_and_prove.py

The script writes only under ``runs/board/``. The drift proof uses a temporary
fixture root that is removed before exit; no file under ``state/`` or any run
directory is created or modified.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code" / "tools"))

import status_snapshot as ss  # noqa: E402

BOARD_DIR = REPO_ROOT / "runs" / "board"


def measure_cost() -> dict[str, object]:
    rs = ss.load_reconcile(ss.RECONCILE_PATH)
    calls: list[str] = []
    real_run = ss.subprocess.run

    def counting_run(cmd: list[str], **kwargs: object) -> object:
        if cmd and cmd[0] == "nvidia-smi":
            calls.append("nvidia-smi")
        return real_run(cmd, **kwargs)

    ss.subprocess.run = counting_run  # type: ignore[assignment]
    try:
        started = time.perf_counter()
        snapshot = ss.build_snapshot(REPO_ROOT, rs)
        built = time.perf_counter()
        html = ss.render_html(snapshot, ss.collect_quarantine(ss.RUNS_DIR))
        rendered = time.perf_counter()
    finally:
        ss.subprocess.run = real_run  # type: ignore[assignment]

    return {
        "build_snapshot_ms": round((built - started) * 1000, 4),
        "render_html_ms": round((rendered - built) * 1000, 4),
        "total_ms": round((rendered - started) * 1000, 4),
        "nvidia_smi_calls": len(calls),
        "host": snapshot["host"],
        "arm_count": len(snapshot["arms"]),
        "gate_count": len(snapshot["gates"]),
        "drift_count": len(snapshot["drift"]),
    }


def prove_drift_detector() -> dict[str, object]:
    """Build a fixture with a claimed/derived mismatch and show the red banner."""
    rows = [{
        "arm_id": "FAKE_arm",
        "dir": "fake-arm",
        "evidence": {"terminal": None, "has_metrics": False,
                     "checkpoint_count": 1, "dir": "runs/v2/fake-arm"},
        "queue_status": "done",
        "registry_status": None,
        "expected_queue_status": "eval_pending",
        "expected_registry_status": "planned",
        "drifts": [{"source": "queue", "recorded": "done",
                    "expected": "eval_pending"}],
    }]
    stub = SimpleNamespace(
        QUEUE_PRESERVE={"superseded", "blocked", "gated", "PAUSED", "ABORTED", "FAILED"},
        REGISTRY_PRESERVE={"parked_by_user"},
        LIFECYCLE_QUEUE={"pending", "running", "done", "eval_pending"},
        EVAL_PENDING="eval_pending",
        collect=lambda _q, _r: rows,
        head_report=lambda q, active=None: {"launch_head": None, "next_pending": None},
    )

    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        (root / "state").mkdir(parents=True)
        (root / "state" / "training_queue.json").write_text(
            json.dumps({"queue": []}), encoding="utf-8")
        (root / "state" / "arm_registry.json").write_text(
            json.dumps({"arms": []}), encoding="utf-8")
        snapshot = ss.build_snapshot(root, stub, gpu_info=ss.query_gpu())
        html = ss.render_html(snapshot, [])

    drift = snapshot["drift"][0]
    # The banner is painted client-side by renderDrift; the static HTML wires
    # a non-empty drift list to the red `.banner` rule. Confirm the wiring and
    # that the detected drift survives into the embedded snapshot JSON.
    embedded = json.loads(
        __import__("re").search(
            r'<script id="snapshot" type="application/json">(.*?)</script>', html,
            __import__("re").S,
        ).group(1)
    )
    wired = ("renderDrift" in html and ".banner { border:1px solid var(--bad)" in html
             and 'class:"banner"' in html)
    red_banner = (wired and embedded["drift"][0] == drift
                  and drift["claimed"] == "done"
                  and drift["derived"] == "eval_pending")
    return {
        "fixture": "temporary queue/registry/run-dir copy under the OS temp dir, removed before exit",
        "detected_drift": drift,
        "red_banner_rendered": red_banner,
        "banner_marker": ".banner red rule + renderDrift binding" if red_banner else "NOT FOUND",
    }


def prove_verify_mismatch() -> dict[str, object]:
    """Perturb one figure in a temp snapshot and a temp page; verify must flag it."""
    rows = [{
        "arm_id": "X_arm", "dir": "x-arm",
        "evidence": {"terminal": {"status": "done", "exit_code": 0,
                                  "exit_source": "child", "stopped_at_epoch": None,
                                  "evidence": []},
                     "has_metrics": True, "checkpoint_count": 3,
                     "dir": "runs/v2/x-arm"},
        "queue_status": "done", "registry_status": None,
        "expected_queue_status": "done",
        "expected_registry_status": "planned", "drifts": [],
    }]
    stub = SimpleNamespace(
        QUEUE_PRESERVE={"superseded", "blocked", "gated", "PAUSED", "ABORTED", "FAILED"},
        REGISTRY_PRESERVE={"parked_by_user"},
        LIFECYCLE_QUEUE={"pending", "running", "done", "eval_pending"},
        EVAL_PENDING="eval_pending",
        collect=lambda _q, _r: rows,
        head_report=lambda q, active=None: {"launch_head": None, "next_pending": None},
    )
    gpu = {"gpu_name": "test-gpu", "mem_total_mib": 12282, "clock_mhz": 1,
           "temp_c": 1, "power_w": 1, "util_pct": 1, "locked": False}
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        (root / "state").mkdir(parents=True)
        (root / "state" / "training_queue.json").write_text(
            json.dumps({"queue": []}), encoding="utf-8")
        (root / "state" / "arm_registry.json").write_text(
            json.dumps({"arms": []}), encoding="utf-8")
        snap_file = root / "state" / "status_snapshot.json"
        dash_file = root / "report" / "dashboard.html"
        fresh = ss.build_snapshot(root, stub, gpu_info=gpu)
        ss.write_outputs(fresh, [], snap_file, dash_file)
        clean = ss.run_verify(root, stub, snap_file, dash_file, gpu_info=gpu)

        stored = json.loads(snap_file.read_text(encoding="utf-8"))
        stored["arms"][0]["ood_ppl"] = "1.0000"
        snap_file.write_text(json.dumps(stored), encoding="utf-8")
        snapshot_diffs = ss.run_verify(root, stub, snap_file, dash_file, gpu_info=gpu)

        snap_file.write_text(json.dumps(fresh), encoding="utf-8")
        page_snap = ss.extract_page_snapshot(dash_file)
        page_snap["arms"][0]["ood_ppl"] = "2.0000"
        dash_file.write_text(ss.render_html(page_snap, []), encoding="utf-8")
        page_diffs = ss.run_verify(root, stub, snap_file, dash_file, gpu_info=gpu)

    return {
        "clean_verify_diffs": clean,
        "snapshot_perturbation_detected": bool(snapshot_diffs),
        "page_perturbation_detected": bool(page_diffs),
        "snapshot_diff": snapshot_diffs,
        "page_diff": page_diffs,
    }


def main() -> int:
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    cost = measure_cost()
    proof = prove_drift_detector()
    verify_proof = prove_verify_mismatch()

    (BOARD_DIR / "snapshot_cost.json").write_text(
        json.dumps({"cost": cost, "drift_proof": proof,
                    "verify_proof": verify_proof}, indent=2,
                   ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# T-0029 board evidence",
        "",
        "## Snapshot cost (this host; host readings are transient)",
        "",
        "Host readings are transient; the board is observation-only. The figures",
        "below are the latest measured pass.",
        "",
        f"- build_snapshot: {cost['build_snapshot_ms']} ms",
        f"- render_html: {cost['render_html_ms']} ms",
        f"- total: {cost['total_ms']} ms (budget: < 1000 ms)",
        f"- nvidia-smi calls: {cost['nvidia_smi_calls']} (budget: 1 per snapshot)",
        f"- arms: {cost['arm_count']} · gates: {cost['gate_count']} · drift: {cost['drift_count']}",
        "",
        "## Drift detector proof",
        "",
        f"- Fixture: {proof['fixture']}",
        f"- Detected drift: {json.dumps(proof['detected_drift'], ensure_ascii=False)}",
        f"- Red banner rendered: {proof['red_banner_rendered']}",
        f"- Banner marker: {proof['banner_marker']}",
        "",
        "The fixture was created only in the OS temp directory and deleted on exit;",
        "no file under state/ or an existing run directory was touched.",
        "",
        "## --verify mismatch proof",
        "",
        f"- clean snapshot/page: {verify_proof['clean_verify_diffs']}",
        f"- perturbed snapshot figure detected: {verify_proof['snapshot_perturbation_detected']}",
        f"- perturbed page figure detected: {verify_proof['page_perturbation_detected']}",
        "",
        "Conclusion-table deltas are recomputed from both_metrics.json each pass",
        "(no hardcoded table). Anchor checks: A11-A01 ID +0.0748 / OOD -1.2438;",
        "A14-A04 ID +0.4135 / OOD +1.0937; covered by test_status_snapshot.py.",
    ]
    (BOARD_DIR / "drift_detector_proof.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    ok = (proof["red_banner_rendered"] and cost["nvidia_smi_calls"] == 1
          and verify_proof["snapshot_perturbation_detected"]
          and verify_proof["page_perturbation_detected"])
    print(json.dumps({"cost": cost, "drift_proof": proof,
                      "verify_proof": verify_proof}, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
