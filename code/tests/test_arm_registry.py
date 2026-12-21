"""Registry-centric contract tests for the renamed arm queue.

No training, GPU access or writes under ``runs/``. These cases read the
shipped queue and arm registry, validate the new naming convention, and
replay on-disk metrics for finished arms only.
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import PROJECT_ROOT  # noqa: E402

QUEUE_FILE = PROJECT_ROOT / "state" / "training_queue.json"
REGISTRY_FILE = PROJECT_ROOT / "state" / "arm_registry.json"
RUNS_DIR = PROJECT_ROOT / "runs" / "2026-12-03-corpus-v2"

ID_RE = re.compile(r"^A\d{2}_[a-z]+\d+_[a-z]+_s\d{2}$")
DIR_RE = re.compile(r"^a\d{2}-[a-z]+\d+-[a-z]+-s\d{2}$")

#: Legacy placeholder arms have no registry entry by design; they remain in
#: the queue only as superseded / blocked / gated history.
LEGACY_EXEMPT = {"S1a", "S1b", "S2", "S3", "S4"}

OLD_IDS = {
    "C1",
    "C0",
    "T128",
    "seed43",
    "C1_copy_embed",
    "C1_copy_resid",
    "C1_inter_甲",
    "C1_lemma_form",
}

#: Arms whose metrics may legitimately be absent at this point.
METRICS_SKIP = {"A06_tied256_copyresid_s42"}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _queue() -> dict:
    return _load_json(QUEUE_FILE)


def _registry() -> dict:
    return _load_json(REGISTRY_FILE)


def _resolve_metrics_path(arm: dict, results_dir: Path) -> Path | None:
    """Variant-isolated arms write ``<variant>_metrics.json``; fall back to both."""
    variant = "both"
    args = arm.get("args", [])
    if "--variant" in args:
        index = args.index("--variant")
        if index + 1 < len(args):
            variant = args[index + 1]
    candidates: list[Path] = []
    if variant != "both":
        candidates.append(results_dir / f"{variant}_metrics.json")
    candidates.append(results_dir / "both_metrics.json")
    if results_dir.is_dir():
        candidates.extend(sorted(results_dir.glob("*_metrics.json")))
    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            return path
    return None


def _registry_by_id(registry: dict) -> dict[str, dict]:
    return {entry["id"]: entry for entry in registry["arms"]}


class RegistryCoverageTests(unittest.TestCase):
    def test_every_queue_arm_has_registry_entry_or_explicit_exemption(self) -> None:
        queue = _queue()
        registry = _registry_by_id(_registry())
        missing: list[str] = []
        for arm in queue["queue"]:
            if arm["id"] in LEGACY_EXEMPT:
                continue
            if arm["id"] not in registry:
                missing.append(arm["id"])
        self.assertEqual(missing, [])

    def test_registry_params_anchor_present_except_parked_lemma_form(self) -> None:
        registry = _registry()
        for entry in registry["arms"]:
            anchor = entry.get("params_anchor")
            if entry["id"] == "A10_tied256_lemmaform_s42":
                self.assertIsNone(anchor)
                self.assertTrue(entry.get("note"))
            else:
                self.assertIsInstance(anchor, int)
                self.assertGreater(anchor, 0)

    def test_queue_expected_params_match_registry_anchor(self) -> None:
        queue = _queue()
        registry = _registry_by_id(_registry())
        for arm in queue["queue"]:
            if arm["id"] in LEGACY_EXEMPT:
                continue
            expected = arm.get("expected_params")
            anchor = registry[arm["id"]].get("params_anchor")
            if expected is not None and anchor is not None:
                self.assertEqual(expected, anchor, arm["id"])


class NamingConventionTests(unittest.TestCase):
    def test_queue_ids_unique_and_match_new_spec(self) -> None:
        queue = _queue()
        ids = [arm["id"] for arm in queue["queue"]]
        self.assertEqual(len(ids), len(set(ids)))
        for arm_id in ids:
            if arm_id in LEGACY_EXEMPT:
                continue
            self.assertRegex(arm_id, ID_RE, arm_id)

    def test_registry_ids_unique_and_match_new_spec(self) -> None:
        registry = _registry()
        ids = [entry["id"] for entry in registry["arms"]]
        self.assertEqual(len(ids), len(set(ids)))
        for entry in registry["arms"]:
            self.assertRegex(entry["id"], ID_RE, entry["id"])
            self.assertRegex(entry["dir"], DIR_RE, entry["dir"])

    def test_queue_run_dir_segment_matches_new_spec(self) -> None:
        queue = _queue()
        for arm in queue["queue"]:
            if arm["id"] in LEGACY_EXEMPT:
                continue
            run_dir = arm["run_dir"]
            segment = Path(run_dir).name
            self.assertRegex(segment, DIR_RE, arm["id"])

    def test_registry_dir_matches_id(self) -> None:
        registry = _registry()
        for entry in registry["arms"]:
            self.assertEqual(entry["dir"], entry["id"].lower().replace("_", "-"))


class MetricsReplayTests(unittest.TestCase):
    def test_finished_arm_metrics_config_dirs_exist(self) -> None:
        queue = _queue()
        for arm in queue["queue"]:
            if arm["status"] != "done" or arm["id"] in METRICS_SKIP:
                continue
            results_dir = RUNS_DIR / Path(arm["run_dir"]).name / "results"
            metrics_path = _resolve_metrics_path(arm, results_dir)
            self.assertIsNotNone(metrics_path, f"{arm['id']} no metrics file under {results_dir}")
            self.assertTrue(metrics_path.exists(), metrics_path)
            metrics = _load_json(metrics_path)
            config = metrics.get("config", {})
            for key in ("output_dir", "results_dir"):
                raw = config.get(key)
                self.assertTrue(raw, f"{arm['id']} missing config.{key}")
                resolved = Path(raw)
                if not resolved.is_absolute():
                    resolved = PROJECT_ROOT / resolved
                self.assertTrue(resolved.is_dir(), f"{arm['id']} {key}: {resolved}")


class NoLegacyIdsTests(unittest.TestCase):
    def test_queue_arm_ids_have_no_legacy_id(self) -> None:
        queue = _queue()
        for arm in queue["queue"]:
            self.assertNotIn(arm["id"], OLD_IDS)

    def test_roadmap_and_supersede_references_use_new_ids(self) -> None:
        queue = _queue()
        roadmap = queue.get("pillar_roadmap", {})
        for entry_id in roadmap.get("order", []):
            self.assertNotIn(entry_id, OLD_IDS)
        lemma_arm = roadmap.get("lemma_gate", {}).get("arm")
        if lemma_arm:
            self.assertNotIn(lemma_arm, OLD_IDS)
        for arm in queue["queue"]:
            self.assertNotIn(arm.get("superseded_by"), OLD_IDS)

    def test_registry_aliases_point_to_registered_new_ids(self) -> None:
        registry = _registry()
        registered = {entry["id"] for entry in registry["arms"]}
        for old_id, new_id in registry.get("legacy_aliases", {}).items():
            self.assertIn(old_id, OLD_IDS)
            self.assertIn(new_id, registered)


if __name__ == "__main__":
    unittest.main()
