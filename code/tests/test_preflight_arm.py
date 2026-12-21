"""Tests for the four-level arm preflight gate.

The model level builds on CPU in fp32 only; the data level is exercised through
a synthetic ``run_arm`` report so no dry-run subprocess, corpus load, GPU or
``runs/`` write is involved.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from nwlm import runtime_lock  # noqa: E402
from nwlm.arm_spec import parse_arm  # noqa: E402
from nwlm.config import PROJECT_ROOT, Config  # noqa: E402
from nwlm.models import build_model  # noqa: E402

import preflight_arm as pa  # noqa: E402
import preflight_queue as pq  # noqa: E402

VOCAB = PROJECT_ROOT / "data" / "corpus" / "vocab_mf4.json"
MANIFEST = PROJECT_ROOT / "data" / "corpus" / "manifest_v2.json"
SUBSET = PROJECT_ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"
EXPECTED_V = 28_181


def _arm(args: list[str], arm_id: str = "seed43") -> dict:
    return {"id": arm_id, "args": list(args), "lock_mhz": 1900}


def _v2_paths() -> list[str]:
    return [
        "--subset-file",
        str(SUBSET),
        "--corpus-manifest",
        str(MANIFEST),
        "--vocab-file",
        str(VOCAB),
        "--min-freq",
        "4",
    ]


def _seed43_args() -> list[str]:
    return [
        "--variant",
        "both",
        "--seed",
        "43",
        "--hidden-dim",
        "256",
        "--tie-weights",
        "--tied-output-init",
        "uniform_01",
        *_v2_paths(),
        "--output-dir",
        r"runs\2026-12-03-corpus-v2\seed43\checkpoints",
        "--results-dir",
        r"runs\2026-12-03-corpus-v2\seed43\results",
    ]


class ContractLevelTests(unittest.TestCase):
    def test_clean_arm_passes_contract(self) -> None:
        result, spec = pa.check_contract(_arm(_seed43_args()))
        self.assertTrue(result.ok, result.detail)
        self.assertIsNotNone(spec)

    def test_conflicting_arm_fails_contract_without_raising(self) -> None:
        args = _seed43_args() + ["--seed", "42"]
        result, spec = pa.check_contract(_arm(args))
        self.assertFalse(result.ok)
        self.assertIsNone(spec)
        self.assertIn("conflicting values", result.detail)


class ModelLevelTests(unittest.TestCase):
    def test_tied_seed43_model_passes_model_level(self) -> None:
        spec = parse_arm(_arm(_seed43_args()))
        result = pa.check_model(spec)
        self.assertTrue(result.ok, result.detail)
        self.assertIn("total=9479190", result.detail)

    def test_tie_identity_is_true_tied_and_false_untied_on_cpu(self) -> None:
        tied = build_model(
            EXPECTED_V,
            Config(tie_weights=True, use_attention=True, use_copy=True,
                   embed_dim=256, hidden_dim=256, dropout=0.0),
        )
        self.assertIs(tied.output_weight, tied.embedding.weight)

        untied = build_model(
            EXPECTED_V,
            Config(tie_weights=False, use_attention=True, use_copy=True,
                   embed_dim=128, hidden_dim=256, dropout=0.0),
        )
        self.assertIsNot(untied.output_weight, untied.embedding.weight)

    def test_uniform_01_is_proven_from_the_initial_tensor(self) -> None:
        model = build_model(
            EXPECTED_V,
            Config(
                tie_weights=True,
                use_attention=True,
                use_copy=True,
                embed_dim=256,
                hidden_dim=256,
                tied_output_init="uniform_01",
                dropout=0.0,
            ),
        )
        weight = model.embedding.weight
        self.assertGreaterEqual(weight.min().item(), -0.1001)
        self.assertLessEqual(weight.max().item(), 0.1001)
        # The default N(0,1) path has unit spread; uniform_01 stays narrow.
        self.assertLess(weight.std().item(), 0.1)
        self.assertEqual(torch.linalg.norm(weight[0]).item(), 0.0)

    def test_anchor_mismatch_returns_failed_result_instead_of_raising(self) -> None:
        spec = parse_arm(_arm(_seed43_args()))
        bad = dataclasses.replace(spec, expected_params=1)
        result = pa.check_model(bad)
        self.assertFalse(result.ok)
        self.assertIn("total params", result.detail)


class MechanismLivenessTests(unittest.TestCase):
    def test_registry_collects_ctx_key_head_params(self) -> None:
        model = build_model(
            EXPECTED_V,
            Config(
                tie_weights=True, use_attention=True, use_copy=True,
                embed_dim=256, hidden_dim=256, dropout=0.0, copy_ctx_key=True,
            ),
        )
        params = pa._mechanism_named_params(model)
        self.assertEqual(
            set(params),
            {
                "copy_head.W_q.weight",
                "copy_head.alpha",
                "copy_head.log_tau",
                "copy_head.ctx_u.weight",
                "copy_head.ctx_v.weight",
            },
        )

    def test_registry_is_empty_on_base_arm(self) -> None:
        model = build_model(
            EXPECTED_V,
            Config(
                tie_weights=True, use_attention=True, use_copy=True,
                embed_dim=256, hidden_dim=256, dropout=0.0,
            ),
        )
        self.assertEqual(pa._mechanism_named_params(model), {})

    def test_registry_collects_interlayer_params(self) -> None:
        model = build_model(
            EXPECTED_V,
            Config(
                tie_weights=True, use_attention=True, use_copy=True,
                embed_dim=256, hidden_dim=256, num_layers=2, dropout=0.0,
                interlayer_attn=True,
            ),
        )
        params = pa._mechanism_named_params(model)
        self.assertIn("interlayer.key_proj.weight", params)
        self.assertIn("interlayer.value_proj.weight", params)
        self.assertIn("interlayer.alpha", params)

    def test_dead_mechanism_params_list_unchanged_only(self) -> None:
        module = torch.nn.Linear(4, 4)
        mechanism = {"head.frozen": module.weight}
        snapshot = {"head.frozen": module.weight.detach().clone()}
        self.assertEqual(pa._dead_mechanism_params(mechanism, snapshot), ["head.frozen"])
        with torch.no_grad():
            module.weight.add_(0.1)
        self.assertEqual(pa._dead_mechanism_params(mechanism, snapshot), [])


class DataLevelMappingTests(unittest.TestCase):
    def _report(self, **overrides: object) -> dict:
        report: dict = {
            "id": "seed43",
            "status": "pending",
            "exit_code": 0,
            "duration_s": 1.0,
            "train_tokens": 3_396_125,
            "val_tokens": 424_514,
            "test_id_tokens": 826_139,
            "test_ood_tokens": 554_267,
            "V": 28_181,
            "ok": True,
            "stderr_tail": [],
        }
        report.update(overrides)
        return report

    def test_matching_report_passes_data_level(self) -> None:
        spec = parse_arm(_arm(_seed43_args()))
        pa.run_arm = lambda arm, timeout: self._report()  # type: ignore[assignment]
        result = pa.check_data(spec, _arm(_seed43_args()), timeout=1)
        self.assertTrue(result.ok, result.detail)

    def test_vocab_size_mismatch_fails_data_level(self) -> None:
        spec = parse_arm(_arm(_seed43_args()))
        pa.run_arm = lambda arm, timeout: self._report(V=28_180, ok=False)  # type: ignore[assignment]
        result = pa.check_data(spec, _arm(_seed43_args()), timeout=1)
        self.assertFalse(result.ok)


class ResourceLevelTests(unittest.TestCase):
    def test_clean_empty_tmp_output_dir_passes_resource_level(self) -> None:
        spec = parse_arm(_arm(_seed43_args()))
        with tempfile.TemporaryDirectory() as tmp:
            spec = dataclasses.replace(
                spec,
                output_dir=Path(tmp) / "checkpoints",
                results_dir=Path(tmp) / "results",
            )
            result = pa.check_resource(spec)
            self.assertTrue(result.ok, result.detail)
            self.assertIn("lock_mhz=1900", result.detail)


class ResourceLevelPowerTests(unittest.TestCase):
    def _spec_in_tmp(self, tmp: str) -> object:
        spec = parse_arm(_arm(_seed43_args()))
        return dataclasses.replace(
            spec,
            output_dir=Path(tmp) / "checkpoints",
            results_dir=Path(tmp) / "results",
        )

    def test_both_idle_disabled_passes_resource_level(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec = self._spec_in_tmp(tmp)
            with (
                mock.patch.object(
                    pa,
                    "check_standby_disabled",
                    return_value=(True, "standbyidle=disabled ac=0s dc=0s (test)"),
                ),
                mock.patch.object(
                    pa,
                    "check_hibernate_idle_disabled",
                    return_value=(True, "hibernateidle=disabled ac=0s dc=0s (test)"),
                ),
                mock.patch.object(
                    pa,
                    "check_display_on_required",
                    return_value=(True, "videoidle=disabled ac=0s dc=0s (test)"),
                ),
                mock.patch.object(
                    pa,
                    "check_lid_action_none",
                    return_value=(True, "lidaction=disabled ac=0s dc=0s (test)"),
                ),
                mock.patch.object(
                    pa,
                    "check_screensaver_disabled",
                    return_value=(True, "screensaver=disabled active=0 timeout=0s (test)"),
                ),
            ):
                result = pa.check_resource(spec)
        self.assertTrue(result.ok, result.detail)
        self.assertIn("standbyidle=disabled", result.detail)
        self.assertIn("videoidle=disabled", result.detail)
        self.assertIn("lidaction=disabled", result.detail)
        self.assertIn("screensaver=disabled", result.detail)

    def _all_power_ok(self) -> dict[str, tuple[bool, str]]:
        return {
            "check_standby_disabled": (
                True,
                "standbyidle=disabled ac=0s dc=0s (test)",
            ),
            "check_hibernate_idle_disabled": (
                True,
                "hibernateidle=disabled ac=0s dc=0s (test)",
            ),
            "check_display_on_required": (
                True,
                "videoidle=disabled ac=0s dc=0s (test)",
            ),
            "check_lid_action_none": (
                True,
                "lidaction=disabled ac=0s dc=0s (test)",
            ),
            "check_screensaver_disabled": (
                True,
                "screensaver=disabled active=0 timeout=0s (test)",
            ),
        }

    def _run_resource(self, overrides: dict[str, tuple[bool, str]], tmp: str):
        spec = self._spec_in_tmp(tmp)
        patches = self._all_power_ok()
        patches.update(overrides)
        patchers = [
            mock.patch.object(
                pa, "check_standby_disabled",
                return_value=patches["check_standby_disabled"],
            ),
            mock.patch.object(
                pa, "check_hibernate_idle_disabled",
                return_value=patches["check_hibernate_idle_disabled"],
            ),
            mock.patch.object(
                pa, "check_display_on_required",
                return_value=patches["check_display_on_required"],
            ),
            mock.patch.object(
                pa, "check_lid_action_none",
                return_value=patches["check_lid_action_none"],
            ),
            mock.patch.object(
                pa, "check_screensaver_disabled",
                return_value=patches["check_screensaver_disabled"],
            ),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        return pa.check_resource(spec)

    def test_standby_enabled_fails_resource_level(self) -> None:
        standby_fail = (
            False,
            "standbyidle=ENABLED ac=300s dc=180s (test) -> Modern Standby "
            "can freeze training; set STANDBYIDLE to 0",
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run_resource(
                {"check_standby_disabled": standby_fail}, tmp
            )
        self.assertFalse(result.ok)
        self.assertIn("STANDBYIDLE", result.detail)

    def test_display_enabled_fails_resource_level(self) -> None:
        display_fail = (
            False,
            "videoidle=ENABLED ac=300s dc=180s (test) -> display must stay "
            "on during training; set VIDEOIDLE to 0",
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run_resource(
                {"check_display_on_required": display_fail}, tmp
            )
        self.assertFalse(result.ok)
        self.assertIn("VIDEOIDLE", result.detail)

    def test_lid_enabled_fails_resource_level(self) -> None:
        lid_fail = (
            False,
            "lidaction=ENABLED ac=1s dc=0s (test) -> closing the lid must not "
            "sleep/hibernate/shutdown; set LIDACTION AC/DC to 0",
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run_resource(
                {"check_lid_action_none": lid_fail}, tmp
            )
        self.assertFalse(result.ok)
        self.assertIn("LIDACTION", result.detail)

    def test_screensaver_enabled_fails_resource_level(self) -> None:
        scr_fail = (
            False,
            "screensaver=ENABLED active=1 timeout=60s (test) -> screensaver "
            "would blank the screen during training",
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run_resource(
                {"check_screensaver_disabled": scr_fail}, tmp
            )
        self.assertFalse(result.ok)
        self.assertIn("active=1", result.detail)
        self.assertIn("timeout=60s", result.detail)


def _replay_record(pid: int) -> dict[str, object]:
    return {
        "pid": pid,
        "command_line": (
            "D:\\Anything\\python\\python.exe D:\\repo\\code\\train.py "
            "--variant both --output-dir runs\\arm\\checkpoints --dry-run"
        ),
    }


class DryRunCleanupTests(unittest.TestCase):
    """The preflight dry-run must never leave a replay process behind."""

    def test_cleanup_evicts_injected_replay_and_rechecks(self) -> None:
        records = [_replay_record(111)]
        killed: list[int | str] = []

        def enumerator() -> list[dict[str, object]]:
            return records

        def killer(pid: int | str) -> list[str]:
            killed.append(pid)
            records.clear()
            return []

        result = runtime_lock.cleanup_dry_run_processes(
            None, enumerator=enumerator, killer=killer
        )
        self.assertEqual(killed, [111])
        self.assertTrue(result["clean"])


def _a01_reference(tmp: Path, epochs: int = 30) -> tuple[Path, Path]:
    manifest = {
        "config": {
            "context_len": 32,
            "embed_dim": 256,
            "hidden_dim": 256,
            "num_layers": 2,
            "dropout": 0.3,
            "attention_heads": 4,
            "batch_size": 128,
            "lr": 0.0005,
            "weight_decay": 0.0001,
            "grad_clip": 5.0,
            "patience": 4,
            "epochs": epochs,
            "num_workers": 0,
        }
    }
    stats = {
        "context_len": 32,
        "min_freq": 4,
        "vocab_size": 28_181,
        "splits": {
            "train": {"tokens": 3_396_125},
            "val": {"tokens": 424_514},
            "test_id": {"tokens": 826_139},
            "test_ood": {"tokens": 554_267},
        },
    }
    manifest_path = tmp / "run_manifest.json"
    stats_path = tmp / "data_stats.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    return manifest_path, stats_path


def _basic_tied_args(tmp: Path, extra: list[str] | None = None) -> list[str]:
    args = [
        "--variant",
        "basic",
        "--seed",
        "42",
        "--hidden-dim",
        "256",
        "--tie-weights",
        "--tied-output-init",
        "uniform_01",
        *_v2_paths(),
        "--output-dir",
        str(tmp / "checkpoints"),
        "--results-dir",
        str(tmp / "results"),
    ]
    if extra:
        args.extend(extra)
    return args


class ParityLevelTests(unittest.TestCase):
    def test_aligned_arm_passes_parity(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            manifest_path, stats_path = _a01_reference(tmp)
            spec = parse_arm(_arm(_basic_tied_args(tmp)))
            with mock.patch.object(pa, "A01_MANIFEST", manifest_path), mock.patch.object(
                pa, "A01_DATA_STATS", stats_path
            ):
                result = pa.check_parity(spec)
            self.assertTrue(result.ok, result.detail)

    def test_epoch_drift_fails_parity(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            manifest_path, stats_path = _a01_reference(tmp)
            spec = parse_arm(_arm(_basic_tied_args(tmp, ["--epochs", "29"])))
            with mock.patch.object(pa, "A01_MANIFEST", manifest_path), mock.patch.object(
                pa, "A01_DATA_STATS", stats_path
            ):
                result = pa.check_parity(spec)
            self.assertFalse(result.ok)
            self.assertIn("epochs=29 != A01 30", result.detail)

    def test_missing_reference_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            spec = parse_arm(_arm(_basic_tied_args(tmp)))
            missing = tmp / "nope.json"
            with mock.patch.object(pa, "A01_MANIFEST", missing), mock.patch.object(
                pa, "A01_DATA_STATS", missing
            ):
                result = pa.check_parity(spec)
            self.assertFalse(result.ok)


class DryRunCleanupTests(unittest.TestCase):
    def test_cleanup_reports_replay_that_survives(self) -> None:
        record = _replay_record(222)
        result = runtime_lock.cleanup_dry_run_processes(
            None, enumerator=lambda: [record], killer=lambda pid: []
        )
        self.assertFalse(result["clean"])
        self.assertEqual(len(result["remaining"]), 1)

    def test_real_sleeping_process_tree_is_killed(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            runtime_lock.kill_process_tree(proc.pid)
            self.assertFalse(runtime_lock._pid_alive(proc.pid))
        finally:
            if proc.poll() is None:
                runtime_lock.kill_process_tree(proc.pid)

    def _write_fake_train(self, tmp: Path, script: str) -> None:
        code_dir = tmp / "code"
        code_dir.mkdir(parents=True, exist_ok=True)
        (code_dir / "train.py").write_text(script, encoding="utf-8")

    def _arm(self, tmp: Path) -> dict:
        return {
            "id": "X",
            "status": "pending",
            "args": [
                "--variant",
                "both",
                "--output-dir",
                str(tmp / "run-x" / "checkpoints"),
                "--results-dir",
                str(tmp / "run-x" / "results"),
            ],
        }

    def test_run_arm_times_out_and_leaves_no_residual(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pid_file = tmp_path / "child.pid"
            self._write_fake_train(
                tmp_path,
                "import os, time\n"
                f"open(r'{pid_file}', 'w').write(str(os.getpid()))\n"
                "time.sleep(30)\n",
            )
            with (
                mock.patch.object(pq, "ROOT", tmp_path),
                mock.patch.object(pq, "PYTHON", Path(sys.executable)),
            ):
                report = pq.run_arm(self._arm(tmp_path), timeout=1)

            self.assertEqual(report["exit_code"], 124)
            self.assertNotIn("residual_pids", report)
            self.assertFalse(report["ok"])
            child_pid = int(pid_file.read_text(encoding="utf-8"))
            self.assertFalse(runtime_lock._pid_alive(child_pid))

    def test_run_arm_clean_exit_leaves_no_residual(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pid_file = tmp_path / "child.pid"
            self._write_fake_train(
                tmp_path,
                "import os\n"
                f"open(r'{pid_file}', 'w').write(str(os.getpid()))\n",
            )
            with (
                mock.patch.object(pq, "ROOT", tmp_path),
                mock.patch.object(pq, "PYTHON", Path(sys.executable)),
            ):
                report = pq.run_arm(self._arm(tmp_path), timeout=30)

            self.assertEqual(report["exit_code"], 0)
            self.assertNotIn("residual_pids", report)
            child_pid = int(pid_file.read_text(encoding="utf-8"))
            self.assertFalse(runtime_lock._pid_alive(child_pid))


class ResumeCheckpointTests(unittest.TestCase):
    def _spec_in_tmp(self, tmp: str) -> object:
        spec = parse_arm(_arm(_seed43_args()))
        return dataclasses.replace(
            spec,
            output_dir=Path(tmp) / "checkpoints",
            results_dir=Path(tmp) / "results",
        )

    def _patch_power_ok(self) -> None:
        checks = {
            "check_standby_disabled": (True, "standbyidle=disabled ac=0s dc=0s (test)"),
            "check_hibernate_idle_disabled": (True, "hibernateidle=disabled ac=0s dc=0s (test)"),
            "check_display_on_required": (True, "videoidle=disabled ac=0s dc=0s (test)"),
            "check_lid_action_none": (True, "lidaction=disabled ac=0s dc=0s (test)"),
            "check_screensaver_disabled": (True, "screensaver=disabled active=0 timeout=0s (test)"),
        }
        for name, ret in checks.items():
            patcher = mock.patch.object(pa, name, return_value=ret)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_paused_dir_with_epoch_checkpoint_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoints = Path(tmp) / "checkpoints"
            checkpoints.mkdir()
            (checkpoints / "epoch_01.pt").write_bytes(b"")
            # Variant bundle is memorabilia only and must not block resume.
            (checkpoints / "copy.pt").write_bytes(b"")
            spec = self._spec_in_tmp(tmp)
            self._patch_power_ok()
            result = pa.check_resource(spec)
        self.assertTrue(result.ok, result.detail)
        self.assertIn("resume_epoch=1", result.detail)
        self.assertNotIn("no matching resume checkpoint", result.detail)

    def test_empty_dir_is_new_arm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "checkpoints").mkdir()
            spec = self._spec_in_tmp(tmp)
            self._patch_power_ok()
            result = pa.check_resource(spec)
        self.assertTrue(result.ok, result.detail)
        self.assertIn("new_arm", result.detail)
        self.assertNotIn("no matching resume checkpoint", result.detail)


if __name__ == "__main__":
    unittest.main()
