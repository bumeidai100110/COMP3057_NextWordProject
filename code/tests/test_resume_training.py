"""Unit tests for the per-epoch checkpoint contract and atomic writes.

Covers:
  * model / optimizer / epoch / best_val_loss / patience / history / RNG round
    trip through an epoch checkpoint;
  * fail-closed resume validation (config mismatch, variant mismatch, missing
    file, missing keys);
  * atomic serialisation: a failure mid-write leaves the previous complete
    ``.pt`` in place and never exposes a half-written ``.pt``.

Standalone: runs under ``python -m pytest`` and directly with the project
interpreter; no GPU or real corpus required.

Run::

  & 'D:\\Anything\\python\\python.exe' -m pytest code/tests/test_resume_training.py -q
"""

from __future__ import annotations

import copy
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm import training  # noqa: E402


VOCAB_SIZE = 16
HIDDEN = 8
BATCH = 4
SEQ_LEN = 6


class TinyModel(nn.Module):
    """Minimal log-softmax model exercising state_dict round-trip."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, HIDDEN)
        self.head = nn.Linear(HIDDEN, VOCAB_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.emb(x).mean(dim=1)
        return F.log_softmax(self.head(pooled), dim=-1)


def _make_step() -> tuple[nn.Module, torch.optim.AdamW, torch.Tensor, torch.Tensor]:
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    model = TinyModel()
    opt = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=1e-4
    )
    x = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN))
    y = torch.randint(0, VOCAB_SIZE, (BATCH,))
    loss = F.nll_loss(model(x), y)
    loss.backward()
    opt.step()
    return model, opt, x, y


def _build_payload(model, opt, cfg: Config, epoch: int, history: list[dict]) -> dict:
    gen = torch.Generator().manual_seed(cfg.seed)
    return {
        "version": 1,
        "variant": "basic",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "best_state_dict": copy.deepcopy(model.state_dict()),
        "best_val_loss": 2.0480,
        "patience_counter": 1,
        "history": history,
        "config": cfg.to_dict(),
        "rng": training._capture_rng_state(),
        "shuffle_generator": gen.get_state(),
        "rnn_backend": "cudnn",
    }


class ResumeStateContractTests(unittest.TestCase):
    def test_checkpoint_filename_is_two_digit_zero_padded(self):
        self.assertEqual(training._epoch_checkpoint_name(1), "epoch_01.pt")
        self.assertEqual(training._epoch_checkpoint_name(9), "epoch_09.pt")
        self.assertEqual(training._epoch_checkpoint_name(10), "epoch_10.pt")

    def test_state_round_trips_through_checkpoint(self):
        model, opt, x, y = _make_step()
        history = [{"epoch": 1, "train_loss": 2.1000, "val_loss": 2.0480}]
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config(
                seed=7,
                epochs=2,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            payload = _build_payload(model, opt, cfg, epoch=1, history=history)
            target = Path(directory) / "checkpoints" / "epoch_01.pt"
            training._atomic_torch_save(payload, target)

            loaded = torch.load(target, map_location="cpu", weights_only=False)

            # Metadata contract.
            self.assertEqual(loaded["epoch"], 1)
            self.assertEqual(loaded["best_val_loss"], 2.0480)
            self.assertEqual(loaded["patience_counter"], 1)
            self.assertEqual(loaded["history"], history)
            self.assertEqual(loaded["variant"], "basic")

            # Model state restores tensor-for-tensor.
            model2 = TinyModel()
            model2.load_state_dict(loaded["model_state_dict"])
            for key, tensor in model.state_dict().items():
                self.assertTrue(
                    tensor.equal(model2.state_dict()[key]),
                    f"model tensor diverged on {key}",
                )

            # Optimizer state restores: parameter groups match, and after one
            # identical shared step both optimizers drive the paired models
            # to identical parameters.
            opt2 = torch.optim.AdamW(
                model2.parameters(), lr=5e-4, weight_decay=1e-4
            )
            opt2.load_state_dict(loaded["optimizer_state_dict"])
            group = opt.param_groups[0]
            group2 = opt2.param_groups[0]
            for key in ("lr", "weight_decay", "betas", "eps", "maximize", "amsgrad"):
                self.assertEqual(group[key], group2[key])
            self.assertEqual(set(opt.state_dict()["state"]),
                             set(opt2.state_dict()["state"]))

            pre_step_sd = copy.deepcopy(model.state_dict())
            model.train()
            model2.train()
            opt.zero_grad(set_to_none=True)
            opt2.zero_grad(set_to_none=True)
            loss1 = F.nll_loss(model(x), y)
            loss1.backward()
            opt.step()
            loss2 = F.nll_loss(model2(x), y)
            loss2.backward()
            opt2.step()
            for p1, p2 in zip(model.parameters(), model2.parameters()):
                self.assertTrue(p1.equal(p2), "optimizer state diverged after step")

            # Best-state snapshot restores to the pre-step weights it captured.
            best2 = TinyModel()
            best2.load_state_dict(loaded["best_state_dict"])
            for key, tensor in pre_step_sd.items():
                self.assertTrue(tensor.equal(best2.state_dict()[key]))

            # RNG state round-trips: two restores reproduce the same draw stream.
            training._restore_rng_state(loaded["rng"])
            torch_draw_1 = torch.randn(6)
            numpy_draw_1 = np.random.rand(6)
            python_draw_1 = random.random()
            training._restore_rng_state(loaded["rng"])
            torch_draw_2 = torch.randn(6)
            numpy_draw_2 = np.random.rand(6)
            python_draw_2 = random.random()
            self.assertTrue(torch_draw_1.equal(torch_draw_2))
            np.testing.assert_array_equal(numpy_draw_1, numpy_draw_2)
            self.assertEqual(python_draw_1, python_draw_2)

            # Shuffle generator state round-trips to the same draw stream.
            gen1 = torch.Generator()
            gen1.set_state(loaded["shuffle_generator"])
            gen2 = torch.Generator()
            gen2.set_state(loaded["shuffle_generator"])
            self.assertTrue(
                torch.randn(6, generator=gen1).equal(torch.randn(6, generator=gen2))
            )

    def test_config_path_fields_are_not_mismatched(self):
        saved = {"output_dir": "a/out", "results_dir": "a/res", "lr": 5e-4}
        current = {"output_dir": "b/out", "results_dir": "b/res", "lr": 5e-4}
        self.assertEqual(training._config_mismatches(saved, current), [])

    def test_config_hyperparameter_mismatch_is_reported(self):
        saved = {"output_dir": "a/out", "results_dir": "a/res", "lr": 5e-4}
        current = {"output_dir": "b/out", "results_dir": "b/res", "lr": 1e-3}
        self.assertEqual(training._config_mismatches(saved, current), ["lr"])


class ResumeValidationTests(unittest.TestCase):
    def _write_payload(self, directory: str, payload: dict) -> Path:
        target = Path(directory) / "epoch_01.pt"
        training._atomic_torch_save(payload, target)
        return target

    def test_missing_checkpoint_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config(output_dir=Path(directory), results_dir=Path(directory))
            with self.assertRaises(training.ResumeCheckpointError):
                training._load_resume_payload(
                    Path(directory) / "nope.pt", cfg, "basic"
                )

    def test_variant_mismatch_fails_closed(self):
        model, opt, _, _ = _make_step()
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config(
                seed=7,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            payload = _build_payload(model, opt, cfg, 1, [])
            target = self._write_payload(directory, payload)
            with self.assertRaises(training.ResumeCheckpointError) as ctx:
                training._load_resume_payload(target, cfg, "attn")
            self.assertIn("variant", str(ctx.exception))

    def test_config_mismatch_fails_closed(self):
        model, opt, _, _ = _make_step()
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config(
                seed=7,
                lr=5e-4,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            payload = _build_payload(model, opt, cfg, 1, [])
            target = self._write_payload(directory, payload)
            other = Config(
                seed=7,
                lr=1e-3,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            with self.assertRaises(training.ResumeCheckpointError) as ctx:
                training._load_resume_payload(target, other, "basic")
            self.assertIn("lr", str(ctx.exception))

    def _resolved_payload(self, directory: str, cfg: Config) -> Path:
        model, opt, _, _ = _make_step()
        payload = _build_payload(model, opt, cfg, 1, [])
        payload["config"] = cfg.to_resolved_dict()
        return self._write_payload(directory, payload)

    def test_untied_resume_matches_on_resolved_config(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = Config(
                seed=7, tie_weights=False, embed_dim=128, hidden_dim=256,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            target = self._resolved_payload(directory, saved)
            reload_cfg = Config(
                seed=7, tie_weights=False, embed_dim=128, hidden_dim=256,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            training._load_resume_payload(target, reload_cfg, "basic")

    def test_tied_resume_matches_despite_raw_embed_dim_drift(self):
        # Tied arm: configured embed_dim=128 resolves to hidden_dim=256. The
        # snapshot writes the resolved 256 width plus raw_embed_dim=128; the
        # comparison must normalise both sides instead of flagging embed_dim.
        with tempfile.TemporaryDirectory() as directory:
            saved = Config(
                seed=7, tie_weights=True, embed_dim=128, hidden_dim=256,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            target = self._resolved_payload(directory, saved)
            reload_cfg = Config(
                seed=7, tie_weights=True, embed_dim=128, hidden_dim=256,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            training._load_resume_payload(target, reload_cfg, "basic")

    def test_hidden_dim_change_still_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = Config(
                seed=7, embed_dim=128, hidden_dim=256,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            target = self._resolved_payload(directory, saved)
            other = Config(
                seed=7, embed_dim=128, hidden_dim=512,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            with self.assertRaises(training.ResumeCheckpointError) as ctx:
                training._load_resume_payload(target, other, "basic")
            self.assertIn("hidden_dim", str(ctx.exception))

    def test_missing_required_key_fails_closed(self):
        model, opt, _, _ = _make_step()
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config(
                seed=7,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            payload = _build_payload(model, opt, cfg, 1, [])
            del payload["history"]
            target = self._write_payload(directory, payload)
            with self.assertRaises(training.ResumeCheckpointError) as ctx:
                training._load_resume_payload(target, cfg, "basic")
            self.assertIn("history", str(ctx.exception))

    def test_backend_mismatch_fails_closed(self):
        model, opt, _, _ = _make_step()
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config(
                seed=7,
                output_dir=Path(directory) / "out",
                results_dir=Path(directory) / "res",
            )
            payload = _build_payload(model, opt, cfg, 1, [])
            payload["rnn_backend"] = "native"
            target = self._write_payload(directory, payload)
            with self.assertRaises(training.ResumeCheckpointError) as ctx:
                training._load_resume_payload(target, cfg, "basic", "cudnn")
            self.assertIn("backend", str(ctx.exception))

    def test_invalid_backend_env_is_rejected(self):
        with patch.dict(os.environ, {"NWLM_RNN_BACKEND": "gpu"}):
            with self.assertRaises(ValueError):
                training._resolve_rnn_backend()


class AtomicWriteTests(unittest.TestCase):
    def test_serialization_failure_keeps_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "epoch_01.pt"
            previous = {"epoch": 1, "marker": "previous-complete"}
            training._atomic_torch_save(previous, target)
            before_bytes = target.read_bytes()

            def broken_save(_payload, path):
                # Simulate a kill mid-serialisation: a truncated sibling file
                # appears, then the process dies before the rename.
                Path(path).write_bytes(b"partial-bytes")
                raise RuntimeError("simulated kill during serialization")

            with patch.object(training.torch, "save", broken_save):
                with self.assertRaises(RuntimeError):
                    training._atomic_torch_save({"epoch": 2}, target)

            # Formal checkpoint still holds the previous complete payload.
            self.assertTrue(target.exists())
            self.assertEqual(target.read_bytes(), before_bytes)
            restored = torch.load(target, map_location="cpu", weights_only=False)
            self.assertEqual(restored["marker"], "previous-complete")

            # No half-written .pt appears; leftovers carry the .tmp suffix only.
            pt_files = list(Path(directory).glob("*.pt"))
            self.assertEqual(len(pt_files), 1)
            for leftover in Path(directory).glob("*.tmp"):
                self.assertTrue(leftover.name.endswith(".tmp"))

    def test_stale_tmp_is_removed_on_next_successful_save(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "epoch_01.pt"
            training._atomic_torch_save({"epoch": 1}, target)
            stale_tmp = target.with_name(target.name + ".tmp")
            stale_tmp.write_bytes(b"stale")

            training._atomic_torch_save({"epoch": 2}, target)

            self.assertFalse(stale_tmp.exists())
            restored = torch.load(target, map_location="cpu", weights_only=False)
            self.assertEqual(restored["epoch"], 2)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
