"""Contract tests for the A13 lemma-form arm.

A13 keeps the tied surface head but conditions its readout on the predicted
lemma representation: a lemma head predicts the lemma class, the softmax
distribution over lemma rows weights a lemma embedding table, and the form
head projects that representation back into the readout width. The form head
is therefore not a second independent softmax over the surface vocabulary.

These cases build on CPU in fp32; no training is launched, no GPU is touched
and nothing is written under ``runs/``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from nwlm.arm_spec import ArmSpecError, parse_arm  # noqa: E402
from nwlm.config import PROJECT_ROOT, Config, validate_config  # noqa: E402
from nwlm.data import Vocabulary  # noqa: E402
from nwlm.lemma_map import load_lemma_map  # noqa: E402
from nwlm.models import build_model  # noqa: E402

import preflight_arm as pa  # noqa: E402

EXPECTED_V = 28_181
#: v5 lemma table: 17,172 real lemma heads plus the PAD / UNK rows.
LEMMA_ROWS = 17_174
ANCHOR = 15_008_684
REPR_DIM = 64
OFF_BASELINE_PARAMS = 9_479_190
LEMMA_HEAD_PARAMS = 4_413_718
LEMMA_EMBEDDING_PARAMS = 1_099_136
FORM_HEAD_PARAMS = 16_640
V5_MAP_DIR = PROJECT_ROOT / "runs" / "2026-12-06-lemma-map-v5"

VOCAB = PROJECT_ROOT / "data" / "corpus" / "vocab_mf4.json"
MANIFEST = PROJECT_ROOT / "data" / "corpus" / "manifest_v2.json"
SUBSET = PROJECT_ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"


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


def _cfg(hidden: int = 8, rows: int = 8, **over: object) -> Config:
    return Config(
        tie_weights=True,
        use_attention=True,
        use_copy=True,
        embed_dim=hidden,
        hidden_dim=hidden,
        dropout=0.0,
        lemma_form=True,
        lemma_vocab_size=rows,
        **over,
    )


def _total(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    context = torch.tensor([[5, 7, 9, 11, 13, 15], [6, 8, 10, 12, 14, 16]])
    targets = torch.tensor([7, 12])
    return context, targets


class AnchorTests(unittest.TestCase):
    def test_anchor_matches_cpu_build(self) -> None:
        torch.manual_seed(42)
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
                lemma_form=True,
                lemma_vocab_size=LEMMA_ROWS,
            ),
        )
        model.to("cpu").float()
        self.assertEqual(_total(model), ANCHOR)
        breakdown = model.param_breakdown()
        self.assertEqual(breakdown["lemma_head"], LEMMA_HEAD_PARAMS)
        self.assertEqual(breakdown["lemma_embedding"], LEMMA_EMBEDDING_PARAMS)
        self.assertEqual(breakdown["form_head"], FORM_HEAD_PARAMS)
        self.assertEqual(sum(breakdown.values()), _total(model))

    def test_form_head_is_a_conditioner_not_a_second_vocab_softmax(self) -> None:
        model = build_model(32, _cfg())
        # The form head maps the lemma representation back to readout width;
        # it never carries a surface-vocabulary output matrix.
        self.assertEqual(model.form_head.in_features, REPR_DIM)
        self.assertEqual(model.form_head.out_features, 8)
        self.assertNotEqual(model.form_head.out_features, 32)
        self.assertEqual(model.lemma_head.out_features, 8)


class ConditioningTests(unittest.TestCase):
    def test_surface_logits_change_when_lemma_representation_changes(self) -> None:
        torch.manual_seed(0)
        model = build_model(32, _cfg())
        model.eval()
        context, _ = _batch()

        baseline = model(context).detach().clone()
        with torch.no_grad():
            model.lemma_embedding.weight.add_(
                torch.randn_like(model.lemma_embedding.weight) * 0.5
            )
        perturbed = model(context)
        self.assertFalse(torch.allclose(baseline, perturbed, atol=1e-6))

    def test_forward_outputs_are_finite(self) -> None:
        torch.manual_seed(0)
        model = build_model(32, _cfg())
        model.train()
        context, targets = _batch()
        log_probs = model(context)
        loss = F.nll_loss(log_probs, targets)
        self.assertTrue(torch.isfinite(log_probs).all().item())
        self.assertTrue(torch.isfinite(loss).item())


class MechanismLivenessTests(unittest.TestCase):
    def test_registry_collects_lemma_form_params(self) -> None:
        model = build_model(32, _cfg())
        params = pa._mechanism_named_params(model)
        self.assertEqual(
            set(params),
            {
                "lemma_head.weight",
                "lemma_head.bias",
                "lemma_embedding.weight",
                "form_head.weight",
                "form_head.bias",
            },
        )

    def test_branch_params_move_under_optimization(self) -> None:
        torch.manual_seed(0)
        model = build_model(32, _cfg())
        model.train()
        snapshot = {
            "lemma_head.weight": model.lemma_head.weight.detach().clone(),
            "lemma_embedding.weight": model.lemma_embedding.weight.detach().clone(),
            "form_head.weight": model.form_head.weight.detach().clone(),
        }
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        context, targets = _batch()
        for _ in range(3):
            optimizer.zero_grad()
            log_probs = model(context)
            loss = F.nll_loss(log_probs, targets)
            loss.backward()
            optimizer.step()
        current = dict(model.named_parameters())
        for name, before in snapshot.items():
            self.assertGreater(
                (current[name].detach() - before).norm().item(), 0.0, name
            )

    def test_off_arm_has_no_lemma_branch(self) -> None:
        model = build_model(
            32,
            Config(
                tie_weights=True,
                use_attention=True,
                use_copy=True,
                embed_dim=8,
                hidden_dim=8,
                dropout=0.0,
            ),
        )
        self.assertIsNone(model.lemma_head)
        self.assertIsNone(model.lemma_embedding)
        self.assertIsNone(model.form_head)
        self.assertEqual(pa._mechanism_named_params(model), {})


class ContractRejectionTests(unittest.TestCase):
    def test_validate_config_rejects_untied_lemma_form(self) -> None:
        errors = validate_config(
            Config(tie_weights=False, lemma_form=True, lemma_vocab_size=LEMMA_ROWS)
        )
        self.assertTrue(any("lemma_form" in message for message in errors))

    def test_validate_config_rejects_zero_lemma_vocab_size(self) -> None:
        errors = validate_config(Config(tie_weights=True, lemma_form=True))
        self.assertTrue(any("lemma_vocab_size" in message for message in errors))

    def test_arm_spec_rejects_lemma_form_without_tie(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = {
                "id": "A13_bad_untied_s42",
                "expected_params": ANCHOR,
                "args": [
                    "--variant",
                    "both",
                    "--seed",
                    "42",
                    "--hidden-dim",
                    "256",
                    "--lemma-form",
                    "--lemma-vocab-size",
                    str(LEMMA_ROWS),
                    *_v2_paths(),
                    "--output-dir",
                    str(Path(tmp) / "checkpoints"),
                    "--results-dir",
                    str(Path(tmp) / "results"),
                ],
            }
        with self.assertRaises(ArmSpecError) as ctx:
            parse_arm(arm)
        self.assertTrue(any("tie-weights" in p for p in ctx.exception.problems))

    def test_arm_spec_parses_lemmaform_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = {
                "id": "A13_tied256_lemmaform_s42",
                "expected_params": ANCHOR,
                "args": [
                    "--variant",
                    "both",
                    "--seed",
                    "42",
                    "--hidden-dim",
                    "256",
                    "--tie-weights",
                    "--lemma-form",
                    "--lemma-vocab-size",
                    str(LEMMA_ROWS),
                    "--tied-output-init",
                    "uniform_01",
                    *_v2_paths(),
                    "--output-dir",
                    str(Path(tmp) / "checkpoints"),
                    "--results-dir",
                    str(Path(tmp) / "results"),
                ],
            }
        spec = parse_arm(arm)
        self.assertTrue(spec.lemma_form)
        self.assertEqual(spec.lemma_vocab_size, LEMMA_ROWS)
        self.assertEqual(spec.mechanism, "lemmaform")
        self.assertEqual(spec.expected_params, ANCHOR)
        self.assertIn("--lemma-form", spec.train_args)
        self.assertIn("--lemma-vocab-size", spec.train_args)


class OffPathIdentityTests(unittest.TestCase):
    """SPEC 8.1 / 8.2 / 8.7: the flag adds nothing to the off path."""

    def _off_model(self) -> torch.nn.Module:
        torch.manual_seed(42)
        return build_model(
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

    def test_off_state_param_total_is_baseline(self) -> None:
        model = self._off_model().to("cpu").float()
        self.assertEqual(_total(model), OFF_BASELINE_PARAMS)
        breakdown = model.param_breakdown()
        self.assertEqual(breakdown.get("lemma_head", 0), 0)
        self.assertEqual(breakdown.get("lemma_embedding", 0), 0)
        self.assertEqual(breakdown.get("form_head", 0), 0)
        self.assertEqual(sum(breakdown.values()), _total(model))

    def test_off_path_forward_is_bit_identical(self) -> None:
        model_a = self._off_model().to("cpu").float()
        model_b = self._off_model().to("cpu").float()
        context, _ = _batch()
        out_a = model_a(context)
        out_b = model_b(context)
        self.assertTrue(torch.equal(out_a, out_b))

    def test_off_arm_has_no_lemma_parameters(self) -> None:
        model = self._off_model().to("cpu").float()
        self.assertIsNone(model.lemma_head)
        self.assertIsNone(model.lemma_embedding)
        self.assertIsNone(model.form_head)


class ArtifactContractTests(unittest.TestCase):
    """SPEC 8.4 / 8.5: lemma size from the artifact; fallback policy."""

    def test_lemma_size_read_from_v5_artifact(self) -> None:
        payload_file = V5_MAP_DIR / "surface_to_lemma.json"
        payload = json.loads(payload_file.read_text(encoding="utf-8"))
        vocab = Vocabulary.from_itos(
            json.loads((PROJECT_ROOT / "data" / "corpus" / "vocab_mf4.json")
                       .read_text(encoding="utf-8"))["itos"]
        )
        lemma_map = load_lemma_map(V5_MAP_DIR, vocab)
        self.assertEqual(lemma_map.lemma_label_size, len(payload["lemma_itos"]))
        self.assertEqual(lemma_map.lemma_vocab_size, len(payload["lemma_itos"]) + 2)
        self.assertTrue(lemma_map.gate_passed)

    def test_synthetic_fallback_and_mask_policy(self) -> None:
        itos = ["<pad>", "<unk>", "dog", "dogs", "."]
        lemma_itos = ["dog"]
        payload = {
            "V": len(itos),
            "vocab_file": None,
            "vocab_sha256": None,
            "lemma_itos": lemma_itos,
            "map": {"2": 0, "3": 0},
            "forms": {"2": "s", "3": "s"},
            "sources": {"2": "oracle", "3": "v5-rule"},
            "decomp": {},
            "special": {"buckets": {"punctuation": ["."]}},
            "coverage": {"gate": {"passed": True}},
        }
        vocab = Vocabulary.from_itos(itos)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "surface_to_lemma.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            lemma_map = load_lemma_map(tmp_dir, vocab)
        # sid 2 mapped; sid 3 mapped; sid 4 is a masked non-word fallback.
        self.assertEqual(lemma_map.lemma_mask[2], 1)
        self.assertEqual(lemma_map.fallback[2], 0)
        self.assertEqual(lemma_map.lemma_mask[3], 1)
        self.assertEqual(lemma_map.fallback[3], 0)
        self.assertEqual(lemma_map.lemma_mask[4], 0)
        self.assertEqual(lemma_map.fallback[4], 1)
        # PAD / UNK rows and the masked non-word token are all fallback.
        self.assertEqual(sum(lemma_map.fallback), 3)


class LemmaBranchLivenessTests(unittest.TestCase):
    """SPEC 8.6: three fwd/bwd steps, every new branch receives a gradient."""

    def test_three_step_gradients_are_nonzero(self) -> None:
        torch.manual_seed(0)
        model = build_model(32, _cfg(rows=LEMMA_ROWS)).train()
        context, targets = _batch()
        lemma_target = torch.randint(0, LEMMA_ROWS, (context.size(0),))
        lemma_mask = torch.ones(context.size(0), dtype=torch.long)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        for _ in range(3):
            optimizer.zero_grad()
            log_probs, aux = model.forward_with_aux(context)
            loss = F.nll_loss(log_probs, targets)
            loss = loss + 0.5 * F.nll_loss(
                F.log_softmax(aux["lemma_logits"], dim=-1), lemma_target
            )
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            optimizer.step()
        self.assertGreater(model.lemma_head.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.form_head.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.lemma_embedding.weight.grad.abs().sum().item(), 0.0)


class TripleSwitchTests(unittest.TestCase):
    """SPEC 8.8: copy-embed score + interlayer attn + lemma form coexist."""

    def test_triple_switch_fwd_bwd_finite(self) -> None:
        torch.manual_seed(0)
        cfg = Config(
            tie_weights=True,
            use_attention=True,
            use_copy=True,
            embed_dim=8,
            hidden_dim=8,
            dropout=0.0,
            copy_embed_score=True,
            interlayer_attn=True,
            lemma_form=True,
            lemma_vocab_size=LEMMA_ROWS,
        )
        model = build_model(32, cfg).train()
        context, targets = _batch()
        lemma_target = torch.randint(0, LEMMA_ROWS, (context.size(0),))
        lemma_mask = torch.ones(context.size(0), dtype=torch.long)
        log_probs, aux = model.forward_with_aux(context)
        loss = F.nll_loss(log_probs, targets)
        loss = loss + 0.5 * F.nll_loss(
            F.log_softmax(aux["lemma_logits"], dim=-1), lemma_target
        )
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertGreater(model.lemma_head.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.form_head.weight.grad.abs().sum().item(), 0.0)


class PreflightGateTests(unittest.TestCase):
    """Acceptance: preflight rejects a lemma arm whose map gate failed."""

    def _spec(self, lemma_form: bool, map_path: Path | None) -> object:
        return types.SimpleNamespace(lemma_form=lemma_form, lemma_map_path=map_path)

    def _write_payload(self, tmp: Path, passed: bool) -> None:
        payload = {
            "coverage": {
                "gate": {
                    "passed": passed,
                    "failure_tokens": 99_999,
                    "inflectable_token_share": 0.03,
                    "threshold": 0.02,
                }
            }
        }
        (tmp / "surface_to_lemma.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def test_failed_gate_rejects_lemma_arm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            self._write_payload(tmp_dir, passed=False)
            result = pa.check_lemma_gate(self._spec(True, tmp_dir))
        self.assertFalse(result.ok)
        self.assertIn("passed=false", result.detail)

    def test_passing_gate_admits_lemma_arm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            self._write_payload(tmp_dir, passed=True)
            result = pa.check_lemma_gate(self._spec(True, tmp_dir))
        self.assertTrue(result.ok)

    def test_non_lemma_arm_skips_gate(self) -> None:
        result = pa.check_lemma_gate(self._spec(False, None))
        self.assertTrue(result.ok)


class CliVisibilityTests(unittest.TestCase):
    """SPEC 8.9: lemma flags are exposed by the training CLI."""

    def test_train_cli_exposes_lemma_flags(self) -> None:
        result = subprocess.run(
            [sys.executable, str(_CODE_DIR / "train.py"), "--help"],
            capture_output=True,
            text=True,
            cwd=str(_CODE_DIR),
            check=False,
        )
        help_text = result.stdout + result.stderr
        self.assertIn("--lemma-form", help_text)
        self.assertIn("--lemma-loss-weight", help_text)


if __name__ == "__main__":
    unittest.main()
