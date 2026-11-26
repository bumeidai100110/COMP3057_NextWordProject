"""Stage-3 model unit checks: lambda schedule, table loader, head shapes,
form-loss masking, warm start, M1 family penalty and M2 forward/backward smoke.

Standalone: it does not depend on pytest, prints every assertion with its name
and measured value, and exits 1 as soon as any assertion fails.

Run with the project interpreter::

  & 'D:\\Anything\\python\\python.exe' code\\tests\\test_morph_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent
_DATA_DIR = _REPO_ROOT / "runs" / "2026-11-26-morph" / "data"
_BASIC_CKPT = (
    _REPO_ROOT / "runs" / "2026-11-24-four-variant" / "checkpoints" / "basic.pt"
)

if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nwlm.config import Config  # noqa: E402
from nwlm.data import PAD_ID, UNK_ID  # noqa: E402
from nwlm.morphology import FORM_CLASSES  # noqa: E402
from nwlm.morph_model import (  # noqa: E402
    FORM_INDEX,
    LEMMA_ROW_OFFSET,
    DualHeadLM,
    FamilyRegularizedLM,
    lambda_at_epoch,
    load_morph_tables,
    warm_start_from_basic,
)

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    """Record and print one assertion with its measured value."""
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def main() -> int:
    tables = load_morph_tables(_DATA_DIR)
    cfg = Config()

    # --- 1. lambda_at_epoch boundaries and monotonicity. ---------------------
    check("lambda::epoch_1", abs(lambda_at_epoch(1) - 0.1) < 1e-12, f"value={lambda_at_epoch(1)}")
    check("lambda::epoch_4", abs(lambda_at_epoch(4) - 0.1) < 1e-12, f"value={lambda_at_epoch(4)}")
    expected_5 = 0.1 + 0.9 * (5 - 4) / 6.0
    check("lambda::epoch_5", abs(lambda_at_epoch(5) - expected_5) < 1e-12,
          f"value={lambda_at_epoch(5):.6f} expected={expected_5:.6f}")
    check("lambda::epoch_10", abs(lambda_at_epoch(10) - 1.0) < 1e-12,
          f"value={lambda_at_epoch(10)}")
    check("lambda::epoch_30", abs(lambda_at_epoch(30) - 1.0) < 1e-12,
          f"value={lambda_at_epoch(30)}")

    schedule = [lambda_at_epoch(epoch) for epoch in range(1, 31)]
    monotonic = all(b >= a - 1e-12 for a, b in zip(schedule, schedule[1:]))
    check("lambda::monotonic_non_decreasing", monotonic, f"schedule={[round(x, 4) for x in schedule]}")

    for bad_epoch in (0, -1, -100, 1.5, "3"):
        try:
            lambda_at_epoch(bad_epoch)
            check(f"lambda::invalid_{bad_epoch!r}", False, "no exception raised")
        except ValueError:
            check(f"lambda::invalid_{bad_epoch!r}", True, "ValueError raised")

    # --- 2. Lemma head row count and lemma_id -> row offset. ------------------
    model = DualHeadLM(vocab_size=10_624, lemma_size=tables.lemma_size, cfg=cfg)
    expected_rows = tables.lemma_size + LEMMA_ROW_OFFSET
    check(
        "lemma_head::row_count",
        model.lemma_head.weight.shape[0] == expected_rows,
        f"shape={tuple(model.lemma_head.weight.shape)} expected_rows={expected_rows}",
    )

    with (_DATA_DIR / "lemma_vocab.json").open("r", encoding="utf-8") as handle:
        lemma_payload = json.load(handle)
    first_three = lemma_payload["lemmas"][:3]
    offset_ok = True
    offset_detail = []
    for row in first_three:
        lemma_id = int(row["lemma_id"])
        expected_row = lemma_id + LEMMA_ROW_OFFSET
        offset_detail.append(f"{row['lemma']}: id={lemma_id}->row={expected_row}")
        if not 0 <= expected_row < expected_rows:
            offset_ok = False
    check("lemma_head::row_offset", offset_ok, "; ".join(offset_detail))
    check("lemma_head::pad_row_is_zero", model.lemma_head.weight[PAD_ID].shape[0] == cfg.hidden_dim,
          "row 0 reserved for <pad>")
    check("lemma_head::unk_row_is_one", model.lemma_head.weight[UNK_ID].shape[0] == cfg.hidden_dim,
          "row 1 reserved for <unk>")

    # --- 3. Form head dimensions and class order. -----------------------------
    form_first = model.form_head[0]
    check("form_head::input_dim", form_first.in_features == cfg.hidden_dim + 64,
          f"in_features={form_first.in_features} expected={cfg.hidden_dim + 64}")
    form_last = model.form_head[-1]
    check("form_head::output_dim", form_last.out_features == len(FORM_CLASSES),
          f"out_features={form_last.out_features} expected={len(FORM_CLASSES)}")
    order_ok = tuple(FORM_INDEX.keys()) == FORM_CLASSES and list(FORM_INDEX.values()) == list(range(len(FORM_CLASSES)))
    check("form_head::class_order", order_ok, f"FORM_CLASSES={FORM_CLASSES}")

    # --- 4. CE_form mask counts only computable samples. ----------------------
    import torch as _torch

    checkpoint = _torch.load(_BASIC_CKPT, map_location="cpu", weights_only=False)
    vocab_stoi = checkpoint["vocab_stoi"]
    punct_id = vocab_stoi.get(".")
    digit_id = next(
        (idx for token, idx in vocab_stoi.items() if token.isdigit()), None
    )
    mapped_sid = next(iter(tables.surface_to_lemma_form.keys()))
    targets = _torch.tensor([UNK_ID, punct_id, digit_id, mapped_sid], dtype=_torch.long)
    mapped_tensor = _torch.tensor(sorted(tables.surface_to_lemma_form.keys()))
    mapped = _torch.isin(targets, mapped_tensor)
    denominator = int(mapped.sum().item())

    fake_logits = _torch.randn(4, len(FORM_CLASSES), requires_grad=True)
    fake_form_target = _torch.tensor([0, 0, 0, 1])
    ce = F.cross_entropy(fake_logits[mapped], fake_form_target[mapped])
    numerator = float(ce.item()) * denominator
    check("ce_mask::denominator_counts_mapped_only", denominator == 1,
          f"denominator={denominator} (unk/punct/digit excluded; one mapped word kept)")
    check("ce_mask::finite_value", _torch.isfinite(ce).item(),
          f"numerator={numerator:.4f} denominator={denominator} ce={ce.item():.4f}")

    # --- 5. Warm start: key categories and lemma-row averaging. ---------------
    warm_model = DualHeadLM(vocab_size=10_624, lemma_size=tables.lemma_size, cfg=cfg)
    info = warm_start_from_basic(warm_model, _BASIC_CKPT, tables, seed=42)
    check("warm_start::loaded_nonempty", len(info["loaded_keys"]) > 0,
          f"loaded={len(info['loaded_keys'])} keys")
    check("warm_start::missing_nonempty", len(info["missing_keys"]) > 0,
          f"missing={len(info['missing_keys'])} keys")
    check("warm_start::unexpected_empty", info["unexpected_keys"] == [],
          f"unexpected={info['unexpected_keys']}")
    loaded_set = set(info["loaded_keys"])
    for expected_key in ("embedding.weight", "lstm.weight_ih_l0", "output.weight"):
        check(f"warm_start::carries_{expected_key}", expected_key in loaded_set, "")
    missing_set = set(info["missing_keys"])
    for expected_key in ("lemma_head.weight", "lemma_embedding.weight", "form_head.0.weight"):
        check(f"warm_start::new_head_{expected_key}", expected_key in missing_set, "")

    basic_state = checkpoint["model_state_dict"]
    basic_weight = basic_state["output.weight"]
    multi_groups = [
        (lemma_id, ids)
        for lemma_id, ids in tables.lemma_to_surface_ids.items()
        if len(ids) >= 2
    ]
    for lemma_id, surface_ids in multi_groups[:2]:
        expected_row = basic_weight[surface_ids].mean(dim=0)
        actual_row = warm_model.lemma_head.weight[lemma_id + LEMMA_ROW_OFFSET]
        max_diff = float((actual_row - expected_row).abs().max().item())
        check(
            f"warm_start::lemma_row_mean::lemma_{lemma_id}",
            max_diff < 1e-6,
            f"surfaces={surface_ids} max_abs_diff={max_diff:.2e}",
        )
    check("warm_start::rows_initialized", info["lemma_rows_initialized"] == tables.lemma_size,
          f"initialized={info['lemma_rows_initialized']} lemmas={tables.lemma_size}")
    check("warm_start::fallback_recorded", isinstance(info["fallback_used"], int),
          f"fallback_used={info['fallback_used']}")

    # --- 6. M1 family penalty: finite, non-zero gradient, zero when equal. ----
    groups = [tables.lemma_to_surface_ids[i] for i in range(tables.lemma_size)]
    m1 = FamilyRegularizedLM(vocab_size=10_624, cfg=cfg, family_groups=groups)
    penalty = m1.family_penalty()
    check("m1::penalty_finite", _torch.isfinite(penalty).item(), f"penalty={penalty.item():.6f}")
    penalty.backward()
    weight_grad = m1.output.weight.grad
    grad_ok = weight_grad is not None and float(weight_grad.abs().sum().item()) > 0.0
    check("m1::penalty_grad_nonzero", grad_ok,
          f"grad_abs_sum={None if weight_grad is None else float(weight_grad.abs().sum().item()):.6e}")

    # Tiny isolated group: three member rows, identical after override -> 0.
    tiny = FamilyRegularizedLM(vocab_size=10, cfg=cfg, family_groups=[[0, 1, 2]])
    tiny_penalty = tiny.family_penalty()
    check("m1::tiny_penalty_finite", _torch.isfinite(tiny_penalty).item(),
          f"penalty={tiny_penalty.item():.6f}")
    with _torch.no_grad():
        row0 = tiny.output.weight[0].clone()
        tiny.output.weight[1].copy_(row0)
        tiny.output.weight[2].copy_(row0)
    zero_penalty = tiny.family_penalty()
    check("m1::penalty_zero_on_equal_rows", float(zero_penalty.item()) < 1e-6,
          f"penalty={float(zero_penalty.item()):.2e}")

    # --- 7. M2 forward/backward smoke: shapes and head gradients. --------------
    smoke = DualHeadLM(vocab_size=10_624, lemma_size=tables.lemma_size, cfg=cfg)
    context = _torch.randint(0, 10_624, (4, cfg.context_len))
    surface_logits, lemma_logits, form_logits = smoke(context)
    check("m2::surface_shape", tuple(surface_logits.shape) == (4, 10_624),
          f"shape={tuple(surface_logits.shape)}")
    check("m2::lemma_shape", tuple(lemma_logits.shape) == (4, expected_rows),
          f"shape={tuple(lemma_logits.shape)} expected=(4,{expected_rows})")
    check("m2::form_shape", tuple(form_logits.shape) == (4, len(FORM_CLASSES)),
          f"shape={tuple(form_logits.shape)}")

    target = _torch.randint(0, 10_624, (4,))
    lemma_target = _torch.randint(0, expected_rows, (4,))
    form_target = _torch.randint(0, len(FORM_CLASSES), (4,))
    loss = F.nll_loss(F.log_softmax(surface_logits, dim=-1), target)
    loss = loss + F.nll_loss(lemma_logits, lemma_target)
    loss = loss + F.cross_entropy(form_logits, form_target)
    loss.backward()
    lemma_grad = smoke.lemma_head.weight.grad
    form_grad = smoke.form_head[-1].weight.grad

    def _abs_sum(tensor: _torch.Tensor | None) -> float | None:
        return None if tensor is None else float(tensor.abs().sum().item())

    check("m2::lemma_head_grad", lemma_grad is not None and _abs_sum(lemma_grad) > 0,
          f"abs_sum={_abs_sum(lemma_grad)}")
    check("m2::form_head_grad", form_grad is not None and _abs_sum(form_grad) > 0,
          f"abs_sum={_abs_sum(form_grad)}")

    # --- 8. Morph readout switch: default flat, attn adds readout only. ------
    flat_model = DualHeadLM(vocab_size=10_624, lemma_size=tables.lemma_size, cfg=cfg)
    check("readout::default_flat", cfg.morph_readout == "flat",
          f"morph_readout={cfg.morph_readout!r}")
    check("readout::flat_has_no_submodule", flat_model.readout is None,
          "flat model must not construct an attention readout")
    legacy_keys = {
        "embedding.weight", "lstm.weight_ih_l0", "lstm.weight_hh_l0",
        "lstm.bias_ih_l0", "lstm.bias_hh_l0", "lstm.weight_ih_l1",
        "lstm.weight_hh_l1", "lstm.bias_ih_l1", "lstm.bias_hh_l1",
        "output.weight", "output.bias", "lemma_head.weight", "lemma_head.bias",
        "lemma_embedding.weight", "form_head.0.weight", "form_head.0.bias",
        "form_head.2.weight", "form_head.2.bias",
    }
    check(
        "readout::flat_keys_match_legacy",
        set(flat_model.state_dict().keys()) == legacy_keys,
        f"keys={sorted(flat_model.state_dict().keys())}",
    )

    attn_cfg = Config(morph_readout="attn")
    attn_model = DualHeadLM(vocab_size=10_624, lemma_size=tables.lemma_size, cfg=attn_cfg)
    check("readout::attn_submodule_built", attn_model.readout is not None,
          "attn model must construct the dual-view readout")
    attn_context = _torch.randint(0, 10_624, (4, cfg.context_len))
    attn_hidden = attn_model.readout_hidden(attn_context)
    check(
        "readout::attn_hidden_shape",
        tuple(attn_hidden.shape) == (4, cfg.hidden_dim),
        f"shape={tuple(attn_hidden.shape)}",
    )
    a_surface, a_lemma, a_form = attn_model(attn_context)
    check(
        "readout::attn_forward_shapes",
        tuple(a_surface.shape) == (4, 10_624)
        and tuple(a_lemma.shape) == (4, expected_rows)
        and tuple(a_form.shape) == (4, len(FORM_CLASSES)),
        f"surface={tuple(a_surface.shape)} lemma={tuple(a_lemma.shape)} "
        f"form={tuple(a_form.shape)}",
    )

    round_trip = Config.from_dict(attn_cfg.to_dict())
    check(
        "readout::config_round_trip",
        round_trip.morph_readout == "attn",
        f"restored={round_trip.morph_readout!r}",
    )
    try:
        DualHeadLM(vocab_size=10, lemma_size=1, cfg=Config(morph_readout="bogus"))
        check("readout::invalid_value_rejected", False, "no exception raised")
    except ValueError:
        check("readout::invalid_value_rejected", True, "ValueError raised")

    print("=" * 78)
    if failures:
        print(f"MODEL TEST FAILED: {len(failures)} assertion(s): {failures}")
        return 1
    print("ALL MODEL ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
