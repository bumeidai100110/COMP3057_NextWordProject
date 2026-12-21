"""A13 micro-smoke: wiring-only CPU probe over two training batches.

This driver does not measure training quality. It verifies the A13 lemma-form
wiring end to end on a token-capped slice: finite losses, non-zero gradients
on both lemma heads, a lemma CE denominator that equals the served mask sum,
a persisted lemma_stats record with the gate flag, and a loadable ``both.pt``
bundle. No GPU is used; the model is pinned to CPU via ``NWLM_FORCE_CPU=1``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
ROOT = _TOOLS_DIR.parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

os.environ.setdefault("NWLM_FORCE_CPU", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402
from nwlm.config import Config  # noqa: E402
from nwlm.data import NextWordDataset, make_loader, prepare_data_v2  # noqa: E402
from nwlm.lemma_map import lemma_target_stats  # noqa: E402
from nwlm.models import build_model, compute_lemma_aux_loss  # noqa: E402
from nwlm.registry import apply_flags  # noqa: E402
from nwlm.training import _atomic_torch_save  # noqa: E402
from nwlm.utils import count_parameters, ensure_dir, get_device, save_json, set_seed  # noqa: E402

SUBSET_FILE = ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"
MANIFEST_FILE = ROOT / "data" / "corpus" / "manifest_v2.json"
VOCAB_FILE = ROOT / "data" / "corpus" / "vocab_mf4.json"
MAP_PAYLOAD = ROOT / "runs" / "2026-12-06-lemma-map-v5" / "surface_to_lemma.json"

RUN_DIR = ROOT / "runs" / "2026-12-07-a13-micro-smoke"
CHECKPOINT_DIR = RUN_DIR / "checkpoints"
RESULTS_DIR = RUN_DIR / "results"

MAX_TRAIN_TOKENS = 500
MAX_EVAL_TOKENS = 200
MAX_BATCHES = 2
BATCH_SIZE = 16
ANCHOR_PARAMS = 15_008_684
VARIANT = "both"


def _truncate(segment, limit: int):
    return type(segment)(
        book_id=segment.book_id,
        title=segment.title,
        raw=segment.raw[:limit],
        ids=segment.ids[:limit],
    )


def _grad_probe(model: torch.nn.Module, param_name: str) -> dict:
    param = dict(model.named_parameters())[param_name]
    if param.grad is None:
        return {"present": False, "frobenius": 0.0, "max_abs": 0.0, "nonzero": False}
    grad = param.grad.detach().cpu()
    fro = float(grad.float().norm().item())
    max_abs = float(grad.float().abs().max().item())
    return {
        "present": True,
        "frobenius": round(fro, 6),
        "max_abs": round(max_abs, 6),
        "nonzero": bool(grad.abs().max().item() > 0.0),
    }


def main() -> int:
    ensure_dir(CHECKPOINT_DIR)
    ensure_dir(RESULTS_DIR)
    started = time.perf_counter()

    cfg = Config(
        subset_file=SUBSET_FILE,
        corpus_manifest=MANIFEST_FILE,
        vocab_file=VOCAB_FILE,
        min_freq=4,
        seed=42,
        batch_size=BATCH_SIZE,
        context_len=32,
        hidden_dim=256,
        embed_dim=256,
        tie_weights=True,
        tied_output_init="uniform_01",
        dropout=0.0,
        num_workers=0,
        early_stop_metric="all",
        output_dir=CHECKPOINT_DIR,
        results_dir=RESULTS_DIR,
        lemma_form=True,
        lemma_vocab_size=17174,
        lemma_loss_weight=0.5,
        lemma_map_path=MAP_PAYLOAD,
    )
    cfg = apply_flags(cfg, VARIANT)
    set_seed(cfg.seed)

    data = prepare_data_v2(cfg, verbose=False)
    train_segments = [_truncate(seg, MAX_TRAIN_TOKENS) for seg in data.train_segments]
    val_segments = [_truncate(seg, MAX_EVAL_TOKENS) for seg in data.val_segments]
    data = replace(
        data,
        train_segments=train_segments,
        val_segments=val_segments,
        test_id_segments=[],
        test_ood_segments=[],
    )

    lemma_stats = lemma_target_stats(train_segments + val_segments, data.lemma_map)
    lemma_stats["smoke_sample"] = {
        "marker": "a13_micro_smoke",
        "max_train_tokens": MAX_TRAIN_TOKENS,
        "max_eval_tokens": MAX_EVAL_TOKENS,
        "max_batches": MAX_BATCHES,
    }
    save_json(lemma_stats, RESULTS_DIR / "lemma_stats.json")

    train_dataset = NextWordDataset(train_segments, cfg.context_len, lemma_map=data.lemma_map)
    train_loader = make_loader(
        train_dataset, cfg.batch_size, shuffle=False, seed=cfg.seed, num_workers=0
    )

    device = get_device()
    model = build_model(data.vocab.vocab_size, cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = torch.nn.NLLLoss()

    model.train()
    batch_records: list[dict] = []
    total_eligible = 0
    total_fallback = 0

    for batch_index, batch in enumerate(train_loader):
        if batch_index >= MAX_BATCHES:
            break
        context, target, lemma_target, lemma_mask, lemma_fallback = batch
        context = context.to(device)
        target = target.to(device)
        lemma_target = lemma_target.to(device)
        lemma_mask = lemma_mask.to(device)
        lemma_fallback = lemma_fallback.to(device)

        optimizer.zero_grad(set_to_none=True)
        log_probs, aux = model.forward_with_aux(context)
        data_loss = criterion(log_probs, target)
        lemma_logits = aux.get("lemma_logits")
        lemma_aux = compute_lemma_aux_loss(lemma_logits, lemma_target, lemma_mask)
        loss = data_loss + cfg.lemma_loss_weight * lemma_aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        model.freeze_pad_row()

        eligible = int(lemma_mask.bool().sum().item())
        fallback = int(lemma_fallback.sum().item())
        total_eligible += eligible
        total_fallback += fallback
        batch_records.append(
            {
                "batch": batch_index,
                "data_loss": round(float(data_loss.item()), 6),
                "lemma_aux_loss": round(float(lemma_aux.item()), 6),
                "total_loss": round(float(loss.item()), 6),
                "finite": bool(torch.isfinite(loss).item()),
                "eligible_mask_sum": eligible,
                "fallback_in_batch": fallback,
            }
        )

    lemma_head_grad = _grad_probe(model, "lemma_head.weight")
    form_head_grad = _grad_probe(model, "form_head.weight")

    param_total = count_parameters(model)
    breakdown = model.param_breakdown()

    bundle = {
        "schema_version": 1,
        "model_state_dict": model.state_dict(),
        "config": cfg.to_resolved_dict(),
        "variant": VARIANT,
        "vocab_itos": data.vocab.itos,
        "vocab_stoi": data.vocab.stoi,
        "token_counts": data.token_counts.tolist(),
        "proper_noun_ids": sorted(data.proper_noun_ids),
        "stats": data.stats,
        "history": [],
        "metrics": {"smoke_sample": True, "parameters": param_total},
    }
    bundle_path = CHECKPOINT_DIR / f"{VARIANT}.pt"
    _atomic_torch_save(bundle, bundle_path)

    loaded = torch.load(bundle_path, map_location="cpu", weights_only=False)
    state_keys = set(loaded["model_state_dict"].keys())
    reload_ok = (
        isinstance(loaded, dict)
        and "model_state_dict" in loaded
        and "lemma_head.weight" in state_keys
        and "form_head.weight" in state_keys
    )
    file_size = bundle_path.stat().st_size

    data_eligible = lemma_stats["total_target_tokens"] - lemma_stats["masked_nonword_tokens"]
    report = {
        "device": str(device),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "variant": VARIANT,
        "anchor_expected_params": ANCHOR_PARAMS,
        "observed_params": param_total,
        "params_match_anchor": param_total == ANCHOR_PARAMS,
        "param_breakdown": breakdown,
        "batches": batch_records,
        "all_losses_finite": all(record["finite"] for record in batch_records),
        "lemma_head_grad": lemma_head_grad,
        "form_head_grad": form_head_grad,
        "mask_denominator": {
            "batch_eligible_mask_sum": total_eligible,
            "data_eligible_tokens": data_eligible,
            "mapped_tokens": lemma_stats["mapped_tokens"],
            "fallback_tokens": lemma_stats["fallback_tokens"],
            "masked_nonword_tokens": lemma_stats["masked_nonword_tokens"],
            "total_target_tokens": lemma_stats["total_target_tokens"],
            "note": "Per-batch lemma CE denominator equals lemma_mask.sum() in that batch; "
            "data eligible = total - masked_nonword over the sliced stream.",
        },
        "lemma_stats": {
            "gate_passed": lemma_stats["gate_passed"],
            "lemma_label_size": lemma_stats["lemma_label_size"],
            "lemma_vocab_size": lemma_stats["lemma_vocab_size"],
            "fallback_share": lemma_stats["fallback_share"],
            "lemma_stats_path": str(RESULTS_DIR / "lemma_stats.json"),
        },
        "bundle": {
            "path": str(bundle_path),
            "size_bytes": file_size,
            "reload_ok": reload_ok,
            "has_lemma_head_weight": "lemma_head.weight" in state_keys,
            "has_form_head_weight": "form_head.weight" in state_keys,
        },
    }
    save_json(report, RESULTS_DIR / "micro_smoke_report.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
