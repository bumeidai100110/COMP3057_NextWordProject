"""Training loop, variant handling and experiment orchestration."""

from __future__ import annotations

import copy
import math
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PROJECT_ROOT, Config, validate_config
from .data import DataBundle, NextWordDataset, make_loader, punctuation_ids
from .errors import CheckpointError, ConfigError
from .evaluation import (
    copy_diagnostics,
    evaluate_copy_oov,
    evaluate_mention_positions,
    evaluate_model,
    generation_metrics,
)
from .generation import generate_text
from .manifest import collect_manifest
from .models import (
    build_model,
    compute_copy_aux_loss,
    compute_lemma_aux_loss,
    compute_open_vocab_copy_loss,
)
from .provenance import attach_snapshot_extras
from .registry import apply_flags, get_spec, shipped_variants
from .utils import (
    count_parameters,
    ensure_dir,
    format_seconds,
    get_device,
    plot_comparison,
    plot_training_history,
    save_json,
    set_seed,
)

# Shipped variant flags, derived from the single source in ``registry``. Kept
# as a mapping for legacy tools that import ``VARIANT_FLAGS``; do not add new
# arms here, register them in ``nwlm/registry.py`` instead.
VARIANT_FLAGS: dict[str, tuple[bool, bool]] = {
    name: (
        spec.use_attention,
        spec.use_copy,
    )
    for name in shipped_variants()
    for spec in [get_spec(name)]
}

PROMPTS = [
    "it is a truth universally acknowledged that",
    "pip was a young orphan",
]


def apply_variant(cfg: Config, variant: str) -> Config:
    """Delegate variant switch assignment to the registry factory."""
    return apply_flags(cfg, variant)


# Output-only locations are excluded from the resume configuration check: a
# continued run may write into a fresh results/checkpoint directory while the
# training hyper-parameters stay identical. Every other field must match.
_RESUME_PATH_KEYS = {"output_dir", "results_dir"}

# cuDNN keeps the between-layer RNN dropout mask in a process-global static
# cache that is neither part of the model ``state_dict`` nor of the CUDA
# generator state. A resumed process rebuilds that cache from a freshly drawn
# seed, so continued training cannot match an uninterrupted run bit-for-bit.
# The native CUDA RNN backend draws its dropout masks from the restorable
# default CUDA generator, so restoring the saved RNG state reproduces the same
# masks. ``NWLM_RNN_BACKEND=native`` selects that backend; the default stays
# cuDNN, which leaves the canonical training path untouched.
_RNN_BACKEND_ENV = "NWLM_RNN_BACKEND"
_RNN_BACKENDS = ("cudnn", "native")

# Checkpoint on-disk schema. A resume payload without either version key is
# treated as legacy schema 1 (the only format this code has ever written). A
# future schema bumps this constant and adds the migration step in
# ``_migrate_checkpoint``; a payload newer than this build must fail closed.
CHECKPOINT_SCHEMA_VERSION = 1


def _migrate_checkpoint(payload: dict) -> dict:
    """Migrate an older checkpoint payload to the current schema.

    Schema 1 needs no transformation. Later migrations append a version-keyed
    branch here; unknown schemas are rejected before this helper runs.
    """
    return payload


# Control-plane sentinel: when present, the training loop finishes the current
# epoch, persists its checkpoint and log, then stops gracefully. The check is
# pure control flow; it never touches loss, gradients or the optimiser.
_STOP_AFTER_EPOCH_FLAG = PROJECT_ROOT / "state" / "control" / "stop_after_epoch.flag"


def _stop_after_epoch_requested() -> bool:
    """Return True when the stop-after-epoch sentinel file is present."""
    try:
        return _STOP_AFTER_EPOCH_FLAG.exists()
    except OSError:
        return False


class ResumeCheckpointError(CheckpointError):
    """Raised when a resume checkpoint is missing, corrupt or mismatched."""


def _resolve_rnn_backend() -> str:
    """Resolve the RNN kernel backend from the ``NWLM_RNN_BACKEND`` env var."""
    backend = os.environ.get(_RNN_BACKEND_ENV, "cudnn").strip().lower()
    if backend not in _RNN_BACKENDS:
        raise ConfigError(
            f"Invalid {_RNN_BACKEND_ENV}={backend!r}: expected one of "
            f"{_RNN_BACKENDS}. Actual: unsupported backend. "
            "Next step: set the env var to a listed backend before launching."
        )
    return backend


def _capture_rng_state() -> dict:
    """Snapshot torch CPU/CUDA, Python and NumPy RNG states for round-trip."""
    state: dict = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["random"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


# Derived embedding keys are recomputed from the resolved width on both sides;
# they must not be compared as independent hyperparameters.
_RESUME_DERIVED_KEYS = {"raw_embed_dim", "resolved_embed_dim"}


def _config_mismatches(saved: dict, current: dict) -> list[str]:
    keys = set(saved) | set(current)
    mismatches: list[str] = []
    for key in sorted(keys):
        if key in _RESUME_PATH_KEYS or key in _RESUME_DERIVED_KEYS:
            continue
        if saved.get(key) != current.get(key):
            mismatches.append(key)
    return mismatches


def _atomic_torch_save(payload: dict, target: Path) -> None:
    """Serialise to a sibling temporary file, then rename into place.

    The rename is atomic on the same filesystem, so an interruption during
    serialisation can never expose a half-written ``.pt`` file: only a stale
    ``.tmp`` sibling may remain, and the previous complete checkpoint stands.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)


def _epoch_checkpoint_name(epoch: int) -> str:
    return f"epoch_{epoch:02d}.pt"


def _final_bundle(
    model: torch.nn.Module,
    data: DataBundle,
    cfg: Config,
    variant: str,
    history: list[dict],
    metrics: dict | None,
) -> dict:
    """Checkpoint payload persisted to ``<variant>.pt``.

    ``metrics`` is ``None`` for the pre-evaluation early bundle; the post-eval
    save overwrites the same path with the metrics-bearing final bundle.
    """
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_state_dict": model.state_dict(),
        "config": cfg.to_resolved_dict(),
        "variant": variant,
        "vocab_itos": data.vocab.itos,
        "vocab_stoi": data.vocab.stoi,
        "token_counts": data.token_counts.tolist(),
        "proper_noun_ids": sorted(data.proper_noun_ids),
        "stats": data.stats,
        "history": history,
        "metrics": metrics,
    }


def _load_resume_payload(
    path: Path,
    cfg: Config,
    variant: str,
    rnn_backend: str = "cudnn",
) -> dict:
    if not path.exists():
        raise ResumeCheckpointError(f"Resume checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ResumeCheckpointError(f"Cannot load resume checkpoint {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ResumeCheckpointError(f"Resume checkpoint is not a state dict: {path}")

    schema = payload.get("schema_version", payload.get("version", 1))
    if not isinstance(schema, int):
        raise ResumeCheckpointError(
            f"Resume checkpoint schema_version={schema!r} is not an integer. "
            f"Expected: an integer <= {CHECKPOINT_SCHEMA_VERSION}. "
            "Next step: inspect the file for partial or external corruption."
        )
    if schema > CHECKPOINT_SCHEMA_VERSION:
        raise ResumeCheckpointError(
            f"Resume checkpoint schema_version={schema} is newer than this "
            f"build (max supported {CHECKPOINT_SCHEMA_VERSION}). Expected: "
            f"<= {CHECKPOINT_SCHEMA_VERSION}. Next step: rerun on the code "
            "version that wrote this checkpoint, or migrate the file forward."
        )
    payload = _migrate_checkpoint(payload)

    required = {
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "best_val_loss",
        "patience_counter",
        "history",
        "config",
        "rng",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ResumeCheckpointError(f"Resume checkpoint {path} missing keys: {missing}")
    if payload.get("variant") != variant:
        raise ResumeCheckpointError(
            f"Resume checkpoint variant {payload.get('variant')!r} does not match "
            f"requested variant {variant!r}"
        )
    saved_backend = payload.get("rnn_backend", "cudnn")
    if saved_backend != rnn_backend:
        raise ResumeCheckpointError(
            f"Resume checkpoint RNN backend {saved_backend!r} does not match "
            f"current backend {rnn_backend!r}"
        )
    # Normalise both sides through ``to_resolved_dict``: the saved snapshot stores
    # the resolved embedding width, so comparing against a raw ``to_dict`` would
    # false-positive on ``embed_dim`` (and the derived ``raw_embed_dim`` key) for
    # tied arms where the resolved width differs from the configured raw width.
    mismatches = _config_mismatches(
        payload["config"], cfg.to_resolved_dict()
    )
    if mismatches:
        raise ResumeCheckpointError(
            f"Resume checkpoint configuration does not match the current run: {mismatches}"
        )
    return payload


def _build_loaders(data: DataBundle, cfg: Config, device: torch.device):
    lemma_map = data.lemma_map
    train_dataset = NextWordDataset(
        data.train_segments,
        cfg.context_len,
        return_raw=False,
        lemma_map=lemma_map,
        open_vocab_copy=cfg.open_vocab_copy,
    )
    val_dataset = NextWordDataset(
        data.val_segments, cfg.context_len, return_raw=False, lemma_map=lemma_map
    )
    test_id_dataset = NextWordDataset(
        data.test_id_segments, cfg.context_len, return_raw=True, lemma_map=lemma_map
    )
    test_ood_dataset = NextWordDataset(
        data.test_ood_segments, cfg.context_len, return_raw=True, lemma_map=lemma_map
    )

    pin_memory = device.type == "cuda"
    train_loader = make_loader(
        train_dataset,
        cfg.batch_size,
        shuffle=True,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = make_loader(
        val_dataset,
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    test_id_loader = make_loader(
        test_id_dataset,
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    test_ood_loader = make_loader(
        test_ood_dataset,
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_id_loader, test_ood_loader


def _is_no_decay_param(name: str) -> bool:
    """Bias and LayerNorm parameters are excluded from weight decay."""
    return "bias" in name or "norm" in name


def _build_optimizer(model: torch.nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """AdamW optimizer.

    The default single flat group preserves the historical numerics exactly.
    With ``optimizer_param_groups`` on, bias and LayerNorm parameters are
    placed in a zero-weight-decay group; all other parameters keep the
    configured decay.
    """
    if not cfg.optimizer_param_groups:
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    decay: list[torch.Tensor] = []
    no_decay: list[torch.Tensor] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_no_decay_param(name):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )


def _build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: Config, steps_per_epoch: int
) -> torch.optim.lr_scheduler.LambdaLR | None:
    """Optional linear-warmup + cosine-decay LR schedule."""
    if cfg.lr_scheduler != "cosine":
        return None
    total_steps = max(cfg.epochs * max(steps_per_epoch, 1), 1)
    warmup_steps = min(cfg.warmup_epochs * max(steps_per_epoch, 1), total_steps)
    min_ratio = min(max(cfg.min_lr / max(cfg.lr, 1e-12), 0.0), 1.0)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        decay_steps = max(total_steps - warmup_steps, 1)
        progress = min(max(float(step - warmup_steps) / float(decay_steps), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate_variant(
    model: torch.nn.Module,
    data: DataBundle,
    cfg: Config,
    device: torch.device,
    test_id_loader,
    test_ood_loader,
    verbose: bool = True,
) -> dict:
    """Everything that happens after training: metrics, subsets and samples.

    Shared by `train_variant` and by `re_evaluate.py`, so an existing checkpoint
    can be re-measured under a revised metric definition without retraining.
    """
    punct_ids = punctuation_ids(data.vocab)

    if verbose:
        print("[Eval] Test-ID")
    test_id = evaluate_model(
        model,
        test_id_loader,
        device,
        train_counts=data.token_counts,
        proper_noun_ids=data.proper_noun_ids,
        punct_ids=punct_ids,
    )
    if verbose:
        print("[Eval] Test-OOD")
    test_ood = evaluate_model(
        model,
        test_ood_loader,
        device,
        train_counts=data.token_counts,
        proper_noun_ids=data.proper_noun_ids,
        punct_ids=punct_ids,
    )
    if verbose:
        print("[Eval] Early/late mention subsets")
    test_id["mention_positions"] = evaluate_mention_positions(model, test_id_loader, device)
    test_ood["mention_positions"] = evaluate_mention_positions(model, test_ood_loader, device)

    copy_oov = {"n": 0}
    copy_stats = {}
    if cfg.use_copy:
        if verbose:
            print("[Eval] OOV copy subset")
        copy_oov = evaluate_copy_oov(model, test_ood_loader, data.vocab, device)
        copy_stats = copy_diagnostics(model, test_ood_loader, device)

    generations = [generate_text(model, data.vocab, prompt, cfg, device) for prompt in PROMPTS]
    generation_stats = generation_metrics([result["continuation"] for result in generations])

    return {
        "test_id": test_id,
        "test_ood": test_ood,
        "copy_oov": copy_oov,
        "copy_diagnostics": copy_stats,
        "generation": generation_stats,
        "generation_examples": generations,
    }


def train_variant(
    cfg: Config,
    data: DataBundle,
    variant: str,
    verbose: bool = True,
    resume_path: str | Path | None = None,
) -> dict:
    cfg = apply_variant(cfg, variant)
    if cfg.lemma_form and data.lemma_map is not None and cfg.lemma_vocab_size <= 0:
        cfg = replace(cfg, lemma_vocab_size=data.lemma_map.lemma_vocab_size)
    config_errors = validate_config(cfg)
    if config_errors:
        raise ConfigError(
            f"Rejected configuration: {config_errors}. Expected: a config that "
            "passes validate_config. Actual: the listed field violations. "
            "Next step: fix the flagged CLI flags or config file."
        )
    rnn_backend = _resolve_rnn_backend()
    set_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.enabled = rnn_backend == "cudnn"
    device = get_device()
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.results_dir)

    train_loader, val_loader, test_id_loader, test_ood_loader = _build_loaders(data, cfg, device)

    model = build_model(data.vocab.vocab_size, cfg).to(device)
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg, len(train_loader))
    criterion = nn.NLLLoss()
    punct_ids = punctuation_ids(data.vocab)
    punct_tensor = torch.tensor(sorted(punct_ids), device=device) if punct_ids else None

    if verbose:
        print("=" * 78)
        print(f"Variant: {variant} | device: {device}")
        print(
            f"Model parameters: {count_parameters(model):,} | "
            f"context: {cfg.context_len} | vocab: {data.vocab.vocab_size:,}"
        )
        print(
            f"Train windows: {len(train_loader.dataset):,} | "
            f"Val windows: {len(val_loader.dataset):,} | "
            f"Test-ID: {len(test_id_loader.dataset):,} | "
            f"Test-OOD: {len(test_ood_loader.dataset):,}"
        )
        print("=" * 78)

    # Reproducibility snapshot: git revision, source hashes, toolchain, full
    # command line, resolved config and per-module parameter counts.
    manifest = collect_manifest(cfg, model, variant)
    save_json(manifest, Path(cfg.results_dir) / "run_manifest.json")

    # Merge post-build facts into the pre-launch code_snapshot manifest so one
    # run directory carries resolved config, parameters and GPU model.
    try:
        attach_snapshot_extras(
            Path(cfg.results_dir).parent,
            {
                "config": manifest["config"],
                "parameters": manifest["parameters"],
                "toolchain": manifest["toolchain"],
                "variant": variant,
                "seed": cfg.seed,
            },
        )
    except OSError as error:
        print(f"[Error] snapshot manifest update failed: {error}", file=sys.stderr)
        raise

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history: list[dict] = []
    start_epoch = 1
    asgd_active = False
    asgd_trigger_epoch: int | None = None
    paused_due_to_sentinel = False

    if resume_path is not None:
        resume_file = Path(resume_path)
        payload = _load_resume_payload(resume_file, cfg, variant, rnn_backend)
        # Legacy checkpoints may carry an ``output.weight`` key that the tied
        # architecture no longer owns, and a tied checkpoint omits the legacy
        # output head. Strict loading would reject both; tolerate missing and
        # unexpected keys instead of failing historical checkpoints to load.
        model.load_state_dict(payload["model_state_dict"], strict=False)
        # Re-pin the PAD embedding row after a resumed checkpoint load: the
        # frozen row is not part of the learned weights and must stay zero
        # before the first resumed forward / evaluation.
        model.freeze_pad_row()
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if payload.get("best_state_dict") is not None:
            best_state = copy.deepcopy(payload["best_state_dict"])
        best_val_loss = float(payload["best_val_loss"])
        patience_counter = int(payload["patience_counter"])
        history = list(payload["history"])
        _restore_rng_state(payload["rng"])
        if payload.get("shuffle_generator") is not None:
            train_loader.generator.set_state(payload["shuffle_generator"])
        start_epoch = int(payload["epoch"]) + 1
        if verbose:
            print(
                f"[Resume] {resume_file} | restored epoch {payload['epoch']} | "
                f"continue at epoch {start_epoch:02d} | "
                f"best_val_loss {best_val_loss:.4f} | patience {patience_counter}"
            )

    for epoch in range(start_epoch, cfg.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for batch_index, batch in enumerate(train_loader):
            oov_match = None
            if cfg.lemma_form and cfg.open_vocab_copy:
                context, target, lemma_target, lemma_mask, lemma_fallback, oov_match = batch
                lemma_target = lemma_target.to(device, non_blocking=True)
                lemma_mask = lemma_mask.to(device, non_blocking=True)
                lemma_fallback = lemma_fallback.to(device, non_blocking=True)
                oov_match = oov_match.to(device, non_blocking=True)
            elif cfg.lemma_form:
                context, target, lemma_target, lemma_mask, lemma_fallback = batch
                lemma_target = lemma_target.to(device, non_blocking=True)
                lemma_mask = lemma_mask.to(device, non_blocking=True)
                lemma_fallback = lemma_fallback.to(device, non_blocking=True)
            elif cfg.open_vocab_copy:
                context, target, oov_match = batch
                oov_match = oov_match.to(device, non_blocking=True)
            else:
                context, target = batch
            context = context.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            if cfg.randomized_bptt:
                bptt_len = model.sample_bptt_len()
                # Keep the most recent tokens (tail) so the target is still the
                # true next word; the target vector is 1-D and is left untouched.
                context = context[:, context.size(1) - bptt_len :]
                if oov_match is not None:
                    oov_match = oov_match[:, oov_match.size(1) - bptt_len :]
            optimizer.zero_grad(set_to_none=True)
            log_probs, aux = model.forward_with_aux(context)
            if cfg.open_vocab_copy and oov_match is not None and aux.get("copy_attention") is not None:
                data_loss = compute_open_vocab_copy_loss(
                    log_probs,
                    target,
                    aux["p_generate"],
                    aux["copy_attention"],
                    oov_match,
                    oov_weight=cfg.open_vocab_copy_weight,
                )
            else:
                data_loss = criterion(log_probs, target)
            loss = data_loss
            if cfg.attn_gate_l2 > 0:
                loss = loss + cfg.attn_gate_l2 * model.aux_loss()
            if cfg.ar_weight > 0.0 or cfg.tar_weight > 0.0:
                loss = loss + model._last_reg_loss
            if cfg.copy_aux_loss > 0.0 and model.copy_head is not None:
                copy_attention = aux.get("copy_attention")
                if copy_attention is not None:
                    loss = loss + cfg.copy_aux_loss * compute_copy_aux_loss(
                        context, target, copy_attention
                    )
            if cfg.lemma_form and aux.get("lemma_logits") is not None:
                lemma_aux = compute_lemma_aux_loss(
                    aux["lemma_logits"], lemma_target, lemma_mask
                )
                loss = loss + cfg.lemma_loss_weight * lemma_aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            if scheduler is not None and not asgd_active:
                scheduler.step()
            model.freeze_pad_row()

            train_loss_sum += data_loss.item() * context.size(0)
            train_samples += context.size(0)
            if verbose and batch_index > 0 and batch_index % 200 == 0:
                print(
                    f"  epoch {epoch:02d} | batch {batch_index:5d}/{len(train_loader):5d} | "
                    f"loss {loss.item():.4f}"
                )

        train_loss = train_loss_sum / max(train_samples, 1)

        model.eval()
        val_loss_sum = 0.0
        val_word_loss_sum = 0.0
        val_samples = 0
        val_word_samples = 0
        val_lemma_loss_sum = 0.0
        val_lemma_correct = 0
        val_lemma_eligible = 0
        val_lemma_fallback = 0
        with torch.no_grad():
            for batch in val_loader:
                if cfg.lemma_form:
                    context, target, lemma_target, lemma_mask, lemma_fallback = batch
                    lemma_target = lemma_target.to(device, non_blocking=True)
                    lemma_mask = lemma_mask.to(device, non_blocking=True)
                    lemma_fallback = lemma_fallback.to(device, non_blocking=True)
                else:
                    context, target = batch
                context = context.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                log_probs, aux = model.forward_with_aux(context)
                per_loss = F.nll_loss(log_probs, target, reduction="none")
                val_loss_sum += per_loss.sum().item()
                val_samples += context.size(0)
                if punct_tensor is None:
                    val_word_loss_sum += per_loss.sum().item()
                    val_word_samples += target.size(0)
                else:
                    is_word = ~torch.isin(target, punct_tensor)
                    if is_word.any():
                        val_word_loss_sum += per_loss[is_word].sum().item()
                        val_word_samples += int(is_word.sum().item())
                if cfg.lemma_form and aux.get("lemma_logits") is not None:
                    val_lemma_fallback += int(lemma_fallback.sum().item())
                    eligible = lemma_mask.bool()
                    if eligible.any():
                        lemma_lp = F.log_softmax(aux["lemma_logits"], dim=-1)
                        per_lemma = F.nll_loss(
                            lemma_lp[eligible], lemma_target[eligible], reduction="none"
                        )
                        val_lemma_loss_sum += per_lemma.sum().item()
                        pred = lemma_lp[eligible].argmax(dim=-1)
                        val_lemma_correct += int((pred == lemma_target[eligible]).sum().item())
                        val_lemma_eligible += int(eligible.sum().item())

        val_loss = val_loss_sum / max(val_samples, 1)
        val_word_loss = val_word_loss_sum / val_word_samples if val_word_samples else val_loss
        val_ppl = torch.exp(torch.tensor(val_loss)).item()
        val_word_ppl = torch.exp(torch.tensor(val_word_loss)).item()
        val_lemma_loss = (
            val_lemma_loss_sum / val_lemma_eligible if val_lemma_eligible else 0.0
        )
        val_lemma_accuracy = (
            val_lemma_correct / val_lemma_eligible if val_lemma_eligible else 0.0
        )
        tracked_loss = val_word_loss if cfg.early_stop_metric == "word" else val_loss
        elapsed = time.perf_counter() - epoch_start
        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_word_loss": val_word_loss,
            "val_ppl": val_ppl,
            "val_word_ppl": val_word_ppl,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "seconds": elapsed,
        }
        if cfg.lemma_form:
            epoch_record["val_lemma_loss"] = val_lemma_loss
            epoch_record["val_lemma_accuracy"] = val_lemma_accuracy
            epoch_record["lemma_target_fallback_tokens"] = val_lemma_fallback
        history.append(epoch_record)

        # NT-ASGD: non-monotonic trigger over the last n epochs. Once triggered
        # the switch to ASGD is irreversible; ASGD maintains the running weight
        # average and the LR decay path is abandoned.
        if cfg.nt_asgd and not asgd_active and len(history) >= cfg.nt_asgd_n:
            previous = [h["val_loss"] for h in history[-cfg.nt_asgd_n : -1]]
            if previous and val_loss >= min(previous):
                if cfg.asgd_exclude_norm_bias:
                    asgd_params = [
                        param
                        for name, param in model.named_parameters()
                        if not _is_no_decay_param(name)
                    ]
                else:
                    asgd_params = list(model.parameters())
                optimizer = torch.optim.ASGD(asgd_params, lr=cfg.lr, lambd=0.0, t0=0.0)
                asgd_active = True
                asgd_trigger_epoch = epoch
                history[-1]["asgd_triggered"] = True
                if verbose:
                    print(
                        f"[NT-ASGD] triggered at epoch {epoch:02d}; "
                        "optimizer switched to ASGD (irreversible)"
                    )

        if verbose:
            print(
                f"Epoch {epoch:02d}/{cfg.epochs:02d} | train {train_loss:.4f} | "
                f"val {val_loss:.4f} | val ppl {val_ppl:.2f} | "
                f"word ppl {val_word_ppl:.2f} | {format_seconds(elapsed)}"
            )

        if tracked_loss < best_val_loss:
            # Record the tracked metric (word loss when early_stop_metric is
            # "word", otherwise the full loss), not the full val_loss; the
            # patience counter and best-state snapshot must both follow the
            # same metric the early stop was configured on.
            best_val_loss = tracked_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                if verbose:
                    print(f"[Early stopping] No improvement for {cfg.patience} epochs.")
                break

        epoch_payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "version": 1,
            "variant": variant,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_state_dict": best_state,
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "history": history,
            "config": cfg.to_resolved_dict(),
            "rng": _capture_rng_state(),
            "shuffle_generator": train_loader.generator.get_state(),
            "rnn_backend": rnn_backend,
        }
        epoch_checkpoint = Path(cfg.output_dir) / _epoch_checkpoint_name(epoch)
        _atomic_torch_save(epoch_payload, epoch_checkpoint)

        # Control-plane stop-after-epoch: only evaluated after this epoch's
        # checkpoint and log are persisted. Pure control flow; no numeric path
        # is touched. The loop then falls through to the final evaluation and
        # metric save before returning a PAUSED status.
        if _stop_after_epoch_requested():
            paused_due_to_sentinel = True
            if verbose:
                print(
                    f"[Control] stop-after-epoch sentinel hit after epoch "
                    f"{epoch:02d}; pausing the arm."
                )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    checkpoint_path = Path(cfg.output_dir) / f"{variant}.pt"
    # Persist the restored best state before the final evaluation. A crash
    # during evaluation still leaves a loadable checkpoint; the post-eval save
    # below rewrites this same path with the metrics-bearing final bundle.
    _atomic_torch_save(
        _final_bundle(model, data, cfg, variant, history, None),
        checkpoint_path,
    )

    history_path = Path(cfg.results_dir) / f"{variant}_history.json"
    save_json(history, history_path)
    plot_training_history(history, Path(cfg.results_dir) / f"{variant}_training.png")

    evaluated = evaluate_variant(
        model, data, cfg, device, test_id_loader, test_ood_loader, verbose=verbose
    )
    test_id = evaluated["test_id"]
    test_ood = evaluated["test_ood"]

    lemma_head_metrics = None
    if cfg.lemma_form and data.lemma_map is not None:
        lemma_head_metrics = {
            "val_lemma_loss": val_lemma_loss,
            "val_lemma_accuracy": val_lemma_accuracy,
            "lemma_target_fallback_tokens": val_lemma_fallback,
            "lemma_vocab_size": data.lemma_map.lemma_vocab_size,
        }
    metrics = {
        "variant": variant,
        "config": cfg.to_resolved_dict(),
        "parameters": count_parameters(model),
        "best_val_loss": best_val_loss,
        "best_val_metric": cfg.early_stop_metric,
        "asgd_trigger_epoch": asgd_trigger_epoch,
        "paused": paused_due_to_sentinel,
        **evaluated,
        "data": data.stats,
    }
    if lemma_head_metrics is not None:
        metrics["lemma_head"] = lemma_head_metrics

    torch.save(
        {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_state_dict": model.state_dict(),
            "config": cfg.to_resolved_dict(),
            "variant": variant,
            "vocab_itos": data.vocab.itos,
            "vocab_stoi": data.vocab.stoi,
            "token_counts": data.token_counts.tolist(),
            "proper_noun_ids": sorted(data.proper_noun_ids),
            "stats": data.stats,
            "history": history,
            "metrics": metrics,
        },
        checkpoint_path,
    )
    metrics_path = Path(cfg.results_dir) / f"{variant}_metrics.json"
    save_json(metrics, metrics_path)

    if verbose:
        print(f"[Save] Checkpoint: {checkpoint_path}")
        print(f"[Save] Metrics:    {metrics_path}")
        print(
            f"[Result] Test-ID  PPL {test_id['perplexity']:.2f} | "
            f"Top-1 {test_id['top1']:.4f} | Top-5 {test_id['top5']:.4f}"
        )
        word_id = test_id["subsets"]["word_target"]
        word_ood = test_ood["subsets"]["word_target"]
        print(
            f"[Result] Test-ID  words-only PPL {word_id.get('perplexity', 0):.2f} | "
            f"Top-1 {word_id.get('top1', 0):.4f} | Top-5 {word_id.get('top5', 0):.4f}"
        )
        print(
            f"[Result] Test-OOD PPL {test_ood['perplexity']:.2f} | "
            f"Top-1 {test_ood['top1']:.4f} | Top-5 {test_ood['top5']:.4f}"
        )
        print(
            f"[Result] Test-OOD words-only PPL {word_ood.get('perplexity', 0):.2f} | "
            f"Top-1 {word_ood.get('top1', 0):.4f} | Top-5 {word_ood.get('top5', 0):.4f}"
        )
        generation = evaluated.get("generation")
        if generation:
            print(
                f"[Result] Generated distinct-1 {generation['distinct_1']:.4f} | "
                f"repeated-4gram {generation['repeated_4gram']:.4f}"
            )

    return metrics


def arm_pause_requested() -> bool:
    """Public accessor for the epoch-boundary stop-after-epoch sentinel.

    Shared by the single-variant and ``all`` dispatch paths so both respect the
    same sentinel source.
    """
    return _stop_after_epoch_requested()


def run_all_variants(
    cfg: Config,
    data: DataBundle,
    variants: list[str] | None = None,
    verbose: bool = True,
) -> dict:
    variants = variants or list(VARIANT_FLAGS)
    results: dict = {}
    for variant in variants:
        results[variant] = train_variant(cfg, data, variant, verbose=verbose)
        # Respect the same epoch-boundary sentinel the single-variant path uses:
        # once a variant finishes after the sentinel was raised, do not start the
        # next variant. The caller maps this paused state to exit code 10.
        paused = isinstance(results[variant], dict) and bool(results[variant].get("paused"))
        if paused or arm_pause_requested():
            if verbose:
                print(
                    f"[Control] stop-after-epoch sentinel hit after variant {variant}; "
                    "pausing the arm before the next variant."
                )
            break

    comparison_path = Path(cfg.results_dir) / "comparison.json"
    save_json(results, comparison_path)
    plot_comparison(results, Path(cfg.results_dir) / "comparison_top1.png", "top1")
    plot_comparison(results, Path(cfg.results_dir) / "comparison_perplexity.png", "perplexity")

    if verbose:
        print("\n" + "=" * 78)
        print("Comparison")
        print("=" * 78)
        print(
            f"{'variant':<10} {'ID PPL':>10} {'ID Top-1':>10} {'ID Top-5':>10} "
            f"{'OOD PPL':>10} {'OOD Top-1':>10} {'OOD Top-5':>10}"
        )
        for variant, metrics in results.items():
            test_id = metrics["test_id"]
            test_ood = metrics["test_ood"]
            print(
                f"{variant:<10} {test_id['perplexity']:>10.2f} "
                f"{test_id['top1']:>10.4f} {test_id['top5']:>10.4f} "
                f"{test_ood['perplexity']:>10.2f} "
                f"{test_ood['top1']:>10.4f} {test_ood['top5']:>10.4f}"
            )
        print(f"[Save] Comparison: {comparison_path}")

    return results
