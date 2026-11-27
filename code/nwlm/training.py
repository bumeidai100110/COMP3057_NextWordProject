"""Training loop, variant handling and experiment orchestration."""

from __future__ import annotations

import copy
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .data import DataBundle, NextWordDataset, make_loader, punctuation_ids
from .evaluation import (
    copy_diagnostics,
    evaluate_copy_oov,
    evaluate_mention_positions,
    evaluate_model,
    generation_metrics,
)
from .generation import generate_text
from .models import build_model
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

VARIANT_FLAGS = {
    "basic": (False, False),
    "attn": (True, False),
    "copy": (False, True),
    "both": (True, True),
}

PROMPTS = [
    "it is a truth universally acknowledged that",
    "pip was a young orphan",
]


def apply_variant(cfg: Config, variant: str) -> Config:
    if variant not in VARIANT_FLAGS:
        raise ValueError(f"Unknown variant: {variant}")
    use_attention, use_copy = VARIANT_FLAGS[variant]
    return replace(cfg, use_attention=use_attention, use_copy=use_copy)


def _build_loaders(data: DataBundle, cfg: Config, device: torch.device):
    train_dataset = NextWordDataset(data.train_segments, cfg.context_len, return_raw=False)
    val_dataset = NextWordDataset(data.val_segments, cfg.context_len, return_raw=False)
    test_id_dataset = NextWordDataset(data.test_id_segments, cfg.context_len, return_raw=True)
    test_ood_dataset = NextWordDataset(data.test_ood_segments, cfg.context_len, return_raw=True)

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
    test_id["mention_positions"] = evaluate_mention_positions(
        model, test_id_loader, device
    )
    test_ood["mention_positions"] = evaluate_mention_positions(
        model, test_ood_loader, device
    )

    copy_oov = {"n": 0}
    copy_stats = {}
    if cfg.use_copy:
        if verbose:
            print("[Eval] OOV copy subset")
        copy_oov = evaluate_copy_oov(model, test_ood_loader, data.vocab, device)
        copy_stats = copy_diagnostics(model, test_ood_loader, device)

    generations = [
        generate_text(model, data.vocab, prompt, cfg, device) for prompt in PROMPTS
    ]
    generation_stats = generation_metrics(
        [result["continuation"] for result in generations]
    )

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
) -> dict:
    cfg = apply_variant(cfg, variant)
    set_seed(cfg.seed)
    device = get_device()
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.results_dir)

    train_loader, val_loader, test_id_loader, test_ood_loader = _build_loaders(
        data, cfg, device
    )

    model = build_model(data.vocab.vocab_size, cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    criterion = nn.NLLLoss()
    punct_ids = punctuation_ids(data.vocab)
    punct_tensor = (
        torch.tensor(sorted(punct_ids), device=device) if punct_ids else None
    )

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

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for batch_index, (context, target) in enumerate(train_loader):
            context = context.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            log_probs = model(context)
            data_loss = criterion(log_probs, target)
            loss = data_loss
            if cfg.attn_gate_l2 > 0:
                loss = loss + cfg.attn_gate_l2 * model.aux_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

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
        with torch.no_grad():
            for context, target in val_loader:
                context = context.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                log_probs = model(context)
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

        val_loss = val_loss_sum / max(val_samples, 1)
        val_word_loss = (
            val_word_loss_sum / val_word_samples if val_word_samples else val_loss
        )
        val_ppl = torch.exp(torch.tensor(val_loss)).item()
        val_word_ppl = torch.exp(torch.tensor(val_word_loss)).item()
        tracked_loss = val_word_loss if cfg.early_stop_metric == "word" else val_loss
        elapsed = time.perf_counter() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_word_loss": val_word_loss,
                "val_ppl": val_ppl,
                "val_word_ppl": val_word_ppl,
                "seconds": elapsed,
            }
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

    if best_state is not None:
        model.load_state_dict(best_state)

    history_path = Path(cfg.results_dir) / f"{variant}_history.json"
    save_json(history, history_path)
    plot_training_history(history, Path(cfg.results_dir) / f"{variant}_training.png")

    evaluated = evaluate_variant(
        model, data, cfg, device, test_id_loader, test_ood_loader, verbose=verbose
    )
    test_id = evaluated["test_id"]
    test_ood = evaluated["test_ood"]

    metrics = {
        "variant": variant,
        "config": cfg.to_dict(),
        "parameters": count_parameters(model),
        "best_val_loss": best_val_loss,
        "best_val_metric": cfg.early_stop_metric,
        **evaluated,
        "data": data.stats,
    }

    checkpoint_path = Path(cfg.output_dir) / f"{variant}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg.to_dict(),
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


def run_all_variants(
    cfg: Config,
    data: DataBundle,
    variants: list[str] | None = None,
    verbose: bool = True,
) -> dict:
    variants = variants or list(VARIANT_FLAGS)
    results = {}
    for variant in variants:
        results[variant] = train_variant(cfg, data, variant, verbose=verbose)

    comparison_path = Path(cfg.results_dir) / "comparison.json"
    save_json(results, comparison_path)
    plot_comparison(results, Path(cfg.results_dir) / "comparison_top1.png", "top1")
    plot_comparison(
        results, Path(cfg.results_dir) / "comparison_perplexity.png", "perplexity"
    )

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
