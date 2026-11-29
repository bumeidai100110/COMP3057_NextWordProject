"""Reproducible, self-contained quality metric suite for an evaluated checkpoint.

The tool performs checkpoint-only forward inference (no training, no weight
changes) and produces seven metric groups for every requested split:

  1. Word-level perplexity with a percentile bootstrap interval.
  2. Top-1 / Top-5 accuracy with bootstrap intervals.
  3. Gold-word rank over the full vocabulary, with quantiles and hit@k.
  4. Train-frequency buckets (top-500, 501-2000, long-tail + OOV).
  5. Expected calibration error (15 equal-width bins), MCE and reliability table.
  6. Context-length utilization curve (rightmost 4 / 8 / 16 / 32 tokens).
  7. Remote-replication test: target present in context, distance buckets,
     present-vs-absent NLL delta with a bootstrap interval, plus recomputed
     copy-head diagnostics.

Usage:
    python code/tools/metric_suite.py \
        --checkpoint runs/X/checkpoints/both.pt \
        --splits test_id,test_ood \
        --out runs/Y/metrics/both_test_id.json \
        --bootstrap 1000

The vocabulary and token counts are read from the checkpoint's own ``itos`` and
``token_counts``; the dataset segments are re-encoded with that vocabulary so the
encoding matches training exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import (  # noqa: E402
    UNK_ID,
    NextWordDataset,
    Vocabulary,
    make_loader,
    prepare_data,
    punctuation_ids,
)
from nwlm.models import build_model  # noqa: E402
from nwlm.utils import get_device  # noqa: E402

PROJECT_ROOT = _CODE_DIR.parent
BOOKS_DIR = PROJECT_ROOT / "data" / "books"
CACHE_DIR = PROJECT_ROOT / "data" / "candidates" / "_cache"

DEFAULT_BOOTSTRAP_SEED = 20261127
CONTEXT_LENGTHS = (4, 8, 16, 32)
ECE_BINS = 15
BUCKET_HIGH_MAX = 500
BUCKET_MID_MAX = 2000


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def r4(value: float | int | None) -> float | None:
    """Round to four decimal places (four decimals, not four significant digits)."""
    if value is None:
        return None
    if isinstance(value, (np.floating, float)) and (math.isnan(float(value)) or math.isinf(float(value))):
        return None
    return round(float(value), 4)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


GIT_CANDIDATES = (
    r"D:\Desktop\作业\Git\cmd\git.exe",
    "git",
)


def _git(args: list[str]) -> subprocess.CompletedProcess | None:
    for git_bin in GIT_CANDIDATES:
        try:
            return subprocess.run(
                [git_bin, "-C", str(PROJECT_ROOT), *args],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            continue
    return None


def git_commit() -> tuple[str, bool]:
    head = _git(["rev-parse", "HEAD"])
    commit = head.stdout.strip() if head is not None and head.returncode == 0 else "unknown"
    status = _git(["status", "--porcelain"])
    dirty = bool(status.stdout.strip()) if status is not None and status.returncode == 0 else True
    return commit, dirty


def resolve_dir(raw: str | Path | None, fallback: Path) -> Path:
    if raw is None:
        return fallback
    path = Path(raw)
    if str(path) in (".", ""):
        return fallback
    if path.exists():
        return path
    if not path.is_absolute():
        return PROJECT_ROOT / path
    return path


def ppl_from_nll(mean_nll: np.ndarray | float) -> np.ndarray | float:
    return np.exp(np.minimum(np.asarray(mean_nll, dtype=np.float64), 20.0))


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #


def bootstrap_scalar(
    values: np.ndarray,
    statistic,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    """Percentile bootstrap over per-window rows; returns (low, high) at 2.5/97.5."""
    n = values.size
    if n == 0 or iterations <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    replicates = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        rows = rng.integers(0, n, n)
        replicates[index] = float(statistic(values[rows]))
    low, high = np.percentile(replicates, [2.5, 97.5])
    return float(low), float(high)


def entry(point: float | None, values: np.ndarray, statistic, iterations: int, seed: int) -> dict:
    """One metric entry: point estimate plus bootstrap interval and sample size."""
    n = int(values.size) if values is not None else 0
    if n == 0:
        return {"point": None, "ci_low": None, "ci_high": None, "n": 0}
    low, high = bootstrap_scalar(values, statistic, iterations, seed)
    return {
        "point": r4(point),
        "ci_low": r4(low) if not math.isnan(low) else None,
        "ci_high": r4(high) if not math.isnan(high) else None,
        "n": n,
    }


# --------------------------------------------------------------------------- #
# Forward pass: collect per-window arrays for one split
# --------------------------------------------------------------------------- #


@torch.no_grad()
def collect_split(
    model: torch.nn.Module,
    dataset: NextWordDataset,
    cfg: Config,
    device: torch.device,
    punct: set[int],
    batch_size: int,
    limit_batches: int | None,
) -> dict[str, np.ndarray]:
    loader = make_loader(dataset, batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    punct_tensor = torch.tensor(sorted(punct), dtype=torch.long, device=device)

    nll_list: list[np.ndarray] = []
    target_list: list[np.ndarray] = []
    word_list: list[np.ndarray] = []
    gold_prob_list: list[np.ndarray] = []
    rank_list: list[np.ndarray] = []
    top1_list: list[np.ndarray] = []
    top5_list: list[np.ndarray] = []
    present_list: list[np.ndarray] = []
    distance_list: list[np.ndarray] = []
    book_list: list[np.ndarray] = []

    diag_p_generate: list[float] = []
    diag_copy_peak: list[float] = []
    diag_copy_entropy: list[float] = []

    for batch_index, batch in enumerate(loader):
        if limit_batches is not None and batch_index >= limit_batches:
            break
        context = batch[0].to(device, non_blocking=True)
        target = batch[1].to(device, non_blocking=True)
        book_id = np.asarray(batch[4], dtype=np.int64)

        log_probs, aux = model.forward_with_aux(context)
        gold_log = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        nll = -gold_log
        gold_prob = gold_log.exp()

        # Rank: 1 + number of candidates with a strictly higher score.
        # Equal-score ties do not count above the gold word (competition rank
        # via strict comparison), so tied predictions share the same rank.
        rank = (log_probs > gold_log.unsqueeze(1)).sum(dim=1) + 1

        predictions = log_probs.argmax(dim=1)
        top5 = log_probs.topk(5, dim=1).indices
        top1_correct = predictions == target
        top5_correct = top5.eq(target.unsqueeze(1)).any(dim=1)

        is_word = ~torch.isin(target, punct_tensor)

        match = context.eq(target.unsqueeze(1))
        present = match.any(dim=1)
        context_len = context.size(1)
        reversed_match = match.flip(1).long()
        nearest_pos = context_len - 1 - reversed_match.argmax(dim=1)
        distance = torch.where(present, nearest_pos, torch.full_like(nearest_pos, -1))

        nll_list.append(nll.double().cpu().numpy())
        target_list.append(target.cpu().numpy().astype(np.int64))
        word_list.append(is_word.cpu().numpy())
        gold_prob_list.append(gold_prob.double().cpu().numpy())
        rank_list.append(rank.cpu().numpy().astype(np.int64))
        top1_list.append(top1_correct.cpu().numpy())
        top5_list.append(top5_correct.cpu().numpy())
        present_list.append(present.cpu().numpy())
        distance_list.append(distance.cpu().numpy().astype(np.int64))
        book_list.append(book_id)

        if "p_generate" in aux:
            p_generate = aux["p_generate"].detach().cpu()
            attention = aux["copy_attention"].detach().cpu()
            diag_p_generate.append(float(p_generate.mean().item()))
            diag_copy_peak.append(float(attention.max(dim=1).values.mean().item()))
            entropy = -(attention.clamp_min(1e-12).log() * attention).sum(dim=1)
            diag_copy_entropy.append(float(entropy.mean().item()))

    arrays: dict[str, np.ndarray] = {
        "nll": np.concatenate(nll_list),
        "target": np.concatenate(target_list),
        "is_word": np.concatenate(word_list),
        "gold_prob": np.concatenate(gold_prob_list),
        "rank": np.concatenate(rank_list),
        "top1": np.concatenate(top1_list),
        "top5": np.concatenate(top5_list),
        "present": np.concatenate(present_list),
        "distance": np.concatenate(distance_list),
        "book_id": np.concatenate(book_list),
    }
    arrays["copy_diagnostics"] = {
        "mean_p_generate": r4(float(np.mean(diag_p_generate))) if diag_p_generate else None,
        "mean_max_copy_attention": r4(float(np.mean(diag_copy_peak))) if diag_copy_peak else None,
        "mean_copy_entropy": r4(float(np.mean(diag_copy_entropy))) if diag_copy_entropy else None,
        "batches_measured": len(diag_p_generate),
    }
    return arrays


@torch.no_grad()
def context_curve_nll(
    model: torch.nn.Module,
    dataset: NextWordDataset,
    device: torch.device,
    punct: set[int],
    batch_size: int,
    limit_batches: int | None,
) -> dict[int, np.ndarray]:
    """Word-target NLL arrays for rightmost-k contexts, k in CONTEXT_LENGTHS."""
    loader = make_loader(dataset, batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    punct_tensor = torch.tensor(sorted(punct), dtype=torch.long, device=device)
    by_length: dict[int, list[np.ndarray]] = {k: [] for k in CONTEXT_LENGTHS if k != 32}

    for batch_index, batch in enumerate(loader):
        if limit_batches is not None and batch_index >= limit_batches:
            break
        context = batch[0].to(device, non_blocking=True)
        target = batch[1].to(device, non_blocking=True)
        is_word = ~torch.isin(target, punct_tensor)
        word_idx = is_word.nonzero(as_tuple=False).squeeze(1)
        for length in by_length:
            shortened = context[:, -length:]
            log_probs, _ = model.forward_with_aux(shortened)
            nll = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
            by_length[length].append(nll[word_idx].double().cpu().numpy())

    result: dict[int, np.ndarray] = {}
    for length, parts in by_length.items():
        result[length] = np.concatenate(parts) if parts else np.empty(0)
    return result


# --------------------------------------------------------------------------- #
# Metric builders
# --------------------------------------------------------------------------- #


def frequency_buckets(
    arrays: dict[str, np.ndarray],
    token_counts: list[int],
    iterations: int,
    seed: int,
) -> dict:
    target = arrays["target"]
    nll = arrays["nll"]
    counts = np.asarray(token_counts, dtype=np.int64)
    vocab_size = counts.size

    # Deterministic rank: frequency descending, ties broken by vocabulary id.
    order = sorted(range(vocab_size), key=lambda idx: (-int(counts[idx]), idx))
    rank_of = np.empty(vocab_size, dtype=np.int64)
    for rank, idx in enumerate(order, start=1):
        rank_of[idx] = rank

    rank_target = rank_of[target]
    bucket_high = rank_target <= BUCKET_HIGH_MAX
    bucket_mid = (rank_target > BUCKET_HIGH_MAX) & (rank_target <= BUCKET_MID_MAX)
    bucket_long = ~(bucket_high | bucket_mid)

    masks = {"high_top500": bucket_high, "mid_501_2000": bucket_mid, "longtail_over2000_oov": bucket_long}
    total = int(target.size)
    buckets: dict[str, dict] = {}
    for name, mask in masks.items():
        bucket_nll = nll[mask]
        share = float(mask.sum()) / total if total else 0.0
        mean_nll = float(bucket_nll.mean()) if bucket_nll.size else float("nan")
        buckets[name] = {
            "n": int(mask.sum()),
            "share": r4(share),
            "nll": entry(mean_nll, bucket_nll, lambda x: x.mean(), iterations, seed) if bucket_nll.size else {"point": None, "ci_low": None, "ci_high": None, "n": 0},
            "ppl": r4(float(ppl_from_nll(mean_nll))) if bucket_nll.size else None,
        }

    definition = {
        "ranking": "vocabulary ids ordered by checkpoint train token_counts descending; ties broken by vocabulary id ascending",
        "high_top500": {"rank_min": 1, "rank_max": BUCKET_HIGH_MAX},
        "mid_501_2000": {"rank_min": BUCKET_HIGH_MAX + 1, "rank_max": BUCKET_MID_MAX},
        "longtail_over2000_oov": {
            "rank_min": BUCKET_MID_MAX + 1,
            "note": "vocabulary ranks above 2000, plus UNK_ID targets and any target with train count zero",
        },
        "vocab_size": int(vocab_size),
        "n_total": total,
    }
    return {"definition": definition, "buckets": buckets}


def calibration(
    arrays: dict[str, np.ndarray],
    iterations: int,
    seed: int,
) -> dict:
    prob = arrays["gold_prob"]
    correct = arrays["top1"].astype(np.float64)
    n = prob.size
    if n == 0:
        return {"n": 0}

    edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
    bin_index = np.minimum((prob * ECE_BINS).astype(np.int64), ECE_BINS - 1)

    reliability: list[dict] = []
    ece_parts: list[float] = []
    mce = 0.0
    for b in range(ECE_BINS):
        mask = bin_index == b
        bin_n = int(mask.sum())
        if bin_n == 0:
            reliability.append({
                "bin": b,
                "range": [r4(edges[b]), r4(edges[b + 1])],
                "n": 0,
                "mean_confidence": None,
                "accuracy": None,
            })
            continue
        mean_conf = float(prob[mask].mean())
        acc = float(correct[mask].mean())
        gap = abs(acc - mean_conf)
        ece_parts.append(gap * bin_n / n)
        mce = max(mce, gap)
        reliability.append({
            "bin": b,
            "range": [r4(edges[b]), r4(edges[b + 1])],
            "n": bin_n,
            "mean_confidence": r4(mean_conf),
            "accuracy": r4(acc),
        })

    ece = float(np.sum(ece_parts))

    # Bootstrap ECE / MCE on resampled window indices.
    rng = np.random.default_rng(seed)
    ece_reps = np.empty(iterations)
    mce_reps = np.empty(iterations)
    for index in range(iterations):
        rows = rng.integers(0, n, n)
        prob_b = prob[rows]
        correct_b = correct[rows]
        bin_b = np.minimum((prob_b * ECE_BINS).astype(np.int64), ECE_BINS - 1)
        gaps: list[float] = []
        weighted: list[float] = []
        for b in range(ECE_BINS):
            mask = bin_b == b
            if not mask.any():
                continue
            gap = abs(float(correct_b[mask].mean()) - float(prob_b[mask].mean()))
            gaps.append(gap)
            weighted.append(gap * int(mask.sum()) / n)
        ece_reps[index] = float(np.sum(weighted))
        mce_reps[index] = float(max(gaps)) if gaps else 0.0
    ece_low, ece_high = np.percentile(ece_reps, [2.5, 97.5])
    mce_low, mce_high = np.percentile(mce_reps, [2.5, 97.5])

    return {
        "n": n,
        "bins": ECE_BINS,
        "bin_width": r4(1.0 / ECE_BINS),
        "empty_bin_handling": "empty bins contribute zero weight to ECE/MCE and are reported with null confidence/accuracy; they are not imputed",
        "ece": {"point": r4(ece), "ci_low": r4(float(ece_low)), "ci_high": r4(float(ece_high)), "n": n},
        "mce": {"point": r4(mce), "ci_low": r4(float(mce_low)), "ci_high": r4(float(mce_high)), "n": n},
        "reliability": reliability,
    }


def copy_test(
    arrays: dict[str, np.ndarray],
    iterations: int,
    seed: int,
) -> dict:
    nll = arrays["nll"]
    present = arrays["present"]
    distance = arrays["distance"]
    top1 = arrays["top1"]

    present_mask = present
    absent_mask = ~present
    groups: dict[str, np.ndarray] = {
        "present": present_mask,
        "absent": absent_mask,
    }
    group_stats: dict[str, dict] = {}
    for name, mask in groups.items():
        g_nll = nll[mask]
        g_top1 = top1[mask]
        mean_nll = float(g_nll.mean()) if g_nll.size else float("nan")
        group_stats[name] = {
            "n": int(mask.sum()),
            "share": r4(float(mask.sum()) / nll.size) if nll.size else None,
            "nll": entry(mean_nll, g_nll, lambda x: x.mean(), iterations, seed) if g_nll.size else {"point": None, "ci_low": None, "ci_high": None, "n": 0},
            "ppl": r4(float(ppl_from_nll(mean_nll))) if g_nll.size else None,
            "top1": entry(float(g_top1.mean()) if g_top1.size else None, g_top1, lambda x: x.mean(), iterations, seed) if g_top1.size else {"point": None, "ci_low": None, "ci_high": None, "n": 0},
        }

    # Unpaired bootstrap of the present-minus-absent NLL gap: each group is
    # resampled independently because the two sets are disjoint windows.
    present_nll = nll[present_mask]
    absent_nll = nll[absent_mask]
    delta_point = float(present_nll.mean() - absent_nll.mean()) if present_nll.size and absent_nll.size else float("nan")
    rng = np.random.default_rng(seed)
    deltas = np.empty(iterations)
    for index in range(iterations):
        p_rows = rng.integers(0, present_nll.size, present_nll.size)
        a_rows = rng.integers(0, absent_nll.size, absent_nll.size)
        deltas[index] = float(present_nll[p_rows].mean() - absent_nll[a_rows].mean())
    d_low, d_high = np.percentile(deltas, [2.5, 97.5])

    distance_buckets = {
        "distance_1_4": (distance >= 1) & (distance <= 4),
        "distance_5_16": (distance >= 5) & (distance <= 16),
        "distance_17_32": (distance >= 17) & (distance <= 32),
        "absent": absent_mask,
    }
    distance_stats: dict[str, dict] = {}
    for name, mask in distance_buckets.items():
        b_nll = nll[mask]
        mean_nll = float(b_nll.mean()) if b_nll.size else float("nan")
        distance_stats[name] = {
            "n": int(mask.sum()),
            "share": r4(float(mask.sum()) / nll.size) if nll.size else None,
            "nll": entry(mean_nll, b_nll, lambda x: x.mean(), iterations, seed) if b_nll.size else {"point": None, "ci_low": None, "ci_high": None, "n": 0},
            "ppl": r4(float(ppl_from_nll(mean_nll))) if b_nll.size else None,
        }

    return {
        "definition": "distance is the number of context tokens between the target and its nearest occurrence in the 32-token window; distance 1 is the immediately preceding token",
        "groups": group_stats,
        "delta_nll_present_minus_absent": {
            "point": r4(delta_point),
            "ci_low": r4(float(d_low)),
            "ci_high": r4(float(d_high)),
            "n_present": int(present_nll.size),
            "n_absent": int(absent_nll.size),
            "note": "unpaired percentile bootstrap; negative delta means present targets are easier",
        },
        "distance_buckets": distance_stats,
    }


# --------------------------------------------------------------------------- #
# Per-split report assembly
# --------------------------------------------------------------------------- #


def evaluate_split(
    model: torch.nn.Module,
    dataset: NextWordDataset,
    cfg: Config,
    vocab: Vocabulary,
    device: torch.device,
    punct: set[int],
    batch_size: int,
    iterations: int,
    seed: int,
    limit_batches: int | None,
) -> dict:
    arrays = collect_split(model, dataset, cfg, device, punct, batch_size, limit_batches)
    word_mask = arrays["is_word"]

    all_nll = arrays["nll"]
    word_nll = all_nll[word_mask]
    word_top1 = arrays["top1"][word_mask]
    word_top5 = arrays["top5"][word_mask]
    word_rank = arrays["rank"][word_mask]
    word_prob = arrays["gold_prob"][word_mask]
    word_correct = arrays["top1"][word_mask]

    report: dict = {
        "n": {"all": int(all_nll.size), "word_target": int(word_nll.size)},
        "headline_subset": "word_target",
    }

    # 1. Perplexity
    report["perplexity"] = {
        "all_targets": entry(float(ppl_from_nll(all_nll.mean())), all_nll, lambda x: float(ppl_from_nll(x.mean())), iterations, seed),
        "word_target": entry(float(ppl_from_nll(word_nll.mean())), word_nll, lambda x: float(ppl_from_nll(x.mean())), iterations, seed),
    }
    report["nll"] = {
        "all_targets": entry(float(all_nll.mean()), all_nll, lambda x: x.mean(), iterations, seed),
        "word_target": entry(float(word_nll.mean()), word_nll, lambda x: x.mean(), iterations, seed),
    }

    # 2. Top-1 / Top-5
    report["top1"] = {
        "all_targets": entry(float(arrays["top1"].mean()), arrays["top1"], lambda x: x.mean(), iterations, seed),
        "word_target": entry(float(word_top1.mean()), word_top1, lambda x: x.mean(), iterations, seed),
    }
    report["top5"] = {
        "all_targets": entry(float(arrays["top5"].mean()), arrays["top5"], lambda x: x.mean(), iterations, seed),
        "word_target": entry(float(word_top5.mean()), word_top5, lambda x: x.mean(), iterations, seed),
    }

    # 3. Gold rank
    if word_rank.size:
        quantiles = np.percentile(word_rank, [25, 50, 75, 90])
        report["gold_rank"] = {
            "candidates": int(vocab.vocab_size),
            "rank_rule": "rank = 1 + number of candidates with a strictly higher score; equal-score ties do not count above gold",
            "mean": entry(float(word_rank.mean()), word_rank.astype(np.float64), lambda x: x.mean(), iterations, seed),
            "median": r4(float(np.median(word_rank))),
            "quantiles": {
                "p25": r4(float(quantiles[0])),
                "p50": r4(float(quantiles[1])),
                "p75": r4(float(quantiles[2])),
                "p90": r4(float(quantiles[3])),
            },
            "hit_at_1": entry(float((word_rank == 1).mean()), (word_rank == 1).astype(np.float64), lambda x: x.mean(), iterations, seed),
            "hit_at_5": entry(float((word_rank <= 5).mean()), (word_rank <= 5).astype(np.float64), lambda x: x.mean(), iterations, seed),
            "hit_at_10": entry(float((word_rank <= 10).mean()), (word_rank <= 10).astype(np.float64), lambda x: x.mean(), iterations, seed),
        }
    else:
        report["gold_rank"] = {"n": 0}

    # 4. Frequency buckets (all targets, matching the existing evaluator subsets).
    report["frequency_buckets"] = frequency_buckets(arrays, list(vocab.token_counts), iterations, seed)

    # 5. Calibration on word targets.
    word_arrays = {
        "gold_prob": word_prob,
        "top1": word_correct,
    }
    report["ece"] = calibration(word_arrays, iterations, seed)

    # 6. Context-length curve (word targets).
    curve_extra = context_curve_nll(model, dataset, device, punct, batch_size, limit_batches)
    curve: list[dict] = []
    for length in CONTEXT_LENGTHS:
        if length == 32:
            curve_nll = word_nll
        else:
            curve_nll = curve_extra[length]
        mean_nll = float(curve_nll.mean()) if curve_nll.size else float("nan")
        curve.append({
            "context_len": length,
            "nll": entry(mean_nll, curve_nll, lambda x: x.mean(), iterations, seed) if curve_nll.size else {"point": None, "ci_low": None, "ci_high": None, "n": 0},
            "ppl": r4(float(ppl_from_nll(mean_nll))) if curve_nll.size else None,
        })
    report["context_curve"] = {
        "definition": "rightmost k tokens of the 32-token window; the LSTM is re-run on the shortened window with no padding",
        "lengths": curve,
    }

    # 7. Remote-replication test on word targets.
    word_arrays_copy = {
        "nll": word_nll,
        "present": arrays["present"][word_mask],
        "distance": arrays["distance"][word_mask],
        "top1": word_top1,
    }
    report["copy_test"] = copy_test(word_arrays_copy, iterations, seed)
    report["copy_diagnostics"] = arrays["copy_diagnostics"]

    return report


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Checkpoint-only quality metric suite.")
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt checkpoint.")
    parser.add_argument(
        "--splits",
        default="test_id,test_ood",
        help="Comma-separated subset of test_id,test_ood,val.",
    )
    parser.add_argument("--out", required=True, help="Destination JSON file.")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap iterations (default 1000).")
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--data-dir", default=None, help="Override the checkpoint books directory.")
    parser.add_argument("--limit-batches", type=int, default=None, help="Debug: cap batches per split.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise SystemExit(f"[FAIL] checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg_raw = dict(payload["config"])
    cfg_raw["data_dir"] = str(resolve_dir(args.data_dir or cfg_raw.get("data_dir"), BOOKS_DIR))
    cfg_raw["extra_data_dir"] = str(resolve_dir(cfg_raw.get("extra_data_dir"), CACHE_DIR))
    cfg = Config.from_dict(cfg_raw)

    vocab = Vocabulary.from_itos(payload["vocab_itos"], payload.get("token_counts"))
    model = build_model(vocab.vocab_size, cfg)
    model.load_state_dict(payload["model_state_dict"])
    device = get_device()
    model.to(device)
    model.eval()

    # Rebuild the deterministic splits, then re-encode with the checkpoint vocab
    # so ids match the training-time vocabulary exactly.
    data = prepare_data(cfg, download=False, verbose=False)
    segment_map = {
        "test_id": data.test_id_segments,
        "test_ood": data.test_ood_segments,
        "val": data.val_segments,
    }
    for segments in segment_map.values():
        for segment in segments:
            segment.ids = vocab.encode(segment.raw)

    punct = punctuation_ids(vocab)
    splits = [name.strip() for name in args.splits.split(",") if name.strip()]
    run_started = datetime.now(timezone.utc).astimezone()

    split_reports: dict[str, dict] = {}
    for split_name in splits:
        if split_name not in segment_map:
            raise SystemExit(f"[FAIL] unknown split: {split_name}")
        dataset = NextWordDataset(segment_map[split_name], cfg.context_len, return_raw=True)
        print(f"[Suite] {split_name}: {len(dataset)} windows, vocab {vocab.vocab_size}")
        started = time.perf_counter()
        split_reports[split_name] = evaluate_split(
            model=model,
            dataset=dataset,
            cfg=cfg,
            vocab=vocab,
            device=device,
            punct=punct,
            batch_size=args.batch_size,
            iterations=args.bootstrap,
            seed=args.bootstrap_seed,
            limit_batches=args.limit_batches,
        )
        elapsed = time.perf_counter() - started
        split_reports[split_name]["elapsed_seconds"] = r4(elapsed)
        word_ppl = split_reports[split_name]["perplexity"]["word_target"]["point"]
        print(f"[Suite] {split_name}: word ppl {word_ppl} in {elapsed:.1f}s")

    commit, dirty = git_commit()
    command_line = [sys.executable] + sys.argv
    report = {
        "metadata": {
            "checkpoint": checkpoint_path.resolve().as_posix(),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "seed": int(cfg.seed),
            "variant": str(payload.get("variant", "unknown")),
            "vocab_size": int(vocab.vocab_size),
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "git_commit": commit,
            "git_dirty": dirty,
            "timestamp_utc": run_started.isoformat(),
            "command_line": command_line,
            "device": str(device),
            "batch_size": args.batch_size,
            "bootstrap": {
                "iterations": args.bootstrap,
                "seed": args.bootstrap_seed,
                "method": "percentile bootstrap over per-window rows; 2.5/97.5 percentile; point estimate is the full sample",
            },
            "splits": splits,
        },
        "splits": split_reports,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Suite] saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
