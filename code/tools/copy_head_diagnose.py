"""Read-only diagnosis of the copy head on saved A01 / A05 checkpoints.

This tool performs forward-only evaluation on the frozen Test-ID split. It
never calls ``backward``, never writes a checkpoint, and never modifies the
model, the training queue or any existing arm directory.

Measured blocks:

  (a) Copy-pointer top-1 hit rate, with a position-level random baseline
      (expected uniform-pointer hit = 1 / number of non-pad candidates).
      The main denominator contains only positions whose target surface id
      actually appears in the context window; OOV-target and low-frequency
      target positions are reported as separate sub-sets.
  (b) ``p_copy`` mass on the true target and copy-attention entropy, with a
      uniform-distribution reference entropy ``log K`` and a normalized
      entropy ``H / log K``.
  (c) Cross-context discrimination: 100 pairs of examples sharing the same
      target surface type but different context windows; the key vector the
      head uses for that mention is compared between the two contexts.

Usage::

    python code/tools/copy_head_diagnose.py
    python code/tools/copy_head_diagnose.py --groups 100 --low-freq-cutoff 5

Outputs land in ``runs/2026-12-04-copy-head-diag/`` (JSON + markdown summary).
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
ROOT = _TOOLS_DIR.parents[1]
sys.path.insert(0, str(_CODE_DIR))

from nwlm.data import (  # noqa: E402
    PAD_ID,
    UNK_ID,
    NextWordDataset,
    make_loader,
    punctuation_ids,
    prepare_data_v2,
)
from nwlm.generation import load_checkpoint  # noqa: E402
from nwlm.utils import get_device, save_json, set_seed  # noqa: E402

ARM_DEFAULTS: dict[str, dict[str, str]] = {
    "A01_tied256_base_s42": {
        "checkpoint": "runs/2026-12-03-corpus-v2/a01-tied256-base-s42/checkpoints/both.pt",
        "head_kind": "tied, additive hidden-state MLP copy head",
    },
    "A05_tied256_copyembed_s42": {
        "checkpoint": "runs/2026-12-03-corpus-v2/a05-tied256-copyembed-s42/checkpoints/both.pt",
        "head_kind": "tied, shared-embedding dot-product copy head",
    },
}

OUTPUT_DIR = ROOT / "runs" / "2026-12-04-copy-head-diag"
KEY_TOL = 1e-6


def _percentile(values: np.ndarray, q: float) -> float | None:
    if values.size == 0:
        return None
    return float(np.percentile(values, q))


def _stats_block(values: np.ndarray) -> dict[str, float | None]:
    return {
        "mean": float(values.mean()) if values.size else None,
        "p50": _percentile(values, 50.0),
        "p90": _percentile(values, 90.0),
        "n": int(values.size),
    }


@torch.no_grad()
def evaluate_position_metrics(
    model: torch.nn.Module,
    data: Any,
    loader: Any,
    device: torch.device,
    low_freq_cutoff: int,
) -> dict[str, Any]:
    """Aggregate (a) hit-rate and (b) distribution metrics over one arm."""
    model.eval()
    counts = data.token_counts.to(device)

    main_hit: list[np.ndarray] = []
    main_inv_k: list[np.ndarray] = []
    main_p_copy: list[np.ndarray] = []
    main_entropy: list[np.ndarray] = []
    main_entropy_norm: list[np.ndarray] = []
    main_k: list[np.ndarray] = []

    all_p_copy: list[np.ndarray] = []
    all_entropy: list[np.ndarray] = []
    all_entropy_norm: list[np.ndarray] = []

    oov_n = 0
    oov_hit = 0
    low_n = 0
    low_hit = 0
    not_in_context_n = 0

    for batch in loader:
        context, target, _target_raw, _context_raw, _book_id = batch
        context = context.to(device)
        target = target.to(device)

        _, aux = model.forward_with_aux(context)
        attn = aux["copy_attention"].detach()
        p_copy = aux["p_copy"].detach()

        nonpad = context.ne(PAD_ID)
        k = nonpad.sum(dim=1)
        masked_attn = attn.masked_fill(~nonpad, -1e9)
        top_pos = masked_attn.argmax(dim=1)
        top_ids = context.gather(1, top_pos.unsqueeze(1)).squeeze(1)

        in_context = torch.isin(target, context)
        oov_mask = target.eq(UNK_ID)
        target_counts = counts[target]
        low_mask = (~oov_mask) & (target_counts <= low_freq_cutoff)
        hit = top_ids.eq(target)

        log_attn = attn.clamp_min(1e-12).log()
        entropy = -(attn * log_attn).sum(dim=1)
        entropy_uniform = k.clamp_min(1).log()
        entropy_norm = entropy / entropy_uniform.clamp_min(1e-12)
        p_copy_tgt = p_copy.gather(1, target.unsqueeze(1)).squeeze(1)

        main_mask = in_context
        main_hit.append(hit[main_mask].cpu().numpy().astype(np.float64))
        main_inv_k.append((1.0 / k.clamp_min(1).float())[main_mask].cpu().numpy())
        main_p_copy.append(p_copy_tgt[main_mask].cpu().numpy())
        main_entropy.append(entropy[main_mask].cpu().numpy())
        main_entropy_norm.append(entropy_norm[main_mask].cpu().numpy())
        main_k.append(k[main_mask].cpu().numpy())

        all_p_copy.append(p_copy_tgt.cpu().numpy())
        all_entropy.append(entropy.cpu().numpy())
        all_entropy_norm.append(entropy_norm.cpu().numpy())

        oov_n += int(oov_mask.sum().item())
        oov_hit += int((hit & oov_mask).sum().item())
        low_n += int(low_mask.sum().item())
        low_hit += int((hit & low_mask).sum().item())
        not_in_context_n += int((~in_context).sum().item())

    main_hit_arr = np.concatenate(main_hit) if main_hit else np.zeros(0)
    main_inv_k_arr = np.concatenate(main_inv_k) if main_inv_k else np.zeros(0)
    main_p_copy_arr = np.concatenate(main_p_copy) if main_p_copy else np.zeros(0)
    main_entropy_arr = np.concatenate(main_entropy) if main_entropy else np.zeros(0)
    main_entropy_norm_arr = (
        np.concatenate(main_entropy_norm) if main_entropy_norm else np.zeros(0)
    )
    main_k_arr = np.concatenate(main_k) if main_k else np.zeros(0)

    all_p_copy_arr = np.concatenate(all_p_copy) if all_p_copy else np.zeros(0)
    all_entropy_arr = np.concatenate(all_entropy) if all_entropy else np.zeros(0)
    all_entropy_norm_arr = (
        np.concatenate(all_entropy_norm) if all_entropy_norm else np.zeros(0)
    )
    uniform_entropy = np.log(main_k_arr.astype(np.float64).clip(min=1))

    main_n = int(main_hit_arr.size)
    main_hit_rate = float(main_hit_arr.mean()) if main_n else None
    random_baseline = float(main_inv_k_arr.mean()) if main_n else None

    return {
        "a_top1": {
            "main": {
                "n": main_n,
                "hit": int(main_hit_arr.sum()) if main_n else 0,
                "hit_rate": main_hit_rate,
                "random_baseline_mean_1_over_K": random_baseline,
                "mean_candidates_K": (
                    float(main_k_arr.mean()) if main_n else None
                ),
            },
            "oov_target": {
                "n": oov_n,
                "hit": oov_hit,
                "hit_rate": (oov_hit / oov_n) if oov_n else None,
            },
            "low_frequency": {
                "definition": "in-vocabulary target whose train token count <= cutoff",
                "cutoff": low_freq_cutoff,
                "n": low_n,
                "hit": low_hit,
                "hit_rate": (low_hit / low_n) if low_n else None,
            },
            "not_in_context": {"n": not_in_context_n},
        },
        "b_distribution": {
            "p_copy_target_all": _stats_block(all_p_copy_arr),
            "p_copy_target_in_context": _stats_block(main_p_copy_arr),
            "copy_entropy_nats": _stats_block(all_entropy_arr),
            "uniform_entropy_log_K": _stats_block(uniform_entropy),
            "normalized_entropy_H_over_logK": _stats_block(all_entropy_norm_arr),
            "normalized_entropy_in_context": _stats_block(main_entropy_norm_arr),
            "mean_candidates_K": (
                float(main_k_arr.mean()) if main_n else None
            ),
        },
    }


def _build_pairs(
    dataset: NextWordDataset,
    vocab: Any,
    groups_wanted: int,
    seed: int,
) -> list[tuple[int, int]]:
    """Pair examples by shared target type; contexts must differ."""
    rng = random.Random(seed)
    punct = punctuation_ids(vocab)
    by_target: dict[int, list[int]] = {}

    for index in range(len(dataset)):
        _ctx, tgt, tgt_raw, ctx_raw, _book = dataset[index]
        t = int(tgt.item())
        if t == UNK_ID or t in punct:
            continue
        if tgt_raw not in ctx_raw.split():
            continue
        by_target.setdefault(t, []).append(index)

    targets = [t for t, idxs in by_target.items() if len(idxs) >= 2]
    rng.shuffle(targets)

    pairs: list[tuple[int, int]] = []
    for t in targets:
        idxs = by_target[t]
        rng.shuffle(idxs)
        for a in range(len(idxs)):
            matched = False
            for b in range(a + 1, len(idxs)):
                if dataset[idxs[a]][3] != dataset[idxs[b]][3]:
                    pairs.append((idxs[a], idxs[b]))
                    matched = True
                    break
            if matched:
                break
        if len(pairs) >= groups_wanted:
            break
    return pairs


@torch.no_grad()
def _head_keys_and_scores(
    model: torch.nn.Module,
    context: torch.Tensor,
    lstm_states: torch.Tensor,
    final_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replicate the copy-head key/score math read-only.

    Returns keys ``[B, T, D]`` and pre-softmax scores ``[B, T]`` without
    touching any parameter or writing any buffer.
    """
    head = model.copy_head
    if head.embed_score:
        keys = model.embedding(context)
        query = torch.tanh(head.W_q(final_state))
        scores = torch.matmul(query.unsqueeze(1), keys.transpose(1, 2)).squeeze(1)
        scores = scores / math.sqrt(keys.size(-1))
    else:
        keys = head.key_projection(lstm_states)
        projected_query = head.query_projection(final_state)
        scores = head.score(
            torch.tanh(keys + projected_query.unsqueeze(1))
        ).squeeze(-1)
    return keys, scores


@torch.no_grad()
def evaluate_discrimination(
    model: torch.nn.Module,
    dataset: NextWordDataset,
    pairs: list[tuple[int, int]],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compare mention keys/scores for the same target type across contexts."""
    model.eval()
    pair_rows: list[dict[str, Any]] = []
    key_diffs: list[float] = []
    score_diffs: list[float] = []
    key_equal = 0

    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        contexts: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        mention_pos: list[torch.Tensor] = []
        pair_index: list[tuple[int, int]] = []

        for a, b in chunk:
            for index in (a, b):
                ctx, tgt, _raw, _ctx_raw, _book = dataset[index]
                contexts.append(ctx)
                targets.append(tgt)
                pos = (ctx == tgt).nonzero()[0][0]
                mention_pos.append(pos)
            pair_index.append((a, b))

        context = torch.stack(contexts).to(device)
        mention = torch.stack(mention_pos).to(device)
        _token_emb, lstm_states, final_state, _h_n = model.encode(context)
        keys, scores = _head_keys_and_scores(model, context, lstm_states, final_state)

        keys_at = keys.gather(
            1, mention.view(-1, 1, 1).expand(-1, 1, keys.size(-1))
        ).squeeze(1)
        scores_at = scores.gather(1, mention.unsqueeze(1)).squeeze(1)

        for row, (a, b) in enumerate(pair_index):
            ka, kb = keys_at[2 * row], keys_at[2 * row + 1]
            sa, sb = scores_at[2 * row], scores_at[2 * row + 1]
            key_diff = float((ka - kb).abs().max().item())
            score_diff = float((sa - sb).abs().item())
            key_diffs.append(key_diff)
            score_diffs.append(score_diff)
            if key_diff <= KEY_TOL:
                key_equal += 1
            pair_rows.append(
                {
                    "example_a": a,
                    "example_b": b,
                    "key_max_abs_diff": key_diff,
                    "score_max_abs_diff": score_diff,
                }
            )

    key_arr = np.asarray(key_diffs)
    score_arr = np.asarray(score_diffs)
    return {
        "groups": len(pairs),
        "key_equal_within_tol": KEY_TOL,
        "key_equal_groups": key_equal,
        "key_diff": {
            "mean": float(key_arr.mean()) if key_arr.size else None,
            "max": float(key_arr.max()) if key_arr.size else None,
        },
        "score_diff": {
            "mean": float(score_arr.mean()) if score_arr.size else None,
            "max": float(score_arr.max()) if score_arr.size else None,
        },
        "pairs": pair_rows,
    }


def _arm_config_summary(checkpoint: dict[str, Any], cfg: Any) -> dict[str, Any]:
    return {
        "seed": cfg.seed,
        "tie_weights": cfg.tie_weights,
        "hidden_dim": cfg.hidden_dim,
        "resolved_embed_dim": cfg.resolved_embed_dim,
        "copy_embed_score": cfg.copy_embed_score,
        "use_attention": cfg.use_attention,
        "use_copy": cfg.use_copy,
        "tied_output_init": cfg.tied_output_init,
        "checkpoint_variant": checkpoint.get("variant"),
    }


def run_arm(
    arm_label: str,
    rel_checkpoint: str,
    data: Any,
    device: torch.device,
    groups: int,
    low_freq_cutoff: int,
    pairs: list[tuple[int, int]],
) -> dict[str, Any]:
    ckpt_path = ROOT / rel_checkpoint
    model, vocab, cfg, checkpoint = load_checkpoint(ckpt_path, device)
    model.eval()

    loader = make_loader(
        NextWordDataset(data.test_id_segments, cfg.context_len, return_raw=True),
        cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )

    position_metrics = evaluate_position_metrics(
        model, data, loader, device, low_freq_cutoff
    )

    dataset = NextWordDataset(
        data.test_id_segments, cfg.context_len, return_raw=True
    )
    discrimination = evaluate_discrimination(model, dataset, pairs, device)

    return {
        "checkpoint": rel_checkpoint,
        "head_kind": ARM_DEFAULTS[arm_label]["head_kind"],
        "config": _arm_config_summary(checkpoint, cfg),
        **position_metrics,
        "c_context_discrimination": discrimination,
    }


def _format_block(value: dict[str, Any]) -> str:
    if not isinstance(value, dict):
        return str(value)
    parts = []
    for key in ("n", "hit", "hit_rate", "random_baseline_mean_1_over_K", "mean_candidates_K"):
        if key in value and value[key] is not None:
            parts.append(f"{key}={value[key]:.4f}" if isinstance(value[key], float) else f"{key}={value[key]}")
    return ", ".join(parts)


def render_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Copy-head diagnosis: A01 vs A05 (read-only)",
        "",
        f"Split: `{report['split']}`; low-frequency cutoff: train count <= "
        f"{report['low_freq_cutoff']}; discrimination groups: {report['groups']}.",
        "",
        "## Corpus signature",
        "",
        f"- manifest sha256: `{report['corpus']['manifest_sha256']}`",
        f"- vocab size: {report['corpus']['vocab_size']}; min_freq: {report['corpus']['min_freq']}",
        f"- selected books: {len(report['corpus']['selected_ids'])}",
        f"- splits: train {report['corpus']['splits']['train']} / "
        f"val {report['corpus']['splits']['val']} / Test-ID "
        f"{report['corpus']['splits']['test_id']} / Test-OOD "
        f"{report['corpus']['splits']['test_ood']}",
        "",
    ]

    for label, arm in report["arms"].items():
        top1 = arm["a_top1"]
        dist = arm["b_distribution"]
        disc = arm["c_context_discrimination"]
        lines += [
            f"## {label}: {arm['head_kind']}",
            "",
            f"- checkpoint: `{arm['checkpoint']}`",
            f"- (a) main top-1 hit rate: {_format_block(top1['main'])}",
            f"- (a) OOV target: {_format_block(top1['oov_target'])}",
            f"- (a) low-frequency target: {_format_block(top1['low_frequency'])}",
            f"- (a) target absent from context: n={top1['not_in_context']['n']}",
            f"- (b) p_copy on target (all): {_stats_md(dist['p_copy_target_all'])}",
            f"- (b) p_copy on target (in context): {_stats_md(dist['p_copy_target_in_context'])}",
            f"- (b) copy entropy nats: {_stats_md(dist['copy_entropy_nats'])}",
            f"- (b) uniform entropy log K: {_stats_md(dist['uniform_entropy_log_K'])}",
            f"- (b) normalized entropy: {_stats_md(dist['normalized_entropy_H_over_logK'])}",
            f"- (c) key-equal groups: {disc['key_equal_groups']}/{disc['groups']} "
            f"(tol={disc['key_equal_within_tol']}); key diff mean/max: "
            f"{fmt(disc['key_diff']['mean'])} / {fmt(disc['key_diff']['max'])}; "
            f"score diff mean/max: {fmt(disc['score_diff']['mean'])} / "
            f"{fmt(disc['score_diff']['max'])}",
            "",
        ]
    return "\n".join(lines) + "\n"


def _stats_md(block: dict[str, Any]) -> str:
    return (
        f"mean={fmt(block['mean'])}, p50={fmt(block['p50'])}, "
        f"p90={fmt(block['p90'])}, n={block['n']}"
    )


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only copy-head diagnosis")
    parser.add_argument("--groups", type=int, default=100, help="cross-context groups")
    parser.add_argument(
        "--low-freq-cutoff",
        type=int,
        default=5,
        help="in-vocab train count below/equal to this is low frequency",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = get_device()

    # Load one checkpoint first to recover the v2 config, then rebuild the
    # shared Test-ID bundle once for both arms.
    first_ckpt = ROOT / ARM_DEFAULTS["A05_tied256_copyembed_s42"]["checkpoint"]
    _model, _vocab, cfg, _checkpoint = load_checkpoint(first_ckpt, device)
    data = prepare_data_v2(cfg, verbose=False)

    dataset = NextWordDataset(
        data.test_id_segments, cfg.context_len, return_raw=True
    )
    pairs = _build_pairs(dataset, data.vocab, args.groups, args.seed)

    arms: dict[str, Any] = {}
    for label, meta in ARM_DEFAULTS.items():
        arms[label] = run_arm(
            label,
            meta["checkpoint"],
            data,
            device,
            args.groups,
            args.low_freq_cutoff,
            pairs,
        )

    corpus = data.stats["corpus"]
    report: dict[str, Any] = {
        "split": "test_id",
        "groups": args.groups,
        "low_freq_cutoff": args.low_freq_cutoff,
        "device": str(device),
        "corpus": {
            "manifest_sha256": corpus["manifest_sha256"],
            "vocab_size": data.stats["vocab_size"],
            "min_freq": data.stats["min_freq"],
            "selected_ids": corpus["selected_ids"],
            "splits": {
                "train": data.stats["splits"]["train"]["tokens"],
                "val": data.stats["splits"]["val"]["tokens"],
                "test_id": data.stats["splits"]["test_id"]["tokens"],
                "test_ood": data.stats["splits"]["test_ood"]["tokens"],
            },
        },
        "arms": arms,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "diagnose.json"
    summary_path = OUTPUT_DIR / "summary.md"
    save_json(report, json_path)
    summary_path.write_text(render_summary(report), encoding="utf-8")

    print(render_summary(report))
    print(f"[Save] {json_path}")
    print(f"[Save] {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
