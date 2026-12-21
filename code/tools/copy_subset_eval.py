"""Read-only post-hoc subset evaluation for one finished copy-head arm.

The tool splits every target position of a frozen split into three tiers and
reports generation-side PPL / Top-1 plus copy-pointer Top-1 hit rate and
attention entropy for each:

  * ``all``           - every target position in the split.
  * ``oov_target``    - target id equals ``UNK_ID``. OOV targets are excluded
    from the low-frequency denominator; they only appear in the OOV tier and
    in ``all``.
  * ``low_frequency`` - in-vocabulary target whose train token count is below or
    equal to the cutoff (default 5).

Copy-side hit rate and entropy reuse the formulas in
``copy_head_diagnose.py``; the diagnosis block is produced verbatim by
``evaluate_position_metrics`` from that module. The tool never calls
``backward``, never writes a checkpoint, and never touches the queue or an
existing arm artifact beyond its own ``results/copy_subsets.json``.

Usage::

    python code/tools/copy_subset_eval.py --run-dir runs/2026-12-03-corpus-v2/a06-tied256-copyresid-s42
    python code/tools/copy_subset_eval.py --checkpoint path/to/both.pt --split test_ood
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
ROOT = _TOOLS_DIR.parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from eval_from_checkpoint import _select_checkpoint  # noqa: E402
from nwlm.data import (  # noqa: E402
    PAD_ID,
    UNK_ID,
    NextWordDataset,
    make_loader,
    prepare_data_v2,
)
from nwlm.generation import load_checkpoint  # noqa: E402
from nwlm.utils import get_device, save_json, set_seed  # noqa: E402

import copy_head_diagnose as diagnose  # noqa: E402

SUBSET_KEYS = ("all", "oov_target", "low_frequency")


def classify_targets(
    target: torch.Tensor,
    counts: torch.Tensor,
    cutoff: int,
    unk_id: int = UNK_ID,
) -> dict[str, torch.Tensor]:
    """Boolean masks for each tier.

    The OOV mask and the low-frequency mask are disjoint: an OOV target never
    enters the low-frequency denominator. ``in_vocab`` and ``regular`` are
    helper masks kept so the denominator bookkeeping can be asserted.
    """

    oov = target.eq(unk_id)
    in_vocab = ~oov
    low = in_vocab & (counts[target] <= cutoff)
    regular = in_vocab & ~low
    return {
        "all": torch.ones_like(target, dtype=torch.bool),
        "oov_target": oov,
        "low_frequency": low,
        "in_vocab": in_vocab,
        "regular": regular,
    }


class _SubsetAccumulator:
    """Per-tier sums: loss, generation Top-1, copy hit, entropy."""

    def __init__(self) -> None:
        self.n = 0
        self.loss = 0.0
        self.top1 = 0
        self.copy_hit = 0
        self.entropy = 0.0
        self.entropy_norm = 0.0

    def update(
        self,
        mask: torch.Tensor,
        per_loss: torch.Tensor,
        top1_ok: torch.Tensor,
        copy_ok: torch.Tensor,
        entropy: torch.Tensor,
        entropy_norm: torch.Tensor,
    ) -> None:
        if not mask.any():
            return
        self.n += int(mask.sum().item())
        self.loss += float(per_loss[mask].sum().item())
        self.top1 += int(top1_ok[mask].sum().item())
        self.copy_hit += int(copy_ok[mask].sum().item())
        self.entropy += float(entropy[mask].sum().item())
        self.entropy_norm += float(entropy_norm[mask].sum().item())

    def report(self) -> dict[str, Any]:
        if self.n == 0:
            return {"n": 0}
        mean_loss = self.loss / self.n
        return {
            "n": self.n,
            "loss": round(mean_loss, 4),
            "perplexity": round(math.exp(min(mean_loss, 20.0)), 4),
            "top1": round(self.top1 / self.n, 4),
            "copy_top1_hit": self.copy_hit,
            "copy_top1_hit_rate": round(self.copy_hit / self.n, 4),
            "copy_entropy_nats_mean": round(self.entropy / self.n, 4),
            "copy_entropy_norm_mean": round(self.entropy_norm / self.n, 4),
        }


@torch.no_grad()
def evaluate_subsets(
    model: torch.nn.Module,
    data: Any,
    loader: Any,
    device: torch.device,
    low_freq_cutoff: int,
) -> dict[str, Any]:
    """Aggregate per-tier PPL, Top-1, copy hit and entropy over one loader."""

    model.eval()
    counts = data.token_counts.to(device)
    accs = {key: _SubsetAccumulator() for key in SUBSET_KEYS}

    for batch in loader:
        context, target, *_rest = batch
        context = context.to(device)
        target = target.to(device)

        log_probs, aux = model.forward_with_aux(context)
        per_loss = F.nll_loss(log_probs, target, reduction="none")
        top1_ok = log_probs.argmax(dim=1).eq(target)

        attn = aux["copy_attention"].detach()
        nonpad = context.ne(PAD_ID)
        k = nonpad.sum(dim=1)
        masked_attn = attn.masked_fill(~nonpad, -1e9)
        top_pos = masked_attn.argmax(dim=1)
        top_ids = context.gather(1, top_pos.unsqueeze(1)).squeeze(1)
        copy_ok = top_ids.eq(target)

        log_attn = attn.clamp_min(1e-12).log()
        entropy = -(attn * log_attn).sum(dim=1)
        entropy_norm = entropy / k.clamp_min(1).log().clamp_min(1e-12)

        masks = classify_targets(target, counts, low_freq_cutoff)
        for key in SUBSET_KEYS:
            accs[key].update(
                masks[key], per_loss, top1_ok, copy_ok, entropy, entropy_norm
            )

    return {key: acc.report() for key, acc in accs.items()}


def _resolve_checkpoint(args: argparse.Namespace) -> Path:
    if args.checkpoint:
        candidate = Path(args.checkpoint)
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        return candidate
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    return _select_checkpoint(run_dir / "checkpoints", None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only subset PPL / copy-head evaluation")
    parser.add_argument("--run-dir", help="Arm run directory containing checkpoints/.")
    parser.add_argument("--checkpoint", default=None, help="Explicit checkpoint path.")
    parser.add_argument(
        "--split",
        choices=["test_id", "test_ood"],
        default="test_id",
        help="Frozen split to evaluate.",
    )
    parser.add_argument(
        "--low-freq-cutoff",
        type=int,
        default=5,
        help="In-vocab train count below/equal to this is low frequency.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not args.run_dir and not args.checkpoint:
        parser.error("one of --run-dir or --checkpoint is required")

    set_seed(args.seed)
    device = get_device()

    ckpt_path = _resolve_checkpoint(args)
    model, _vocab, cfg, checkpoint = load_checkpoint(ckpt_path, device)
    model.eval()

    data = prepare_data_v2(cfg, verbose=False)
    segments = data.test_id_segments if args.split == "test_id" else data.test_ood_segments
    loader = make_loader(
        NextWordDataset(segments, cfg.context_len, return_raw=True),
        cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )

    subsets = evaluate_subsets(model, data, loader, device, args.low_freq_cutoff)
    # Reuse the shipped diagnosis block verbatim: copy top-1 hit and entropy on
    # the same split, same masks, same formulas as copy_head_diagnose.py.
    diagnosis = diagnose.evaluate_position_metrics(
        model, data, loader, device, args.low_freq_cutoff
    )

    corpus = data.stats["corpus"]
    report: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "split": args.split,
        "low_freq_cutoff": args.low_freq_cutoff,
        "device": str(device),
        "config": {
            "seed": cfg.seed,
            "tie_weights": cfg.tie_weights,
            "hidden_dim": cfg.hidden_dim,
            "copy_embed_score": cfg.copy_embed_score,
            "copy_embed_residual": cfg.copy_embed_residual,
            "copy_ctx_key": cfg.copy_ctx_key,
            "use_attention": cfg.use_attention,
            "use_copy": cfg.use_copy,
        },
        "corpus": {
            "manifest_sha256": corpus["manifest_sha256"],
            "vocab_size": data.stats["vocab_size"],
            "min_freq": data.stats["min_freq"],
            "splits": {
                "train": data.stats["splits"]["train"]["tokens"],
                "val": data.stats["splits"]["val"]["tokens"],
                "test_id": data.stats["splits"]["test_id"]["tokens"],
                "test_ood": data.stats["splits"]["test_ood"]["tokens"],
            },
        },
        "denominator_rules": {
            "all": "every target position in the split",
            "oov_target": "target == UNK_ID; excluded from low_frequency",
            "low_frequency": "target != UNK_ID and train token count <= cutoff",
            "consistency": "n_all = n_oov + n_in_vocab; n_low_frequency <= n_in_vocab",
        },
        "subsets": subsets,
        "copy_diagnosis": diagnosis,
    }

    if args.run_dir:
        run_dir = Path(args.run_dir)
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
        results_dir = run_dir / "results"
    else:
        results_dir = ckpt_path.parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "copy_subsets.json"
    save_json(report, json_path)

    for key in SUBSET_KEYS:
        block = subsets[key]
        if block.get("n"):
            print(
                f"[{key}] n={block['n']} PPL {block['perplexity']:.4f} "
                f"Top-1 {block['top1']:.4f} copy hit {block['copy_top1_hit_rate']:.4f} "
                f"entropy norm {block['copy_entropy_norm_mean']:.4f}"
            )
    print(f"[Save] {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
