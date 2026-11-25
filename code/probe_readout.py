"""Read-only diagnostics for the current checkpoints. Nothing is trained here.

Probe 1 -- context truncation. Every test window is 32 tokens. Feeding only its
last k tokens to the same weights shows how much of that window the model
actually converts into accuracy. Two caveats stated up front: shorter inputs are
a length regime the model never trained on, and truncation removes information
as well as shortening the sequence. So absolute numbers are not comparable
across k; the comparison that is meaningful is between variants at the same k,
because they see identical windows and identical targets.

Probe 2 -- readout statistics. Entropy of the M1 attention distributions
normalised by the uniform entropy log(k), the peak weight, and the fusion gate
mean. A head at entropy ratio 0.95 is close to averaging the context and is
contributing almost nothing; a gate pinned near one side means one view is
unused. For the copy head the same probe reports the generation gate and copy
attention entropy, which is where the "p_gen stuck at 0.89" reading comes from.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import torch

from nwlm.config import BOOKS_DIR, CANONICAL_RUN
from nwlm.data import NextWordDataset, make_loader, prepare_data, punctuation_ids
from nwlm.generation import load_checkpoint
from nwlm.training import VARIANT_FLAGS
from nwlm.utils import ensure_dir, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Context and readout diagnostics")
    parser.add_argument("--checkpoint-dir", default=str(CANONICAL_RUN / "checkpoints"))
    parser.add_argument(
        "--variants", nargs="+", choices=list(VARIANT_FLAGS), default=list(VARIANT_FLAGS)
    )
    parser.add_argument("--contexts", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--attention-batches", type=int, default=20)
    parser.add_argument("--output", default=str(CANONICAL_RUN / "results" / "readout_probe.json"))
    return parser.parse_args()


@torch.no_grad()
def truncation_probe(model, loader, punct_tensor, contexts, device) -> dict:
    """WORD-target perplexity and top-1 for each truncated context length."""
    model.eval()
    totals = {k: {"loss": 0.0, "n": 0, "top1": 0, "top5": 0, "all_loss": 0.0, "all_n": 0} for k in contexts}

    for batch in loader:
        full_context = batch[0].to(device)
        target = batch[1].to(device)
        is_word = ~torch.isin(target, punct_tensor)

        for k in contexts:
            context = full_context[:, -k:]
            log_probs = model(context)
            per_loss = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
            predictions = log_probs.argmax(dim=1)
            top5 = log_probs.topk(5, dim=1).indices
            hit5 = (top5 == target.unsqueeze(1)).any(dim=1)

            totals[k]["all_loss"] += per_loss.sum().item()
            totals[k]["all_n"] += target.numel()
            if is_word.any():
                totals[k]["loss"] += per_loss[is_word].sum().item()
                totals[k]["n"] += int(is_word.sum().item())
                totals[k]["top1"] += int((predictions == target)[is_word].sum().item())
                totals[k]["top5"] += int(hit5[is_word].sum().item())

    out = {}
    for k, acc in totals.items():
        if acc["n"] == 0:
            continue
        out[k] = {
            "word_ppl": math.exp(min(acc["loss"] / acc["n"], 20.0)),
            "word_top1": acc["top1"] / acc["n"],
            "word_top5": acc["top5"] / acc["n"],
            "all_ppl": math.exp(min(acc["all_loss"] / acc["all_n"], 20.0)),
        }
    return out


@torch.no_grad()
def attention_probe(model, loader, max_batches, device) -> dict:
    """Entropy of every attention distribution exposed by forward_with_aux."""
    model.eval()
    stats: dict[str, dict[str, float]] = {}
    for index, batch in enumerate(loader):
        context = batch[0].to(device)
        _, aux = model.forward_with_aux(context)
        heads = len(context[0])
        uniform = math.log(heads)

        for name in ("lexical_attention", "contextual_attention", "copy_attention"):
            weights = aux.get(name)
            if weights is None:
                continue
            weights = weights.detach()
            if weights.dim() == 3:
                weights = weights.squeeze(1)
            entropy = -(weights.clamp_min(1e-12).log() * weights).sum(dim=-1)
            entry = stats.setdefault(name, {"entropy_ratio": 0.0, "peak": 0.0, "batches": 0})
            entry["entropy_ratio"] += float((entropy / uniform).mean().item())
            entry["peak"] += float(weights.max(dim=-1).values.mean().item())
            entry["batches"] += 1

        for name in ("gate", "p_generate"):
            value = aux.get(name)
            if value is not None:
                entry = stats.setdefault(name, {"mean": 0.0, "batches": 0})
                entry["mean"] += float(value.detach().mean().item())
                entry["batches"] += 1

        if index + 1 >= max_batches:
            break

    result = {}
    for name, entry in stats.items():
        batches = max(entry["batches"], 1)
        result[name] = {
            key: value / batches for key, value in entry.items() if key != "batches"
        }
    return result


def main() -> None:
    args = parse_args()
    device = get_device()
    ensure_dir(Path(args.output).parent)
    data = None
    report: dict[str, dict] = {}

    for variant in args.variants:
        path = Path(args.checkpoint_dir) / f"{variant}.pt"
        if not path.exists():
            print(f"[Skip] {variant}: {path} not found")
            continue

        model, vocab, cfg, checkpoint = load_checkpoint(path, device)
        cfg = replace(cfg, data_dir=BOOKS_DIR)

        if data is None:
            data = prepare_data(cfg, verbose=False)
            if data.vocab.itos != list(checkpoint["vocab_itos"]):
                raise RuntimeError("Vocabulary rebuilt from the corpus does not match the checkpoint.")
            punct_tensor = torch.tensor(
                sorted(punctuation_ids(data.vocab)), device=device
            )

        pin = device.type == "cuda"
        loader = make_loader(
            NextWordDataset(data.test_id_segments, cfg.context_len, return_raw=True),
            cfg.batch_size,
            shuffle=False,
            pin_memory=pin,
        )
        contexts = [k for k in args.contexts if k <= cfg.context_len]

        print(f"\n=== {variant} ===")
        truncation = truncation_probe(model, loader, punct_tensor, contexts, device)
        for k, values in sorted(truncation.items()):
            print(
                f"  k={k:2d}  WORD ppl {values['word_ppl']:7.2f}  "
                f"top1 {values['word_top1']:.4f}  top5 {values['word_top5']:.4f}  "
                f"ALL ppl {values['all_ppl']:7.2f}"
            )

        attention = attention_probe(model, loader, args.attention_batches, device)
        for name, values in attention.items():
            if "entropy_ratio" in values:
                print(
                    f"  {name}: entropy/uniform {values['entropy_ratio']:.4f}  "
                    f"peak {values['peak']:.4f}"
                )
            else:
                print(f"  {name}: mean {values['mean']:.4f}")

        report[variant] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "truncation": {str(k): v for k, v in truncation.items()},
            "attention": attention,
        }

    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Save] {args.output}")


if __name__ == "__main__":
    main()
