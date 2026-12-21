"""Read-only activity probe for copy-head and inter-layer branches.

Loads a saved checkpoint and runs a small forward-only pass over the v2
validation stream. No backward pass is taken, no checkpoint is written, and
the model, queue or arm directories are never modified.

Reported blocks:

  * copy: ``mean_max_copy_attention`` (row-wise pointer mass; a value near
    ``1 / context_len`` means the pointer has collapsed to uniform) and the
    ``p_generate`` gate mean / min / max (a gate pinned at 0 or 1 means the
    branch is dead).
  * interlayer: the residual gate ``alpha`` absolute value and its distribution.

Usage::

    python code/tools/arm_activity_probe.py --checkpoint runs/.../both.pt \\
        --device cpu --batches 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

_TOOLS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _TOOLS_DIR.parent
sys.path.insert(0, str(_CODE_DIR))

from nwlm.data import NextWordDataset, make_loader, prepare_data_v2  # noqa: E402
from nwlm.generation import load_checkpoint  # noqa: E402


def _scalar_stats(values: torch.Tensor) -> dict[str, float]:
    return {
        "mean": float(values.mean().item()),
        "min": float(values.min().item()),
        "max": float(values.max().item()),
    }


def copy_stats(aux: dict[str, Any]) -> dict[str, Any]:
    """Aggregate copy-head activity from one ``forward_with_aux`` output."""
    gate = aux.get("p_generate")
    attention = aux.get("copy_attention")
    report: dict[str, Any] = {"present": gate is not None or attention is not None}

    if gate is not None:
        report["p_gen"] = _scalar_stats(gate.detach().float().cpu())
    if attention is not None:
        attn = attention.detach().float().cpu()
        row_max = attn.max(dim=1).values
        report["copy"] = {
            "mean_max_copy_attention": float(row_max.mean().item()),
            "uniform_baseline": 1.0 / attn.size(1),
        }
    return report


def interlayer_stats(model: torch.nn.Module) -> dict[str, Any]:
    """Report the inter-layer residual gate when the branch is built."""
    layer = getattr(model, "interlayer", None)
    if layer is None or not hasattr(layer, "alpha"):
        return {"present": False}
    alpha = layer.alpha.detach().float().cpu()
    return {
        "present": True,
        "alpha_abs": {
            "value": float(alpha.abs().item()),
            "mean": float(alpha.abs().mean().item()),
            "min": float(alpha.abs().min().item()),
            "max": float(alpha.abs().max().item()),
        },
    }


def run_probe(
    model: torch.nn.Module,
    cfg: Any,
    device: torch.device,
    batches: int,
    batch_size: int,
) -> dict[str, Any]:
    """Forward-only pass over a small slice of the validation stream."""
    data = prepare_data_v2(cfg, verbose=False)
    dataset = NextWordDataset(data.val_segments, cfg.context_len, return_raw=False)
    loader = make_loader(dataset, batch_size, shuffle=False, num_workers=0)

    gate_values: list[torch.Tensor] = []
    attention_values: list[torch.Tensor] = []
    seen = 0

    model.eval()
    with torch.no_grad():
        for context, _target in loader:
            context = context.to(device)
            _log_probs, aux = model.forward_with_aux(context)
            gate = aux.get("p_generate")
            attention = aux.get("copy_attention")
            if gate is not None:
                gate_values.append(gate.detach().float().cpu())
            if attention is not None:
                attention_values.append(attention.detach().float().cpu())
            seen += 1
            if seen >= batches:
                break

    report: dict[str, Any] = {"batches": seen, "copy": {"present": False}}
    if gate_values:
        gate = torch.cat(gate_values, dim=0)
        report["copy"] = {
            "present": True,
            "p_gen": _scalar_stats(gate),
        }
    if attention_values:
        attention = torch.cat(attention_values, dim=0)
        row_max = attention.max(dim=1).values
        report["copy"]["mean_max_copy_attention"] = float(row_max.mean().item())
        report["copy"]["uniform_baseline"] = 1.0 / attention.size(1)

    report["interlayer"] = interlayer_stats(model)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only arm activity probe.")
    parser.add_argument("--checkpoint", required=True, help="Saved arm checkpoint.")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="cpu"
    )
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--json", default=None, help="Write the JSON record to PATH.")
    args = parser.parse_args(argv)

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, _vocab, cfg, _ = load_checkpoint(args.checkpoint, device)
    report = run_probe(model, cfg, device, args.batches, args.batch_size)
    report["checkpoint"] = args.checkpoint

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
