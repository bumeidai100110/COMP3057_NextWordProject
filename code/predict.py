"""Load a checkpoint, return top-5 next words and optionally generate text."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from nwlm.config import CANONICAL_RUN
from nwlm.generation import generate_text, load_checkpoint, predict_aux
from nwlm.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Next-word prediction demo")
    parser.add_argument(
        "--checkpoint",
        default=str(CANONICAL_RUN / "checkpoints" / "both.pt"),
    )
    parser.add_argument(
        "--prompt",
        default="it is a truth universally acknowledged that",
    )
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Fix the sampling seed before prediction/generation for reproducibility.",
    )
    parser.add_argument(
        "--json",
        metavar="PATH",
        default=None,
        help="Write a structured record (top-5, continuation, copy diagnostics) to PATH.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute device; auto follows the shared device selection.",
    )
    parser.add_argument(
        "--open-vocab",
        action="store_true",
        help="Extend candidate predictions with raw OOV words from the prompt context.",
    )
    parser.add_argument("--beam-width", type=int, default=1, help="Beam search width (>1 enables beam search).")
    parser.add_argument("--length-penalty", type=float, default=0.7, help="Length normalization exponent for beam search.")
    parser.add_argument("--no-repeat-ngram", type=int, default=0, help="Block repeating n-grams of this size during beam search.")
    return parser.parse_args()


def _resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        return torch.device("cuda")
    return get_device()


def _round_top5(top5: list[dict]) -> list[dict]:
    return [
        {"word": item["word"], "probability": round(item["probability"], 4)}
        for item in top5
    ]


def main() -> None:
    args = parse_args()
    device = _resolve_device(args.device)
    model, vocab, cfg, _ = load_checkpoint(args.checkpoint, device)

    if args.seed is not None:
        set_seed(args.seed)

    aux = predict_aux(model, vocab, args.prompt, cfg, device, open_vocab=args.open_vocab)
    record: dict = {
        "checkpoint": args.checkpoint,
        "variant": cfg.variant_name,
        "prompt": args.prompt,
        "top5": _round_top5(aux["top5"]),
        "mean_p_generate": aux["mean_p_generate"],
        "copy_diagnostic": aux["copy_diagnostic"],
        "continuation": None,
        "command": sys.argv,
    }

    if args.generate:
        result = generate_text(
            model,
            vocab,
            args.prompt,
            cfg,
            device,
            max_len=args.max_len,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
            open_vocab=args.open_vocab,
            beam_width=args.beam_width,
            length_penalty=args.length_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram,
        )
        record["continuation"] = {
            "text": result["text"],
            "full_text": result["full_text"],
            "continuation_tokens": result["continuation"],
        }
        if result["mean_p_generate"] is not None:
            record["mean_p_generate"] = result["mean_p_generate"]
        if result["copy_diagnostic"] is not None:
            record["copy_diagnostic"] = result["copy_diagnostic"]

    if args.json:
        Path(args.json).write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(f"[Checkpoint] {args.checkpoint}")
    print(f"[Variant] {cfg.variant_name}")
    print(f"[Prompt] {args.prompt}")

    print("\nTop-5 next words:")
    for rank, item in enumerate(aux["top5"], start=1):
        print(f"  {rank}. {item['word']:<18} {item['probability']:.6f}")

    if args.generate:
        print("\nGenerated continuation:")
        print(f"  {record['continuation']['text']}")


if __name__ == "__main__":
    main()
