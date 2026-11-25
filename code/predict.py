"""Load a checkpoint, return top-5 next words and optionally generate text."""

from __future__ import annotations

import argparse

from nwlm.config import CANONICAL_RUN
from nwlm.generation import generate_text, load_checkpoint, predict_top5
from nwlm.utils import get_device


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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    model, vocab, cfg, _ = load_checkpoint(args.checkpoint, device)

    print(f"[Checkpoint] {args.checkpoint}")
    print(f"[Variant] {cfg.variant_name}")
    print(f"[Prompt] {args.prompt}")

    print("\nTop-5 next words:")
    for rank, item in enumerate(
        predict_top5(model, vocab, args.prompt, cfg, device), start=1
    ):
        print(f"  {rank}. {item['word']:<18} {item['probability']:.6f}")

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
        )
        print("\nGenerated continuation:")
        print(f"  {result['text']}")


if __name__ == "__main__":
    main()
