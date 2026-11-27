"""Train a piece-level language model and report a word-level perplexity.

This is the B4 batch's runner. It reuses the LSTM model, the configuration and
the optimizer recipe of the word-level pipeline, and changes only the time step:
one step is one piece, and a word's probability is the product of its pieces.
Word-level perplexity is therefore accumulated after the fact, by summing the
piece losses that belong to each word occurrence.

Deliberately not reported: top-1 and top-5 over words. Ranking 10,624 whole
words from piece probabilities needs a trie walk over the vocabulary, which is a
separate decoder; the batch's acceptance criterion is perplexity, coverage and
the expansion ratio, and those are all here.

Usage:
    python code/bpe_train.py --seed 42 --epochs 30 --patience 4 --vocab-size 16000 \
        --use-attention --output-dir runs/X/checkpoints --results-dir runs/X/results
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.bpe_data import UNK_ID, PieceBundle, batch_windows, build_piece_bundle, window_starts
from nwlm.config import BOOKS_DIR, Config
from nwlm.models import build_model
from nwlm.utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Piece-level BPE language model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--min-pair-count", type=int, default=2)
    parser.add_argument("--context-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--use-attention", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def word_metrics(
    model, segments, context_len: int, batch_size: int, device
) -> dict:
    """Word-target perplexity: sum piece losses per occurrence, then divide."""
    model.eval()
    total_words = 0
    total_nats = 0.0
    total_pieces = 0
    total_piece_nats = 0.0
    unknown_pieces = 0

    with torch.no_grad():
        for segment in segments:
            if len(segment.pieces) <= context_len:
                continue
            pairs = [(0, start) for start in range(len(segment.pieces) - context_len)]
            losses: list[np.ndarray] = []
            occurrences: list[np.ndarray] = []
            for begin in range(0, len(pairs), batch_size):
                chunk = pairs[begin : begin + batch_size]
                context, target, occurrence = batch_windows([segment], chunk, context_len)
                context_t = torch.from_numpy(context).to(device)
                target_t = torch.from_numpy(target).to(device)
                log_probs = model(context_t)
                nll = -log_probs.gather(1, target_t.unsqueeze(1)).squeeze(1)
                losses.append(nll.cpu().numpy())
                occurrences.append(occurrence)

            nll = np.concatenate(losses)
            occurrence = np.concatenate(occurrences)
            words = np.arange(len(segment.word_punct))
            punct = np.asarray(segment.word_punct, dtype=bool)
            piece_loss = np.zeros(len(words), dtype=np.float64)
            np.add.at(piece_loss, occurrence, nll)
            piece_count = np.zeros(len(words), dtype=np.int64)
            np.add.at(piece_count, occurrence, 1)

            keep = (~punct) & (piece_count > 0)
            total_words += int(keep.sum())
            total_nats += float(piece_loss[keep].sum())
            total_pieces += int(piece_count.sum())
            total_piece_nats += float(nll.sum())

            targets = segment.pieces[context_len:]
            unknown_pieces += int((targets == UNK_ID).sum())

    word_ppl = math.exp(min(total_nats / max(total_words, 1), 20.0))
    piece_ppl = math.exp(min(total_piece_nats / max(total_pieces, 1), 20.0))
    return {
        "word_targets": total_words,
        "word_loss": round(total_nats / max(total_words, 1), 4),
        "word_ppl": round(word_ppl, 4),
        "piece_targets": total_pieces,
        "piece_ppl": round(piece_ppl, 4),
        "unknown_piece_rate": round(unknown_pieces / max(total_pieces, 1), 4),
    }


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    cfg = Config()
    cfg.seed = args.seed
    cfg.epochs = args.epochs
    cfg.patience = args.patience
    cfg.use_attention = bool(args.use_attention)
    cfg.data_dir = BOOKS_DIR
    if args.context_len:
        cfg.context_len = args.context_len
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.smoke_test:
        cfg.epochs = 1
        cfg.smoke_test = True
        cfg.max_train_tokens = 20000

    bundle = build_piece_bundle(cfg, BOOKS_DIR, args.vocab_size, args.min_pair_count)
    model = build_model(bundle.vocab_size, cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[BPE] parameters {params:,} | pieces {bundle.vocab_size:,}")

    train_pairs = window_starts(bundle.train, cfg.context_len)
    if args.smoke_test:
        train_pairs = train_pairs[:400]
    val_pairs = window_starts(bundle.val, cfg.context_len)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = torch.nn.NLLLoss()

    best_metric = float("inf")
    best_state = None
    best_epoch = 0
    history: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        started = time.time()
        model.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train_pairs))
        running = 0.0
        seen = 0
        for begin in range(0, len(order), cfg.batch_size):
            chunk = [train_pairs[i] for i in order[begin : begin + cfg.batch_size]]
            context, target, _ = batch_windows(bundle.train, chunk, cfg.context_len)
            context_t = torch.from_numpy(context).to(device, non_blocking=True)
            target_t = torch.from_numpy(target).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            log_probs = model(context_t)
            loss = criterion(log_probs, target_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            running += loss.item() * target_t.size(0)
            seen += target_t.size(0)
            if begin % 1000 == 0:
                print(f"  epoch {epoch:02d} | batch {begin}/{len(order)} | loss {loss.item():.4f}")

        train_loss = running / max(seen, 1)
        val = word_metrics(model, bundle.val, cfg.context_len, cfg.batch_size, device)
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | train {train_loss:.4f} | "
            f"val word ppl {val['word_ppl']:.2f} | {int(time.time() - started)}s"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_word_ppl": val["word_ppl"],
                "val_word_loss": val["word_loss"],
                "seconds": int(time.time() - started),
            }
        )

        if val["word_loss"] < best_metric:
            best_metric = val["word_loss"]
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            if epoch - best_epoch >= cfg.patience:
                print(f"[Early stopping] No improvement for {cfg.patience} epochs.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"[Best] epoch {best_epoch} | val word loss {best_metric:.4f}")

    results = {
        "variant": "bpe",
        "parameters": params,
        "config": cfg.to_dict(),
        "bpe": bundle.stats,
        "best_epoch": best_epoch,
        "best_val_word_loss": round(best_metric, 4),
        "history": history,
        "test_id": word_metrics(model, bundle.test_id, cfg.context_len, cfg.batch_size, device),
        "test_ood": word_metrics(model, bundle.test_ood, cfg.context_len, cfg.batch_size, device),
        "notes": [
            "word ppl = exp(sum of piece losses per word / number of non-punctuation words)",
            "a 32-piece window covers fewer words than a 32-word window; words_in_context is the trade",
            "top-1 over words is not reported: it needs a trie decode over the word vocabulary",
        ],
    }

    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "variant": "bpe",
                "config": cfg.to_dict(),
                "model_state_dict": model.state_dict(),
                "bpe": bundle.tokenizer.to_dict(),
                "stats": bundle.stats,
            },
            out / "bpe.pt",
        )
        print(f"[Save] {out / 'bpe.pt'}")

    if args.results_dir:
        res = Path(args.results_dir)
        res.mkdir(parents=True, exist_ok=True)
        (res / "bpe_metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"[Save] {res / 'bpe_metrics.json'}")

    print(
        f"[Result] Test-ID word ppl {results['test_id']['word_ppl']:.4f} | "
        f"Test-OOD word ppl {results['test_ood']['word_ppl']:.4f} | "
        f"expansion {bundle.stats['expansion_ratio']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
