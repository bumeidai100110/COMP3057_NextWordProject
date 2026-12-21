"""Persist per-target losses of one checkpoint so they can be resampled later.

The evaluator only stores aggregate means, and a mean has no interval. This tool
re-measures an existing checkpoint without touching its weights or its run
directory: it rebuilds the deterministic split, replays the evaluation loader in
order, and writes one row per target.

Outputs, next to each other in ``--output``:

* ``loss``        float32 per-target negative log-likelihood (nats)
* ``target``      int64 target id
* ``is_word``     bool, true when the target is not one of the punctuation ids
* ``book_id``     int64 book the window came from
* ``context_oov`` bool, true when the context holds at least one ``<unk>``

Rows are in loader order, which is fixed per split, so two variants measured on
the same split produce aligned arrays and a paired resample is valid.

Usage:
    python code/tools/dump_token_losses.py --checkpoint runs/X/checkpoints/attn.pt \
        --output runs/Y/token_losses/attn_test_id.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import (  # noqa: E402
    PAD_ID,
    UNK_ID,
    NextWordDataset,
    make_loader,
    prepare_data,
    prepare_data_v2,
    punctuation_ids,
)
from nwlm.models import build_model  # noqa: E402
from nwlm.utils import get_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump per-target losses for one checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt checkpoint.")
    parser.add_argument("--output", required=True, help="Destination .npz file.")
    parser.add_argument(
        "--split",
        choices=["test_id", "test_ood", "val"],
        default="test_id",
        help="Which split to measure (default: test_id).",
    )
    parser.add_argument("--data-dir", default=None, help="Override the checkpoint's data directory.")
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def _normalize_colab_paths(cfg_dict: dict, project_root: Path) -> dict:
    """Remap ``/content/3057Project/...`` Colab paths to the local repository root."""
    out = dict(cfg_dict)
    prefix = "/content/3057Project/"
    for key in ("data_dir", "corpus_manifest", "subset_file", "vocab_file", "lemma_map_path"):
        val = out.get(key)
        if isinstance(val, str) and val.startswith(prefix):
            out[key] = str((project_root / val[len(prefix) :]).resolve())
    return out


def main() -> int:
    args = parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg_dict = _normalize_colab_paths(payload["config"], _CODE_DIR.parent)
    if args.data_dir:
        cfg_dict["data_dir"] = args.data_dir
    cfg = Config.from_dict(cfg_dict)
    cfg.batch_size = args.batch_size

    if cfg.corpus_manifest or cfg.subset_file or cfg.vocab_file:
        data = prepare_data_v2(cfg, verbose=False)
    else:
        data = prepare_data(cfg, download=False, verbose=False)
    model = build_model(data.vocab.vocab_size, cfg)
    model.load_state_dict(payload["model_state_dict"])
    device = get_device()
    model.to(device)
    model.eval()

    segments = {
        "test_id": data.test_id_segments,
        "test_ood": data.test_ood_segments,
        "val": data.val_segments,
    }[args.split]
    dataset = NextWordDataset(segments, cfg.context_len, return_raw=True)
    loader = make_loader(
        dataset,
        cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    punct = torch.tensor(
        sorted(punctuation_ids(data.vocab)), dtype=torch.long, device=device
    )

    losses: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    is_words: list[np.ndarray] = []
    books: list[np.ndarray] = []
    oov: list[np.ndarray] = []

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            context = batch[0].to(device, non_blocking=True)
            target = batch[1].to(device, non_blocking=True)
            log_probs = model(context)
            per_loss = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)

            losses.append(per_loss.double().cpu().numpy())
            targets.append(target.cpu().numpy().astype(np.int64))
            is_words.append((~torch.isin(target, punct)).cpu().numpy())
            books.append(np.asarray(batch[4], dtype=np.int64))
            oov.append(context.eq(UNK_ID).any(dim=1).cpu().numpy())

            if batch_index % 200 == 0:
                print(f"[Dump] batch {batch_index}/{len(loader)}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        loss=np.concatenate(losses),
        target=np.concatenate(targets),
        is_word=np.concatenate(is_words),
        book_id=np.concatenate(books),
        context_oov=np.concatenate(oov),
        split=np.asarray(args.split),
        variant=np.asarray(str(payload.get("variant", "unknown"))),
        checkpoint=np.asarray(str(Path(args.checkpoint).as_posix())),
        params=np.asarray(int(sum(p.numel() for p in model.parameters()))),
    )

    word = np.concatenate(is_words)
    word_loss = np.concatenate(losses)[word]
    print(
        f"[Dump] {args.split}: {word_loss.size:,} word targets, "
        f"word ppl {float(np.exp(word_loss.mean())):.4f}, saved {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
