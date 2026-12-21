"""Assemble a CLI-loadable bundle from the a06 epoch_08 training archive.

The epoch archive stores optimizer/RNG state and lacks the vocab bundle fields
predict.py's loader expects. This script does not touch model weights: it copies
``best_state_dict`` verbatim and attaches the frozen vocabulary from
``vocab_mf4.json`` (verified identical to the v2 bundle itos). The output is a
scratch bundle for inference only, clearly labelled in the report appendix.
"""

from __future__ import annotations

import json
import torch
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
EPOCH_CK = REPO / "runs" / "2026-12-03-corpus-v2" / "a06-tied256-copyresid-s42" / "checkpoints" / "epoch_08.pt"
VOCAB = REPO / "data" / "corpus" / "vocab_mf4.json"
OUT_DIR = HERE / "cli_rerun" / "_scratch"
OUT_BUNDLE = OUT_DIR / "a06_epoch08_bundle.pt"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    epoch = torch.load(EPOCH_CK, map_location="cpu", weights_only=False)
    vocab = json.loads(VOCAB.read_text(encoding="utf-8"))

    bundle = {
        "schema_version": epoch.get("schema_version"),
        "variant": epoch.get("variant"),
        "config": epoch["config"],
        "vocab_itos": vocab["itos"],
        "token_counts": vocab.get("token_counts"),
        "model_state_dict": epoch["best_state_dict"],
        "source_epoch_checkpoint": str(EPOCH_CK.relative_to(REPO)),
        "source_vocab": str(VOCAB.relative_to(REPO)),
        "note": "Derived inference bundle: weights copied verbatim from epoch_08.pt best_state_dict; vocab attached from frozen vocab_mf4.json. Not a training-produced both.pt.",
    }
    torch.save(bundle, OUT_BUNDLE)
    print(f"[WROTE] {OUT_BUNDLE}")
    print(f"[INFO] vocab_size={len(vocab['itos'])} params_keys={len(epoch['best_state_dict'])}")


if __name__ == "__main__":
    main()
