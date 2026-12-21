"""Freeze the v2 training vocabulary from the 38 role=train books.

The vocabulary is counted over the full text of every ``role=train`` book in the
v2 manifest; the two ``role=test`` books (145, 153) never enter the count. The
frozen file is the only vocabulary the training path reads: it records the
manifest sha256, the token total, the ``itos`` table, a hash of the ``stoi``
ordering and the generation timestamp.

Usage:
    python code/tools/freeze_vocab.py --min-freq 3 --out data/corpus/vocab_mf3.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from nwlm.config import Config, PROJECT_ROOT  # noqa: E402
from nwlm.data import Vocabulary, clean_gutenberg_text, tokenize  # noqa: E402
from nwlm.models import build_model  # noqa: E402

DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "corpus" / "manifest_v2.json"
HONG_KONG_TZ = timezone(timedelta(hours=8))

EMBED_DIM = 256
HIDDEN_DIM = 256
NUM_LAYERS = 2
ATTENTION_HEADS = 4


def _fixed_backbone_params() -> int:
    """V-independent backbone params measured from a dummy-V model."""
    cfg = Config()
    cfg.embed_dim = EMBED_DIM
    cfg.hidden_dim = HIDDEN_DIM
    cfg.num_layers = NUM_LAYERS
    cfg.attention_heads = ATTENTION_HEADS
    cfg.use_attention = True
    cfg.use_copy = True
    model = build_model(100, cfg)
    breakdown = model.param_breakdown()
    return breakdown["lstm"] + breakdown["readout"] + breakdown["copy_head"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--min-freq", type=int, default=3)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train_books = sorted(
        (book for book in manifest["books"] if book["role"] == "train"),
        key=lambda book: book["ebook_id"],
    )

    train_tokens: list[str] = []
    for book in train_books:
        raw = (ROOT / book["path"]).read_text(encoding="utf-8", errors="replace")
        train_tokens.extend(tokenize(clean_gutenberg_text(raw)))

    corpus_tokens = len(train_tokens)
    manifest_total = int(manifest["counts"]["train_tokens_total"])
    if corpus_tokens != manifest_total:
        raise SystemExit(
            f"recomputed train tokens {corpus_tokens} != manifest "
            f"train_tokens_total {manifest_total}"
        )

    vocab = Vocabulary(train_tokens, min_freq=args.min_freq)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    stoi_hash = hashlib.sha256(
        json.dumps(vocab.itos, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    payload = {
        "schema_version": "1.0",
        "min_freq": args.min_freq,
        "V": vocab.vocab_size,
        "corpus_tokens": corpus_tokens,
        "corpus_books": len(train_books),
        "manifest_sha256": manifest_sha,
        "manifest_path": manifest_path.as_posix(),
        "itos": vocab.itos,
        "token_counts": vocab.token_counts.tolist(),
        "stoi_hash": stoi_hash,
        "generated_at": datetime.now(HONG_KONG_TZ).isoformat(timespec="seconds"),
    }

    out_path = Path(args.out) if args.out else (
        PROJECT_ROOT / "data" / "corpus" / f"vocab_mf{args.min_freq}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    fixed = _fixed_backbone_params()
    untied = vocab.vocab_size * 513 + fixed
    tied = vocab.vocab_size * 257 + fixed
    output_params_untied = vocab.vocab_size * EMBED_DIM + vocab.vocab_size
    output_share = output_params_untied / untied if untied else 0.0

    print(f"[freeze-vocab] V={vocab.vocab_size}")
    print(f"[freeze-vocab] corpus_tokens={corpus_tokens}")
    print(f"[freeze-vocab] params_untied={untied}")
    print(f"[freeze-vocab] params_tied={tied}")
    print(f"[freeze-vocab] output_share_untied={output_share:.4f}")
    print(f"[freeze-vocab] written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
