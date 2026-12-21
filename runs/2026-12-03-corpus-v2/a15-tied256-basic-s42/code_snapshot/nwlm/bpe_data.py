"""Piece-level view of the same corpus and the same book split.

The word layer is untouched: books are cleaned and regex-tokenised by
`nwlm.data`, and the 0.8/0.1/0.1 split is taken from the same `_build_segments`
call, so a BPE run sees identical books in identical order. What changes is
only that each word is spelled into pieces and each piece becomes one time step.

Every piece carries the id of the word occurrence it belongs to, and every word
occurrence carries whether it is a punctuation token. That is what lets a
piece-level model report a word-level perplexity: sum the piece losses of an
occurrence and divide by the number of non-punctuation occurrences.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter

import numpy as np

from . import data as word_data
from .bpe import END_OF_WORD, PUNCTUATION_PIECES, BPETokenizer, is_bpe_word
from .config import Config

UNK_ID = word_data.UNK_ID


@dataclass
class PieceSegment:
    book_id: int
    title: str
    pieces: np.ndarray
    word_occ: np.ndarray
    word_end: np.ndarray
    word_punct: list[bool]


@dataclass
class PieceBundle:
    cfg: Config
    tokenizer: BPETokenizer
    train: list[PieceSegment]
    val: list[PieceSegment]
    test_id: list[PieceSegment]
    test_ood: list[PieceSegment]
    stats: dict = field(default_factory=dict)

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)


def _encode_segment(segment, tokenizer: BPETokenizer) -> PieceSegment:
    pieces: list[int] = []
    word_occ: list[int] = []
    word_end: list[bool] = []
    word_punct: list[bool] = []
    for token in segment.raw:
        occurrence = len(word_punct)
        word_punct.append(token in PUNCTUATION_PIECES)
        encoded = tokenizer.encode_token(token)
        for index, piece in enumerate(encoded):
            pieces.append(tokenizer.id_of(piece))
            word_occ.append(occurrence)
            word_end.append(index == len(encoded) - 1)
    return PieceSegment(
        book_id=segment.book_id,
        title=segment.title,
        pieces=np.asarray(pieces, dtype=np.int32),
        word_occ=np.asarray(word_occ, dtype=np.int32),
        word_end=np.asarray(word_end, dtype=bool),
        word_punct=word_punct,
    )


def build_piece_bundle(
    cfg: Config,
    data_dir,
    vocab_size: int,
    min_pair_count: int = 2,
    verbose: bool = True,
) -> PieceBundle:
    splits = word_data._build_segments(cfg, data_dir)
    train_segments, val_segments, test_id_segments, test_ood_segments = splits

    counts: Counter = Counter()
    tokens = 0
    for segment in train_segments:
        counts.update(segment.raw)
        tokens += len(segment.raw)
    types = len(counts)

    if verbose:
        print(f"[BPE] learning merges from {types:,} word types over {tokens:,} tokens")
    tokenizer = BPETokenizer.train(
        counts, vocab_size, min_pair_count=min_pair_count, max_merges=vocab_size
    )
    if verbose:
        print(f"[BPE] vocabulary {len(tokenizer)} pieces from {len(tokenizer.merges):,} merges")

    bundle = PieceBundle(
        cfg=cfg,
        tokenizer=tokenizer,
        train=[_encode_segment(s, tokenizer) for s in train_segments],
        val=[_encode_segment(s, tokenizer) for s in val_segments],
        test_id=[_encode_segment(s, tokenizer) for s in test_id_segments],
        test_ood=[_encode_segment(s, tokenizer) for s in test_ood_segments],
    )

    train_pieces = sum(len(s.pieces) for s in bundle.train)
    train_words = sum(len(s.word_punct) for s in bundle.train)
    unknown_types = 0
    for word in counts:
        if not is_bpe_word(word):
            continue
        if any(piece not in tokenizer.piece_to_id for piece in tokenizer.encode_word(word)):
            unknown_types += 1
    unk_pieces = int(sum((s.pieces == UNK_ID).sum() for s in bundle.train))

    bundle.stats = {
        "vocab_size": len(tokenizer),
        "merges": len(tokenizer.merges),
        "learned_from_types": types,
        "learned_from_tokens": tokens,
        "train_words": train_words,
        "train_pieces": train_pieces,
        "expansion_ratio": round(train_pieces / max(train_words, 1), 4),
        "word_types_with_unknown_piece": unknown_types,
        "word_type_coverage": round(1.0 - unknown_types / max(types, 1), 4),
        "unknown_piece_rate_train": round(unk_pieces / max(train_pieces, 1), 4),
        "context_len": cfg.context_len,
    }

    # How many whole words a 32-piece window actually covers, measured on the
    # first training segment rather than guessed.
    first = bundle.train[0]
    if len(first.pieces) > cfg.context_len:
        covered = float(first.word_end[: cfg.context_len].sum())
        bundle.stats["words_in_context"] = covered
        bundle.stats["words_per_window"] = round(covered, 4)

    if verbose:
        for key, value in bundle.stats.items():
            print(f"[BPE] {key}: {value}")
    return bundle


def window_starts(segments: list[PieceSegment], context_len: int) -> list[tuple[int, int]]:
    """Every (segment, start) whose window has one real target."""
    pairs: list[tuple[int, int]] = []
    for segment_index, segment in enumerate(segments):
        for start in range(len(segment.pieces) - context_len):
            pairs.append((segment_index, start))
    return pairs


def batch_windows(
    segments: list[PieceSegment], pairs: list[tuple[int, int]], context_len: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack window contexts, target pieces and the target's word occurrence."""
    context = np.empty((len(pairs), context_len), dtype=np.int64)
    target = np.empty(len(pairs), dtype=np.int64)
    occurrence = np.empty(len(pairs), dtype=np.int64)
    for row, (segment_index, start) in enumerate(pairs):
        segment = segments[segment_index]
        context[row] = segment.pieces[start : start + context_len]
        target[row] = segment.pieces[start + context_len]
        occurrence[row] = segment.word_occ[start + context_len]
    return context, target, occurrence
