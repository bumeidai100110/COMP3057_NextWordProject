"""A byte-pair encoder for the word-level corpus, written in plain Python.

The pipeline it serves keeps the existing regex tokenisation as the *word*
layer and adds a piece layer underneath it: every word is spelled as one or more
pieces, the last of which carries the end-of-word marker. Word probability is
then the product of its piece probabilities, which is what makes a piece-level
language model still report a word-level perplexity.

Two deliberate limits: pieces are learned from word types with their corpus
counts, and merges stop when no adjacent pair is seen at least ``min_pair_count``
times, so the achieved vocabulary can be smaller than the target.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

END_OF_WORD = "</w>"
SPECIALS = ("<pad>", "<unk>", END_OF_WORD)
PUNCTUATION_PIECES = set(".,!?;:\"'()-")

ALPHABETIC = set("abcdefghijklmnopqrstuvwxyz'")


def is_bpe_word(token: str) -> bool:
    """True when the token should be spelled out rather than kept atomic."""
    return bool(token) and all(char in ALPHABETIC for char in token)


class BPETokenizer:
    """Merges, pieces and the encode/decode pair that goes with them."""

    def __init__(self, merges: list[tuple[str, str]], pieces: list[str]):
        self.merges = [(str(a), str(b)) for a, b in merges]
        self.pieces = list(pieces)
        self.piece_to_id = {piece: index for index, piece in enumerate(self.pieces)}
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._cache: dict[str, list[str]] = {}

    def __len__(self) -> int:
        return len(self.pieces)

    def id_of(self, piece: str) -> int:
        return self.piece_to_id.get(piece, self.piece_to_id["<unk>"])

    @classmethod
    def train(
        cls,
        word_counts: Counter,
        vocab_size: int,
        min_pair_count: int = 2,
        max_merges: int = 6000,
    ) -> "BPETokenizer":
        """Learn merges from word types, most frequent pair first."""
        alphabet: set[str] = set()
        for word in word_counts:
            alphabet.update(word)
        base_pieces = sorted(alphabet) + [END_OF_WORD] + sorted(PUNCTUATION_PIECES)
        pieces = list(SPECIALS) + [p for p in base_pieces if p not in SPECIALS]
        symbols = {word: list(word) + [END_OF_WORD] for word in word_counts}

        merges: list[tuple[str, str]] = []
        while len(pieces) < vocab_size and len(merges) < max_merges:
            pair_counts: Counter = Counter()
            for word, parts in symbols.items():
                weight = word_counts[word]
                for index in range(len(parts) - 1):
                    pair_counts[(parts[index], parts[index + 1])] += weight
            if not pair_counts:
                break
            best, count = pair_counts.most_common(1)[0]
            if count < min_pair_count:
                break
            merged = best[0] + best[1]
            merges.append(best)
            pieces.append(merged)
            for word, parts in symbols.items():
                if best[0] not in parts:
                    continue
                symbols[word] = cls._apply(parts, best, merged)
        return cls(merges, pieces)

    @staticmethod
    def _apply(parts: list[str], pair: tuple[str, str], merged: str) -> list[str]:
        out: list[str] = []
        index = 0
        while index < len(parts):
            if (
                index + 1 < len(parts)
                and parts[index] == pair[0]
                and parts[index + 1] == pair[1]
            ):
                out.append(merged)
                index += 2
            else:
                out.append(parts[index])
                index += 1
        return out

    def encode_word(self, word: str) -> list[str]:
        """Greedy lowest-rank merge, cached per word type."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        parts = list(word) + [END_OF_WORD]
        while len(parts) > 1:
            best_rank = None
            best_index = -1
            for index in range(len(parts) - 1):
                rank = self.ranks.get((parts[index], parts[index + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = index
            if best_index < 0:
                break
            pair = (parts[best_index], parts[best_index + 1])
            parts = self._apply(parts, pair, pair[0] + pair[1])
        self._cache[word] = parts
        return parts

    def encode_token(self, token: str) -> list[str]:
        """Pieces for one regex token: words spell out, punctuation stays atomic."""
        if is_bpe_word(token):
            return self.encode_word(token)
        return [token]

    def encode_tokens(self, tokens: Iterable[str]) -> list[int]:
        ids: list[int] = []
        for token in tokens:
            for piece in self.encode_token(token):
                ids.append(self.id_of(piece))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        pieces = [self.pieces[index] for index in ids]
        text = "".join(piece.replace(END_OF_WORD, " ") for piece in pieces)
        return text.replace(END_OF_WORD, "").strip()

    def to_dict(self) -> dict:
        return {"merges": [list(pair) for pair in self.merges], "pieces": list(self.pieces)}

    @classmethod
    def from_dict(cls, payload: dict) -> "BPETokenizer":
        return cls([tuple(pair) for pair in payload["merges"]], payload["pieces"])
