"""Smoothed unigram and interpolated bigram baselines."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .data import PAD_ID, Segment


class SmoothedUnigram:
    def __init__(self, token_counts: Counter, vocab_size: int, smoothing: float = 0.1):
        self.counts = token_counts
        self.vocab_size = vocab_size
        self.smoothing = smoothing
        self.total = sum(token_counts.values())
        self.top_ids = [
            token_id
            for token_id, _ in token_counts.most_common(10)
            if token_id not in {PAD_ID}
        ][:5]
        self.probabilities = self._build_probabilities()

    def _build_probabilities(self) -> list[float]:
        denominator = self.total + self.smoothing * self.vocab_size
        return [
            (self.counts.get(token_id, 0) + self.smoothing) / denominator
            for token_id in range(self.vocab_size)
        ]

    def log_prob(self, token_id: int) -> float:
        return math.log(self.probabilities[token_id])


class InterpolatedBigram:
    """Bigram baseline with Jelinek-Mercer interpolation to a unigram model.

    The unigram weight is ``lam``. Top-k lists are computed from the observed
    bigram successors plus the 50 most frequent unigram words, which keeps the
    baseline efficient without materialising a V x V matrix.
    """

    def __init__(
        self,
        segments: list[Segment],
        vocab_size: int,
        unigram: SmoothedUnigram,
        lam: float = 0.5,
        candidate_unigrams: int = 200,
    ):
        self.vocab_size = vocab_size
        self.unigram = unigram
        self.lam = lam
        self.bigram_counts: dict[int, Counter] = defaultdict(Counter)
        self.unigram_counts: Counter = Counter()

        for segment in segments:
            ids = segment.ids
            self.unigram_counts.update(ids)
            for previous, current in zip(ids, ids[1:]):
                self.bigram_counts[previous][current] += 1

        candidate_ids = [
            token_id
            for token_id, _ in self.unigram_counts.most_common(candidate_unigrams)
            if token_id != PAD_ID
        ]
        self.candidates = candidate_ids
        self.top5: dict[int, list[int]] = {}
        for previous, counts in self.bigram_counts.items():
            pool = set(counts) | set(candidate_ids)
            scored = []
            for token_id in pool:
                scored.append((self.prob(previous, token_id), token_id))
            scored.sort(reverse=True)
            self.top5[previous] = [token_id for _, token_id in scored[:5]]

    def prob(self, previous: int, token_id: int) -> float:
        unigram_probability = self.unigram.probabilities[token_id]
        previous_count = self.unigram_counts.get(previous, 0)
        if previous_count == 0:
            return unigram_probability
        bigram_probability = self.bigram_counts[previous].get(token_id, 0) / previous_count
        return self.lam * unigram_probability + (1.0 - self.lam) * bigram_probability

    def log_prob(self, previous: int, token_id: int) -> float:
        return math.log(max(self.prob(previous, token_id), 1e-12))

    def predict_top5(self, previous: int) -> list[int]:
        return self.top5.get(previous, self.unigram.top_ids)


def evaluate_baselines(
    segments: list[Segment],
    context_len: int,
    unigram,
    bigram,
    punct_ids: set[int] | None = None,
) -> dict:
    punct = punct_ids or set()

    def _evaluate(use_unigram: bool) -> dict:
        total_loss = 0.0
        n = 0
        top1 = 0
        top5 = 0
        word_loss = 0.0
        word_n = 0
        word_top1 = 0
        word_top5 = 0
        unigram_top = unigram.top_ids

        for segment in segments:
            ids = segment.ids
            for start in range(len(ids) - context_len):
                previous = ids[start + context_len - 1]
                target = ids[start + context_len]
                if use_unigram:
                    loss = -unigram.log_prob(target)
                    predictions = unigram_top
                else:
                    loss = -bigram.log_prob(previous, target)
                    predictions = bigram.predict_top5(previous)
                hit1 = bool(predictions) and predictions[0] == target
                hit5 = target in predictions
                total_loss += loss
                top1 += int(hit1)
                top5 += int(hit5)
                n += 1
                if target not in punct:
                    word_loss += loss
                    word_n += 1
                    word_top1 += int(hit1)
                    word_top5 += int(hit5)

        result = {
            "n": n,
            "perplexity": math.exp(min(total_loss / max(n, 1), 20.0)),
            "top1": top1 / max(n, 1),
            "top5": top5 / max(n, 1),
        }
        result["word"] = {
            "n": word_n,
            "perplexity": math.exp(min(word_loss / max(word_n, 1), 20.0)),
            "top1": word_top1 / max(word_n, 1),
            "top5": word_top5 / max(word_n, 1),
        }
        return result

    return {"unigram": _evaluate(True), "bigram": _evaluate(False)}


def build_baselines(train_segments: list[Segment], vocab_size: int):
    unigram_counts = Counter()
    for segment in train_segments:
        unigram_counts.update(segment.ids)
    unigram = SmoothedUnigram(unigram_counts, vocab_size)
    bigram = InterpolatedBigram(train_segments, vocab_size, unigram)
    return unigram, bigram
