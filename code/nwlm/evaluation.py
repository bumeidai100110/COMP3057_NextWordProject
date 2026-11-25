"""Evaluation utilities for language-modelling quality and copy behaviour."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .data import UNK_ID

FUNCTION_WORDS = {
    ".",
    ",",
    "!",
    "?",
    ";",
    ":",
    '"',
    "'",
    "(",
    ")",
    "-",
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "is",
    "was",
    "were",
    "be",
    "been",
    "it",
    "he",
    "she",
    "they",
    "i",
    "you",
    "his",
    "her",
    "their",
    "my",
    "your",
    "that",
    "this",
    "as",
    "not",
    "had",
    "have",
    "has",
    "said",
}


@dataclass
class Accumulator:
    loss: float = 0.0
    n: int = 0
    top1: int = 0
    top5: int = 0

    def update(self, loss_sum: float, n: int, top1: int, top5: int) -> None:
        self.loss += loss_sum
        self.n += n
        self.top1 += top1
        self.top5 += top5

    def result(self) -> dict:
        if self.n == 0:
            return {"n": 0}
        return {
            "n": self.n,
            "loss": self.loss / self.n,
            "perplexity": math.exp(min(self.loss / self.n, 20.0)),
            "top1": self.top1 / self.n,
            "top5": self.top5 / self.n,
        }


def _batch_metrics(log_probs: torch.Tensor, target: torch.Tensor) -> tuple:
    per_loss = F.nll_loss(log_probs, target, reduction="none")
    top1 = log_probs.argmax(dim=1)
    top5 = log_probs.topk(5, dim=1).indices
    correct1 = (top1 == target).sum().item()
    correct5 = (top5 == target.unsqueeze(1)).any(dim=1).sum().item()
    return per_loss, correct1, correct5


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    train_counts: torch.Tensor | None = None,
    proper_noun_ids: set[int] | None = None,
    punct_ids: set[int] | None = None,
) -> dict:
    model.eval()
    overall = Accumulator()
    subsets = {
        "word_target": Accumulator(),
        # Frequency buckets tile the axis so every target lands in exactly one
        # bucket. With min_freq = 3, count 0-2 is everything collapsed into
        # <unk>, 3-5 is the rarest in-vocabulary band, and so on upwards.
        "freq_0_2": Accumulator(),
        "freq_3_5": Accumulator(),
        "freq_6_20": Accumulator(),
        "freq_21_100": Accumulator(),
        "freq_101_plus": Accumulator(),
        "proper_noun": Accumulator(),
        "oov_context": Accumulator(),
        "oov_target": Accumulator(),
    }
    bucket_covered = 0

    counts_tensor = None
    if train_counts is not None:
        counts_tensor = train_counts.to(device)
    proper_tensor = None
    if proper_noun_ids:
        proper_tensor = torch.tensor(sorted(proper_noun_ids), device=device)
    punct_tensor = None
    if punct_ids:
        punct_tensor = torch.tensor(sorted(punct_ids), device=device)

    for batch in loader:
        context = batch[0].to(device)
        target = batch[1].to(device)
        log_probs = model(context)
        per_loss, correct1, correct5 = _batch_metrics(log_probs, target)
        batch_size = target.size(0)
        overall.update(per_loss.sum().item(), batch_size, correct1, correct5)

        if punct_tensor is not None:
            is_word = ~torch.isin(target, punct_tensor)
            if is_word.any():
                subsets["word_target"].update(
                    per_loss[is_word].sum().item(),
                    int(is_word.sum().item()),
                    int((log_probs.argmax(1) == target)[is_word].sum().item()),
                    int(
                        log_probs.topk(5, dim=1)
                        .indices.eq(target.unsqueeze(1))
                        .any(dim=1)[is_word]
                        .sum()
                        .item()
                    ),
                )

        if counts_tensor is not None:
            frequency = counts_tensor[target]
            masks = {
                "freq_0_2": frequency <= 2,
                "freq_3_5": (frequency >= 3) & (frequency <= 5),
                "freq_6_20": (frequency >= 6) & (frequency <= 20),
                "freq_21_100": (frequency >= 21) & (frequency <= 100),
                "freq_101_plus": frequency > 100,
            }
            for name, mask in masks.items():
                bucket_covered += int(mask.sum().item())
                if mask.any():
                    subsets[name].update(
                        per_loss[mask].sum().item(),
                        int(mask.sum().item()),
                        int((mask & (log_probs.argmax(1) == target)).sum().item()),
                        int(
                            (
                                mask
                                & (
                                    log_probs.topk(5, dim=1)
                                    .indices.eq(target.unsqueeze(1))
                                    .any(dim=1)
                                )
                            ).sum().item()
                        ),
                    )

        if proper_tensor is not None:
            mask = torch.isin(target, proper_tensor)
            if mask.any():
                subsets["proper_noun"].update(
                    per_loss[mask].sum().item(),
                    int(mask.sum().item()),
                    int((mask & (log_probs.argmax(1) == target)).sum().item()),
                    int(
                        (
                            mask
                            & (
                                log_probs.topk(5, dim=1)
                                .indices.eq(target.unsqueeze(1))
                                .any(dim=1)
                            )
                        ).sum().item()
                    ),
                )

        context_mask = context.eq(UNK_ID).any(dim=1)
        if context_mask.any():
            subsets["oov_context"].update(
                per_loss[context_mask].sum().item(),
                int(context_mask.sum().item()),
                int(
                    (
                        context_mask
                        & (log_probs.argmax(1) == target)
                    ).sum().item()
                ),
                int(
                    (
                        context_mask
                        & (
                            log_probs.topk(5, dim=1)
                            .indices.eq(target.unsqueeze(1))
                            .any(dim=1)
                        )
                    ).sum().item()
                ),
            )

        target_mask = target.eq(UNK_ID)
        if target_mask.any():
            subsets["oov_target"].update(
                per_loss[target_mask].sum().item(),
                int(target_mask.sum().item()),
                int(
                    (
                        target_mask
                        & (log_probs.argmax(1) == target)
                    ).sum().item()
                ),
                int(
                    (
                        target_mask
                        & (
                            log_probs.topk(5, dim=1)
                            .indices.eq(target.unsqueeze(1))
                            .any(dim=1)
                        )
                    ).sum().item()
                ),
            )

    result = overall.result()
    result["subsets"] = {
        name: accumulator.result() for name, accumulator in subsets.items()
    }
    result["freq_coverage"] = {"covered": bucket_covered, "total": overall.n}
    return result


@torch.no_grad()
def evaluate_copy_oov(
    model: torch.nn.Module,
    loader,
    vocab,
    device: torch.device,
) -> dict:
    """Evaluate true OOV copying with an extended per-example vocabulary.

    Training supervises copying over the base vocabulary. This analysis lets the
    copy distribution include raw OOV context tokens, so it measures whether the
    learned attention can transfer to an open-vocabulary setting.
    """
    if getattr(model, "copy_head", None) is None:
        return {"n": 0}

    model.eval()
    accumulator = Accumulator()

    for batch in loader:
        context, target, target_raw, context_raw, _ = batch
        context = context.to(device)
        _, aux = model.forward_with_aux(context)
        p_generate = aux["p_generate"].detach().cpu()
        copy_attention = aux["copy_attention"].detach().cpu()
        p_vocab = aux["p_vocab"].detach().cpu()

        for index in range(context.size(0)):
            target_word = target_raw[index]
            if target_word in vocab.stoi:
                continue
            context_tokens = context_raw[index].split()
            if target_word not in context_tokens:
                continue

            extended_tokens = list(vocab.itos)
            extended_to_id = dict(vocab.stoi)
            for token in context_tokens:
                if token not in extended_to_id:
                    extended_to_id[token] = len(extended_tokens)
                    extended_tokens.append(token)

            context_extended = torch.tensor(
                [extended_to_id[token] for token in context_tokens], dtype=torch.long
            )
            p_copy_extended = torch.zeros(len(extended_tokens))
            p_copy_extended.index_add_(0, context_extended, copy_attention[index])
            p_copy_extended = p_copy_extended / p_copy_extended.sum().clamp_min(1e-12)

            p_vocab_extended = torch.zeros(len(extended_tokens))
            p_vocab_extended[: vocab.vocab_size] = p_vocab[index]
            p_next = (
                p_generate[index] * p_vocab_extended
                + (1.0 - p_generate[index]) * p_copy_extended
            )

            target_id = extended_to_id[target_word]
            rank = int((p_next > p_next[target_id]).sum().item()) + 1
            log_prob = math.log(float(p_next[target_id].clamp_min(1e-12)))
            accumulator.update(
                -log_prob,
                1,
                int(rank == 1),
                int(rank <= 5),
            )

    result = accumulator.result()
    if result["n"] == 0:
        return {"n": 0}
    return result


@torch.no_grad()
def evaluate_mention_positions(
    model: torch.nn.Module,
    loader,
    device: torch.device,
) -> dict:
    """Compare targets whose lemma appears early in the context vs near the end.

    This is a task-specific proxy for long-range dependency: if the target word
    was mentioned in the first half of the context but not in the last three
    positions, the model must retrieve an earlier lexical cue.
    """
    model.eval()
    early = Accumulator()
    late = Accumulator()

    for batch in loader:
        context = batch[0].to(device)
        target = batch[1].to(device)
        target_raw = batch[2]
        context_raw = batch[3]
        log_probs = model(context)
        per_loss, _, _ = _batch_metrics(log_probs, target)
        predictions = log_probs.argmax(dim=1)
        top5 = log_probs.topk(5, dim=1).indices

        for index in range(target.size(0)):
            word = target_raw[index]
            if word in FUNCTION_WORDS or not word.strip():
                continue
            tokens = context_raw[index].split()
            if not tokens:
                continue
            early_tokens = tokens[: len(tokens) // 2]
            late_tokens = tokens[-3:]
            if word in late_tokens:
                late.update(
                    per_loss[index].item(),
                    1,
                    int(predictions[index].item() == target[index].item()),
                    int(
                        bool(
                            (top5[index] == target[index]).any().item()
                        )
                    ),
                )
            elif word in early_tokens:
                early.update(
                    per_loss[index].item(),
                    1,
                    int(predictions[index].item() == target[index].item()),
                    int(
                        bool(
                            (top5[index] == target[index]).any().item()
                        )
                    ),
                )

    return {
        "early_mention": early.result(),
        "late_mention": late.result(),
    }


@torch.no_grad()
def copy_diagnostics(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    max_batches: int = 50,
) -> dict:
    if getattr(model, "copy_head", None) is None:
        return {}
    model.eval()
    p_generate_values = []
    copy_peaks = []
    copy_entropy = []
    for batch_index, batch in enumerate(loader):
        context = batch[0].to(device)
        _, aux = model.forward_with_aux(context)
        p_generate = aux["p_generate"].detach().cpu()
        attention = aux["copy_attention"].detach().cpu()
        p_generate_values.append(p_generate.mean().item())
        copy_peaks.append(attention.max(dim=1).values.mean().item())
        entropy = -(attention.clamp_min(1e-12).log() * attention).sum(dim=1)
        copy_entropy.append(entropy.mean().item())
        if batch_index + 1 >= max_batches:
            break
    if not p_generate_values:
        return {}
    return {
        "mean_p_generate": sum(p_generate_values) / len(p_generate_values),
        "mean_max_copy_attention": sum(copy_peaks) / len(copy_peaks),
        "mean_copy_entropy": sum(copy_entropy) / len(copy_entropy),
    }


def distinct_n(tokens: list[str], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def repeated_ngram_ratio(tokens: list[str], n: int = 4) -> float:
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return 1.0 - len(set(ngrams)) / len(ngrams)


def generation_metrics(texts: list[list[str]]) -> dict:
    if not texts:
        return {}
    lengths = [len(text) for text in texts]
    return {
        "mean_length": sum(lengths) / len(lengths),
        "distinct_1": sum(distinct_n(text, 1) for text in texts) / len(texts),
        "distinct_2": sum(distinct_n(text, 2) for text in texts) / len(texts),
        "repeated_4gram": sum(repeated_ngram_ratio(text, 4) for text in texts)
        / len(texts),
        "unk_rate": sum(text.count("<unk>") for text in texts)
        / max(sum(lengths), 1),
        "pad_rate": sum(text.count("<pad>") for text in texts)
        / max(sum(lengths), 1),
    }
