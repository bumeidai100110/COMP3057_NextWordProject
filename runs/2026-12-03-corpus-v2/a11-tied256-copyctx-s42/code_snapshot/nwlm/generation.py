"""Checkpoint loading, top-5 prediction and autoregressive generation."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .data import PAD_ID, UNK_ID, Vocabulary, tokenize
from .models import build_model


def load_checkpoint(path: str | Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    cfg = Config.from_dict(checkpoint["config"])
    vocab = Vocabulary.from_itos(
        checkpoint["vocab_itos"], checkpoint.get("token_counts")
    )
    model = build_model(vocab.vocab_size, cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocab, cfg, checkpoint


def encode_prompt(prompt: str, vocab: Vocabulary, context_len: int) -> tuple[list[str], list[int]]:
    """Tokenise a prompt into an actual context window.

    The window is never padded. Training windows are always context_len real
    tokens, so a PAD prefix would be an input pattern the model has never seen;
    the LSTM itself accepts a shorter window without difficulty. A shorter prefix
    is still a mild length shift, and generation reaches the trained length once
    the continuation has added enough tokens.
    """
    tokens = tokenize(prompt)
    ids = vocab.encode(tokens)
    if not ids:
        raise ValueError("Prompt contains no tokens; provide at least one word.")
    ids = ids[-context_len:]
    return tokens, ids


@torch.no_grad()
def predict_top5(
    model: torch.nn.Module,
    vocab: Vocabulary,
    prompt: str,
    cfg: Config,
    device: torch.device,
    k: int = 5,
    exclude_special: bool = True,
) -> list[dict]:
    _, ids = encode_prompt(prompt, vocab, cfg.context_len)
    context = torch.tensor([ids], dtype=torch.long, device=device)
    log_probs = model(context)
    scores = log_probs.clone()
    if exclude_special:
        scores[:, PAD_ID] = float("-inf")
        scores[:, UNK_ID] = float("-inf")
    top_scores, top_ids = scores.topk(k, dim=1)
    probabilities = top_scores.exp().squeeze(0).tolist()
    indices = top_ids.squeeze(0).tolist()
    return [
        {"word": vocab.itos[index], "probability": probability}
        for index, probability in zip(indices, probabilities)
    ]


@torch.no_grad()
def generate_text(
    model: torch.nn.Module,
    vocab: Vocabulary,
    prompt: str,
    cfg: Config,
    device: torch.device,
    max_len: int | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    avoid_special: bool = True,
) -> dict:
    max_len = cfg.gen_max_len if max_len is None else max_len
    temperature = cfg.gen_temperature if temperature is None else temperature
    top_k = cfg.gen_top_k if top_k is None else top_k

    prompt_tokens, window = encode_prompt(prompt, vocab, cfg.context_len)
    continuation: list[int] = []

    for _ in range(max_len):
        context = torch.tensor([window], dtype=torch.long, device=device)
        log_probs = model(context)
        scores = log_probs.clone()
        if avoid_special:
            scores[:, PAD_ID] = float("-inf")
            scores[:, UNK_ID] = float("-inf")

        if temperature <= 0:
            next_id = int(scores.argmax(dim=1).item())
        else:
            scores = scores / max(temperature, 1e-6)
            if top_k and top_k > 0:
                values, indices = scores.topk(min(top_k, scores.size(1)), dim=1)
                probabilities = F.softmax(values, dim=1)
                sampled = torch.multinomial(probabilities, num_samples=1)
                next_id = int(indices.gather(1, sampled).item())
            else:
                probabilities = F.softmax(scores, dim=1)
                next_id = int(torch.multinomial(probabilities, num_samples=1).item())

        continuation.append(next_id)
        window = (window + [next_id])[-cfg.context_len:]

    continuation_tokens = [vocab.itos[index] for index in continuation]
    full_tokens = prompt_tokens + continuation_tokens
    return {
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "continuation": continuation_tokens,
        "text": " ".join(continuation_tokens),
        "full_text": " ".join(full_tokens),
    }
