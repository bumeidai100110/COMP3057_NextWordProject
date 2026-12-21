"""Checkpoint loading, top-5 prediction and autoregressive generation."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .data import PAD_ID, UNK_ID, Vocabulary, tokenize
from .models import build_model
from .utils import set_seed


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


def _copy_diagnostic(
    aux: dict, tokens: list[str], ids: list[int], vocab: Vocabulary
) -> dict | None:
    """Argmax copy-attention slot for the prompt window, surface and decoded token.

    An OOV surface token encodes as ``<unk>`` in ``itos``; both the raw prompt
    token and the decoded vocabulary row are returned so the slot can be aligned
    either way.
    """
    attention = aux.get("copy_attention")
    if attention is None:
        return None
    attn = attention[0].detach().cpu()
    pos = int(attn.argmax().item())
    weight = float(attn[pos].item())
    surface = tokens[pos] if pos < len(tokens) else None
    decoded = vocab.itos[ids[pos]] if pos < len(ids) else None
    return {
        "argmax_position": pos,
        "surface_token": surface,
        "decoded_token": decoded,
        "weight": weight,
    }


@torch.no_grad()
def predict_aux(
    model: torch.nn.Module,
    vocab: Vocabulary,
    prompt: str,
    cfg: Config,
    device: torch.device,
    k: int = 5,
) -> dict:
    """Top-5 next words plus prompt-step copy diagnostics, in one forward pass."""
    tokens, ids = encode_prompt(prompt, vocab, cfg.context_len)
    tokens = tokens[-cfg.context_len:]
    context = torch.tensor([ids], dtype=torch.long, device=device)
    log_probs, aux = model.forward_with_aux(context)
    scores = log_probs.clone()
    scores[:, PAD_ID] = float("-inf")
    scores[:, UNK_ID] = float("-inf")
    top_scores, top_ids = scores.topk(k, dim=1)
    probabilities = top_scores.exp().squeeze(0).tolist()
    indices = top_ids.squeeze(0).tolist()
    top5 = [
        {"word": vocab.itos[index], "probability": probability}
        for index, probability in zip(indices, probabilities)
    ]
    gate = aux.get("p_generate")
    mean_p_generate = float(gate.mean().item()) if gate is not None else None
    return {
        "top5": top5,
        "mean_p_generate": mean_p_generate,
        "copy_diagnostic": _copy_diagnostic(aux, tokens, ids, vocab),
    }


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
    seed: int | None = None,
) -> dict:
    if seed is not None:
        set_seed(seed)
    max_len = cfg.gen_max_len if max_len is None else max_len
    temperature = cfg.gen_temperature if temperature is None else temperature
    top_k = cfg.gen_top_k if top_k is None else top_k

    prompt_tokens, window = encode_prompt(prompt, vocab, cfg.context_len)
    prompt_tokens = prompt_tokens[-cfg.context_len:]
    continuation: list[int] = []
    p_generate_values: list[float] = []
    copy_diagnostic: dict | None = None

    for step in range(max_len):
        context = torch.tensor([window], dtype=torch.long, device=device)
        log_probs, aux = model.forward_with_aux(context)
        gate = aux.get("p_generate")
        if gate is not None:
            p_generate_values.append(float(gate.mean().item()))
        if step == 0:
            copy_diagnostic = _copy_diagnostic(aux, prompt_tokens, window, vocab)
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
    mean_p_generate = (
        sum(p_generate_values) / len(p_generate_values)
        if p_generate_values
        else None
    )
    return {
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "continuation": continuation_tokens,
        "text": " ".join(continuation_tokens),
        "full_text": " ".join(full_tokens),
        "mean_p_generate": mean_p_generate,
        "copy_diagnostic": copy_diagnostic,
    }
