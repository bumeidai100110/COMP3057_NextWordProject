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


def _open_vocab_next_probs(
    aux: dict,
    window_tokens: list[str],
    vocab: Vocabulary,
) -> tuple[torch.Tensor, list[str]] | None:
    """Extend next-word probabilities over OOV surface strings present in context."""
    copy_attn = aux.get("copy_attention")
    p_gen = aux.get("p_generate")
    p_vocab = aux.get("p_vocab")
    if copy_attn is None or p_gen is None or p_vocab is None:
        return None

    extended_tokens = list(vocab.itos)
    extended_to_id = dict(vocab.stoi)
    for token in window_tokens:
        if token not in extended_to_id:
            extended_to_id[token] = len(extended_tokens)
            extended_tokens.append(token)

    context_ext = torch.tensor(
        [extended_to_id[token] for token in window_tokens],
        dtype=torch.long,
        device=p_vocab.device,
    )
    p_copy_ext = torch.zeros(len(extended_tokens), device=p_vocab.device, dtype=p_vocab.dtype)
    p_copy_ext.index_add_(0, context_ext, copy_attn[0])
    p_vocab_ext = torch.zeros(len(extended_tokens), device=p_vocab.device, dtype=p_vocab.dtype)
    p_vocab_ext[: vocab.vocab_size] = p_vocab[0]
    p_next = p_gen[0].squeeze(-1) * p_vocab_ext + (1.0 - p_gen[0].squeeze(-1)) * p_copy_ext
    return p_next.clamp_min(1e-12), extended_tokens


def _next_step_scores(
    model: torch.nn.Module,
    window: list[int],
    window_tokens: list[str],
    vocab: Vocabulary,
    device: torch.device,
    open_vocab: bool = False,
    avoid_special: bool = True,
) -> tuple[torch.Tensor, list[str], dict]:
    """Run one forward step and return ``([V_ext] log-scores, candidate_itos, aux)``."""
    context = torch.tensor([window], dtype=torch.long, device=device)
    log_probs, aux = model.forward_with_aux(context)
    candidate_itos = vocab.itos
    if open_vocab:
        ext = _open_vocab_next_probs(aux, window_tokens, vocab)
        if ext is not None:
            p_next_ext, candidate_itos = ext
            scores = torch.log(p_next_ext)
        else:
            scores = log_probs[0].clone()
    else:
        scores = log_probs[0].clone()

    if avoid_special:
        scores[PAD_ID] = float("-inf")
        scores[UNK_ID] = float("-inf")
    return scores, candidate_itos, aux


def _banned_ngram_tokens(history: list[str], n: int) -> set[str]:
    """Tokens whose selection would repeat an n-gram already present in ``history``."""
    if n < 2 or len(history) < n - 1:
        return set()
    prefix = tuple(history[-(n - 1) :])
    return {
        history[idx + n - 1]
        for idx in range(len(history) - n + 1)
        if tuple(history[idx : idx + n - 1]) == prefix
    }


@torch.no_grad()
def predict_aux(
    model: torch.nn.Module,
    vocab: Vocabulary,
    prompt: str,
    cfg: Config,
    device: torch.device,
    k: int = 5,
    open_vocab: bool = False,
) -> dict:
    """Top-5 next words plus prompt-step copy diagnostics, in one forward pass."""
    tokens, ids = encode_prompt(prompt, vocab, cfg.context_len)
    tokens = tokens[-cfg.context_len:]
    scores, candidate_itos, aux = _next_step_scores(
        model, ids, tokens, vocab, device, open_vocab=open_vocab, avoid_special=True
    )
    top_scores, top_ids = scores.topk(min(k, scores.size(0)))
    probabilities = top_scores.exp().tolist()
    indices = top_ids.tolist()
    top5 = [
        {"word": candidate_itos[index], "probability": probability}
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
def generate_text_beam(
    model: torch.nn.Module,
    vocab: Vocabulary,
    prompt: str,
    cfg: Config,
    device: torch.device,
    max_len: int | None = None,
    beam_width: int = 5,
    length_penalty: float = 0.7,
    no_repeat_ngram_size: int = 3,
    avoid_special: bool = True,
    open_vocab: bool = False,
) -> dict:
    """Length-normalized beam search with optional n-gram blocking and open-vocab copy."""
    if beam_width < 1:
        raise ValueError(f"beam_width must be >= 1, got {beam_width}")
    max_len = cfg.gen_max_len if max_len is None else max_len
    prompt_tokens, window = encode_prompt(prompt, vocab, cfg.context_len)
    prompt_tokens = prompt_tokens[-cfg.context_len:]

    # Beam entry: (sum_log_prob, window_ids, window_tokens, continuation_tokens, p_gen_vals)
    beams: list[tuple[float, list[int], list[str], list[str], list[float]]] = [
        (0.0, list(window), list(prompt_tokens), [], [])
    ]
    copy_diagnostic: dict | None = None

    for step in range(max_len):
        candidates: list[tuple[float, float, list[int], list[str], list[str], list[float]]] = []
        expand_k = max(beam_width * 2, beam_width + 4)

        for sum_lp, win_ids, win_toks, cont, p_gens in beams:
            scores, candidate_itos, aux = _next_step_scores(
                model, win_ids, win_toks, vocab, device,
                open_vocab=open_vocab, avoid_special=avoid_special,
            )
            if step == 0 and copy_diagnostic is None:
                copy_diagnostic = _copy_diagnostic(aux, prompt_tokens, window, vocab)

            gate = aux.get("p_generate")
            step_p_gens = p_gens + ([float(gate.mean().item())] if gate is not None else [])

            if no_repeat_ngram_size >= 2:
                banned = _banned_ngram_tokens(prompt_tokens + cont, no_repeat_ngram_size)
                if banned:
                    masked = scores.clone()
                    for idx, word in enumerate(candidate_itos):
                        if word in banned:
                            masked[idx] = float("-inf")
                    if torch.isfinite(masked).any():
                        scores = masked

            top_vals, top_idx = scores.topk(min(expand_k, scores.size(0)))
            for lp_tensor, idx_tensor in zip(top_vals.tolist(), top_idx.tolist()):
                if not torch.isfinite(torch.tensor(lp_tensor)):
                    continue
                word = candidate_itos[idx_tensor]
                new_cont = cont + [word]
                new_sum_lp = sum_lp + float(lp_tensor)
                norm_score = new_sum_lp / (len(new_cont) ** max(length_penalty, 0.0))
                next_vocab_id = vocab.stoi.get(word, UNK_ID)
                candidates.append((
                    norm_score,
                    new_sum_lp,
                    (win_ids + [next_vocab_id])[-cfg.context_len:],
                    (win_toks + [word])[-cfg.context_len:],
                    new_cont,
                    step_p_gens,
                ))

        if not candidates:
            break
        candidates.sort(key=lambda item: item[0], reverse=True)
        beams = [
            (c_sum_lp, c_win_ids, c_win_toks, c_cont, c_p_gens)
            for _, c_sum_lp, c_win_ids, c_win_toks, c_cont, c_p_gens in candidates[:beam_width]
        ]

    best_sum_lp, _, _, continuation_tokens, p_generate_values = beams[0]
    best_score = best_sum_lp / (max(len(continuation_tokens), 1) ** max(length_penalty, 0.0))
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
        "full_text": " ".join(prompt_tokens + continuation_tokens),
        "mean_p_generate": mean_p_generate,
        "copy_diagnostic": copy_diagnostic,
        "beam_width": beam_width,
        "length_penalty": length_penalty,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "score": best_score,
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
    open_vocab: bool = False,
    beam_width: int = 1,
    length_penalty: float = 0.7,
    no_repeat_ngram_size: int = 0,
) -> dict:
    if beam_width > 1:
        return generate_text_beam(
            model,
            vocab,
            prompt,
            cfg,
            device,
            max_len=max_len,
            beam_width=beam_width,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            avoid_special=avoid_special,
            open_vocab=open_vocab,
        )
    if seed is not None:
        set_seed(seed)
    max_len = cfg.gen_max_len if max_len is None else max_len
    temperature = cfg.gen_temperature if temperature is None else temperature
    top_k = cfg.gen_top_k if top_k is None else top_k

    prompt_tokens, window = encode_prompt(prompt, vocab, cfg.context_len)
    prompt_tokens = prompt_tokens[-cfg.context_len:]
    window_tokens = list(prompt_tokens)
    continuation_tokens: list[str] = []
    p_generate_values: list[float] = []
    copy_diagnostic: dict | None = None

    for step in range(max_len):
        scores, candidate_itos, aux = _next_step_scores(
            model, window, window_tokens, vocab, device,
            open_vocab=open_vocab, avoid_special=avoid_special,
        )
        gate = aux.get("p_generate")
        if gate is not None:
            p_generate_values.append(float(gate.mean().item()))
        if step == 0:
            copy_diagnostic = _copy_diagnostic(aux, prompt_tokens, window, vocab)

        scores_batch = scores.unsqueeze(0)
        if temperature <= 0:
            next_id = int(scores_batch.argmax(dim=1).item())
        else:
            scores_batch = scores_batch / max(temperature, 1e-6)
            if top_k and top_k > 0:
                values, indices = scores_batch.topk(min(top_k, scores_batch.size(1)), dim=1)
                probabilities = F.softmax(values, dim=1)
                sampled = torch.multinomial(probabilities, num_samples=1)
                next_id = int(indices.gather(1, sampled).item())
            else:
                probabilities = F.softmax(scores_batch, dim=1)
                next_id = int(torch.multinomial(probabilities, num_samples=1).item())

        next_word = candidate_itos[next_id]
        continuation_tokens.append(next_word)
        next_vocab_id = vocab.stoi.get(next_word, UNK_ID)
        window = (window + [next_vocab_id])[-cfg.context_len:]
        window_tokens = (window_tokens + [next_word])[-cfg.context_len:]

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
