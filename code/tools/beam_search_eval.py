"""Greedy vs beam-search decoding comparison on a saved checkpoint.

This tool never retrains and never modifies the model. It loads an existing
checkpoint, draws evaluation windows from the held-out test splits, and compares
autoregressive greedy decoding against beam search (default width 5) under three
length-normalization schemes:

* ``sum``  : raw joint log-probability (no length penalty);
* ``mean`` : joint log-probability divided by the continuation length;
* ``gnmt`` : Google GNMT-style length penalty, score = sum / ((5+n)^a / 6^a).

The model returned by ``forward`` already mixes the vocabulary generation
distribution with the copy-head distribution. Beam search and greedy decoding
both operate on that final mixed distribution; the copy head only reallocates
probability mass among vocabulary ids that appear in the current window, so it
never introduces out-of-vocabulary ids at decode time.

Usage::

    python code/tools/beam_search_eval.py \
        --checkpoint runs/2026-11-28-b3-20books-retry6/checkpoints/both.pt \
        --beam 5 --max-new 5 --out runs/2026-11-29-beam/beam_eval.json
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import BOOKS_DIR, Config  # noqa: E402
from nwlm.data import PAD_ID, UNK_ID, prepare_data, punctuation_ids  # noqa: E402
from nwlm.generation import load_checkpoint  # noqa: E402
from nwlm.provenance import collect_provenance  # noqa: E402
from nwlm.utils import count_parameters, ensure_dir, get_device, save_json  # noqa: E402


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #


@dataclass
class Sample:
    """One evaluation window with its teacher-forced reference continuation."""

    index: int
    split: str
    book_id: int
    window_start: int
    prompt_ids: list[int]
    prompt_tokens: list[str]
    reference_ids: list[int]
    reference_tokens: list[str]


@dataclass
class Beam:
    """A partially decoded candidate continuation."""

    tokens: list[int]
    logp: float
    window: list[int]


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #


def gnmt_penalty(length: int, alpha: float) -> float:
    """Google GNMT length penalty: ``((5+n)^alpha) / (6^alpha)``."""
    return ((5.0 + length) ** alpha) / (6.0 ** alpha)


def beam_score(raw_logp: float, length: int, norm: str, alpha: float) -> float:
    """Ranking score for a beam under the chosen normalization."""
    if norm == "mean":
        return raw_logp / max(length, 1)
    if norm == "gnmt":
        return raw_logp / gnmt_penalty(length, alpha)
    return raw_logp


def r4(value: float) -> float:
    """Round to four decimal places (fixed decimals, not significant digits)."""
    return round(float(value), 4)


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #


@torch.no_grad()
def first_step_distribution(
    model: torch.nn.Module,
    samples: list[Sample],
    device: torch.device,
    forbidden: torch.Tensor,
    chunk: int,
) -> dict:
    """Top-1 / top-2 next-token ids and log-probs from the prompt only."""
    n = len(samples)
    top1_id = [0] * n
    top1_lp = [0.0] * n
    top2_id = [0] * n
    top2_lp = [0.0] * n

    for start in range(0, n, chunk):
        batch = samples[start : start + chunk]
        ctx = torch.tensor([s.prompt_ids for s in batch], device=device)
        logp = model(ctx)
        logp[:, forbidden] = float("-inf")
        topv, topi = logp.topk(2, dim=1)
        for i in range(len(batch)):
            top1_id[start + i] = int(topi[i, 0])
            top1_lp[start + i] = float(topv[i, 0])
            top2_id[start + i] = int(topi[i, 1])
            top2_lp[start + i] = float(topv[i, 1])

    return {
        "top1_id": top1_id,
        "top1_lp": top1_lp,
        "top2_id": top2_id,
        "top2_lp": top2_lp,
    }


@torch.no_grad()
def run_greedy(
    model: torch.nn.Module,
    samples: list[Sample],
    max_new: int,
    context_len: int,
    device: torch.device,
    forbidden: torch.Tensor,
    chunk: int,
) -> dict:
    """Batched greedy decoding. Returns continuations, joint log-probs and traces."""
    n = len(samples)
    continuations: list[list[int]] = [[] for _ in range(n)]
    joint_logp = [0.0] * n
    step_logps: list[list[float]] = [[] for _ in range(n)]

    for start in range(0, n, chunk):
        batch = samples[start : start + chunk]
        windows = [list(s.prompt_ids) for s in batch]
        conts: list[list[int]] = [[] for _ in batch]
        jlp = [0.0] * len(batch)
        slps: list[list[float]] = [[] for _ in batch]

        for _ in range(max_new):
            ctx = torch.tensor(windows, device=device)
            logp = model(ctx)
            logp[:, forbidden] = float("-inf")
            nxt = logp.argmax(dim=1)
            lp = logp.gather(1, nxt.unsqueeze(1)).squeeze(1)

            for i in range(len(batch)):
                token = int(nxt[i])
                value = float(lp[i])
                conts[i].append(token)
                jlp[i] += value
                slps[i].append(value)
                windows[i] = (windows[i] + [token])[-context_len:]

        for i in range(len(batch)):
            continuations[start + i] = conts[i]
            joint_logp[start + i] = jlp[i]
            step_logps[start + i] = slps[i]

    return {
        "continuations": continuations,
        "joint_logp": joint_logp,
        "step_logps": step_logps,
    }


@torch.no_grad()
def run_beam(
    model: torch.nn.Module,
    samples: list[Sample],
    beam_width: int,
    max_new: int,
    context_len: int,
    device: torch.device,
    forbidden: torch.Tensor,
    norm: str,
    alpha: float,
    chunk: int,
) -> dict:
    """Batched beam search. Flat batch is ``chunk * beam_width`` rows per step."""
    n = len(samples)
    winners: list[list[int]] = [[] for _ in range(n)]
    winner_logp = [0.0] * n
    final_beams: list[list[Beam]] = [[] for _ in range(n)]

    for start in range(0, n, chunk):
        batch = samples[start : start + chunk]
        p_count = len(batch)

        # Step 0: seed one beam per candidate using the prompt distribution.
        ctx = torch.tensor([s.prompt_ids for s in batch], device=device)
        logp = model(ctx)
        logp[:, forbidden] = float("-inf")
        topv, topi = logp.topk(beam_width, dim=1)

        states: list[list[Beam]] = []
        for p in range(p_count):
            beams: list[Beam] = []
            for j in range(beam_width):
                token = int(topi[p, j])
                value = float(topv[p, j])
                window = (batch[p].prompt_ids + [token])[-context_len:]
                beams.append(Beam([token], value, window))
            states.append(beams)

        # Steps 1 .. max_new-1: expand, prune, keep the top beam_width per prompt.
        for _ in range(1, max_new):
            flat: list[list[int]] = []
            owner: list[tuple[int, int]] = []
            for p, beams in enumerate(states):
                for bi, beam in enumerate(beams):
                    flat.append(beam.window)
                    owner.append((p, bi))

            ctx = torch.tensor(flat, device=device)
            forward = model(ctx)
            forward[:, forbidden] = float("-inf")
            topv, topi = forward.topk(beam_width, dim=1)

            new_states: list[list[Beam]] = [[] for _ in range(p_count)]
            for p in range(p_count):
                scored: list[tuple[float, float, int, int]] = []
                for bi, beam in enumerate(states[p]):
                    row = owner.index((p, bi))
                    for j in range(beam_width):
                        token = int(topi[row, j])
                        value = float(topv[row, j])
                        new_logp = beam.logp + value
                        score = beam_score(new_logp, len(beam.tokens) + 1, norm, alpha)
                        scored.append((score, new_logp, bi, token))

                scored.sort(key=lambda item: -item[0])
                kept: list[Beam] = []
                seen: set[tuple[int, ...]] = set()
                for _, new_logp, bi, token in scored:
                    parent = states[p][bi]
                    prefix = tuple(parent.tokens + [token])
                    if prefix in seen:
                        continue
                    seen.add(prefix)
                    kept.append(
                        Beam(
                            list(prefix),
                            new_logp,
                            (parent.window + [token])[-context_len:],
                        )
                    )
                    if len(kept) == beam_width:
                        break
                new_states[p] = kept
            states = new_states

        for p, beams in enumerate(states):
            beams.sort(key=lambda b: -beam_score(b.logp, len(b.tokens), norm, alpha))
            winners[start + p] = beams[0].tokens
            winner_logp[start + p] = beams[0].logp
            final_beams[start + p] = beams

    return {
        "continuations": winners,
        "joint_logp": winner_logp,
        "final_beams": final_beams,
    }


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


def paired_bootstrap(
    deltas: list[float],
    iterations: int,
    seed: int,
    ci: float = 95.0,
) -> dict:
    """Paired percentile bootstrap for the mean of per-sample deltas."""
    arr = np.asarray(deltas, dtype=np.float64)
    n = arr.size
    if n == 0:
        return {"n": 0, "mean": None, "se": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for i in range(iterations):
        rows = rng.integers(0, n, n)
        means[i] = arr[rows].mean()
    low, high = np.percentile(means, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    se = float(arr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        "n": int(n),
        "mean": r4(arr.mean()),
        "se": r4(se),
        "ci95": [r4(float(low)), r4(float(high))],
        "iterations": int(iterations),
        "seed": int(seed),
    }


def agreement_stats(a: list[list[int]], b: list[list[int]]) -> dict:
    """Exact, first-token and first-three-token agreement between two sequences."""
    n = len(a)
    exact = 0
    first = 0
    first3 = 0
    for i in range(n):
        if a[i] == b[i]:
            exact += 1
        if a[i] and b[i] and a[i][0] == b[i][0]:
            first += 1
        if a[i][:3] == b[i][:3] and a[i][:3]:
            first3 += 1
    return {
        "n": int(n),
        "exact_match": r4(exact / n) if n else None,
        "first_token_match": r4(first / n) if n else None,
        "first_3_match": r4(first3 / n) if n else None,
        "exact_match_count": int(exact),
        "first_token_match_count": int(first),
        "first_3_match_count": int(first3),
    }


def teacher_matches(continuation: list[int], reference: list[int]) -> int:
    """Position-wise exact token matches against the teacher-forced reference."""
    return sum(1 for pred, target in zip(continuation, reference) if pred == target)


# --------------------------------------------------------------------------- #
# Sample construction
# --------------------------------------------------------------------------- #


def _collect_split(
    segments,
    split_name: str,
    vocab,
    context_len: int,
    max_new: int,
) -> list[Sample]:
    """Eligible word-target windows for one split, in dataset order."""
    punct = punctuation_ids(vocab)
    collected: list[Sample] = []
    for segment in segments:
        ids = segment.ids
        raw = segment.raw
        last_start = len(ids) - context_len - max_new
        for start in range(last_start + 1):
            target = ids[start + context_len]
            if target in punct:
                continue
            reference = ids[start + context_len : start + context_len + max_new]
            if len(reference) != max_new:
                continue
            window = ids[start : start + context_len]
            prompt_tokens = raw[start : start + context_len]
            reference_tokens = raw[start + context_len : start + context_len + max_new]
            collected.append(
                Sample(
                    index=-1,
                    split=split_name,
                    book_id=int(segment.book_id),
                    window_start=int(start),
                    prompt_ids=window,
                    prompt_tokens=prompt_tokens,
                    reference_ids=reference,
                    reference_tokens=reference_tokens,
                )
            )
    return collected


def build_samples(
    data,
    vocab,
    context_len: int,
    max_new: int,
    num_prompts: int,
) -> list[Sample]:
    """Round-robin word-target windows from test_id and test_ood.

    A window is kept only when its target is a non-punctuation word and enough
    trailing tokens exist to form the teacher-forced reference continuation.
    Within each split windows follow the canonical dataset order: segment order,
    then ascending start index, matching ``NextWordDataset``. Splits are drawn
    alternately so the sample covers both in-distribution and OOD context.
    """
    id_pool = _collect_split(data.test_id_segments, "test_id", vocab, context_len, max_new)
    ood_pool = _collect_split(data.test_ood_segments, "test_ood", vocab, context_len, max_new)

    samples: list[Sample] = []
    iid = ood = 0
    while len(samples) < num_prompts and (iid < len(id_pool) or ood < len(ood_pool)):
        if iid < len(id_pool):
            samples.append(id_pool[iid])
            iid += 1
        if len(samples) >= num_prompts:
            break
        if ood < len(ood_pool):
            samples.append(ood_pool[ood])
            ood += 1

    for serial, sample in enumerate(samples):
        sample.index = serial
    return samples


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Greedy vs beam decoding comparison.")
    parser.add_argument("--checkpoint", required=True, help="Saved model checkpoint (.pt).")
    parser.add_argument("--beam", type=int, default=5, help="Beam width (default 5).")
    parser.add_argument("--max-new", type=int, default=5, help="Generated tokens per prompt.")
    parser.add_argument(
        "--out",
        default="runs/2026-11-29-beam/beam_eval.json",
        help="Primary evaluation JSON path.",
    )
    parser.add_argument(
        "--cases-out",
        default="runs/2026-11-29-beam/beam_cases.json",
        help="Structured case-family JSON path.",
    )
    parser.add_argument(
        "--report-out",
        default="runs/2026-11-29-beam/section_beam.md",
        help="Markdown report section path.",
    )
    parser.add_argument("--num-prompts", type=int, default=500)
    parser.add_argument("--control-max-new", type=int, default=10)
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--gnmt-alpha", type=float, default=0.6)
    parser.add_argument("--chunk", type=int, default=32, help="Prompts per beam batch.")
    parser.add_argument("--greedy-chunk", type=int, default=128)
    parser.add_argument(
        "--normalizations",
        nargs="+",
        choices=["sum", "mean", "gnmt"],
        default=["sum", "mean", "gnmt"],
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = get_device()

    checkpoint_path = Path(args.checkpoint)
    model, vocab, cfg, checkpoint = load_checkpoint(checkpoint_path, device)
    context_len = int(cfg.context_len)
    model.eval()

    # Rebuild the canonical splits and verify the checkpoint vocabulary matches.
    data_cfg = Config.from_dict(checkpoint["config"])
    data_cfg.data_dir = BOOKS_DIR
    data = prepare_data(data_cfg, verbose=False)
    if data.vocab.itos != list(checkpoint["vocab_itos"]):
        raise RuntimeError("Rebuilt vocabulary does not match the checkpoint itos.")
    if data.vocab.vocab_size != vocab.vocab_size:
        raise RuntimeError("Vocabulary size disagrees between corpus and checkpoint.")

    samples = build_samples(data, vocab, context_len, args.max_new, args.num_prompts)
    if len(samples) < args.num_prompts:
        print(f"[Warn] only {len(samples)} eligible windows found")

    forbidden = torch.tensor([PAD_ID, UNK_ID], device=device)
    has_eos = any(token in vocab.stoi for token in ("</s>", "<eos>", "<bos>"))

    split_counts: dict[str, int] = {}
    for sample in samples:
        split_counts[sample.split] = split_counts.get(sample.split, 0) + 1

    print(f"[Data] {len(samples)} prompts: {split_counts}")
    print(f"[Model] variant={cfg.variant_name} params={count_parameters(model):,}")

    # --- Greedy on the primary length ------------------------------------- #
    wall_start = time.perf_counter()
    first_step = first_step_distribution(model, samples, device, forbidden, args.greedy_chunk)
    greedy = run_greedy(
        model, samples, args.max_new, context_len, device, forbidden, args.greedy_chunk
    )

    # --- Beam under each requested normalization -------------------------- #
    beam_runs: dict[str, dict] = {}
    for norm in args.normalizations:
        beam_runs[norm] = run_beam(
            model,
            samples,
            args.beam,
            args.max_new,
            context_len,
            device,
            forbidden,
            norm,
            args.gnmt_alpha,
            args.chunk,
        )
    primary = beam_runs["sum"]
    wall_decode = time.perf_counter() - wall_start

    n = len(samples)
    greedy_cont = greedy["continuations"]
    greedy_logp = greedy["joint_logp"]

    # --- Log-likelihood comparison (primary sum normalization) ------------- #
    beam_cont = primary["continuations"]
    beam_logp = primary["joint_logp"]
    joint_deltas = [beam_logp[i] - greedy_logp[i] for i in range(n)]
    per_token_greedy = [greedy_logp[i] / args.max_new for i in range(n)]
    per_token_beam = [beam_logp[i] / args.max_new for i in range(n)]

    ll_block = {
        "max_new": args.max_new,
        "greedy_mean_joint_logp": r4(np.mean(greedy_logp)),
        "beam_mean_joint_logp": r4(np.mean(beam_logp)),
        "delta_beam_minus_greedy": r4(np.mean(joint_deltas)),
        "delta_bootstrap_ci95": paired_bootstrap(
            joint_deltas, args.bootstrap_iters, args.seed
        ),
        "greedy_mean_per_token_logp": r4(np.mean(per_token_greedy)),
        "beam_mean_per_token_logp": r4(np.mean(per_token_beam)),
        "beam_winner_logp_gt_greedy_count": int(
            sum(1 for i in range(n) if beam_logp[i] > greedy_logp[i])
        ),
        "caveat": (
            "Higher joint log-probability is the objective beam search "
            "optimizes; it is not evidence of more faithful text. The "
            "teacher-forced block below measures fidelity to the real "
            "continuation."
        ),
    }

    # --- Agreement per normalization -------------------------------------- #
    agreement_by_norm: dict[str, dict] = {}
    for norm, run in beam_runs.items():
        agreement_by_norm[norm] = agreement_stats(greedy_cont, run["continuations"])

    # --- Teacher-forced overlap ------------------------------------------- #
    greedy_matches = [
        teacher_matches(greedy_cont[i], samples[i].reference_ids) for i in range(n)
    ]
    beam_matches = [
        teacher_matches(beam_cont[i], samples[i].reference_ids) for i in range(n)
    ]
    match_deltas = [beam_matches[i] - greedy_matches[i] for i in range(n)]
    teacher_block = {
        "max_new": args.max_new,
        "greedy_mean_matches": r4(np.mean(greedy_matches)),
        "beam_mean_matches": r4(np.mean(beam_matches)),
        "greedy_match_rate": r4(np.mean(greedy_matches) / args.max_new),
        "beam_match_rate": r4(np.mean(beam_matches) / args.max_new),
        "delta_beam_minus_greedy_matches": r4(np.mean(match_deltas)),
        "delta_bootstrap_ci95": paired_bootstrap(
            match_deltas, args.bootstrap_iters, args.seed
        ),
    }

    # --- First-step proof --------------------------------------------------- #
    seeded_top1 = first_step["top1_id"]
    first_step_eq = sum(
        1 for i in range(n) if seeded_top1[i] == greedy_cont[i][0]
    )
    first_step_block = {
        "beam_seed_top1_eq_greedy_first_token": r4(first_step_eq / n) if n else None,
        "count": int(first_step_eq),
        "n": int(n),
        "note": (
            "For a single next token, beam search and greedy decoding read the "
            "identical model distribution; the seeded beam top-1 is the argmax by "
            "construction. Beam search never sees the future and does not change "
            "the model distribution; it only explores the multi-step path space "
            "more thoroughly. Divergence can appear only after the first token."
        ),
    }

    # --- Case family: low-first-step-probability prefix whose multi-step joint
    #     likelihood beats the greedy path ---------------------------------- #
    cases: list[dict] = []
    w2_absent = 0
    for i, sample in enumerate(samples):
        w1 = seeded_top1[i]
        w2 = first_step["top2_id"][i]
        p1 = float(np.exp(first_step["top1_lp"][i]))
        p2 = float(np.exp(first_step["top2_lp"][i]))

        best_w2: Beam | None = None
        for beam in primary["final_beams"][i]:
            if beam.tokens and beam.tokens[0] == w2:
                if best_w2 is None or beam.logp > best_w2.logp:
                    best_w2 = beam

        if best_w2 is None:
            w2_absent += 1
            continue
        greedy_seq = greedy_cont[i]
        w2_seq = best_w2.tokens
        logp_g = greedy_logp[i]
        logp_w2 = best_w2.logp
        if not (p1 > p2):
            continue
        if not (logp_w2 > logp_g):
            continue

        cases.append(
            {
                "id": len(cases) + 1,
                "sample_index": sample.index,
                "split": sample.split,
                "book_id": sample.book_id,
                "window_start": sample.window_start,
                "prompt": " ".join(sample.prompt_tokens),
                "w1": vocab.itos[w1],
                "p_w1": r4(p1),
                "w2": vocab.itos[w2],
                "p_w2": r4(p2),
                "greedy_continuation": [vocab.itos[t] for t in greedy_seq],
                "greedy_joint_logp": r4(logp_g),
                "best_w2_continuation": [vocab.itos[t] for t in w2_seq],
                "best_w2_joint_logp": r4(logp_w2),
                "logp_delta_w2_minus_greedy": r4(logp_w2 - logp_g),
                "beam_winner_continuation": [vocab.itos[t] for t in beam_cont[i]],
                "beam_winner_joint_logp": r4(beam_logp[i]),
                "reference": sample.reference_tokens,
            }
        )

    case_deltas = [c["logp_delta_w2_minus_greedy"] for c in cases]
    case_block = {
        "rule": (
            "p(w1) > p(w2) at the first step, and the best beam path starting "
            "with w2 has a higher raw joint log-probability than the greedy path "
            "starting with w1. This is a multi-step phenomenon only."
        ),
        "qualifying_cases": len(cases),
        "w2_pruned_before_final_count": int(w2_absent),
        "delta_mean": r4(np.mean(case_deltas)) if case_deltas else None,
        "delta_min": r4(min(case_deltas)) if case_deltas else None,
        "delta_max": r4(max(case_deltas)) if case_deltas else None,
    }

    # --- Normalization effect on the beam winner -------------------------- #
    norm_winner_diff = 0
    for i in range(n):
        winners = {tuple(beam_runs[norm]["continuations"][i]) for norm in beam_runs}
        if len(winners) > 1:
            norm_winner_diff += 1
    norm_block = {
        "normalizations": args.normalizations,
        "gnmt_alpha": args.gnmt_alpha,
        "prompts_with_winner_differing_across_norms": int(norm_winner_diff),
        "share": r4(norm_winner_diff / n) if n else None,
        "note": (
            "Every continuation is forced to the same max_new length and the "
            "vocabulary has no EOS token, so all candidate beams have equal "
            "length at every pruning step. Under that condition mean = sum/n "
            "and the GNMT penalty are strictly monotone transforms of the raw "
            "sum; they induce the same ranking at every step, which is why "
            "winner differences are structurally zero here. Normalization can "
            "change the beam choice only with variable-length outputs (EOS "
            "stopping) or unequal candidate lengths."
        ),
    }

    # --- Control run at a longer horizon ---------------------------------- #
    control_block: dict = {}
    if args.control_max_new and args.control_max_new > 0:
        control_samples = build_samples(
            data, vocab, context_len, args.control_max_new, args.num_prompts
        )
        c_greedy = run_greedy(
            model,
            control_samples,
            args.control_max_new,
            context_len,
            device,
            forbidden,
            args.greedy_chunk,
        )
        c_beam = run_beam(
            model,
            control_samples,
            args.beam,
            args.control_max_new,
            context_len,
            device,
            forbidden,
            "sum",
            args.gnmt_alpha,
            args.chunk,
        )
        c_deltas = [
            c_beam["joint_logp"][i] - c_greedy["joint_logp"][i]
            for i in range(len(control_samples))
        ]
        c_g_matches = [
            teacher_matches(c_greedy["continuations"][i], control_samples[i].reference_ids)
            for i in range(len(control_samples))
        ]
        c_b_matches = [
            teacher_matches(c_beam["continuations"][i], control_samples[i].reference_ids)
            for i in range(len(control_samples))
        ]
        control_block = {
            "max_new": args.control_max_new,
            "n_prompts": len(control_samples),
            "greedy_mean_joint_logp": r4(np.mean(c_greedy["joint_logp"])),
            "beam_mean_joint_logp": r4(np.mean(c_beam["joint_logp"])),
            "delta_beam_minus_greedy": r4(np.mean(c_deltas)),
            "agreement": agreement_stats(c_greedy["continuations"], c_beam["continuations"]),
            "greedy_mean_matches": r4(np.mean(c_g_matches)),
            "beam_mean_matches": r4(np.mean(c_b_matches)),
        }

    wall_total = time.perf_counter() - wall_start
    mem_bytes = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )

    eval_payload = {
        "checkpoint": str(checkpoint_path),
        "model": {
            "variant": cfg.variant_name,
            "parameters": int(count_parameters(model)),
            "vocab_size": int(vocab.vocab_size),
            "context_len": context_len,
            "use_attention": bool(cfg.use_attention),
            "use_copy": bool(cfg.use_copy),
            "copy_reads_readout": bool(cfg.copy_reads_readout),
        },
        "prompt_source": {
            "rule": (
                "Eligible word-target windows drawn round-robin from test_id and "
                "test_ood. Within each split the canonical NextWordDataset order "
                "is kept: segment order, then ascending start index. A window is "
                "kept when its target is a non-punctuation word and a full "
                "reference continuation of length max_new remains in the segment."
            ),
            "n_prompts": n,
            "splits": split_counts,
            "num_prompts_requested": args.num_prompts,
            "seed": args.seed,
        },
        "decoding": {
            "beam_width": args.beam,
            "max_new": args.max_new,
            "normalizations": args.normalizations,
            "gnmt_alpha": args.gnmt_alpha,
            "masked_special_tokens": [vocab.itos[PAD_ID], vocab.itos[UNK_ID]],
            "eos_token_present": bool(has_eos),
            "copy_mechanism_note": (
                "The forward pass already returns log p_next = log(p_gen * p_vocab "
                "+ (1-p_gen) * p_copy). Decoding chooses from this final mixed "
                "distribution. The copy head only redistributes mass over ids "
                "present in the current sliding window; it does not add OOV ids. "
                "As the window slides, continuation tokens enter the window and "
                "become eligible copy sources on later steps."
            ),
        },
        "first_step_proof": first_step_block,
        "log_likelihood": ll_block,
        "agreement": agreement_by_norm,
        "teacher_forced": teacher_block,
        "normalization_effect": norm_block,
        "case_family": case_block,
        "control_max_new": control_block,
        "timing": {
            "wall_decode_seconds": r4(wall_decode),
            "wall_total_seconds": r4(wall_total),
            "cuda_max_memory_bytes": int(mem_bytes) if mem_bytes is not None else None,
        },
        "provenance": collect_provenance(seed=cfg.seed, device=str(device)),
    }

    cases_payload = {
        "checkpoint": str(checkpoint_path),
        "rule": case_block["rule"],
        "beam_width": args.beam,
        "max_new": args.max_new,
        "count": len(cases),
        "cases": cases,
    }

    out_path = Path(args.out)
    ensure_dir(out_path.parent)
    save_json(eval_payload, out_path)
    cases_path = Path(args.cases_out)
    save_json(cases_payload, cases_path)

    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_report(eval_payload, cases_payload), encoding="utf-8"
    )

    print(f"[Save] {out_path}")
    print(f"[Save] {cases_path}")
    print(f"[Save] {report_path}")
    print(
        f"[Result] n={n} beam={args.beam} ll delta={ll_block['delta_beam_minus_greedy']} "
        f"exact={agreement_by_norm['sum']['exact_match']} "
        f"cases={len(cases)} wall={wall_total:.1f}s"
    )
    return 0


# --------------------------------------------------------------------------- #
# Markdown report (Chinese prose; code identifiers stay English)
# --------------------------------------------------------------------------- #


def render_report(eval_payload: dict, cases_payload: dict) -> str:
    ll = eval_payload["log_likelihood"]
    ag = eval_payload["agreement"]["sum"]
    tf = eval_payload["teacher_forced"]
    fp = eval_payload["first_step_proof"]
    cf = eval_payload["case_family"]
    nb = eval_payload["normalization_effect"]
    dm = eval_payload["decoding"]
    src = eval_payload["prompt_source"]
    ctl = eval_payload.get("control_max_new") or {}

    lines: list[str] = []
    split_text = ", ".join(f"{name}={count}" for name, count in src["splits"].items())
    lines.append("# Beam=5 解码对比（greedy vs beam search）")
    lines.append("")
    lines.append("## 1. 结论先行")
    lines.append("")
    lines.append(
        f"- 样本量：{src['n_prompts']} 个真实评测窗口（{split_text}），"
        f"beam 宽度 {dm['beam_width']}，续写长度 {dm['max_new']} token。"
    )
    lines.append(
        f"- 序列平均联合对数似然：greedy {ll['greedy_mean_joint_logp']}，"
        f"beam=5 {ll['beam_mean_joint_logp']}，差值（beam−greedy）"
        f"{ll['delta_beam_minus_greedy']}，95% bootstrap 区间 "
        f"[{ll['delta_bootstrap_ci95']['ci95'][0]}, {ll['delta_bootstrap_ci95']['ci95'][1]}]。"
    )
    lines.append(
        f"- 逐词完全一致率 {ag['exact_match']}，首词一致率 {ag['first_token_match']}，"
        f"前三词一致率 {ag['first_3_match']}。"
    )
    lines.append(
        f"- Teacher-forced 对照：greedy 平均命中 {tf['greedy_mean_matches']} token，"
        f"beam 平均命中 {tf['beam_mean_matches']} token，差值 "
        f"{tf['delta_beam_minus_greedy_matches']}。"
    )
    lines.append(
        f"- 多步“拉回”案例（首步 p(w1)>p(w2)，但以 w2 开头的路径联合似然高于贪婪路径）："
        f"{cf['qualifying_cases']} 个。"
    )
    lines.append("")

    lines.append("## 2. 必须明确的技术前提")
    lines.append("")
    lines.append(
        "本模型是单向因果语言模型。对**单个下一个词**，beam=5 与 greedy 读取的是"
        "同一个模型分布，beam 的种子 top-1 按构造就是 argmax；本批数据上二者首词"
        f"一致率为 {fp['beam_seed_top1_eq_greedy_first_token']}（{fp['count']}/{fp['n']}）。"
        "beam **不会看到未来**，也不改变模型分布，只是在多步路径空间上搜索得更彻底。"
        "两者只可能在第二步及以后出现分歧；所谓“把词 2 拉回”只能发生在多步续写层面："
        "某个首步概率较低的前缀，其整条序列的联合似然高于贪婪路径。"
    )
    lines.append("")
    lines.append("### copy 机制在解码时的处理")
    lines.append("")
    lines.append(
        "模型前向返回的已经是混合后的最终分布 "
        "`log p_next = log(p_gen · p_vocab + (1 − p_gen) · p_copy)`，"
        "greedy 与 beam 都直接在该最终分布上选 token。copy 头只在当前滑动窗口"
        "已有的词表 id 之间重新分配概率质量，不会在解码时引入词表外 id；"
        "随着窗口滑动，已生成的续写 token 进入窗口，后续步也可成为 copy 来源。"
    )
    lines.append("")
    eos_label = "是" if dm["eos_token_present"] else "否"
    lines.append(
        f"特殊 token 处理：解码每一步屏蔽 {dm['masked_special_tokens']}；"
        f"词表中存在 EOS/句末标记：{eos_label}。"
        "本词表无独立 `</s>`，停止条件由 `max_new` 长度控制。"
    )
    lines.append("")

    lines.append("## 3. 对数似然对比（sum 归一化，主设置）")
    lines.append("")
    lines.append("| 指标 | greedy | beam=5 | 差值（beam−greedy） |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(
        f"| 平均联合对数似然 | {ll['greedy_mean_joint_logp']} | "
        f"{ll['beam_mean_joint_logp']} | {ll['delta_beam_minus_greedy']} |"
    )
    lines.append(
        f"| 平均每 token 对数似然 | {ll['greedy_mean_per_token_logp']} | "
        f"{ll['beam_mean_per_token_logp']} | — |"
    )
    lines.append("")
    lines.append(
        f"配对 bootstrap（{ll['delta_bootstrap_ci95']['iterations']} 次重采样，"
        f"seed={ll['delta_bootstrap_ci95']['seed']}）：均值 {ll['delta_bootstrap_ci95']['mean']}，"
        f"标准误 {ll['delta_bootstrap_ci95']['se']}，95% 区间 "
        f"[{ll['delta_bootstrap_ci95']['ci95'][0]}, {ll['delta_bootstrap_ci95']['ci95'][1]}]。"
    )
    lines.append(
        f"beam 获胜路径联合似然高于贪婪路径的 prompt 数："
        f"{ll['beam_winner_logp_gt_greedy_count']}/{src['n_prompts']}。"
    )
    lines.append("")
    lines.append(
        "注意：联合对数似然更高只是 beam 所优化目标的结果，不代表文本更贴合"
        "真实续写；是否更接近真实后续以第 5 节 teacher-forced 对照为准。"
    )
    lines.append("")

    lines.append("## 4. 一致率（beam 各归一化 vs greedy）")
    lines.append("")
    lines.append("| 归一化 | 完全一致 | 首词一致 | 前三词一致 |")
    lines.append("| --- | ---: | ---: | ---: |")
    for norm, block in eval_payload["agreement"].items():
        lines.append(
            f"| {norm} | {block['exact_match']} | {block['first_token_match']} | "
            f"{block['first_3_match']} |"
        )
    lines.append("")
    lines.append(
        f"不同归一化选出的 beam 获胜序列互不相同的 prompt 数："
        f"{nb['prompts_with_winner_differing_across_norms']}（占比 {nb['share']}），"
        f"GNMT alpha={nb['gnmt_alpha']}。"
    )
    lines.append("")
    lines.append(
        "本实验所有续写被强制截到同一 `max_new` 长度，且词表无 EOS 标记，"
        "各候选在每一步长度都相同；此时平均对数似然是 sum 的严格单调变换，"
        "GNMT 长度惩罚同理，三者在每一步给出相同排序，因此获胜序列差异"
        "在本设置下结构性为零。归一化只有在可变长输出（EOS 停止）或候选"
        "长度不等时才会改变 beam 选择。"
    )
    lines.append("")

    lines.append("## 5. Teacher-forced 真实续写对照")
    lines.append("")
    lines.append(
        f"以评测窗口真实后续 {tf['max_new']} 个 token 为参照，位置对齐计数："
        f"greedy 平均命中 {tf['greedy_mean_matches']}（命中率 {tf['greedy_match_rate']}），"
        f"beam 平均命中 {tf['beam_mean_matches']}（命中率 {tf['beam_match_rate']}），"
        f"差值 {tf['delta_beam_minus_greedy_matches']}，95% 区间 "
        f"[{tf['delta_bootstrap_ci95']['ci95'][0]}, {tf['delta_bootstrap_ci95']['ci95'][1]}]。"
    )
    lines.append("")

    section_no = 6
    if ctl:
        lines.append(f"## {section_no}. 对照：max_new={ctl['max_new']}")
        lines.append("")
        lines.append(
            f"- 样本 {ctl['n_prompts']}；greedy 平均联合对数似然 {ctl['greedy_mean_joint_logp']}，"
            f"beam {ctl['beam_mean_joint_logp']}，差值 {ctl['delta_beam_minus_greedy']}。"
        )
        lines.append(
            f"- 一致率：完全 {ctl['agreement']['exact_match']}，"
            f"首词 {ctl['agreement']['first_token_match']}，"
            f"前三词 {ctl['agreement']['first_3_match']}。"
        )
        lines.append(
            f"- Teacher 命中：greedy {ctl['greedy_mean_matches']}，beam {ctl['beam_mean_matches']}。"
        )
        lines.append("")
        section_no += 1

    lines.append(f"## {section_no}. 案例明细")
    lines.append("")
    lines.append(
        f"筛选规则：首步 p(w1) > p(w2)，且以 w2 开头的最佳 beam 路径联合对数似然"
        f"高于以 w1 开头的贪婪路径。共 {cases_payload['count']} 个真实案例，"
        "全部来自 checkpoint 实际解码，无构造数据。"
    )
    lines.append("")
    if cases_payload["cases"]:
        lines.append("| # | split | prompt | w1 (p) | w2 (p) | greedy 序列 (LL) | w2 最佳序列 (LL) | ΔLL |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | ---: |")
        for case in cases_payload["cases"]:
            prompt = case["prompt"][:48] + ("…" if len(case["prompt"]) > 48 else "")
            greedy_seq = " ".join(case["greedy_continuation"])
            w2_seq = " ".join(case["best_w2_continuation"])
            lines.append(
                f"| {case['id']} | {case['split']} | {prompt} | "
                f"{case['w1']} ({case['p_w1']}) | {case['w2']} ({case['p_w2']}) | "
                f"{greedy_seq} ({case['greedy_joint_logp']}) | "
                f"{w2_seq} ({case['best_w2_joint_logp']}) | "
                f"{case['logp_delta_w2_minus_greedy']} |"
            )
    else:
        lines.append("（本批样本未命中符合规则的案例。）")
    lines.append("")

    lines.append(f"## {section_no + 1}. 诚实边界")
    lines.append("")
    lines.append(
        "- beam 提高的是候选路径的对数似然排序，不保证更贴合真实续写；"
        "teacher-forced 对照若未显示优势，应以对照表数字为准。"
    )
    lines.append(
        "- 对数似然受长度与归一化方式影响，跨归一化比较时必须注明打分口径。"
    )
    lines.append(
        "- 本工具未训练、未改动模型权重；仅在已有 checkpoint 上做推理评估。"
    )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
