"""KN 5-gram judge: discriminative real-vs-model continuation evaluation.

This tool uses an existing KenLM ARPA model as an independent pairwise judge.
For each sampled prompt it scores the real continuation and the LSTM
continuation (greedy or beam-5) under the same prompt context, and reports
how often the judge prefers the real sequence. Calibration controls bound
the achievable range:

* ceiling : real continuation vs another real continuation from a different
  position in the same split;
* floor   : real continuation vs the same tokens shuffled out of order.

The judge only ever looks at the last ``ORDER_CONTEXT`` (4) words, so long
range coherence is outside its reach. This metric measures "which sequence
looks more like English to a 5-gram model", not semantic correctness or task
quality.

Usage::

    python code/tools/kn_judge.py \
        --checkpoint runs/2026-11-28-b3-20books-retry6/checkpoints/both.pt \
        --split test_id,test_ood --k 1,3,5 \
        --judge runs/2026-11-29-kn-baseline/model_28 \
        --out runs/2026-11-29-kn-judge/judge_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

_CODE_DIR = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(_CODE_DIR), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nwlm.config import BOOKS_DIR, Config  # noqa: E402
from nwlm.data import PAD_ID, UNK_ID, prepare_data  # noqa: E402
from nwlm.generation import load_checkpoint  # noqa: E402
from nwlm.utils import count_parameters, ensure_dir, get_device, save_json  # noqa: E402

# Beam decoding helpers are imported unchanged; beam_search_eval.py is not
# modified by this tool.
from beam_search_eval import run_beam, run_greedy, build_samples  # noqa: E402

PROJECT_ROOT = _CODE_DIR.parent
RUN_BASELINE = PROJECT_ROOT / "runs" / "2026-11-29-kn-baseline"
RUN_JUDGE = PROJECT_ROOT / "runs" / "2026-11-29-kn-judge"
CPP_ROOT = Path(__import__("os").environ.get("KN_CPP_ROOT", r"D:\Desktop\作业\C++"))
QUERY_EXE = CPP_ROOT / "build" / "kenlm" / "bin" / "query.exe"

ORDER_CONTEXT = 4
MAX_K = 5
BEAM_WIDTH = 5
NUM_PROMPTS = 500
BOOTSTRAP_ITERS = 1000
BOOTSTRAP_SEED = 20261127
NATURAL_LOG10 = math.log(10.0)
WORD_ENTRY_RE = re.compile(r"^(\S+)=(\d+)\s+(\d+)\s+(-?[0-9.eE+-]+)\s*$")
QUERY_BATCH = 200


def r4(value: float) -> float:
    """Round to four decimal places (fixed decimals, not significant digits)."""
    return round(float(value), 4)


# --------------------------------------------------------------------------- #
# KenLM query scoring
# --------------------------------------------------------------------------- #


def _query_batch(arpa: Path, lines: list[str]) -> list[list[float]]:
    """Return per-line continuation log10 probabilities from one query batch.

    Each input line already carries the 4-word context followed by the
    candidate continuation. Entries are emitted in token order; the trailing
    ``k`` entries belong to the continuation.
    """
    cmd = [str(QUERY_EXE), "-n", "-v", "word", str(arpa)]
    result = subprocess.run(
        cmd,
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    # Windows error 109 (broken pipe at stdin EOF) exits query with code 1
    # after every per-token entry has been printed; it is benign.
    entries: list[float] = []
    for raw_line in result.stdout.splitlines():
        for entry in raw_line.split("\t"):
            entry = entry.strip()
            if not entry or entry.startswith("Total:"):
                continue
            match = WORD_ENTRY_RE.match(entry)
            if match:
                entries.append(float(match.group(4)))

    context = ORDER_CONTEXT
    per_line = context + MAX_K
    if len(entries) != len(lines) * per_line:
        raise RuntimeError(
            f"query output mismatch: {len(entries)} entries for "
            f"{len(lines)} lines x {per_line} tokens (exit={result.returncode})"
        )
    return [
        entries[line * per_line + context : line * per_line + per_line]
        for line in range(len(lines))
    ]


def score_candidates(
    arpa: Path,
    prompts: list[list[int]],
    candidates: list[list[int]],
    itos: list[str],
) -> list[list[float]]:
    """Score a full 5-token continuation per prompt; return log10 per token."""
    lines: list[str] = []
    for prompt, cand in zip(prompts, candidates):
        ctx = prompt[-ORDER_CONTEXT:]
        tokens = ctx + cand
        lines.append(" ".join(itos[t] for t in tokens))

    scored: list[list[float]] = []
    for start in range(0, len(lines), QUERY_BATCH):
        scored.extend(_query_batch(arpa, lines[start : start + QUERY_BATCH]))
    return scored


def mean_prefix(scores: list[float], k: int) -> float:
    """Mean per-token log10 probability over the first ``k`` tokens."""
    return float(np.mean(scores[:k]))


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #


def bootstrap_pair(
    wins: np.ndarray, deltas: np.ndarray, seed: int
) -> dict:
    """Percentile bootstrap for accuracy and mean paired delta."""
    n = wins.size
    rng = np.random.default_rng(seed)
    accs = np.empty(BOOTSTRAP_ITERS, dtype=np.float64)
    means = np.empty(BOOTSTRAP_ITERS, dtype=np.float64)
    for i in range(BOOTSTRAP_ITERS):
        idx = rng.integers(0, n, n)
        accs[i] = wins[idx].mean()
        means[i] = deltas[idx].mean()
    acc_low, acc_high = np.percentile(accs, [2.5, 97.5])
    mean_low, mean_high = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "accuracy": r4(wins.mean()),
        "ci95": [r4(float(acc_low)), r4(float(acc_high))],
        "delta_mean": r4(deltas.mean()),
        "delta_ci95": [r4(float(mean_low)), r4(float(mean_high))],
        "iterations": BOOTSTRAP_ITERS,
        "seed": int(seed),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KN 5-gram pairwise judge eval.")
    parser.add_argument(
        "--checkpoint",
        default="runs/2026-11-28-b3-20books-retry6/checkpoints/both.pt",
        help="Saved LSTM checkpoint (.pt) producing the model continuations.",
    )
    parser.add_argument("--split", default="test_id,test_ood", help="Splits to sample.")
    parser.add_argument("--k", default="1,3,5", help="Continuation lengths to evaluate.")
    parser.add_argument(
        "--judge",
        default="runs/2026-11-29-kn-baseline/model_28",
        help="Primary judge model directory under the KN baseline run.",
    )
    parser.add_argument(
        "--contrast-judge",
        default="runs/2026-11-29-kn-baseline/model_8",
        help="Contrast judge model directory (shared-training-data bias check).",
    )
    parser.add_argument("--beam", type=int, default=BEAM_WIDTH)
    parser.add_argument("--num-prompts", type=int, default=NUM_PROMPTS)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--greedy-chunk", type=int, default=128)
    parser.add_argument("--out", default=str(RUN_JUDGE / "judge_eval.json"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = get_device()
    ks = [int(x) for x in args.k.split(",")]
    splits = [x.strip() for x in args.split.split(",")]

    checkpoint_path = Path(args.checkpoint)
    checkpoint_bytes = checkpoint_path.read_bytes()
    checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()

    model, vocab, cfg, checkpoint = load_checkpoint(checkpoint_path, device)
    context_len = int(cfg.context_len)
    model.eval()

    data_cfg = Config.from_dict(checkpoint["config"])
    data_cfg.data_dir = BOOKS_DIR
    data = prepare_data(data_cfg, verbose=False)
    if data.vocab.itos != list(checkpoint["vocab_itos"]):
        raise RuntimeError("Rebuilt vocabulary does not match the checkpoint itos.")

    samples = build_samples(
        data, vocab, context_len, MAX_K, args.num_prompts
    )
    samples = [s for s in samples if s.split in splits]
    n = len(samples)
    split_counts: dict[str, int] = {}
    for s in samples:
        split_counts[s.split] = split_counts.get(s.split, 0) + 1

    prompts = [s.prompt_ids for s in samples]
    real_ids = [list(s.reference_ids) for s in samples]
    split_index: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        split_index.setdefault(s.split, []).append(i)

    # Deterministic same-split partner for the ceiling control.
    partner_ids: list[list[int]] = [[] for _ in range(n)]
    for split, idxs in split_index.items():
        half = len(idxs) // 2
        for pos, i in enumerate(idxs):
            j = idxs[(pos + half) % len(idxs)]
            partner_ids[i] = list(real_ids[j])

    # Deterministic shuffled real continuation for the floor control.
    shuffled_ids: list[list[int]] = []
    for i, real in enumerate(real_ids):
        rng = np.random.default_rng(BOOTSTRAP_SEED + i)
        order = rng.permutation(len(real))
        shuffled_ids.append([real[int(j)] for j in order])

    forbidden = torch.tensor([PAD_ID, UNK_ID], device=device)

    wall_decode = time.perf_counter()
    greedy = run_greedy(
        model, samples, MAX_K, context_len, device, forbidden, args.greedy_chunk
    )
    beam = run_beam(
        model,
        samples,
        args.beam,
        MAX_K,
        context_len,
        device,
        forbidden,
        "sum",
        0.6,
        args.chunk,
    )
    wall_decode = time.perf_counter() - wall_decode

    greedy_ids = greedy["continuations"]
    beam_ids = beam["continuations"]

    judge_dirs = {
        "model_28": Path(args.judge),
        "model_8": Path(args.contrast_judge),
    }
    judge_arpa: dict[str, Path] = {}
    for tag, directory in judge_dirs.items():
        arpa = next(directory.glob("*.arpa"))
        judge_arpa[tag] = arpa

    conditions: list[dict] = []
    judge_wall: dict[str, float] = {}

    for judge_tag, arpa in judge_arpa.items():
        wall_judge = time.perf_counter()
        real_scores = score_candidates(arpa, prompts, real_ids, vocab.itos)
        partner_scores = score_candidates(arpa, prompts, partner_ids, vocab.itos)
        shuffled_scores = score_candidates(arpa, prompts, shuffled_ids, vocab.itos)
        greedy_scores = score_candidates(arpa, prompts, greedy_ids, vocab.itos)
        beam_scores = score_candidates(arpa, prompts, beam_ids, vocab.itos)
        judge_wall[judge_tag] = time.perf_counter() - wall_judge

        decoders = {"greedy": greedy_scores, "beam5": beam_scores}

        for k in ks:
            real_k = np.array([mean_prefix(s, k) for s in real_scores])
            partner_k = np.array([mean_prefix(s, k) for s in partner_scores])
            shuffled_k = np.array([mean_prefix(s, k) for s in shuffled_scores])

            ceil_wins = (real_k > partner_k).astype(np.float64)
            ceil_delta = real_k - partner_k
            floor_wins = (real_k > shuffled_k).astype(np.float64)
            floor_delta = real_k - shuffled_k

            ceiling_overall = bootstrap_pair(ceil_wins, ceil_delta, BOOTSTRAP_SEED)
            floor_overall = bootstrap_pair(floor_wins, floor_delta, BOOTSTRAP_SEED)

            for decoder, model_scores in decoders.items():
                model_k = np.array([mean_prefix(s, k) for s in model_scores])
                wins = (real_k > model_k).astype(np.float64)
                losses = (model_k > real_k).astype(np.float64)
                ties = 1.0 - wins - losses
                deltas = real_k - model_k

                overall = bootstrap_pair(wins, deltas, BOOTSTRAP_SEED)
                overall["ties_rate"] = r4(ties.mean())
                overall["model_wins_rate"] = r4(losses.mean())

                per_split: dict[str, dict] = {}
                for split in splits:
                    idxs = np.array(split_index[split], dtype=np.int64)
                    sub_wins = wins[idxs]
                    sub_delta = deltas[idxs]
                    sub = bootstrap_pair(sub_wins, sub_delta, BOOTSTRAP_SEED)
                    sub["model_wins_rate"] = r4(losses[idxs].mean())
                    sub["ties_rate"] = r4(ties[idxs].mean())
                    per_split[split] = sub

                conditions.append(
                    {
                        "judge": judge_tag,
                        "judge_arpa": str(arpa),
                        "decoder": decoder,
                        "k": k,
                        "split": "all",
                        **overall,
                        "ceiling": ceiling_overall,
                        "floor": floor_overall,
                        "per_split": per_split,
                    }
                )

    cuda_mem = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )

    payload = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "model": {
            "variant": cfg.variant_name,
            "parameters": int(count_parameters(model)),
            "vocab_size": int(vocab.vocab_size),
            "context_len": context_len,
            "decoder": {"greedy": True, "beam_width": args.beam},
        },
        "sample": {
            "rule": (
                "Eligible word-target windows drawn round-robin from the requested "
                "splits, canonical NextWordDataset order (segment order then "
                "ascending start). Kept when the target is a non-punctuation word "
                "and a full reference continuation of length 5 remains."
            ),
            "n_prompts": n,
            "splits": split_counts,
            "max_k": MAX_K,
            "seed": BOOTSTRAP_SEED,
        },
        "judge_protocol": {
            "model": "KenLM 5-gram modified Kneser-Ney ARPA",
            "context_words": ORDER_CONTEXT,
            "scored_tokens": "only the k continuation tokens, conditioned on the "
            "4-word prompt history and the already generated continuation prefix",
            "score_unit": "mean per-token log10 probability; nats = log10 * ln(10)",
            "oov": "unseen surfaces map to <unk> by KenLM; candidate ids all come "
            "from the 10,624-token vocabulary",
            "ceiling": "real continuation vs another real continuation from a "
            "different same-split position, scored under this prompt's context",
            "floor": "real continuation vs a deterministic shuffle of the same "
            "real tokens",
            "bootstrap": {
                "iterations": BOOTSTRAP_ITERS,
                "seed": BOOTSTRAP_SEED,
                "method": "percentile 2.5/97.5 on paired sample level",
            },
        },
        "timing": {
            "wall_decode_seconds": r4(wall_decode),
            "wall_judge_seconds": {k: r4(v) for k, v in judge_wall.items()},
            "cuda_max_memory_bytes": int(cuda_mem) if cuda_mem is not None else None,
            "query_exit_code_note": (
                "query.exe may exit 1 with Windows error 109 (broken pipe at stdin "
                "EOF); all per-token entries are printed before close, so this is "
                "benign and not treated as a failure."
            ),
        },
        "conditions": conditions,
    }

    out_path = Path(args.out)
    ensure_dir(out_path.parent)
    save_json(payload, out_path)
    print(f"[Save] {out_path}")
    print(f"[Result] n={n} splits={split_counts} conditions={len(conditions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
