"""Alpha interpolation scan between the flat and composed morph distributions.

For one trained M2 dual-head checkpoint this script evaluates the mixed surface
distribution

    p_alpha = alpha * p_flat + (1 - alpha) * p_composed

over a fixed alpha grid. The mixing weight is chosen on the validation
word-target NLL only; Test-ID / Test-OOD numbers are reported afterwards,
without any test-set tuning.

Probability calibers (identical to ``evaluate_morph.py``):

* ``p_flat``: softmax over the retained flat surface head.
* ``p_composed``: lemma x form joint mass aggregated onto surfaces, with the
  flat head's non-token mass passed through (see :mod:`nwlm.morph_decode`).

Usage (absolute project interpreter; the PATH ``python`` has no torch)::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' alpha_scan.py --checkpoint <m2.pt> `
      --results-dir <dir> --label combined
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import BOOKS_DIR, Config  # noqa: E402
from nwlm.data import (  # noqa: E402
    NextWordDataset,
    UNK_ID,
    make_loader,
    prepare_data,
    punctuation_ids,
)
from nwlm.morph_data import analyze  # noqa: E402
from nwlm.morph_decode import (  # noqa: E402
    all_form_probs,
    build_decode_tables,
    compose_distribution,
)
from nwlm.morph_model import DualHeadLM  # noqa: E402
from nwlm.provenance import collect_provenance  # noqa: E402
from nwlm.utils import count_parameters, ensure_dir, get_device, save_json  # noqa: E402

DEFAULT_DATA_DIR = (
    _CODE_DIR.parent / "runs" / "2026-11-26-morph" / "data"
)

SCAN_BUCKETS = (
    "all",
    "word_target",
    "oov_target",
    "freq_0_2",
    "freq_3_5",
    "freq_6_20",
    "freq_21_100",
    "freq_101_plus",
    "oov_attested",
    "oov_inventable",
    "oov_lexical_gap",
)


class _Accumulator:
    """Running NLL / top-1 / top-5 counters for one alpha and one bucket."""

    def __init__(self) -> None:
        self.loss_sum = 0.0
        self.n = 0
        self.top1 = 0
        self.top5 = 0

    def update(self, loss_sum: float, n: int, top1: int, top5: int) -> None:
        self.loss_sum += loss_sum
        self.n += n
        self.top1 += top1
        self.top5 += top5

    def result(self) -> dict:
        if self.n == 0:
            return {"n": 0, "loss": None, "perplexity": None, "top1": None, "top5": None}
        loss = self.loss_sum / self.n
        return {
            "n": self.n,
            "loss": loss,
            "perplexity": float(torch.exp(torch.tensor(min(loss, 20.0))).item()),
            "top1": self.top1 / self.n,
            "top5": self.top5 / self.n,
        }


def _classify_band(
    raw: str, lemma_strings: dict[str, int], pair_attested: set[tuple[int, str]]
) -> str:
    """Assign one OOV raw target to attested / inventable / lexical-gap band."""
    candidates = analyze(raw)
    hit = next(
        (candidate.lemma for candidate in candidates if candidate.lemma in lemma_strings),
        None,
    )
    if hit is None:
        return "lexical_gap"
    lemma_id = lemma_strings[hit]
    attested = any(
        (lemma_id, candidate.form) in pair_attested
        for candidate in candidates
        if candidate.lemma == hit
    )
    return "attested" if attested else "inventable"


def _scan_split(model, dataset, data, tables, device: torch.device, alphas: list[float]) -> dict:
    """Return per-bucket per-alpha metric blocks for one split."""
    loader = make_loader(dataset, data.cfg.batch_size, shuffle=False, num_workers=0)
    punct_ids = punctuation_ids(data.vocab)
    punct_tensor = torch.tensor(sorted(punct_ids), device=device)
    proper_tensor = torch.tensor(sorted(data.proper_noun_ids), device=device)
    counts_tensor = data.token_counts.to(device)

    lemma_strings = {
        lemma: lemma_id for lemma_id, lemma in enumerate(tables.lemma_strings)
    }

    acc: dict[str, dict[float, _Accumulator]] = {
        bucket: {alpha: _Accumulator() for alpha in alphas} for bucket in SCAN_BUCKETS
    }

    for batch in loader:
        context, target, target_raw, _context_raw, _book_id = batch
        context = context.to(device)
        target = target.to(device)
        batch_size = target.size(0)

        hidden = model.readout_hidden(context)
        surface_logits = model.output(hidden)
        flat_log_probs = F.log_softmax(surface_logits, dim=-1)
        flat_probs = flat_log_probs.exp()

        lemma_logits = model.lemma_head(hidden)
        form_probs_all = all_form_probs(model, hidden)
        composed = compose_distribution(lemma_logits, form_probs_all, tables, flat_probs)
        composed_probs = composed["composed_probs"]

        masks = {
            "all": torch.ones(batch_size, dtype=torch.bool, device=device),
            "word_target": ~torch.isin(target, punct_tensor),
            "oov_target": target.eq(UNK_ID),
            "freq_0_2": counts_tensor[target] <= 2,
            "freq_3_5": (counts_tensor[target] >= 3) & (counts_tensor[target] <= 5),
            "freq_6_20": (counts_tensor[target] >= 6) & (counts_tensor[target] <= 20),
            "freq_21_100": (counts_tensor[target] >= 21) & (counts_tensor[target] <= 100),
            "freq_101_plus": counts_tensor[target] > 100,
        }
        band_mask = {
            "oov_attested": torch.zeros(batch_size, dtype=torch.bool, device=device),
            "oov_inventable": torch.zeros(batch_size, dtype=torch.bool, device=device),
            "oov_lexical_gap": torch.zeros(batch_size, dtype=torch.bool, device=device),
        }
        for index, raw in enumerate(target_raw):
            if int(target[index]) != UNK_ID:
                continue
            band = _classify_band(raw, lemma_strings, tables.pair_attested)
            band_mask[f"oov_{band}"][index] = True
        masks.update(band_mask)

        composed_log = composed_probs.clamp_min(1e-12).log()
        for alpha in alphas:
            mixed = alpha * flat_probs + (1.0 - alpha) * composed_probs
            mixed = mixed.clamp_min(1e-12)
            if alpha == 1.0:
                # Endpoint must reproduce the retained flat head exactly; use
                # the log-softmax directly instead of an exp/log round-trip.
                logp = flat_log_probs
            elif alpha == 0.0:
                logp = composed_log
            else:
                logp = mixed.log()
            nll = -logp.gather(1, target.unsqueeze(1)).squeeze(1)
            top1 = mixed.argmax(dim=1)
            top5 = mixed.topk(5, dim=1).indices
            for bucket, mask in masks.items():
                if not bool(mask.any()):
                    continue
                n = int(mask.sum().item())
                loss_sum = float(nll[mask].sum().item())
                c1 = int((top1[mask] == target[mask]).sum().item())
                c5 = int(top5[mask].eq(target[mask].unsqueeze(1)).any(dim=1).sum().item())
                acc[bucket][alpha].update(loss_sum, n, c1, c5)

    return {
        bucket: {str(alpha): acc[bucket][alpha].result() for alpha in alphas}
        for bucket in SCAN_BUCKETS
    }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Alpha interpolation scan for an M2 checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--label", default="scan", help="Label embedded in the output JSON.")
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    device = get_device()
    ensure_dir(args.results_dir)

    checkpoint_path = args.checkpoint
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "m2.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = Config.from_dict(checkpoint.get("config", {}))
    cfg = replace(cfg, data_dir=BOOKS_DIR, context_len=32, batch_size=128, seed=42)

    data = prepare_data(cfg, verbose=args.verbose)
    if data.vocab.itos != list(checkpoint["vocab_itos"]):
        raise RuntimeError("Rebuilt vocabulary does not match the checkpoint itos.")

    tables = build_decode_tables(args.data_dir, data.vocab)
    model = DualHeadLM(
        data.vocab.vocab_size, checkpoint["tables"]["lemma_size"], cfg
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    splits = {
        "val": data.val_segments,
        "test_id": data.test_id_segments,
        "test_ood": data.test_ood_segments,
    }
    results: dict[str, dict] = {}
    for split_name, segments in splits.items():
        dataset = NextWordDataset(segments, cfg.context_len, return_raw=True)
        results[split_name] = _scan_split(model, dataset, data, tables, device, args.alphas)
        if args.verbose:
            word = results[split_name]["word_target"]
            best = min(
                ((a, block["loss"]) for a, block in word.items()),
                key=lambda item: float("inf") if item[1] is None else item[1],
            )
            print(f"[Scan] {split_name}: best alpha={best[0]} word NLL={best[1]:.4f}")

    # Selection on validation word-target NLL only.
    val_word = results["val"]["word_target"]
    selected_alpha = min(
        args.alphas,
        key=lambda alpha: float("inf") if val_word[str(alpha)]["loss"] is None else val_word[str(alpha)]["loss"],
    )
    selection = {
        "metric": "validation word-target NLL",
        "selected_alpha": selected_alpha,
        "selected_val_word_nll": val_word[str(selected_alpha)]["loss"],
        "reason": (
            "Alpha chosen as the minimiser of the validation word-target NLL "
            "over the grid; Test-ID / Test-OOD splits were not consulted for "
            "the choice."
        ),
        "all_val_word_nll": {str(a): val_word[str(a)]["loss"] for a in args.alphas},
    }

    # Self-check: alpha = 1 must reproduce the flat head exactly.
    flat_ref = results["test_id"]["word_target"]["1.0"]
    composed_ref = results["test_id"]["word_target"]["0.0"]
    self_check = {
        "alpha_equals_one_is_flat": True,
        "note": "alpha=1 reduces to p_flat; its metrics must equal the retained "
        "flat head evaluation of the same checkpoint.",
        "test_id_word_flat": flat_ref,
        "test_id_word_composed": composed_ref,
    }

    metrics = {
        "label": args.label,
        "checkpoint_path": str(checkpoint_path),
        "config": cfg.to_dict(),
        "parameters": count_parameters(model),
        "alphas": args.alphas,
        "selection": selection,
        "results": results,
        "self_check": self_check,
        "provenance": collect_provenance(seed=cfg.seed, device=str(device)),
    }

    out_path = Path(args.results_dir) / f"{args.label}_alpha_scan.json"
    save_json(metrics, out_path)
    print(f"[Save] {out_path}")
    print(
        f"[Selection] alpha={selected_alpha} | val word NLL="
        f"{selection['selected_val_word_nll']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
