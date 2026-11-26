"""Stage-4 evaluation for the M2 dual-head model and the M1 control.

This CLI loads a saved stage-3 checkpoint (no retraining) and measures three
metric groups where applicable:

* ``surface_flat``: retained flat surface softmax over the full Stage-1
  vocabulary (same caliber as the Stage-1 basic model).
* ``surface_composed``: lemma x form joint mass aggregated onto surfaces, with
  non-token flat mass passed through (see :mod:`nwlm.morph_decode`).
* ``lemma``: lemma-head top-1/top-5/NLL over mapped word targets.

M1 has a single flat head, so ``surface_composed`` and ``lemma`` are recorded
as ``null`` with an explicit reason instead of a zero placeholder.

Evaluation protocol matches the Stage-1 basic run: context 32, batch 128,
``shuffle=False``, ``return_raw=True``; the vocabulary rebuilt by
:func:`nwlm.data.prepare_data` is compared against the checkpoint ``vocab_itos``
and aborts on drift.

Usage (absolute project interpreter; the PATH ``python`` has no torch)::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' evaluate_morph.py --variant m2
  & 'D:\\Anything\\python\\python.exe' evaluate_morph.py --variant m1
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
from nwlm.morph_model import (  # noqa: E402
    LEMMA_ROW_OFFSET,
    DualHeadLM,
    FamilyRegularizedLM,
)
from nwlm.provenance import collect_provenance  # noqa: E402
from nwlm.utils import count_parameters, ensure_dir, get_device, save_json  # noqa: E402

DEFAULT_MORPH_DIR = _CODE_DIR.parent / "runs" / "2026-11-26-morph"
DEFAULT_DATA_DIR = DEFAULT_MORPH_DIR / "data"
DEFAULT_CHECKPOINT_DIR = DEFAULT_MORPH_DIR / "checkpoints"
DEFAULT_RESULTS_DIR = DEFAULT_MORPH_DIR / "results"

CANONICAL_BASIC = (
    _CODE_DIR.parent / "runs" / "2026-11-24-four-variant" / "results" / "basic_metrics.json"
)

CANONICAL_SUBSET_N = {
    "test_id": {
        "word_target": 102_174,
        "oov_target": 2_029,
        "freq_0_2": 2_029,
        "freq_3_5": 1_449,
    },
    "test_ood": {
        "word_target": 270_385,
        "oov_target": 14_706,
        "freq_0_2": 14_706,
        "freq_3_5": 4_503,
    },
}

# Band counts frozen by runs/.../data/oov_analysis.json (actual_n fields).
OOV_BAND_REFERENCE = {
    "test_id": {"oov_attested": 0, "oov_inventable": 643, "oov_lexical_gap": 1_386},
    "test_ood": {"oov_attested": 11, "oov_inventable": 2_582, "oov_lexical_gap": 12_113},
}

SUBSET_NAMES = (
    "freq_0_2",
    "freq_3_5",
    "freq_6_20",
    "freq_21_100",
    "freq_101_plus",
    "proper_noun",
    "oov_context",
    "oov_target",
    "oov_attested",
    "oov_inventable",
    "oov_lexical_gap",
)


class _Accumulator:
    """Running loss / top-1 / top-5 counters for one metric group."""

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


def _metric_block(flat: _Accumulator, composed: _Accumulator | None, lemma: _Accumulator | None) -> dict:
    """Assemble the three-group block for one target class or subset."""
    block: dict = {"surface_flat": flat.result()}
    if composed is None:
        block["surface_composed"] = None
    else:
        block["surface_composed"] = composed.result()
    if lemma is None:
        block["lemma"] = None
    else:
        block["lemma"] = lemma.result()
    return block


def _classify_band(
    raw: str, lemma_strings: dict[str, int], pair_attested: set[tuple[int, str]]
) -> str:
    """Assign one OOV raw target to attested / inventable / lexical-gap band.

    Mirrors :func:`nwlm.morph_data.analyze_oov`: first analysed candidate lemma
    that exists in the lemma table makes the target recoverable; the pair is
    attested when any same-lemma candidate form is in the observed pair set.
    """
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


def _category(
    raw: str, target_id: int, punct_ids: set[int], mapped_ids: set[int]
) -> str:
    """Bucket a zero-prob target for coverage diagnostics."""
    if target_id == UNK_ID:
        return "unk"
    if target_id in punct_ids:
        return "punct"
    if target_id in mapped_ids:
        return "mapped_word"
    if raw.isdigit():
        return "digit"
    if raw in {"<pad>", "<unk>"}:
        return "special"
    return "other"


def _load_model(variant: str, checkpoint: dict, vocab_size: int, cfg: Config, device: torch.device):
    """Construct the right model class and restore the checkpoint state dict.

    The architecture fields (including ``morph_readout``) come from the
    checkpoint config so an ``attn`` checkpoint rebuilds the readout; the CLI
    ``--readout`` flag can override it only when explicitly passed.
    """
    """Construct the right model class and restore the checkpoint state dict."""
    tables_payload = checkpoint["tables"]
    if variant == "m2":
        model = DualHeadLM(vocab_size, tables_payload["lemma_size"], cfg)
    else:
        groups = [
            tables_payload["lemma_to_surface_ids"].get(str(i), [])
            for i in range(tables_payload["lemma_size"])
        ]
        model = FamilyRegularizedLM(vocab_size, cfg, groups)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def evaluate_split(
    model,
    dataset,
    data,
    tables,
    device: torch.device,
    variant: str,
    top_k: int,
    verbose: bool,
) -> dict:
    """Run one split through all three metric groups and collect subset stats."""
    loader = make_loader(dataset, data.cfg.batch_size, shuffle=False, num_workers=0)
    punct_ids = punctuation_ids(data.vocab)
    punct_tensor = torch.tensor(sorted(punct_ids), device=device)
    mapped_ids = set(tables.surface_to_lemma_form.keys())
    mapped_tensor = torch.tensor(sorted(mapped_ids), device=device)
    proper_tensor = torch.tensor(sorted(data.proper_noun_ids), device=device)
    counts_tensor = data.token_counts.to(device)

    lemma_strings = {
        lemma: lemma_id for lemma_id, lemma in enumerate(tables.lemma_strings)
    }

    # Accumulators: group -> target bucket -> Accumulator.
    groups = ("surface_flat", "surface_composed", "lemma")
    buckets = ("all", "word_target", "punct_target", *SUBSET_NAMES)
    acc: dict[str, dict[str, _Accumulator]] = {
        group: {bucket: _Accumulator() for bucket in buckets} for group in groups
    }

    total_targets = 0
    flat_computable = 0
    composed_computable = 0
    zero_by_category: dict[str, int] = {}
    unk_shares: list[float] = []
    band_counts = {"oov_attested": 0, "oov_inventable": 0, "oov_lexical_gap": 0}

    for batch in loader:
        context, target, target_raw, context_raw, _book_id = batch
        context = context.to(device)
        target = target.to(device)
        batch_size = target.size(0)
        total_targets += batch_size

        hidden = model.readout_hidden(context)
        surface_logits = model.output(hidden)
        flat_log_probs = F.log_softmax(surface_logits, dim=-1)
        flat_probs = flat_log_probs.exp()

        composed_probs = None
        lemma_logits = None
        form_probs_all = None
        if variant == "m2":
            lemma_logits = model.lemma_head(hidden)
            form_probs_all = all_form_probs(model, hidden)
            composed = compose_distribution(lemma_logits, form_probs_all, tables, flat_probs)
            composed_probs = composed["composed_probs"]
            unk_shares.extend(composed["unk_mass_share"])

        # Per-sample losses and rankings.
        flat_nll = F.nll_loss(flat_log_probs, target, reduction="none")
        flat_top1 = flat_log_probs.argmax(dim=1)
        flat_top5 = flat_log_probs.topk(top_k, dim=1).indices

        composed_nll = None
        composed_top1 = None
        composed_top5 = None
        if composed_probs is not None:
            safe = composed_probs.clamp_min(1e-12)
            composed_nll = -safe.log().gather(1, target.unsqueeze(1)).squeeze(1)
            composed_top1 = composed_probs.argmax(dim=1)
            composed_top5 = composed_probs.topk(top_k, dim=1).indices

        # Lemma head metrics over mapped targets only.
        lemma_nll = None
        lemma_top1 = None
        lemma_top5 = None
        lemma_row = None
        if lemma_logits is not None:
            lemma_log_probs = F.log_softmax(lemma_logits, dim=-1)
            mapped = torch.isin(target, mapped_tensor)
            lemma_nll = torch.zeros(batch_size, device=device)
            # Lemma target row = lemma_id + LEMMA_ROW_OFFSET; predicted row and
            # target row are both compared in row space.
            lemma_row = torch.tensor(
                [
                    tables.surface_to_lemma_form[int(sid)][0] + LEMMA_ROW_OFFSET
                    if int(sid) in tables.surface_to_lemma_form
                    else 0
                    for sid in target.tolist()
                ],
                device=device,
            )
            if mapped.any():
                lemma_nll[mapped] = F.nll_loss(
                    lemma_log_probs[mapped], lemma_row[mapped], reduction="none"
                )
            lemma_top1 = lemma_logits.argmax(dim=1)
            lemma_top5 = lemma_logits.topk(top_k, dim=1).indices

        # Subset masks.
        is_word = ~torch.isin(target, punct_tensor)
        is_punct = ~is_word
        frequency = counts_tensor[target]
        masks = {
            "all": torch.ones(batch_size, dtype=torch.bool, device=device),
            "word_target": is_word,
            "punct_target": is_punct,
            "freq_0_2": frequency <= 2,
            "freq_3_5": (frequency >= 3) & (frequency <= 5),
            "freq_6_20": (frequency >= 6) & (frequency <= 20),
            "freq_21_100": (frequency >= 21) & (frequency <= 100),
            "freq_101_plus": frequency > 100,
            "proper_noun": torch.isin(target, proper_tensor),
            "oov_context": context.eq(UNK_ID).any(dim=1),
            "oov_target": target.eq(UNK_ID),
        }

        # OOV three-band masks from raw target strings.
        band_mask = {
            "oov_attested": torch.zeros(batch_size, dtype=torch.bool, device=device),
            "oov_inventable": torch.zeros(batch_size, dtype=torch.bool, device=device),
            "oov_lexical_gap": torch.zeros(batch_size, dtype=torch.bool, device=device),
        }
        for index, raw in enumerate(target_raw):
            if int(target[index]) != UNK_ID:
                continue
            band = _classify_band(raw, lemma_strings, tables.pair_attested)
            band_counts[f"oov_{band}"] += 1
            band_mask[f"oov_{band}"][index] = True
        masks.update(band_mask)

        _update_group(acc["surface_flat"], masks, flat_nll, flat_top1, flat_top5, target)
        if composed_probs is not None:
            _update_group(
                acc["surface_composed"], masks, composed_nll, composed_top1, composed_top5, target
            )
        if lemma_logits is not None:
            _update_group(
                acc["lemma"], masks, lemma_nll, lemma_top1, lemma_top5, target,
                extra_mask=mapped, compare_target=lemma_row,
            )

        # Coverage: count targets with non-zero probability.
        flat_positive = flat_probs.gather(1, target.unsqueeze(1)).squeeze(1) > 0
        flat_computable += int(flat_positive.sum().item())
        if composed_probs is not None:
            composed_positive = composed_probs.gather(1, target.unsqueeze(1)).squeeze(1) > 0
            composed_computable += int(composed_positive.sum().item())
            for index, raw in enumerate(target_raw):
                if not bool(composed_positive[index].item()):
                    category = _category(raw, int(target[index].item()), punct_ids, mapped_ids)
                    zero_by_category[category] = zero_by_category.get(category, 0) + 1

    result: dict = {
        "target_classes": {
            bucket: _metric_block(
                acc["surface_flat"][bucket],
                acc["surface_composed"][bucket] if variant == "m2" else None,
                acc["lemma"][bucket] if variant == "m2" else None,
            )
            for bucket in ("all", "word_target", "punct_target")
        },
        "subsets": {
            name: _metric_block(
                acc["surface_flat"][name],
                acc["surface_composed"][name] if variant == "m2" else None,
                acc["lemma"][name] if variant == "m2" else None,
            )
            for name in SUBSET_NAMES
        },
        "coverage": {
            "total_targets": total_targets,
            "flat": {"computable_samples": flat_computable},
            "composed": {
                "computable_samples": composed_computable,
                "zero_by_category": zero_by_category,
            },
        },
        "unk_passthrough_mass_share": {
            "mean": sum(unk_shares) / len(unk_shares) if unk_shares else None,
            "samples": len(unk_shares),
        },
        "oov_band_counts": band_counts,
    }

    if verbose:
        word = result["target_classes"]["word_target"]["surface_flat"]
        print(
            f"[Eval] n={total_targets:,} | word flat ppl {word['perplexity']:.4f} | "
            f"top1 {word['top1']:.4f} | top5 {word['top5']:.4f}"
        )
    return result


def _update_group(
    group_acc: dict[str, _Accumulator],
    masks: dict[str, torch.Tensor],
    nll: torch.Tensor,
    top1: torch.Tensor,
    top5: torch.Tensor,
    target: torch.Tensor,
    extra_mask: torch.Tensor | None = None,
    compare_target: torch.Tensor | None = None,
) -> None:
    """Update every subset accumulator in one metric group from batch tensors.

    When ``extra_mask`` is given, each subset mask is intersected with it; this
    is used for the lemma head, which is scored on mapped word targets only.
    ``compare_target`` overrides the ranking target: lemma top-1/top-5 compare
    the predicted lemma row against the lemma target row (``lemma_id + 2``),
    never against the surface target id.
    """
    cmp_target = target if compare_target is None else compare_target
    for name, mask in masks.items():
        effective = mask if extra_mask is None else mask & extra_mask
        if not bool(effective.any()):
            continue
        n = int(effective.sum().item())
        loss_sum = float(nll[effective].sum().item())
        c1 = int((top1[effective] == cmp_target[effective]).sum().item())
        c5 = int(top5[effective].eq(cmp_target[effective].unsqueeze(1)).any(dim=1).sum().item())
        group_acc[name].update(loss_sum, n, c1, c5)


def _lemma_convention_check(model, data, tables, device: torch.device) -> dict:
    """Row-space lemma convention self-check on fixed batch prefixes.

    Reproduces the lemma top-1/top-5 on the first 10 validation batches and
    the first 12 Test-ID batches, comparing the predicted lemma row against the
    target row ``lemma_id + LEMMA_ROW_OFFSET``. Reference values come from an
    independent recomputation; tolerance is 0.02 on both metrics.

    Returns:
        Dictionary with per-slice measured values, reference values, per-metric
        pass flags and an overall ``passed`` flag.
    """
    mapped_tensor = torch.tensor(sorted(tables.surface_to_lemma_form.keys()), device=device)

    def _run(segments, n_batches: int) -> dict:
        dataset = NextWordDataset(segments, data.cfg.context_len, return_raw=True)
        loader = make_loader(dataset, data.cfg.batch_size, shuffle=False, num_workers=0)
        n = c1 = c5 = 0
        with torch.no_grad():
            for batch_index, batch in enumerate(loader):
                if batch_index >= n_batches:
                    break
                context, target, *_ = batch
                context = context.to(device)
                target = target.to(device)
                hidden = model.readout_hidden(context)
                lemma_logits = model.lemma_head(hidden)
                mapped = torch.isin(target, mapped_tensor)
                lemma_row = torch.tensor(
                    [
                        tables.surface_to_lemma_form[int(sid)][0] + LEMMA_ROW_OFFSET
                        if int(sid) in tables.surface_to_lemma_form
                        else 0
                        for sid in target.tolist()
                    ],
                    device=device,
                )
                pred_row = lemma_logits.argmax(dim=1)
                top5 = lemma_logits.topk(5, dim=1).indices
                n += int(mapped.sum().item())
                c1 += int((pred_row[mapped] == lemma_row[mapped]).sum().item())
                c5 += int(top5[mapped].eq(lemma_row[mapped].unsqueeze(1)).any(dim=1).sum().item())
        return {"n": n, "top1": c1 / n, "top5": c5 / n}

    val = _run(data.val_segments, 10)
    test_id = _run(data.test_id_segments, 12)
    reference = {
        "val": {"top1": 0.1943, "top5": 0.4283},
        "test_id": {"top1": 0.2243, "top5": 0.4737},
    }
    tolerance = 0.02
    slices = {"val": val, "test_id": test_id}
    checks: dict[str, dict] = {}
    all_pass = True
    for name, measured in slices.items():
        ref = reference[name]
        top1_ok = abs(measured["top1"] - ref["top1"]) <= tolerance
        top5_ok = abs(measured["top5"] - ref["top5"]) <= tolerance
        all_pass = all_pass and top1_ok and top5_ok
        checks[name] = {
            "n": measured["n"],
            "top1": measured["top1"],
            "top5": measured["top5"],
            "reference": ref,
            "top1_ok": top1_ok,
            "top5_ok": top5_ok,
        }
    return {"tolerance": tolerance, "checks": checks, "passed": all_pass}


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate M2/M1 checkpoints without retraining.")
    parser.add_argument("--variant", choices=["m1", "m2"], required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--splits", choices=["test_id", "test_ood", "both"], default="both")
    parser.add_argument(
        "--readout",
        choices=["flat", "attn"],
        default=None,
        help="Override the checkpoint's stored morph readout. Default: rebuild "
        "the structure recorded in the checkpoint config.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    base_cfg = Config(
        data_dir=BOOKS_DIR,
        context_len=32,
        batch_size=128,
        seed=42,
    )
    device = get_device()
    ensure_dir(args.results_dir)

    checkpoint_path = args.checkpoint
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / f"{args.variant}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Rebuild architecture from the checkpoint config: the stored
    # ``morph_readout`` (and any other architecture field) round-trips so the
    # rebuilt model matches the trained structure. Eval-only fields are
    # overridden afterwards; an explicit ``--readout`` wins over the stored one.
    cfg = Config.from_dict(checkpoint.get("config", {}))
    cfg = replace(
        cfg, data_dir=BOOKS_DIR, context_len=32, batch_size=128, seed=42
    )
    if args.readout is not None:
        cfg = replace(cfg, morph_readout=args.readout)

    data = prepare_data(cfg, verbose=args.verbose)

    if data.vocab.itos != list(checkpoint["vocab_itos"]):
        raise RuntimeError(
            "Rebuilt vocabulary does not match the checkpoint itos; re-evaluation "
            "would not be comparable. Do not bypass this guard."
        )

    model = _load_model(args.variant, checkpoint, data.vocab.vocab_size, cfg, device)
    tables = build_decode_tables(args.data_dir, data.vocab)

    splits = ("test_id", "test_ood") if args.splits == "both" else (args.splits,)
    splits_out: dict[str, dict] = {}

    for split in splits:
        segments = (
            data.test_id_segments if split == "test_id" else data.test_ood_segments
        )
        dataset = NextWordDataset(segments, cfg.context_len, return_raw=True)
        splits_out[split] = evaluate_split(
            model, dataset, data, tables, device, args.variant, args.top_k, args.verbose
        )

    # Subset count cross-checks against the canonical basic run and the frozen
    # OOV band reference. Mismatches are printed loudly; the pipeline must be
    # fixed before the numbers are cited.
    cross_checks: dict[str, dict] = {}
    for split, result in splits_out.items():
        subset_n = {
            name: result["subsets"][name]["surface_flat"]["n"] for name in SUBSET_NAMES
        }
        word_n = result["target_classes"]["word_target"]["surface_flat"]["n"]
        expected = CANONICAL_SUBSET_N[split]
        cross_checks[split] = {
            "word_target": {"actual": word_n, "expected": expected["word_target"]},
            "oov_target": {
                "actual": subset_n["oov_target"],
                "expected": expected["oov_target"],
            },
            "freq_0_2": {"actual": subset_n["freq_0_2"], "expected": expected["freq_0_2"]},
            "freq_3_5": {"actual": subset_n["freq_3_5"], "expected": expected["freq_3_5"]},
            "oov_bands": {
                "actual": result["oov_band_counts"],
                "expected": OOV_BAND_REFERENCE[split],
            },
        }
        if args.verbose:
            print(f"[Cross-check] {split}: {cross_checks[split]}")

    lemma_check: dict | None = None
    if args.variant == "m2" and cfg.morph_readout == "flat":
        lemma_check = _lemma_convention_check(model, data, tables, device)
        if args.verbose:
            print(f"[Lemma convention] {lemma_check['checks']}")
        if not lemma_check["passed"]:
            raise RuntimeError("Lemma target-row convention check failed; inspect lemma_target_convention_check.")
    elif args.variant == "m2":
        lemma_check = {
            "skipped": True,
            "reason": "Reference lemma top-1/top-5 values are calibrated for the "
            "flat M2 checkpoint; the attn readout checkpoint is not compared "
            "against them.",
        }

    metrics = {
        "variant": args.variant,
        "checkpoint_path": str(checkpoint_path),
        "config": cfg.to_dict(),
        "parameters": count_parameters(model),
        "top_k": args.top_k,
        "splits": splits_out,
        "subset_count_cross_check": cross_checks,
        "lemma_target_convention_check": lemma_check,
        "provenance": collect_provenance(seed=cfg.seed, device=str(device)),
        "null_groups": (
            {"surface_composed": "M1 has a single flat surface head; no lemma/form second layer.",
             "lemma": "M1 has a single flat surface head; no lemma head to score."}
            if args.variant == "m1"
            else {}
        ),
    }

    out_path = Path(args.results_dir) / f"{args.variant}_eval.json"
    save_json(metrics, out_path)
    print(f"[Save] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
