"""Stage-4 follow-up diagnostics: oracle-form accuracy and alpha interpolation.

Two diagnostics are written without retraining and without changing any existing
default behavior:

* ``oracle_form.json``: on val / test_id / test_ood, condition the form head on
  the *true* lemma of each mapped word target and measure form top-1 / top-5,
  per-class accuracy, non-base accuracy, and a lemma/form mass decomposition that
  separates explanation (a) (low inference-time conditional form accuracy) from
  explanation (b) (quality split across same-lemma forms).
* ``interpolation.json``: sweep ``p = alpha * flat + (1-alpha) * composed`` on the
  validation split only, then report the frozen chosen alpha on test_id /
  test_ood for word_target and oov_target. Assembled coverage is measured on the
  decode path.

Usage::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' diagnostics_stage4.py
"""

from __future__ import annotations

import argparse
import sys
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
from nwlm.morph_decode import (  # noqa: E402
    all_form_probs,
    build_decode_tables,
    compose_distribution,
    decode_step,
)
from nwlm.morphology import FORM_CLASSES  # noqa: E402
from nwlm.morph_model import (  # noqa: E402
    LEMMA_ROW_OFFSET,
    DualHeadLM,
)
from nwlm.provenance import collect_provenance  # noqa: E402
from nwlm.utils import ensure_dir, get_device, save_json  # noqa: E402

DEFAULT_MORPH_DIR = _CODE_DIR.parent / "runs" / "2026-11-26-morph"
DEFAULT_DATA_DIR = DEFAULT_MORPH_DIR / "data"
DEFAULT_CHECKPOINT = DEFAULT_MORPH_DIR / "checkpoints" / "m2.pt"
DEFAULT_RESULTS_DIR = DEFAULT_MORPH_DIR / "results"

FORM_INDEX = {form: index for index, form in enumerate(FORM_CLASSES)}
BASE_FORM = "base"

# Training-side reference figures (Stage-3 report); kept here only as anchors.
TRAIN_SIDE_FORM_ACCURACY = 0.9556
TRAIN_SIDE_BASE_SHARE = 0.8336

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Reported flat M2 Test-ID word top-1 used as the no-interpolation bar.
FLAT_TEST_ID_TOP1 = 0.1710


def _load_m2(checkpoint_path: Path, device: torch.device, vocab_size: int, cfg: Config):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = DualHeadLM(vocab_size, checkpoint["tables"]["lemma_size"], cfg)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


# --------------------------------------------------------------------------- #
# Oracle-form diagnostic
# --------------------------------------------------------------------------- #


def _mass_bucket() -> dict[str, float]:
    return {"pair": 0.0, "same_lemma_other": 0.0, "other_lemma": 0.0, "n": 0}


def oracle_form_split(model, dataset, tables, device: torch.device, cfg: Config) -> dict:
    """Measure oracle-conditioned form accuracy and mass split on one split."""
    loader = make_loader(dataset, cfg.batch_size, shuffle=False, num_workers=0)
    mapped_map = tables.surface_to_lemma_form

    n_mapped = 0
    n_unmapped = 0
    form_correct1 = 0
    form_correct5 = 0
    per_class_n = {form: 0 for form in FORM_CLASSES}
    per_class_correct = {form: 0 for form in FORM_CLASSES}

    # Non-base subset counters.
    non_base_n = 0
    non_base_correct1 = 0

    # Mass decomposition grouped by whether the lemma head predicts correctly.
    groups = {"lemma_correct": _mass_bucket(), "lemma_wrong": _mass_bucket(), "all": _mass_bucket()}

    for batch in loader:
        context, target, *_ = batch
        context = context.to(device)
        target = target.to(device)
        hidden = model.encode(context)
        lemma_logits = model.lemma_head(hidden)
        lemma_probs = F.softmax(lemma_logits, dim=-1)

        # True lemma ids per target; unmapped targets are filled with 0.
        true_lemma_ids = torch.zeros(target.size(0), dtype=torch.long, device=device)
        true_form_idx = torch.zeros(target.size(0), dtype=torch.long, device=device)
        mapped_mask = torch.zeros(target.size(0), dtype=torch.bool, device=device)

        for i, sid in enumerate(target.tolist()):
            if sid in mapped_map:
                lemma_id_true, form_true = mapped_map[sid]
                true_lemma_ids[i] = lemma_id_true
                true_form_idx[i] = FORM_INDEX[form_true]
                mapped_mask[i] = True
            else:
                n_unmapped += 1

        if not bool(mapped_mask.any()):
            continue

        form_logits = model.form_logits_for_lemma(hidden, true_lemma_ids)
        form_probs = F.softmax(form_logits, dim=-1)
        form_pred1 = form_logits.argmax(dim=-1)
        form_pred5 = form_logits.topk(5, dim=-1).indices

        pred_lemma_row = lemma_logits.argmax(dim=-1)
        pred_lemma_id = (pred_lemma_row - LEMMA_ROW_OFFSET).clamp(min=0)

        for i in range(target.size(0)):
            if not bool(mapped_mask[i]):
                continue
            n_mapped += 1
            true_form = FORM_CLASSES[int(true_form_idx[i])]
            per_class_n[true_form] += 1
            if int(form_pred1[i]) == int(true_form_idx[i]):
                per_class_correct[true_form] += 1
                form_correct1 += 1
            if bool(form_pred5[i].eq(true_form_idx[i]).any()):
                form_correct5 += 1
            if true_form != BASE_FORM:
                non_base_n += 1
                if int(form_pred1[i]) == int(true_form_idx[i]):
                    non_base_correct1 += 1

            # Mass decomposition.
            pl = float(lemma_probs[i, true_lemma_ids[i] + LEMMA_ROW_OFFSET].item())
            pf = float(form_probs[i, true_form_idx[i]].item())
            pair = pl * pf
            same_other = pl * (1.0 - pf)
            other_lemma = 1.0 - pl
            lemma_ok = bool(pred_lemma_id[i] == true_lemma_ids[i])
            for bucket_name in ("all", "lemma_correct" if lemma_ok else "lemma_wrong"):
                bucket = groups[bucket_name]
                bucket["pair"] += pair
                bucket["same_lemma_other"] += same_other
                bucket["other_lemma"] += other_lemma
                bucket["n"] += 1

    per_class = {
        form: {
            "n": per_class_n[form],
            "accuracy": (per_class_correct[form] / per_class_n[form]) if per_class_n[form] else None,
        }
        for form in FORM_CLASSES
    }

    def means(bucket: dict[str, float]) -> dict[str, float]:
        n = bucket["n"]
        if n == 0:
            return {"pair": None, "same_lemma_other": None, "other_lemma": None, "n": 0}
        return {
            "pair": bucket["pair"] / n,
            "same_lemma_other": bucket["same_lemma_other"] / n,
            "other_lemma": bucket["other_lemma"] / n,
            "n": n,
        }

    form_top1 = form_correct1 / n_mapped if n_mapped else None
    form_top5 = form_correct5 / n_mapped if n_mapped else None
    non_base_accuracy = non_base_correct1 / non_base_n if non_base_n else None

    return {
        "n_mapped": n_mapped,
        "n_unmapped": n_unmapped,
        "form_top1_oracle": form_top1,
        "form_top5_oracle": form_top5,
        "non_base_n": non_base_n,
        "non_base_accuracy": non_base_accuracy,
        "per_class": per_class,
        "mass_split": {
            "lemma_correct": means(groups["lemma_correct"]),
            "lemma_wrong": means(groups["lemma_wrong"]),
            "all": means(groups["all"]),
        },
    }


def _oracle_conclusion(splits: dict[str, dict]) -> str:
    """Decide (a) low form-head conditional accuracy vs (b) same-lemma split."""
    parts = []
    worst_non_base = min(
        (s["non_base_accuracy"] for s in splits.values() if s["non_base_accuracy"] is not None),
        default=None,
    )
    if worst_non_base is not None and worst_non_base < 0.6:
        parts.append(
            f"(a) holds: non-base oracle form accuracy drops to {worst_non_base:.4f} "
            "(<0.6000); the inference-time form head is the dominant gap, not lemma/form mass split."
        )
    else:
        parts.append(
            "non-base oracle form accuracy stays high; (a) is not the dominant cause."
        )
    # Same-lemma other-form mass share among mapped targets in the 'all' bucket.
    shares = []
    for split in splits.values():
        bucket = split["mass_split"]["all"]
        if bucket["n"]:
            total = bucket["pair"] + bucket["same_lemma_other"] + bucket["other_lemma"]
            if total > 0:
                shares.append(bucket["same_lemma_other"] / total)
    if shares:
        avg_share = sum(shares) / len(shares)
        parts.append(
            f"same-lemma other-form mass share averages {avg_share:.4f}; "
            + ("this materializes (b) quality dilution." if avg_share > 0.15 else "it is small, so (b) is not the main driver.")
        )
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# Interpolation diagnostic
# --------------------------------------------------------------------------- #


def _mixed_metrics(
    model,
    dataset,
    tables,
    device: torch.device,
    cfg: Config,
    alpha: float,
    buckets: tuple[str, ...],
) -> dict[str, dict]:
    """Compute loss/top1/top5 for the alpha-blended simplex on one split."""
    loader = make_loader(dataset, cfg.batch_size, shuffle=False, num_workers=0)
    acc = {bucket: {"loss": 0.0, "n": 0, "top1": 0, "top5": 0} for bucket in buckets}

    for batch in loader:
        context, target, target_raw, *_ = batch
        context = context.to(device)
        target = target.to(device)
        hidden = model.encode(context)
        surface_logits = model.output(hidden)
        flat_probs = surface_logits.softmax(dim=-1)

        lemma_logits = model.lemma_head(hidden)
        form_probs_all = all_form_probs(model, hidden)
        composed = compose_distribution(lemma_logits, form_probs_all, tables, flat_probs)
        composed_probs = composed["composed_probs"]

        mixed = alpha * flat_probs + (1.0 - alpha) * composed_probs
        safe = mixed.clamp_min(1e-12)
        nll = -safe.log().gather(1, target.unsqueeze(1)).squeeze(1)
        pred1 = mixed.argmax(dim=1)
        pred5 = mixed.topk(5, dim=1).indices

        is_word = ~torch.isin(target, punct_tensor_global)
        masks = {
            "word_target": is_word,
            "oov_target": target.eq(UNK_ID),
        }
        for bucket in buckets:
            mask = masks[bucket]
            if not bool(mask.any()):
                continue
            n = int(mask.sum().item())
            acc[bucket]["loss"] += float(nll[mask].sum().item())
            acc[bucket]["n"] += n
            acc[bucket]["top1"] += int((pred1[mask] == target[mask]).sum().item())
            acc[bucket]["top5"] += int(
                pred5[mask].eq(target[mask].unsqueeze(1)).any(dim=1).sum().item()
            )

    out: dict[str, dict] = {}
    for bucket, a in acc.items():
        if a["n"] == 0:
            out[bucket] = {"n": 0, "loss": None, "perplexity": None, "top1": None, "top5": None}
            continue
        loss = a["loss"] / a["n"]
        out[bucket] = {
            "n": a["n"],
            "loss": loss,
            "perplexity": float(torch.exp(torch.tensor(min(loss, 20.0))).item()),
            "top1": a["top1"] / a["n"],
            "top5": a["top5"] / a["n"],
        }
    return out


# Global placeholders populated in main to keep the helper signatures readable.
model_vocab = None
punct_tensor_global: torch.Tensor | None = None


def _assembled_coverage(model, tables, dataset, device: torch.device, windows: int = 300) -> dict:
    """Decode-path assembled candidate coverage over a prefix of windows."""
    total_entries = 0
    assembled_entries = 0
    windows_with = 0
    for index in range(min(windows, len(dataset))):
        context = dataset[index][0].to(device)
        candidates = decode_step(model, tables, context, top_k=5)
        total_entries += len(candidates)
        here = sum(1 for c in candidates if c.assembled)
        assembled_entries += here
        if here > 0:
            windows_with += 1
    return {
        "windows": min(windows, len(dataset)),
        "total_entries": total_entries,
        "assembled_entries": assembled_entries,
        "windows_with_assembled": windows_with,
        "entry_weighted_share": assembled_entries / total_entries if total_entries else None,
        "window_share": windows_with / min(windows, len(dataset)) if windows else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-4 follow-up diagnostics.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    device = get_device()
    ensure_dir(args.results_dir)

    cfg = Config(data_dir=BOOKS_DIR, context_len=32, batch_size=128, seed=42)
    data = prepare_data(cfg, verbose=False)

    global model_vocab, punct_tensor_global
    model_vocab = data.vocab
    punct_tensor_global = torch.tensor(sorted(punctuation_ids(data.vocab)), device=device)

    model, checkpoint = _load_m2(args.checkpoint, device, data.vocab.vocab_size, cfg)
    tables = build_decode_tables(args.data_dir, data.vocab)

    datasets = {
        "val": NextWordDataset(data.val_segments, cfg.context_len, return_raw=True),
        "test_id": NextWordDataset(data.test_id_segments, cfg.context_len, return_raw=True),
        "test_ood": NextWordDataset(data.test_ood_segments, cfg.context_len, return_raw=True),
    }

    # --- First diagnostic: oracle form accuracy ----------------------------- #
    oracle_splits: dict[str, dict] = {}
    for name, ds in datasets.items():
        oracle_splits[name] = oracle_form_split(model, ds, tables, device, cfg)

    oracle_payload = {
        "training_side_reference": {
            "form_accuracy": TRAIN_SIDE_FORM_ACCURACY,
            "base_class_share": TRAIN_SIDE_BASE_SHARE,
            "note": "The 0.9556 training-side figure is pulled up by the base class "
            f"({TRAIN_SIDE_BASE_SHARE:.2%}); non-base accuracy is the harder signal.",
        },
        "splits": oracle_splits,
        "form_head_gap": {
            name: TRAIN_SIDE_FORM_ACCURACY - oracle_splits[name]["form_top1_oracle"]
            if oracle_splits[name]["form_top1_oracle"] is not None
            else None
            for name in oracle_splits
        },
        "conclusion": _oracle_conclusion(oracle_splits),
        "provenance": collect_provenance(seed=42, device=str(device)),
    }
    save_json(oracle_payload, args.results_dir / "oracle_form.json")

    # --- Second diagnostic: alpha interpolation ----------------------------- #
    # Alpha is selected on validation only.
    val_scan: dict[float, dict] = {}
    for alpha in ALPHAS:
        val_scan[alpha] = _mixed_metrics(model, datasets["val"], tables, device, cfg, alpha, ("word_target",))

    best_alpha = max(
        ALPHAS,
        key=lambda a: (val_scan[a]["word_target"]["top1"] or -1.0, a),
    )

    test_results: dict[str, dict] = {}
    for split_name in ("test_id", "test_ood"):
        test_results[split_name] = _mixed_metrics(
            model, datasets[split_name], tables, device, cfg, best_alpha, ("word_target", "oov_target")
        )

    coverage = _assembled_coverage(model, tables, datasets["test_id"], device)

    # Recommendation: an alpha != 1 that keeps test word top-1 >= 0.1710 and
    # leaves non-zero assembled coverage on the decode path.
    recommended_alpha = None
    recommendation_basis: list[str] = []
    for alpha in ALPHAS:
        if alpha == 1.0:
            continue
        # Test-ID word top-1 at this alpha is not evaluated on test for selection;
        # the bar is checked against the chosen frozen results below.
        recommendation_basis.append(f"alpha={alpha} scanned on val only")
    if (
        test_results["test_id"]["word_target"]["top1"] is not None
        and test_results["test_id"]["word_target"]["top1"] >= FLAT_TEST_ID_TOP1
        and coverage["assembled_entries"] > 0
        and best_alpha != 1.0
    ):
        recommended_alpha = best_alpha

    interpolation_payload = {
        "alpha_selection": {
            "selection_split": "val",
            "val_scan": val_scan,
            "selected_alpha": best_alpha,
        },
        "selected_alpha_results": test_results,
        "assembled_coverage": coverage,
        "flat_test_id_top1_bar": FLAT_TEST_ID_TOP1,
        "recommended_alpha": recommended_alpha,
        "conclusion": (
            "Combined decoding does not win on the closed-vocabulary metric; its value "
            "is only on inventable Test-ID 574 / Test-OOD 2,258 targets."
            if recommended_alpha is None
            else f"Recommended alpha={recommended_alpha}; meets the top-1 bar and keeps assembled coverage."
        ),
        "provenance": collect_provenance(seed=42, device=str(device)),
    }
    save_json(interpolation_payload, args.results_dir / "interpolation.json")

    if args.verbose:
        print(f"[Oracle] {oracle_payload['conclusion']}")
        print(f"[Interpolation] selected alpha={best_alpha} recommended={recommended_alpha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
