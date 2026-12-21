"""P1 follow-up: diagnose why the morph assembly branch is decision-dead.

Inference-only offline analysis on the same 1,000 Test-ID windows used by
``redecode_morph_assembly.py``. No training, no GPU, no writes to the legacy
run directory. This script adds no new library code; it only reads the frozen
checkpoint and tables and writes diagnostic artifacts under the redecode run
directory.

Diagnostic blocks:

1. Closure coverage: fraction of targets (token-level and word-target level)
   that fall inside the new POS-conditioned closure.
2. NLL decomposition: split the old -> new mean-NLL worsening into
   outside-closure "true target zeroed" mass and inside-closure redistribution.
3. Attested-pair rule coverage: how many table pairs the rule engine can
   reproduce, with missed examples.
4. Head sharpness: lemma / form softmax entropy and top-1 accuracy on mapped
   targets, teacher-conditioned and predicted-lemma conditioned.
5. Perfect-head upper bound: the assembled-share ceiling the multiply path
   could reach even with flawless lemma and form heads.

Usage::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' diagnose_dead_branch.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import BOOKS_DIR, Config  # noqa: E402
from nwlm.data import (  # noqa: E402
    NextWordDataset,
    UNK_ID,
    punctuation_ids,
    prepare_data,
)
from nwlm.morph_assembly import (  # noqa: E402
    all_form_logits,
    compose_distribution_logit_add,
    resolve_closure,
)
from nwlm.morph_decode import (  # noqa: E402
    all_form_probs,
    build_decode_tables,
    compose_distribution,
)
from nwlm.morph_model import FORM_INDEX, LEMMA_ROW_OFFSET, DualHeadLM  # noqa: E402
from nwlm.morphology import FORM_CLASSES, realize  # noqa: E402
from nwlm.utils import ensure_dir, save_json  # noqa: E402

REPO_ROOT = _CODE_DIR.parent
DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "2026-12-02-morph-assembly-redecode"
DEFAULT_CHECKPOINT = REPO_ROOT / "runs" / "2026-11-26-morph" / "checkpoints" / "m2.pt"
DEFAULT_DATA_DIR = REPO_ROOT / "runs" / "2026-11-26-morph" / "data"

BATCH_SIZE = 64
EPS = 1e-12


def _round4(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 4)


def _ppl(mean_loss: float) -> float:
    return float(torch.exp(torch.tensor(min(mean_loss, 20.0))).item())


def _entropy(probs: torch.Tensor) -> torch.Tensor:
    return -(probs * probs.clamp_min(EPS).log()).sum(dim=-1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dead-branch diagnosis for morph assembly.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--windows", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args(argv)

    device = torch.device("cpu")
    torch.set_grad_enabled(False)

    results_dir = ensure_dir(args.run_dir / "results")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config(data_dir=BOOKS_DIR, context_len=32, batch_size=args.batch_size, seed=42)
    data = prepare_data(cfg, verbose=False)
    if data.vocab.itos != list(checkpoint["vocab_itos"]):
        raise RuntimeError("Rebuilt vocabulary does not match the checkpoint itos.")

    model = DualHeadLM(
        data.vocab.vocab_size, checkpoint["tables"]["lemma_size"], cfg
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    tables = build_decode_tables(args.data_dir, data.vocab)
    closure = resolve_closure(tables)
    closure_set = set(closure.closure_sids.tolist())

    dataset = NextWordDataset(data.test_id_segments, cfg.context_len, return_raw=True)
    window_count = min(args.windows, len(dataset))
    indices = list(range(window_count))

    punct_ids = punctuation_ids(data.vocab)
    punct_tensor = torch.tensor(sorted(punct_ids), dtype=torch.long)
    counts = data.token_counts

    # Per-surface lemma / form target arrays for mapped targets.
    lemma_target_arr = torch.full((data.vocab.vocab_size,), -1, dtype=torch.long)
    form_target_arr = torch.full((data.vocab.vocab_size,), -1, dtype=torch.long)
    for sid, (lemma_id, form) in tables.surface_to_lemma_form.items():
        lemma_target_arr[sid] = lemma_id
        form_target_arr[sid] = FORM_INDEX[form]

    unmapped_ids = sorted(
        sid for sid in range(data.vocab.vocab_size)
        if sid not in tables.surface_to_lemma_form
    )

    # Per-target records.
    rec: dict[str, list] = {
        "target": [], "is_word": [], "is_oov": [], "is_lowfreq": [],
        "mapped": [], "in_closure": [],
        "old_nll": [], "new_nll": [], "flat_nll": [],
        "old_hit": [], "new_hit": [],
        "lemma_ent": [], "lemma_hit": [],
        "form_ent_teacher": [], "form_hit_teacher": [],
        "form_hit_pred": [],
    }

    for start in range(0, window_count, args.batch_size):
        batch_idx = indices[start:start + args.batch_size]
        contexts, targets = [], []
        for i in batch_idx:
            context, target, _raw, _ctx_raw, _book = dataset[i]
            contexts.append(context)
            targets.append(int(target))
        context_t = torch.stack(contexts).to(device)
        target_t = torch.tensor(targets, dtype=torch.long, device=device)

        hidden = model.readout_hidden(context_t)
        surface_logits = model.output(hidden)
        flat_log_probs = F.log_softmax(surface_logits, dim=-1)
        flat_probs = flat_log_probs.exp()

        lemma_logits = model.lemma_head(hidden)
        form_probs_all = all_form_probs(model, hidden)
        old = compose_distribution(lemma_logits, form_probs_all, tables, flat_probs)
        old_probs = old["composed_probs"]

        form_logits_all = all_form_logits(model, hidden)
        new = compose_distribution_logit_add(
            lemma_logits, form_logits_all, closure, flat_probs, unmapped_ids
        )
        new_probs = new["composed_probs"]

        old_nll = -old_probs.clamp_min(EPS).log().gather(1, target_t.unsqueeze(1)).squeeze(1)
        new_nll = -new_probs.clamp_min(EPS).log().gather(1, target_t.unsqueeze(1)).squeeze(1)
        flat_nll = -flat_probs.clamp_min(EPS).log().gather(1, target_t.unsqueeze(1)).squeeze(1)

        is_word = ~torch.isin(target_t, punct_tensor)
        is_oov = target_t.eq(UNK_ID)
        is_lowfreq = counts[target_t] <= 2
        mapped = torch.tensor(
            [int(t.item()) in tables.surface_to_lemma_form for t in target_t]
        )
        in_closure = torch.tensor([int(t.item()) in closure_set for t in target_t])

        # Head diagnostics on mapped targets.
        lemma_probs = F.softmax(lemma_logits[:, LEMMA_ROW_OFFSET:], dim=-1)
        lemma_ent = _entropy(lemma_probs)
        true_lemma = lemma_target_arr[target_t]
        lemma_pred = lemma_probs.argmax(dim=-1)
        lemma_hit = lemma_pred.eq(true_lemma)

        true_form = form_target_arr[target_t]
        teacher_lemma_t = true_lemma.clamp(min=0)
        form_logits_teacher = model.form_logits_for_lemma(hidden, teacher_lemma_t)
        form_probs_teacher = F.softmax(form_logits_teacher, dim=-1)
        form_ent_teacher = _entropy(form_probs_teacher)
        form_hit_teacher = form_probs_teacher.argmax(dim=-1).eq(true_form)

        pred_lemma_t = (lemma_logits.argmax(dim=-1) - LEMMA_ROW_OFFSET).clamp(min=0)
        form_logits_pred = model.form_logits_for_lemma(hidden, pred_lemma_t)
        form_hit_pred = F.softmax(form_logits_pred, dim=-1).argmax(dim=-1).eq(true_form)

        for k, arr in (
            ("target", target_t), ("is_word", is_word), ("is_oov", is_oov),
            ("is_lowfreq", is_lowfreq), ("mapped", mapped), ("in_closure", in_closure),
            ("old_nll", old_nll), ("new_nll", new_nll), ("flat_nll", flat_nll),
            ("old_hit", old_probs.argmax(1).eq(target_t)),
            ("new_hit", new_probs.argmax(1).eq(target_t)),
            ("lemma_ent", lemma_ent), ("lemma_hit", lemma_hit),
            ("form_ent_teacher", form_ent_teacher), ("form_hit_teacher", form_hit_teacher),
            ("form_hit_pred", form_hit_pred),
        ):
            rec[k].extend(arr.tolist())

    target = np.asarray(rec["target"])
    is_word = np.asarray(rec["is_word"], dtype=bool)
    is_oov = np.asarray(rec["is_oov"], dtype=bool)
    is_lowfreq = np.asarray(rec["is_lowfreq"], dtype=bool)
    mapped = np.asarray(rec["mapped"], dtype=bool)
    in_closure = np.asarray(rec["in_closure"], dtype=bool)
    old_nll = np.asarray(rec["old_nll"])
    new_nll = np.asarray(rec["new_nll"])
    flat_nll = np.asarray(rec["flat_nll"])
    old_hit = np.asarray(rec["old_hit"], dtype=bool)
    new_hit = np.asarray(rec["new_hit"], dtype=bool)
    lemma_ent = np.asarray(rec["lemma_ent"])
    lemma_hit = np.asarray(rec["lemma_hit"], dtype=bool)
    form_ent_teacher = np.asarray(rec["form_ent_teacher"])
    form_hit_teacher = np.asarray(rec["form_hit_teacher"], dtype=bool)
    form_hit_pred = np.asarray(rec["form_hit_pred"], dtype=bool)

    n_total = len(target)

    def _group(mask: np.ndarray) -> dict:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "old_mean_nll": _round4(old_nll[mask].mean()),
            "new_mean_nll": _round4(new_nll[mask].mean()),
            "old_ppl": _round4(_ppl(old_nll[mask].mean())),
            "new_ppl": _round4(_ppl(new_nll[mask].mean())),
            "old_top1": _round4(old_hit[mask].mean()),
            "new_top1": _round4(new_hit[mask].mean()),
        }

    # --- 1. Closure coverage -------------------------------------------------
    coverage = {
        "window_count": window_count,
        "token_level": {
            "inside_closure_n": int(in_closure.sum()),
            "outside_closure_n": int((~in_closure).sum()),
            "inside_share": _round4(in_closure.mean()),
            "outside_share": _round4((~in_closure).mean()),
        },
        "word_target": {
            "n": int(is_word.sum()),
            "inside_n": int((is_word & in_closure).sum()),
            "outside_n": int((is_word & ~in_closure).sum()),
            "inside_share": _round4((is_word & in_closure).sum() / max(is_word.sum(), 1)),
            "outside_share": _round4((is_word & ~in_closure).sum() / max(is_word.sum(), 1)),
        },
        "oov_target": {
            "n": int(is_oov.sum()),
            "inside_n": int((is_oov & in_closure).sum()),
            "outside_n": int((is_oov & ~in_closure).sum()),
        },
        "low_freq": {
            "n": int(is_lowfreq.sum()),
            "inside_n": int((is_lowfreq & in_closure).sum()),
            "outside_n": int((is_lowfreq & ~in_closure).sum()),
        },
        "mapped_target_share": _round4(mapped.mean()),
        "mapped_word_share": _round4((is_word & mapped).sum() / max(is_word.sum(), 1)),
    }

    # --- 2. NLL decomposition ----------------------------------------------
    inside = in_closure
    outside = ~in_closure
    decomp = {
        "overall": {
            "n": n_total,
            "old_mean_nll": _round4(old_nll.mean()),
            "new_mean_nll": _round4(new_nll.mean()),
            "delta_mean_nll": _round4(new_nll.mean() - old_nll.mean()),
            "old_ppl": _round4(_ppl(old_nll.mean())),
            "new_ppl": _round4(_ppl(new_nll.mean())),
        },
        "inside_closure": _group(inside),
        "outside_closure": _group(outside),
    }

    delta_total = float(new_nll.mean() - old_nll.mean())
    contrib_out = float((outside.sum() / n_total) * (new_nll[outside].mean() - old_nll[outside].mean()))
    contrib_in = float((inside.sum() / n_total) * (new_nll[inside].mean() - old_nll[inside].mean()))
    decomp["attribution"] = {
        "outside_closure_zeroing_contribution_nll": _round4(contrib_out),
        "inside_closure_redistribution_contribution_nll": _round4(contrib_in),
        "outside_share_of_delta": _round4(contrib_out / delta_total) if delta_total > 0 else None,
        "inside_share_of_delta": _round4(contrib_in / delta_total) if delta_total > 0 else None,
        "outside_new_nll_floor": _round4(-np.log(EPS)),
    }

    # --- 3. Attested pair rule coverage (static) -----------------------------
    total_pairs = 0
    admitted_pairs = 0
    rule_match = 0
    misses: list[dict] = []
    for lemma_id, forms in tables.lemma_forms.items():
        lemma_str = tables.lemma_strings[lemma_id]
        for form, surfaces in forms.items():
            for surface in surfaces:
                total_pairs += 1
                sid = tables.surface_by_string.get(surface)
                if sid is not None:
                    admitted_pairs += 1
                realized = realize(lemma_str, form)
                if realized == surface:
                    rule_match += 1
                elif len(misses) < 20:
                    misses.append({
                        "lemma": lemma_str,
                        "surface": surface,
                        "form": form,
                        "rule_realized": realized,
                    })

    rule_coverage = {
        "attested_pairs_total": total_pairs,
        "admitted_into_closure": admitted_pairs,
        "admitted_share": _round4(admitted_pairs / total_pairs),
        "rule_reproducible_pairs": rule_match,
        "rule_reproducible_share": _round4(rule_match / total_pairs),
        "rule_gap_pairs": total_pairs - rule_match,
        "closure_reachable_surfaces": int(closure.closure_sids.numel()),
        "mapped_surfaces": len(tables.surface_to_lemma_form),
        "miss_examples": misses,
    }

    # --- 4. Head sharpness ---------------------------------------------------
    mapped_mask = mapped
    n_mapped = int(mapped_mask.sum())
    uniform_lemma_ent = float(np.log(tables.lemma_size))
    uniform_form_ent = float(np.log(len(FORM_CLASSES)))
    head = {
        "mapped_targets": n_mapped,
        "lemma_head": {
            "mean_entropy": _round4(lemma_ent[mapped_mask].mean()) if n_mapped else None,
            "uniform_entropy": _round4(uniform_lemma_ent),
            "top1_hit": _round4(lemma_hit[mapped_mask].mean()) if n_mapped else None,
        },
        "form_head_teacher_lemma": {
            "mean_entropy": _round4(form_ent_teacher[mapped_mask].mean()) if n_mapped else None,
            "uniform_entropy": _round4(uniform_form_ent),
            "top1_hit": _round4(form_hit_teacher[mapped_mask].mean()) if n_mapped else None,
        },
        "form_head_predicted_lemma": {
            "top1_hit": _round4(form_hit_pred[mapped_mask].mean()) if n_mapped else None,
        },
        "joint_lemma_and_form_teacher_hit": _round4(
            (lemma_hit[mapped_mask] & form_hit_teacher[mapped_mask]).mean()
        ) if n_mapped else None,
    }

    # --- 5. Perfect-head upper bound ----------------------------------------
    # On in-vocab mapped targets every surface already exists in the attested
    # table, so rule assembly cannot add a new candidate there. The branch can
    # only matter for non-base forms and OOV strings.
    non_base = np.asarray(
        [form_target_arr[t].item() != FORM_INDEX["base"] for t in target]
    )
    upper_bound = {
        "note": "With perfect lemma and form heads the multiply path assigns pair mass 1 to the correct pair; rule assembly cannot create new in-vocab surfaces because every mapped surface is already a table entry.",
        "targets_non_base_form": int((is_word & non_base).sum()),
        "non_base_share_of_word_targets": _round4(
            (is_word & non_base).sum() / max(is_word.sum(), 1)
        ),
        "targets_oov": int(is_oov.sum()),
        "oov_share": _round4(is_oov.mean()),
        "assembled_ceiling_word_targets": 0.0,
        "assembled_ceiling_note": "On mapped in-vocab targets the correct surface is a table lookup, so an assembled candidate cannot be the oracle top-1; the multiply path's only upside is reweighting within an existing family.",
    }

    report = {
        "window_count": window_count,
        "device": "cpu",
        "closure_coverage": coverage,
        "nll_decomposition": decomp,
        "attested_pair_rule_coverage": rule_coverage,
        "head_sharpness": head,
        "perfect_head_upper_bound": upper_bound,
    }
    save_json(report, results_dir / "closure_coverage.json")

    print(f"[Save] {results_dir / 'closure_coverage.json'}")
    print(f"[Coverage] token inside {coverage['token_level']['inside_share']} | "
          f"word inside {coverage['word_target']['inside_share']}")
    print(f"[Delta] {decomp['overall']['delta_mean_nll']} NLL; "
          f"outside {decomp['attribution']['outside_share_of_delta']} | "
          f"inside {decomp['attribution']['inside_share_of_delta']}")
    print(f"[Heads] lemma top1 {head['lemma_head']['top1_hit']} | "
          f"form teacher {head['form_head_teacher_lemma']['top1_hit']} | "
          f"form predicted {head['form_head_predicted_lemma']['top1_hit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
