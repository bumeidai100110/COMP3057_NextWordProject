"""Five-level vocabulary report with rule-based min_freq selection.

Vocabularies are built once per ``min_freq`` in {3, 4, 5, 6, 8} over the full
text of the 38 ``role=train`` books. The two test books (145, 153) are never
ingested into a vocabulary; their token-level OOV rates are evaluated against
each frozen vocabulary afterwards.

Vocabulary semantics follow ``nwlm.data.Vocabulary`` exactly:

* a type is kept when its training count is ``>= min_freq``;
* ``itos`` is ``[<pad>, <unk>] + kept_types``, so both special symbols count
  toward ``V``; neither special symbol ever occurs in the raw token stream.

Parameter counts reproduce the C0/C1 architecture widths (embedding 256,
hidden 256, 2 LSTM layers, dual-view attention readout, copy head):

* untied: ``V*256`` embedding + fixed backbone + ``V*256`` output weight +
  ``V`` output bias  -> ``V*513 + FIXED``;
* tied: shared ``V*256`` embedding + fixed backbone + ``V`` output bias ->
  ``V*257 + FIXED``.

``FIXED`` (lstm + readout + copy_head) is measured once from a dummy-V model
built through ``nwlm.models.build_model``; the formulas are accepted only if
they reproduce the two archived anchors at V=10624 (untied 7,686,785;
tied 4,967,041).

Epoch-time estimate (``est_epoch_s``) is an explicit upper-bound estimate,
not a measurement:

* per-step time is derived from the archived C0 run
  (``runs/2026-12-02-arch-c0-untied256``): wall duration from
  ``thermal/thermal-attempt01.json``, epochs and batches/epoch parsed from
  ``training.log`` and ``results/both_history.json``, batch size from
  ``results/run_manifest.json``;
* new corpus train tokens are the half-corpus subset tokens scaled by the
  0.8 train slice ratio; new steps are ``ceil(new_train_tokens / batch_size)``;
* ``est_epoch_s = per_step_s * new_steps * (V_new / 10624)``. The V ratio
  covers softmax/output growth, so this is an upper bound.

Selection rule: take ``min_freq=3`` as the OOV baseline. Among levels whose
``oov_total - baseline <= 0.0020`` (four-decimal absolute increase), pick the
largest ``min_freq`` (smallest V). If no level above 3 qualifies, fall back
to 3 and record the reason.

Usage:
    python code/tools/build_vocab_report.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from nwlm.config import Config  # noqa: E402
from nwlm.data import Vocabulary, clean_gutenberg_text, tokenize  # noqa: E402
from nwlm.models import build_model  # noqa: E402

DEFAULT_MANIFEST = ROOT / "data" / "corpus" / "manifest_v2.json"
DEFAULT_SUBSET = ROOT / "data" / "corpus" / "subsets" / "half_4245162_seed42.json"
RUN_DIR = ROOT / "runs" / "2026-12-03-corpus-vocab"
DEFAULT_OUT = RUN_DIR / "vocab_report_mf34568.json"
DEFAULT_TABLE = RUN_DIR / "vocab_table.md"

C0_RUN_DIR = ROOT / "runs" / "2026-12-02-arch-c0-untied256"
MIN_FREQS = (3, 4, 5, 6, 8)
SCHEMA_VERSION = "1.0"
HONG_KONG_TZ = timezone(timedelta(hours=8))

# Archived anchors used to accept the parameter formulas.
ANCHOR_V = 10_624
ANCHOR_UNTIED = 7_686_785
ANCHOR_TIED = 4_967_041

EMBED_DIM = 256
HIDDEN_DIM = 256
NUM_LAYERS = 2
ATTENTION_HEADS = 4

TOLERANCE = 0.0020
TRAIN_SLICE_RATIO = 0.8
ESTIMATION_METHOD = "scaled from C0, upper bound, includes softmax growth"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_stamp() -> str:
    return datetime.now(HONG_KONG_TZ).isoformat(timespec="seconds")


def read_tokens(rel_path: str) -> list[str]:
    path = ROOT / rel_path
    raw = path.read_text(encoding="utf-8", errors="replace")
    return tokenize(clean_gutenberg_text(raw))


def measure_fixed_backbone() -> int:
    """Measure the V-independent backbone params from a dummy-V model."""
    cfg = Config()
    cfg.embed_dim = EMBED_DIM
    cfg.hidden_dim = HIDDEN_DIM
    cfg.num_layers = NUM_LAYERS
    cfg.attention_heads = ATTENTION_HEADS
    cfg.use_attention = True
    cfg.use_copy = True
    model = build_model(100, cfg)
    breakdown = model.param_breakdown()
    return breakdown["lstm"] + breakdown["readout"] + breakdown["copy_head"]


def param_counts(vocab_size: int, fixed: int) -> dict[str, int | float]:
    untied = vocab_size * 513 + fixed
    tied = vocab_size * 257 + fixed
    output_params_untied = vocab_size * EMBED_DIM + vocab_size
    return {
        "params_untied": untied,
        "params_tied": tied,
        "output_share_untied": round(output_params_untied / untied, 4),
    }


def load_c0_basis() -> dict:
    """Derive per-step timing from the archived C0 run, no guessed values."""
    history = json.loads(
        (C0_RUN_DIR / "results" / "both_history.json").read_text(encoding="utf-8")
    )
    epochs = len(history)

    thermal = json.loads(
        (C0_RUN_DIR / "thermal" / "thermal-attempt01.json").read_text(encoding="utf-8")
    )
    duration_s = float(thermal["duration_s"])

    log_text = (C0_RUN_DIR / "training.log").read_text(encoding="utf-8")
    batches_per_epoch = max(
        int(match) for match in re.findall(r"batch\s+\d+/(\d+)", log_text)
    )

    manifest = json.loads(
        (C0_RUN_DIR / "results" / "run_manifest.json").read_text(encoding="utf-8")
    )
    batch_size = int(manifest["config"]["batch_size"])

    total_steps = epochs * batches_per_epoch
    per_step_s = duration_s / total_steps
    return {
        "c0_run": str(C0_RUN_DIR.relative_to(ROOT).as_posix()),
        "c0_epochs": epochs,
        "c0_batches_per_epoch": batches_per_epoch,
        "c0_total_steps": total_steps,
        "c0_total_duration_s": duration_s,
        "c0_per_step_s": per_step_s,
        "c0_per_step_s_display": round(per_step_s, 6),
        "batch_size": batch_size,
        "anchor_v": ANCHOR_V,
        "formula": (
            "est_epoch_s = per_step_s * new_steps * (V_new / anchor_V); "
            "new_steps = ceil(subset_tokens * train_slice_ratio / batch_size)"
        ),
    }


def estimate_epoch_s(
    vocab_size: int, basis: dict, subset_tokens: int
) -> tuple[float, int, float]:
    """Return ``(est_epoch_s, new_steps, new_train_tokens)`` upper bound."""
    new_train_tokens = subset_tokens * TRAIN_SLICE_RATIO
    new_steps = math.ceil(new_train_tokens / basis["batch_size"])
    est = basis["c0_per_step_s"] * new_steps * (vocab_size / ANCHOR_V)
    return round(est, 4), new_steps, new_train_tokens


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--subset", default=str(DEFAULT_SUBSET))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--table", default=str(DEFAULT_TABLE))
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train_books = [b for b in manifest["books"] if b["role"] == "train"]
    test_books = [b for b in manifest["books"] if b["role"] == "test"]
    train_books.sort(key=lambda b: b["ebook_id"])
    test_books.sort(key=lambda b: b["ebook_id"])

    train_tokens: list[str] = []
    for book in train_books:
        train_tokens.extend(read_tokens(book["path"]))

    train_type_counts: dict[str, int] = {}
    for token in train_tokens:
        train_type_counts[token] = train_type_counts.get(token, 0) + 1
    train_type_total = len(train_type_counts)
    train_token_total = len(train_tokens)

    manifest_train_total = manifest["counts"]["train_tokens_total"]
    if train_token_total != manifest_train_total:
        raise ValueError(
            f"recomputed train tokens {train_token_total} != manifest "
            f"train_tokens_total {manifest_train_total}"
        )

    test_tokens_by_id: dict[int, list[str]] = {}
    for book in test_books:
        test_tokens_by_id[book["ebook_id"]] = read_tokens(book["path"])

    subset_payload = json.loads(Path(args.subset).read_text(encoding="utf-8"))
    subset_tokens = int(subset_payload["tokens_total"])

    fixed_backbone = measure_fixed_backbone()
    c0_basis = load_c0_basis()

    levels: list[dict] = []
    for min_freq in MIN_FREQS:
        vocab = Vocabulary(train_tokens, min_freq=min_freq)
        stoi = vocab.stoi
        V = vocab.vocab_size

        matched_tokens = sum(1 for token in train_tokens if token in stoi)
        matched_types = sum(1 for token in train_type_counts if token in stoi)

        def oov_stats(tokens: list[str]) -> tuple[float, int, int]:
            total = len(tokens)
            oov = sum(1 for token in tokens if token not in stoi)
            return (round(oov / total, 4) if total else 0.0, oov, total)

        oov_145_rate, oov_145, total_145 = oov_stats(test_tokens_by_id[145])
        oov_153_rate, oov_153, total_153 = oov_stats(test_tokens_by_id[153])
        combined = test_tokens_by_id[145] + test_tokens_by_id[153]
        combined_rate, combined_oov, combined_total = oov_stats(combined)

        params = param_counts(V, fixed_backbone)
        est_epoch_s, new_steps, new_train_tokens = estimate_epoch_s(
            V, c0_basis, subset_tokens
        )

        levels.append(
            {
                "min_freq": min_freq,
                "V": V,
                "coverage_token": round(matched_tokens / train_token_total, 4),
                "coverage_type": round(matched_types / train_type_total, 4),
                "oov_145": oov_145_rate,
                "oov_153": oov_153_rate,
                "oov_total": combined_rate,
                "oov_delta_vs_mf3": 0.0,  # filled after baseline is known
                "params_untied": params["params_untied"],
                "params_tied": params["params_tied"],
                "output_share_untied": params["output_share_untied"],
                "est_epoch_s": est_epoch_s,
                "estimation": {"method": ESTIMATION_METHOD},
                "_debug": {
                    "oov_145": oov_145,
                    "oov_145_tokens": total_145,
                    "oov_153": oov_153,
                    "oov_153_tokens": total_153,
                    "oov_combined": combined_oov,
                    "oov_combined_tokens": combined_total,
                    "new_steps": new_steps,
                    "new_train_tokens": new_train_tokens,
                },
            }
        )

    # Selection rule against the min_freq=3 baseline.
    baseline_level = next(level for level in levels if level["min_freq"] == 3)
    baseline_oov = baseline_level["oov_total"]
    for level in levels:
        level["oov_delta_vs_mf3"] = round(level["oov_total"] - baseline_oov, 4)

    eligible = [
        level["min_freq"]
        for level in levels
        if level["oov_delta_vs_mf3"] <= TOLERANCE
    ]
    chosen_min_freq = max(eligible)
    chosen_level = next(level for level in levels if level["min_freq"] == chosen_min_freq)
    fallback = eligible == [3]
    selection: dict[str, object] = {
        "baseline_min_freq": 3,
        "baseline_oov_total": baseline_oov,
        "tolerance": TOLERANCE,
        "eligible": eligible,
        "chosen_min_freq": chosen_min_freq,
        "chosen_V": chosen_level["V"],
        "rule": "largest min_freq whose oov_total increase over mf=3 is <= 0.0020",
        "fallback": fallback,
    }
    if fallback:
        selection["reason"] = (
            "no min_freq above 3 keeps the oov_total increase within 0.0020; "
            "fell back to the baseline min_freq=3"
        )

    # Anchor self-check at V=10624.
    anchor_params = param_counts(ANCHOR_V, fixed_backbone)
    untied_hit = anchor_params["params_untied"] == ANCHOR_UNTIED
    tied_hit = anchor_params["params_tied"] == ANCHOR_TIED
    if not (untied_hit and tied_hit):
        raise ValueError(
            "parameter anchors missed: "
            f"untied={anchor_params['params_untied']} (expected {ANCHOR_UNTIED}), "
            f"tied={anchor_params['params_tied']} (expected {ANCHOR_TIED})"
        )

    report_levels = [
        {key: value for key, value in level.items() if not key.startswith("_")}
        for level in levels
    ]

    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_stamp(),
        "manifest_sha256": sha256_file(manifest_path),
        "corpus": {"books": len(train_books), "tokens": train_token_total},
        "estimation_basis": c0_basis,
        "levels": report_levels,
        "selection": selection,
        "parameter_check": {
            "anchor_v": ANCHOR_V,
            "expected_untied": ANCHOR_UNTIED,
            "expected_tied": ANCHOR_TIED,
            "computed_untied": anchor_params["params_untied"],
            "computed_tied": anchor_params["params_tied"],
            "untied_hit": untied_hit,
            "tied_hit": tied_hit,
            "fixed_non_vocab_params": fixed_backbone,
            "widths": {
                "embed_dim": EMBED_DIM,
                "hidden_dim": HIDDEN_DIM,
                "num_layers": NUM_LAYERS,
                "attention_heads": ATTENTION_HEADS,
            },
            "formulas": {
                "untied": "V*256 (embedding) + FIXED + V*256 (output weight) + V (output bias) = V*513 + FIXED",
                "tied": "V*256 (shared embedding) + FIXED + V (output bias) = V*257 + FIXED",
                "output_share_untied": "(V*256 + V) / params_untied",
            },
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Aligned stdout table.
    header = (
        f"{'min_freq':>8} {'V':>7} {'cov_tok':>8} {'cov_type':>9} "
        f"{'oov_145':>8} {'oov_153':>8} {'oov_tot':>8} {'oov_delta':>9} "
        f"{'untied':>10} {'tied':>10} {'out_share':>10} {'est_s':>10}"
    )
    print("[vocab report] five-level summary")
    print(header)
    print("-" * len(header))
    for level in levels:
        print(
            f"{level['min_freq']:>8} {level['V']:>7} "
            f"{level['coverage_token']:>8.4f} {level['coverage_type']:>9.4f} "
            f"{level['oov_145']:>8.4f} {level['oov_153']:>8.4f} "
            f"{level['oov_total']:>8.4f} {level['oov_delta_vs_mf3']:>9.4f} "
            f"{level['params_untied']:>10} {level['params_tied']:>10} "
            f"{level['output_share_untied']:>10.4f} {level['est_epoch_s']:>10.4f}"
        )
    print(
        f"[anchor check] V={ANCHOR_V} untied={anchor_params['params_untied']} "
        f"({'PASS' if untied_hit else 'FAIL'}) tied={anchor_params['params_tied']} "
        f"({'PASS' if tied_hit else 'FAIL'})"
    )
    print(
        f"[selection] chosen mf={chosen_min_freq} (V={chosen_level['V']}) "
        f"eligible={eligible} fallback={fallback}"
    )

    # Markdown table fragment for the plan document.
    md_columns = [
        "min_freq",
        "V",
        "coverage_token",
        "coverage_type",
        "oov_145",
        "oov_153",
        "oov_total",
        "oov_delta_vs_mf3",
        "params_untied",
        "params_tied",
        "output_share_untied",
        "est_epoch_s",
    ]
    md_lines = [
        "| " + " | ".join(md_columns) + " |",
        "|" + "|".join(["---"] * len(md_columns)) + "|",
    ]
    for level in report_levels:
        md_lines.append(
            "| "
            + " | ".join(
                str(level[column]) for column in md_columns
            )
            + " |"
        )
    md_lines.append("")
    md_lines.append(
        f"chosen: mf={chosen_min_freq} (V={chosen_level['V']})"
    )
    Path(args.table).write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[vocab report] written to {out_path}")
    print(f"[vocab report] table written to {Path(args.table)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
