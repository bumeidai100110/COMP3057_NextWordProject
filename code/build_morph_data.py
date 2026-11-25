"""CLI: build the stage-2 lemma / form tables and OOV analysis JSONs.

Usage (absolute project interpreter; the PATH ``python`` has no torch)::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' build_morph_data.py

Optional arguments:

  ``--out-dir``      Output directory (default ``runs/2026-11-26-morph/data``).
  ``--min-freq``     Surface vocabulary frequency threshold (default 3).
  ``--data-dir``     Override the books directory.
  ``--verbose``      Print pipeline progress.

The builder never trains a model. It aborts as soon as an invariant fails,
before any partial JSON is written to the output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import prepare_data  # noqa: E402
from nwlm.morph_data import (  # noqa: E402
    analyze_oov,
    build_tables,
    form_distribution,
    validate_invariants,
)
from nwlm.provenance import collect_provenance  # noqa: E402
from nwlm.utils import ensure_dir  # noqa: E402

# Reference values from the design study. These are comparison baselines, not
# tuning targets; measured values are recorded next to them with deltas.
REFERENCE_FORMS = {
    "base": 644_034,
    "s": 40_859,
    "ed": 60_609,
    "ing": 22_058,
    "er": 20_383,
    "est": 1_769,
    "ly": 10_981,
    "'s": 4_766,
    "irregular-past": 14_692,
}
REFERENCE_LEMMAS = 7_971
REFERENCE_PAIRS = 13_864

# Stage-1 measured OOV target totals (basic_metrics.json -> subsets.oov_target.n).
AUTHORITATIVE_OOV = {"test_id": 2_029, "test_ood": 14_706}

# Design-study reference decomposition. ID counts are absolute; OOD entries
# are percentages of the reference OOD total (14,709).
REFERENCE_OOV = {
    "test_id": {
        "reference_total": 2_032,
        "bands": {
            "lemma_recoverable": 752,
            "attested_pair": 538,
            "inventable": 214,
            "lexical_gap": 1_280,
        },
    },
    "test_ood": {
        "reference_total": 14_709,
        "band_ratios": {
            "lemma_recoverable": 0.242,
            "attested_pair": 0.159,
            "inventable": 0.083,
            "lexical_gap": 0.758,
        },
    },
}


def _serialize(payload: object) -> bytes:
    """Deterministic JSON bytes: sorted keys, fixed indent, ASCII-safe."""
    return json.dumps(
        payload, indent=2, ensure_ascii=False, sort_keys=True
    ).encode("utf-8")


def _sha256(payload: object) -> str:
    return hashlib.sha256(_serialize(payload)).hexdigest()


def _percent(part: int, total: int) -> float:
    return round(100.0 * part / total, 4) if total else 0.0


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build stage-2 morphology tables.")
    default_out = (
        _CODE_DIR.parent / "runs" / "2026-11-26-morph" / "data"
    )
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--min-freq", type=int, default=3)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    cfg = Config(min_freq=args.min_freq)
    if args.data_dir is not None:
        cfg = Config(min_freq=args.min_freq, data_dir=args.data_dir)

    data = prepare_data(cfg, verbose=args.verbose)
    train_tokens = [token for segment in data.train_segments for token in segment.raw]

    # First build: tables + invariant validation.
    tables = build_tables(data.vocab, train_tokens, min_freq=args.min_freq)
    checks = validate_invariants(tables, data.vocab)
    failed = [check for check in checks if not check["passed"]]
    if failed:
        for check in failed:
            print(f"[MorphData] INVARIANT FAILED: {check['name']} | {check['detail']}")
        raise ValueError("Stage-2 invariants failed; aborting before writing outputs.")

    # Determinism: a second independent build must serialize byte-identically.
    tables_b = build_tables(data.vocab, train_tokens, min_freq=args.min_freq)
    tables_payloads_a = {
        "lemma_vocab.json": tables.lemma_vocab,
        "surface_map.json": tables.surface_map,
        "form_table.json": tables.form_table,
    }
    tables_payloads_b = {
        "lemma_vocab.json": tables_b.lemma_vocab,
        "surface_map.json": tables_b.surface_map,
        "form_table.json": tables_b.form_table,
    }
    hashes_a = {name: _sha256(payload) for name, payload in tables_payloads_a.items()}
    hashes_b = {name: _sha256(payload) for name, payload in tables_payloads_b.items()}
    determinism = {
        "build_a_sha256": hashes_a,
        "build_b_sha256": hashes_b,
        "byte_identical": hashes_a == hashes_b,
        "note": (
            "The three table payloads are rebuilt twice and compared by sha256. "
            "morph_stats.json and oov_analysis.json are pure deterministic "
            "functions of those tables plus the fixed splits; they carry no "
            "randomness, timestamp or filesystem-ordered field."
        ),
    }
    if not determinism["byte_identical"]:
        raise ValueError("Two consecutive builds are not byte-identical; aborting.")

    distribution = form_distribution(tables, train_tokens)
    non_base = sum(count for form, count in distribution.items() if form != "base")
    word_tokens = sum(distribution.values())

    # OOV three-band decomposition over both evaluation splits.
    oov_id = analyze_oov(tables, data.test_id_segments, data.vocab, cfg.context_len)
    oov_ood = analyze_oov(tables, data.test_ood_segments, data.vocab, cfg.context_len)

    # OOV reference comparison records.
    oov_report: dict[str, dict] = {}
    for split, actual in (("test_id", oov_id), ("test_ood", oov_ood)):
        ref = REFERENCE_OOV[split]
        bands = actual["bands"]
        band_report: dict[str, dict] = {}
        for band, actual_n in bands.items():
            if "bands" in ref:
                ref_n = ref["bands"][band]
                ref_pct = _percent(ref_n, ref["reference_total"])
            else:
                ref_pct = ref["band_ratios"][band]
                ref_n = round(ref_pct * ref["reference_total"])
            band_report[band] = {
                "reference_n": ref_n,
                "actual_n": actual_n,
                "reference_pct": round(ref_pct, 4),
                "actual_pct": _percent(actual_n, actual["oov_target_n"]),
                "delta_n": actual_n - ref_n,
            }
        oov_report[split] = {
            "reference_total": ref["reference_total"],
            "actual_total": actual["oov_target_n"],
            "total_delta": actual["oov_target_n"] - AUTHORITATIVE_OOV[split],
            "non_word_oov": actual["non_word_oov"],
            "bands": band_report,
            "identity": actual["identity"],
            "note": (
                "The authoritative OOV target total matches "
                "basic_metrics.json -> subsets.oov_target.n. The design-study "
                "reference total is three tokens larger because those OOV raw "
                "tokens sit in the segment prefixes that never become window "
                "targets; band deltas are computed against the reference counts."
            ),
        }

    rule_generated_base = sum(
        1 for row in tables.form_table if row["form"] == "base" and row["rule_generated"]
    )

    stats = {
        "min_freq": args.min_freq,
        "sizes": {
            "word_types": tables.surface_map["coverage"]["word_types"],
            "lemmas": tables.lemma_vocab["size"],
            "lemma_form_pairs": len(tables.form_table),
            "attested_pairs": len(tables.pair_attested),
            "mapped": tables.surface_map["coverage"]["mapped"],
            "unmapped": tables.surface_map["coverage"]["unmapped"],
            "non_word_excluded": tables.surface_map["coverage"]["non_word_excluded"],
            "rule_generated_base": rule_generated_base,
        },
        "size_reference": {
            "lemmas": REFERENCE_LEMMAS,
            "lemma_form_pairs": REFERENCE_PAIRS,
            "lemmas_delta": tables.lemma_vocab["size"] - REFERENCE_LEMMAS,
            "pairs_delta": len(tables.form_table) - REFERENCE_PAIRS,
        },
        "form_distribution": {
            form: {
                "actual": distribution[form],
                "reference": REFERENCE_FORMS[form],
                "delta": distribution[form] - REFERENCE_FORMS[form],
            }
            for form in REFERENCE_FORMS
        },
        "distribution_total": {
            "word_tokens": word_tokens,
            "non_base_tokens": non_base,
            "non_base_ratio": round(non_base / word_tokens, 4) if word_tokens else 0.0,
        },
        "invariants": checks,
        "determinism": determinism,
    }

    provenance = collect_provenance(seed=cfg.seed, device=None)
    stats["provenance"] = provenance
    oov_report["provenance"] = provenance

    ensure_dir(args.out_dir)
    outputs = {
        "lemma_vocab.json": tables.lemma_vocab,
        "surface_map.json": tables.surface_map,
        "form_table.json": tables.form_table,
        "morph_stats.json": stats,
        "oov_analysis.json": oov_report,
    }
    for filename, payload in outputs.items():
        (args.out_dir / filename).write_bytes(_serialize(payload))
        print(f"[MorphData] Wrote {args.out_dir / filename}")

    print(
        f"[MorphData] lemmas={tables.lemma_vocab['size']} "
        f"pairs={len(tables.form_table)} word_tokens={word_tokens}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
