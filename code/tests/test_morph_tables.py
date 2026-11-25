"""Stage-2 table schema, invariant and regression checks.

Standalone: runs without pytest, resolves imports from this file's location,
prints every assertion with its name and measured value, and exits 1 on
failure. It reads the delivered stage-2 JSONs under
``runs/2026-11-26-morph/data/`` and never trains or writes into the canonical
run.

Run with the project interpreter::

  & 'D:\\Anything\\python\\python.exe' code\\tests\\test_morph_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent
_DATA_DIR = _REPO_ROOT / "runs" / "2026-11-26-morph" / "data"

if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.data import PUNCT_TOKENS, Vocabulary, prepare_data  # noqa: E402
from nwlm.morph_data import build_tables  # noqa: E402

failures: list[str] = []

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
TRAIN_WORD_TOKENS = 820_151
EXPECTED_OOV = {"test_id": 2_029, "test_ood": 14_706}


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def load_json(name: str) -> dict:
    with (_DATA_DIR / name).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    lemma_vocab = load_json("lemma_vocab.json")
    surface_map = load_json("surface_map.json")
    form_table = load_json("form_table.json")
    stats = load_json("morph_stats.json")
    oov = load_json("oov_analysis.json")

    # --- A. Schema and size consistency. ---
    lemmas = lemma_vocab["lemmas"]
    check("lemma_size_matches_list", lemma_vocab["size"] == len(lemmas),
          f"size={lemma_vocab['size']} list={len(lemmas)}")
    lemma_ids = [row["lemma_id"] for row in lemmas]
    check("lemma_ids_unique", len(lemma_ids) == len(set(lemma_ids)), f"ids={len(lemma_ids)}")
    check("lemma_ids_contiguous", sorted(lemma_ids) == list(range(len(lemma_ids))))

    # --- B. Invariant 1: unique surface mapping, unmapped == 0. ---
    entries = surface_map["entries"]
    surface_ids = [entry["surface_id"] for entry in entries]
    check("surface_ids_unique", len(surface_ids) == len(set(surface_ids)))
    coverage = surface_map["coverage"]
    check("invariant1_unmapped_zero", coverage["unmapped"] == 0, f"coverage={coverage}")
    check("invariant1_mapped_equals_types", coverage["mapped"] == coverage["word_types"],
          f"mapped={coverage['mapped']} types={coverage['word_types']}")

    # --- C. Invariant 2: every lemma carries a base form. ---
    missing_base = [row["lemma"] for row in lemmas if "base" not in row["forms"]]
    check("invariant2_every_lemma_base", not missing_base, f"missing={missing_base}")

    # --- D. Invariant 3: reverse lookup consistency, full scan. ---
    by_id = {entry["surface_id"]: entry for entry in entries}
    reverse_errors: list[str] = []
    for row in form_table:
        for surface_id, surface in zip(row["surface_ids"], row["surfaces"]):
            mapped = by_id.get(surface_id)
            if mapped is None:
                reverse_errors.append(f"missing {surface_id}")
                continue
            if mapped["surface"] != surface:
                reverse_errors.append(f"surface mismatch {surface_id}")
            if mapped["lemma_id"] != row["lemma_id"] or mapped["form"] != row["form"]:
                reverse_errors.append(f"pair mismatch {surface}")
    check("invariant3_reverse_lookup", not reverse_errors, f"errors={reverse_errors[:5]}")

    # --- E. Invariant 4: non-word tokens excluded from lemma forms. ---
    leaked: list[str] = []
    punct = set(PUNCT_TOKENS)
    for row in lemmas:
        for surfaces in row["forms"].values():
            for surface in surfaces:
                if surface in punct or surface in ("<pad>", "<unk>") or surface.isdigit():
                    leaked.append(surface)
    check("invariant4_non_word_excluded", not leaked, f"leaked={sorted(set(leaked))[:5]}")

    # --- F. Invariant 5: deterministic rebuild, byte-identical hashes. ---
    determinism = stats["determinism"]
    check("invariant5_byte_identical", determinism["byte_identical"] is True)
    check(
        "invariant5_hashes_match",
        determinism["build_a_sha256"] == determinism["build_b_sha256"],
    )

    # --- G. Form distribution reconciles to the training word-token total. ---
    distribution = stats["form_distribution"]
    total = sum(entry["actual"] for entry in distribution.values())
    check("distribution_sum_word_tokens", total == TRAIN_WORD_TOKENS,
          f"sum={total} target={TRAIN_WORD_TOKENS}")
    for form, reference in REFERENCE_FORMS.items():
        actual = distribution[form]["actual"]
        delta = distribution[form]["delta"]
        print(f"[INFO] form::{form} actual={actual} reference={reference} delta={delta}")
        check(f"form_present::{form}", form in distribution)

    non_base = stats["distribution_total"]["non_base_tokens"]
    check("non_base_reconciles", total - non_base == distribution["base"]["actual"])

    # --- H. Size regression against design-study references (informational). ---
    sizes = stats["sizes"]
    print(f"[INFO] lemmas={sizes['lemmas']} reference={REFERENCE_LEMMAS} "
          f"delta={sizes['lemmas'] - REFERENCE_LEMMAS}")
    print(f"[INFO] pairs={sizes['lemma_form_pairs']} reference={REFERENCE_PAIRS} "
          f"delta={sizes['lemma_form_pairs'] - REFERENCE_PAIRS}")
    check("size_pairs_present", sizes["lemma_form_pairs"] == len(form_table))

    # --- I. OOV three-band totals and identities. ---
    for split, expected in EXPECTED_OOV.items():
        block = oov[split]
        check(f"oov_total::{split}", block["actual_total"] == expected,
              f"actual={block['actual_total']} expected={expected}")
        check(f"oov_identity::{split}", block["identity"]["a_plus_d_equals_total"]
              and block["identity"]["b_plus_c_equals_a"])

    # --- J. min_freq sensitivity: threshold 2 and 3 produce different tables;
    #         the min_freq=3 lemma count equals the delivered table. ---
    cfg = Config()
    data = prepare_data(cfg, verbose=False)
    train_tokens = [t for s in data.train_segments for t in s.raw]

    vocab3 = Vocabulary(train_tokens, min_freq=3)
    tables3 = build_tables(vocab3, train_tokens, min_freq=3)
    vocab2 = Vocabulary(train_tokens, min_freq=2)
    tables2 = build_tables(vocab2, train_tokens, min_freq=2)

    check("minfreq_sensitivity_differs",
          tables2.lemma_vocab["size"] != tables3.lemma_vocab["size"],
          f"min2={tables2.lemma_vocab['size']} min3={tables3.lemma_vocab['size']}")
    check("minfreq3_matches_delivered",
          tables3.lemma_vocab["size"] == sizes["lemmas"],
          f"rebuilt={tables3.lemma_vocab['size']} delivered={sizes['lemmas']}")

    print("=" * 78)
    if failures:
        print(f"TABLE TEST FAILED: {len(failures)} assertion(s): {failures}")
        return 1
    print("ALL TABLE ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
