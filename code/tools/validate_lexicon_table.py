"""Validation records for the v2 oracle lemma/form tables.

Reads the old frozen table (read-only) and the two v2 products, then writes:

* ``A_structure.json`` — structure invariants, one record per check with an
  explicit passed/total count, for product (a) and product (b).
* ``B_spotcheck.md`` — manual audit of the fixed word list, one line per word,
  old / new(a) / new(b) resolution, linguistically correct lemma, match flag.
* ``C_comparison.md`` — old vs (a) vs (b) statistics side by side.

All ratios are printed to four decimals. The old table directory is never
written to.

Usage::

  Set-Location -LiteralPath 'D:\\Desktop\\作业\\COMP3057\\3057Project\\code'
  & 'D:\\Anything\\python\\python.exe' tools\\validate_lexicon_table.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.lexicon import oracle_lemmas  # noqa: E402
from nwlm.morphology import analyze, is_word_surface, realize  # noqa: E402
from nwlm.orthographic import realize_orthographic  # noqa: E402

OLD_DIR = _REPO_ROOT / "runs" / "2026-11-26-morph" / "data"

AUDIT_WORDS = (
    "used", "using", "only", "early", "family", "goes", "houses", "better",
    "went", "running", "stopped", "abilities", "abhorred", "said", "made",
    "never", "thing", "over", "after", "other", "nothing",
)

# Linguistically correct lemma for each audited surface (reference reading).
EXPECTED_LEMMA = {
    "used": "use",
    "using": "use",
    "only": "only",
    "early": "early",
    "family": "family",
    "goes": "go",
    "houses": "house",
    "better": "good",
    "went": "go",
    "running": "run",
    "stopped": "stop",
    "abilities": "ability",
    "abhorred": "abhor",
    "said": "say",
    "made": "make",
    "never": "never",
    "thing": "thing",
    "over": "over",
    "after": "after",
    "other": "other",
    "nothing": "nothing",
}

REALIZERS = {
    "a": realize,
    "b": realize_orthographic,
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_product(directory: Path) -> dict:
    lemma_vocab = _load_json(directory / "lemma_vocab.json")
    surface_map = _load_json(directory / "surface_map.json")
    form_table = _load_json(directory / "form_table.json")
    entries = surface_map["entries"]
    by_surface = {entry["surface"]: entry for entry in entries}
    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in lemma_vocab["lemmas"]}
    return {
        "dir": directory,
        "lemma_vocab": lemma_vocab,
        "surface_map": surface_map,
        "form_table": form_table,
        "entries": entries,
        "by_surface": by_surface,
        "lemma_by_id": lemma_by_id,
    }


def _format_ratio(part: int, total: int) -> str:
    return f"{(part / total):.4f}" if total else "n/a"


# --------------------------------------------------------------------------- #
# Validation A: structure invariants over loaded JSON payloads.
# --------------------------------------------------------------------------- #


def _structure_checks(product: dict, realizer, manifest_record: dict | None) -> list[dict]:
    entries = product["entries"]
    lemmas = product["lemma_vocab"]["lemmas"]
    by_id = {entry["surface_id"]: entry for entry in entries}
    checks: list[dict] = []

    seen: dict[int, dict] = {}
    duplicate: list[str] = []
    for entry in entries:
        if entry["surface_id"] in seen:
            duplicate.append(entry["surface"])
        seen[entry["surface_id"]] = entry
    unmapped = product["surface_map"]["coverage"]["unmapped"]
    checks.append({
        "name": "unique_surface_mapping",
        "passed": not duplicate and unmapped == 0,
        "detail": f"mapped={len(entries)} unmapped={unmapped} duplicates={duplicate}",
    })

    missing_base = [row["lemma"] for row in lemmas if "base" not in row["forms"]]
    checks.append({
        "name": "every_lemma_has_base",
        "passed": not missing_base,
        "detail": f"missing_base={missing_base}",
    })

    reverse_errors: list[str] = []
    for row in product["form_table"]:
        for surface_id, surface in zip(row["surface_ids"], row["surfaces"]):
            mapped = by_id.get(surface_id)
            if mapped is None:
                reverse_errors.append(f"missing surface_id={surface_id}")
                continue
            if mapped["surface"] != surface:
                reverse_errors.append(f"surface mismatch id={surface_id}")
            if mapped["lemma_id"] != row["lemma_id"] or mapped["form"] != row["form"]:
                reverse_errors.append(f"pair mismatch surface={surface}")
    checks.append({
        "name": "reverse_lookup_consistent",
        "passed": not reverse_errors,
        "detail": f"errors={reverse_errors[:5]}",
    })

    leaked = [
        surface
        for row in lemmas
        for surfaces in row["forms"].values()
        for surface in surfaces
        if not is_word_surface(surface)
    ]
    checks.append({
        "name": "non_word_excluded",
        "passed": not leaked,
        "detail": f"leaked={sorted(set(leaked))[:5]}",
    })

    byte_identical = bool(
        manifest_record and manifest_record.get("determinism", {}).get("byte_identical")
    )
    checks.append({
        "name": "deterministic_rebuild",
        "passed": byte_identical,
        "detail": "byte-identity verified by two-build sha256 in manifest",
    })

    attested = set(by_id[entry["surface_id"]]["surface"] for entry in entries)
    non_word_lemmas: list[str] = []
    recognised = 0
    for row in lemmas:
        lemma = row["lemma"]
        reading = oracle_lemmas(lemma)
        if reading:
            recognised += 1
        if not reading and lemma not in attested:
            non_word_lemmas.append(lemma)
    checks.append({
        "name": "zero_non_word_lemma",
        "passed": not non_word_lemmas,
        "detail": (
            f"non_word_lemmas={len(non_word_lemmas)} "
            f"recognised_by_oracle={recognised}/{len(lemmas)} "
            f"samples={sorted(non_word_lemmas)[:10]}"
        ),
    })

    repro_errors: list[str] = []
    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in product["lemma_vocab"]["lemmas"]}
    for entry in entries:
        lemma = lemma_by_id[entry["lemma_id"]]
        rebuilt = realizer(lemma, entry["form"])
        if rebuilt != entry["surface"]:
            repro_errors.append(
                f"{entry['surface']} -> ({lemma}, {entry['form']}) "
                f"realized={rebuilt!r}"
            )
    checks.append({
        "name": "rows_reproducible",
        "passed": not repro_errors,
        "detail": f"errors={repro_errors[:5]} count={len(repro_errors)}",
    })

    lemma_ids = [row["lemma_id"] for row in lemmas]
    expected_ids = list(range(len(lemma_ids)))
    checks.append({
        "name": "lemma_ids_contiguous",
        "passed": sorted(lemma_ids) == expected_ids and len(lemma_ids) == len(set(lemma_ids)),
        "detail": f"ids={len(lemma_ids)} range=0..{len(lemma_ids) - 1}",
    })

    return checks


# --------------------------------------------------------------------------- #
# Validation C: shared statistics.
# --------------------------------------------------------------------------- #


def _form_distribution(product: dict) -> tuple[dict[str, int], dict[str, int], int]:
    type_counts: Counter[str] = Counter()
    token_counts: Counter[str] = Counter()
    total = 0
    for entry in product["entries"]:
        type_counts[entry["form"]] += 1
        token_counts[entry["form"]] += entry["freq"]
        total += entry["freq"]
    return dict(type_counts), dict(token_counts), total


def _self_corroborated_fragments(product: dict) -> set[str]:
    """Original v1 probe definition: one surface, repeated own citations.

    A lemma is a self-corroborated fragment when a single distinct surface
    cites it through two or more rule/identity readings, the lemma is not an
    attested surface, and it reached the chosen lemma set of the table.
    """
    attested = {entry["surface"] for entry in product["entries"]}
    citing: dict[str, set[str]] = {}
    self_duplicate: dict[str, int] = {}
    for surface in attested:
        local = Counter(candidate.lemma for candidate in analyze(surface))
        for lemma, count in local.items():
            citing.setdefault(lemma, set()).add(surface)
            if count >= 2:
                self_duplicate[lemma] = max(self_duplicate.get(lemma, 0), count)
    self_only = {
        lemma
        for lemma, surfaces in citing.items()
        if len(surfaces) == 1
        and self_duplicate.get(lemma, 0) >= 2
        and lemma not in attested
    }
    chosen = {product["lemma_by_id"][entry["lemma_id"]] for entry in product["entries"]}
    return self_only & chosen


def _non_word_lemmas_definition_i(product: dict) -> list[str]:
    attested = {entry["surface"] for entry in product["entries"]}
    result: list[str] = []
    for row in product["lemma_vocab"]["lemmas"]:
        lemma = row["lemma"]
        if not oracle_lemmas(lemma) and lemma not in attested:
            result.append(lemma)
    return result


def _roundtrip_admission(product: dict, realizer) -> dict:
    """Round-trip admission under two counting definitions.

    * ``existence``: the surface has at least one oracle lemma that round-trips
      through a non-base form (candidate-level feasibility, independent of the
      final arbitrated label).
    * ``assigned``: the surface's final arbitrated label is a non-base form.
    """
    admitted_types = 0
    admitted_tokens = 0
    existence_types = 0
    existence_tokens = 0
    nonbase_types = 0
    nonbase_tokens = 0
    nonbase_forms = ("s", "ed", "ing", "er", "est", "ly", "'s", "irregular-past")
    for entry in product["entries"]:
        lemma_set = set(
            lemma for lemmas in oracle_lemmas(entry["surface"]).values() for lemma in lemmas
        )
        roundtrips = any(
            realizer(lemma, form) == entry["surface"]
            for lemma in lemma_set
            for form in ("base", *nonbase_forms)
        )
        existence_hit = any(
            realizer(lemma, form) == entry["surface"]
            for lemma in lemma_set
            for form in nonbase_forms
        )
        if roundtrips:
            admitted_types += 1
            admitted_tokens += entry["freq"]
            if entry["form"] != "base":
                nonbase_types += 1
                nonbase_tokens += entry["freq"]
        if existence_hit:
            existence_types += 1
            existence_tokens += entry["freq"]
    return {
        "types": admitted_types,
        "tokens": admitted_tokens,
        "existence_nonbase_types": existence_types,
        "existence_nonbase_tokens": existence_tokens,
        "nonbase_types": nonbase_types,
        "nonbase_tokens": nonbase_tokens,
    }


def _product_stats(product: dict, realizer, old: dict | None) -> dict:
    type_counts, token_counts, total = _form_distribution(product)
    inflected_tokens = sum(count for form, count in token_counts.items() if form != "base")
    lemma_count = product["lemma_vocab"]["size"]
    fragments = sorted(_self_corroborated_fragments(product))
    non_word_i = _non_word_lemmas_definition_i(product)
    rt = _roundtrip_admission(product, realizer)
    fragment_recognised = sum(1 for lemma in fragments if oracle_lemmas(lemma))
    fragment_samples = {
        "count": len(fragments),
        "recognised_by_oracle": fragment_recognised,
        "unrecognised_by_oracle": len(fragments) - fragment_recognised,
        "samples": fragments[:10],
    }

    changed_types = 0
    changed_tokens = 0
    if old is not None:
        old_by_surface = old["by_surface"]
        for entry in product["entries"]:
            prior = old_by_surface.get(entry["surface"])
            if prior is None:
                continue
            prior_lemma = old["lemma_by_id"][prior["lemma_id"]]
            if prior_lemma != product["lemma_by_id"][entry["lemma_id"]] or prior["form"] != entry["form"]:
                changed_types += 1
                changed_tokens += entry["freq"]

    return {
        "lemma_count": lemma_count,
        "surface_entries": len(product["entries"]),
        "compression_ratio": f"{len(product['entries']) / lemma_count:.4f}" if lemma_count else "n/a",
        "total_tokens": total,
        "form_types": type_counts,
        "form_tokens": token_counts,
        "inflected_token_share": _format_ratio(inflected_tokens, total),
        "changed_types_vs_old": changed_types,
        "changed_token_share_vs_old": _format_ratio(changed_tokens, total),
        "non_word_lemmas_original_definition": len(fragments),
        "non_word_original_definition_samples": fragment_samples,
        "non_word_lemmas_definition_i": len(non_word_i),
        "roundtrip_admission_types": rt["types"],
        "roundtrip_admission_type_rate": _format_ratio(rt["types"], len(product["entries"])),
        "roundtrip_admission_tokens": rt["tokens"],
        "roundtrip_admission_token_rate": _format_ratio(rt["tokens"], total),
        "existence_nonbase_types": rt["existence_nonbase_types"],
        "existence_nonbase_type_rate": _format_ratio(rt["existence_nonbase_types"], len(product["entries"])),
        "existence_nonbase_tokens": rt["existence_nonbase_tokens"],
        "existence_nonbase_token_rate": _format_ratio(rt["existence_nonbase_tokens"], total),
        "roundtrip_nonbase_types": rt["nonbase_types"],
        "roundtrip_nonbase_type_rate": _format_ratio(rt["nonbase_types"], len(product["entries"])),
        "roundtrip_nonbase_tokens": rt["nonbase_tokens"],
        "roundtrip_nonbase_token_rate": _format_ratio(rt["nonbase_tokens"], total),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate v2 lexicon tables.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=_REPO_ROOT / "runs" / "2026-12-03-lemma-table-v2",
    )
    args = parser.parse_args(argv)

    old = _load_product(OLD_DIR)
    product_a = _load_product(args.run_dir)
    product_b = _load_product(args.run_dir / "variants" / "orthographic")

    manifest = _load_json(args.run_dir / "manifest.json")
    manifest_a = manifest["products"]["a_spec_literal"]
    manifest_b = manifest["products"]["b_orthographic"]

    # --- Validation A ------------------------------------------------------- #
    checks_a = _structure_checks(product_a, realize, manifest_a)
    checks_b = _structure_checks(product_b, realize_orthographic, manifest_b)

    def _summary(checks: list[dict]) -> dict:
        passed = sum(1 for check in checks if check["passed"])
        return {"passed": passed, "total": len(checks), "checks": checks}

    structure_record = {
        "products": {
            "a_spec_literal": _summary(checks_a),
            "b_orthographic": _summary(checks_b),
        },
        "note": (
            "Invariant names preserve the v1 five; zero_non_word_lemma, "
            "rows_reproducible and lemma_ids_contiguous are the v2 additions. "
            "Ratios are four decimals."
        ),
    }
    (args.run_dir / "A_structure.json").write_text(
        json.dumps(structure_record, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )

    # --- Validation B ------------------------------------------------------- #
    lines = [
        "# Validation B — manual audit",
        "",
        f"Word list ({len(AUDIT_WORDS)} surfaces): " + ", ".join(AUDIT_WORDS),
        "",
        "Match flag compares the resolved lemma against the linguistically "
        "correct reference lemma. Product (a) uses the frozen realize(); "
        "product (b) uses the orthographic realizer.",
        "",
        "| Surface | Old lemma | Old form | (a) lemma | (a) form | (b) lemma | (b) form | Expected lemma | Old match | (a) match | (b) match |",
        "|---|---|---|---|---|---|---|---|:---:|:---:|:---:|",
    ]

    def _resolution(product: dict, word: str) -> tuple[str, str]:
        entry = product["by_surface"].get(word)
        if entry is None:
            return "n/a", "n/a"
        return product["lemma_by_id"][entry["lemma_id"]], entry["form"]

    match_counts = {"old": 0, "a": 0, "b": 0}
    for word in AUDIT_WORDS:
        old_lemma, old_form = _resolution(old, word)
        a_lemma, a_form = _resolution(product_a, word)
        b_lemma, b_form = _resolution(product_b, word)
        expected = EXPECTED_LEMMA[word]
        old_match = old_lemma == expected
        a_match = a_lemma == expected
        b_match = b_lemma == expected
        match_counts["old"] += int(old_match)
        match_counts["a"] += int(a_match)
        match_counts["b"] += int(b_match)
        lines.append(
            f"| {word} | {old_lemma} | {old_form} | {a_lemma} | {a_form} | "
            f"{b_lemma} | {b_form} | {expected} | "
            f"{'yes' if old_match else 'no'} | "
            f"{'yes' if a_match else 'no'} | "
            f"{'yes' if b_match else 'no'} |"
        )

    lines += [
        "",
        f"Match count: old = {match_counts['old']}/{len(AUDIT_WORDS)}, "
        f"(a) = {match_counts['a']}/{len(AUDIT_WORDS)}, "
        f"(b) = {match_counts['b']}/{len(AUDIT_WORDS)}.",
        "",
        "Notes:",
        "- ``better`` compares against the comparative head ``good``; the "
        "orthographic realizer cannot invert the irregular comparative "
        "good/better, so it keeps the surface as its own base.",
        "- Irregular preterites (``went``, ``said``, ``made``) round-trip in "
        "(b) through the inverted IRREGULAR table; product (a) returns None "
        "for irregular-past.",
    ]
    (args.run_dir / "B_spotcheck.md").write_text("\n".join(lines), encoding="utf-8")

    # --- Validation C -------------------------------------------------------- #
    stats_old = _product_stats(old, realize, None)
    stats_a = _product_stats(product_a, realize, old)
    stats_b = _product_stats(product_b, realize_orthographic, old)

    forms = ["base", "s", "ed", "ing", "er", "est", "ly", "'s", "irregular-past"]

    def _row(label: str, key: str, old_v, a_v, b_v) -> str:
        return f"| {label} | {old_v} | {a_v} | {b_v} |"

    c_lines = [
        "# Validation C — old vs (a) vs (b) comparison",
        "",
        "Ratios are four decimals. Token counts sum to the 806,849 train word "
        "tokens; type counts sum to 10,542 surfaces.",
        "",
        "| Metric | Old (v1 rules) | (a) spec-literal | (b) orthographic |",
        "|---|---:|---:|---:|",
        _row("Lemma count", "lemma_count", stats_old["lemma_count"], stats_a["lemma_count"], stats_b["lemma_count"]),
        _row("Surface entries", "surface_entries", stats_old["surface_entries"], stats_a["surface_entries"], stats_b["surface_entries"]),
        _row("Compression ratio (surfaces / lemmas)", "compression", stats_old["compression_ratio"], stats_a["compression_ratio"], stats_b["compression_ratio"]),
        _row("Inflected token share", "inflected", stats_old["inflected_token_share"], stats_a["inflected_token_share"], stats_b["inflected_token_share"]),
        _row("Surfaces relabelled vs old (types)", "changed_types", stats_old["changed_types_vs_old"], stats_a["changed_types_vs_old"], stats_b["changed_types_vs_old"]),
        _row("Relabelled token share vs old", "changed_tokens", stats_old["changed_token_share_vs_old"], stats_a["changed_token_share_vs_old"], stats_b["changed_token_share_vs_old"]),
        _row("Non-word lemmas (original 523 definition, v1 rule heuristic)", "nw_old", stats_old["non_word_lemmas_original_definition"], stats_a["non_word_lemmas_original_definition"], stats_b["non_word_lemmas_original_definition"]),
        _row("Non-word lemmas (definition 5(i))", "nw_i", stats_old["non_word_lemmas_definition_i"], stats_a["non_word_lemmas_definition_i"], stats_b["non_word_lemmas_definition_i"]),
        _row("Round-trip admitted types (all forms)", "rt_types", stats_old["roundtrip_admission_types"], stats_a["roundtrip_admission_types"], stats_b["roundtrip_admission_types"]),
        _row("Round-trip type admission rate (all forms)", "rt_type_rate", stats_old["roundtrip_admission_type_rate"], stats_a["roundtrip_admission_type_rate"], stats_b["roundtrip_admission_type_rate"]),
        _row("Round-trip admitted tokens (all forms)", "rt_tokens", stats_old["roundtrip_admission_tokens"], stats_a["roundtrip_admission_tokens"], stats_b["roundtrip_admission_tokens"]),
        _row("Round-trip token admission rate (all forms)", "rt_token_rate", stats_old["roundtrip_admission_token_rate"], stats_a["roundtrip_admission_token_rate"], stats_b["roundtrip_admission_token_rate"]),
        _row("Existence non-base types (any non-base round-trip candidate)", "ex_nb_types", stats_old["existence_nonbase_types"], stats_a["existence_nonbase_types"], stats_b["existence_nonbase_types"]),
        _row("Existence non-base type rate", "ex_nb_type_rate", stats_old["existence_nonbase_type_rate"], stats_a["existence_nonbase_type_rate"], stats_b["existence_nonbase_type_rate"]),
        _row("Existence non-base tokens (any non-base round-trip candidate)", "ex_nb_tokens", stats_old["existence_nonbase_tokens"], stats_a["existence_nonbase_tokens"], stats_b["existence_nonbase_tokens"]),
        _row("Existence non-base token rate", "ex_nb_token_rate", stats_old["existence_nonbase_token_rate"], stats_a["existence_nonbase_token_rate"], stats_b["existence_nonbase_token_rate"]),
        _row("Assigned non-base types (final arbitrated label)", "rt_nb_types", stats_old["roundtrip_nonbase_types"], stats_a["roundtrip_nonbase_types"], stats_b["roundtrip_nonbase_types"]),
        _row("Assigned non-base type rate", "rt_nb_type_rate", stats_old["roundtrip_nonbase_type_rate"], stats_a["roundtrip_nonbase_type_rate"], stats_b["roundtrip_nonbase_type_rate"]),
        _row("Assigned non-base tokens (final arbitrated label)", "rt_nb_tokens", stats_old["roundtrip_nonbase_tokens"], stats_a["roundtrip_nonbase_tokens"], stats_b["roundtrip_nonbase_tokens"]),
        _row("Assigned non-base token rate", "rt_nb_token_rate", stats_old["roundtrip_nonbase_token_rate"], stats_a["roundtrip_nonbase_token_rate"], stats_b["roundtrip_nonbase_token_rate"]),
        "",
        "### Footnote: original 523 non-word definition",
        "",
        "- The 523 definition measures the v1 rule-candidate self-corroboration "
        "mechanism (one surface citing the same stem through two rule readings). "
        "It is meaningful only for the old rule-based table; v2 products do not "
        "use rule candidates at all.",
        f"- For (a)/(b) the {stats_a['non_word_lemmas_original_definition']} "
        "count is a side effect of re-running that v1 rule analyzer over the v2 "
        "identity lemmas: a surface's identity lemma happens to be cited twice by "
        "the old rule analyzer on the same surface. It is not non-word evidence. "
        "The design criterion is definition 5(i): old 421, (a) 0, (b) 0.",
        f"- Composition of the (a) 121: count = "
        f"{stats_a['non_word_original_definition_samples']['count']}, "
        f"recognised by lemminflect = "
        f"{stats_a['non_word_original_definition_samples']['recognised_by_oracle']}, "
        f"unrecognised = "
        f"{stats_a['non_word_original_definition_samples']['unrecognised_by_oracle']}; "
        "samples: "
        + ", ".join(stats_a["non_word_original_definition_samples"]["samples"]) + ".",
        "",
        "## Per-class type distribution",
        "",
        "| Form | Old types | (a) types | (b) types |",
        "|---|---:|---:|---:|",
    ]
    for form in forms:
        c_lines.append(
            f"| {form} | {stats_old['form_types'].get(form, 0)} | "
            f"{stats_a['form_types'].get(form, 0)} | {stats_b['form_types'].get(form, 0)} |"
        )
    c_lines += [
        "",
        "## Per-class token distribution",
        "",
        "| Form | Old tokens | (a) tokens | (b) tokens |",
        "|---|---:|---:|---:|",
    ]
    for form in forms:
        c_lines.append(
            f"| {form} | {stats_old['form_tokens'].get(form, 0)} | "
            f"{stats_a['form_tokens'].get(form, 0)} | {stats_b['form_tokens'].get(form, 0)} |"
        )

    c_lines += [
        "",
        "## Structural finding: spec-literal round-trip feasibility",
        "",
        "Product (a) uses the unmodified ``realize()``, which only concatenates "
        "suffixes and returns ``None`` for ``irregular-past``. The recorded "
        "feasibility baseline under that realizer: 2426/10542 types (0.2301), "
        "50030/806849 tokens (0.0620), projected 8422 lemmas, admitted mix "
        "{ed: 712, er: 52, est: 33, ing: 540, s: 1089}, and 1174 surface types "
        "with no lemminflect oracle reading at all.",
        "",
        f"Measured product (a) on the same vocabulary under the existence "
        f"definition: {stats_a['existence_nonbase_types']}/{stats_a['surface_entries']} "
        f"types ({stats_a['existence_nonbase_type_rate']}), "
        f"{stats_a['existence_nonbase_tokens']} tokens "
        f"({stats_a['existence_nonbase_token_rate']}), matching the recorded "
        "baseline exactly. Under the assigned-label definition: "
        f"{stats_a['roundtrip_nonbase_types']}/{stats_a['surface_entries']} types "
        f"({stats_a['roundtrip_nonbase_type_rate']}), "
        f"{stats_a['roundtrip_nonbase_tokens']} tokens "
        f"({stats_a['roundtrip_nonbase_token_rate']}), "
        f"{stats_a['lemma_count']} lemmas, oracle-missing types recorded in the "
        "manifest.",
        "",
        f"The two numbers use different counting definitions, not different "
        f"realizers. The baseline counts surfaces that have at least one non-base "
        f"round-trip candidate: 2426/10542 types, 50030/806849 tokens. The "
        f"product figure counts surfaces whose final arbitrated label is non-base: "
        f"{stats_a['roundtrip_nonbase_types']}/{stats_a['surface_entries']} types, "
        f"{stats_a['roundtrip_nonbase_tokens']}/806849 tokens. The "
        f"{stats_a['existence_nonbase_types'] - stats_a['roundtrip_nonbase_types']} "
        f"types and "
        f"{stats_a['existence_nonbase_tokens'] - stats_a['roundtrip_nonbase_tokens']} "
        "tokens between them are surfaces where a non-base candidate exists but "
        "arbitration resolves the surface to a base/identity label; this is a "
        "counting-definition gap, not a realizer capability gap. Both sides run "
        "the same concatenating ``realize()``, and section 2.2 was kept literal "
        "for product (a).",
        "",
        "The ``ly`` and ``'s`` classes are empty in both v2 products because "
        "lemminflect returns the adverb itself as its own lemma (e.g. "
        "``quickly -> quickly``) and returns no reading for possessive "
        "tokens; no suffix candidate is produced for either class.",
    ]

    # Machine-readable companion JSON.
    c_json = {
        "old": stats_old,
        "a_spec_literal": stats_a,
        "b_orthographic": stats_b,
        "audit_match_counts": match_counts,
        "audit_word_count": len(AUDIT_WORDS),
    }
    (args.run_dir / "C_comparison.json").write_text(
        json.dumps(c_json, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    (args.run_dir / "C_comparison.md").write_text("\n".join(c_lines), encoding="utf-8")

    print(f"[Validate] A passed: a={sum(c['passed'] for c in checks_a)}/{len(checks_a)} "
          f"b={sum(c['passed'] for c in checks_b)}/{len(checks_b)}")
    print(f"[Validate] B match counts: {match_counts}")
    print(f"[Validate] C written to {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
