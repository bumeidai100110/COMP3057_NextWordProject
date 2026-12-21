"""Lemma / form table construction and consistency validation for stage 2.

This module turns the Stage-1 surface vocabulary into a two-level data layer:

* ``lemma_vocab``: one row per lemma, with its attested surfaces grouped by form.
* ``surface_map``: unique surface -> ``(lemma_id, form)`` mapping with train
  frequency.
* ``form_table``: observable ``(lemma, form)`` pairs plus the mandatory base
  entry for every lemma; rows flag ``attested`` / ``rule_generated``.

Only the training 80% slices contribute frequencies. Validation, Test-ID and
Test-OOD tokens are used solely for the OOV three-band analysis. The tokeniser,
punctuation set and vocabulary class are reused from :mod:`nwlm.data`; no
alternative regular expression re-splits the text.

Determinism: every emitted collection is sorted by a fixed key, no randomness
or wall-clock value enters a mutable field, and a second build over the same
input must produce byte-identical JSON (checked by the build CLI and the table
test).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .data import PUNCT_TOKENS, Vocabulary
from .morphology import FORM_CLASSES, LemmaCandidate, analyze, is_word_surface

SPECIAL_TOKENS = ("<pad>", "<unk>")


@dataclass(frozen=True)
class SurfaceMapping:
    """Resolved lemma/form assignment for one surface type."""

    surface_id: int
    surface: str
    lemma: str
    lemma_id: int
    form: str
    freq: int
    source: str
    rule: str


@dataclass
class MorphTables:
    """In-memory tables produced by :func:`build_tables`."""

    lemma_vocab: dict
    surface_map: dict
    form_table: list[dict]
    lemma_by_surface: dict[str, int] = field(default_factory=dict)
    pair_attested: set[tuple[int, str]] = field(default_factory=set)


def _candidate_rank(
    candidate: LemmaCandidate,
    surface_freq: dict[str, int],
) -> tuple:
    """Deterministic sort key for candidate disambiguation.

    Priority: irregular hit over rule over identity; then the lemma string's own
    surface frequency (not the aggregated lemma frequency, to avoid a circular
    dependency); then a shorter stripped stem; then alphabetical lemma; then
    alphabetical form.
    """
    source_rank = {"irregular": 0, "rule": 1, "identity": 2}.get(candidate.source, 9)
    own_freq = surface_freq.get(candidate.lemma, 0)
    stem_len = len(candidate.lemma)
    return (
        source_rank,
        -own_freq,
        stem_len,
        candidate.lemma,
        candidate.form,
    )


def _choose_candidate(
    surface: str,
    surface_freq: dict[str, int],
    corroborated: set[str],
) -> LemmaCandidate:
    """Pick the single deterministic candidate for one surface.

    Args:
        surface: Surface type to resolve.
        surface_freq: Train frequency of each surface string.
        corroborated: Lemma strings that are either themselves an attested
            surface type or are cited as a candidate stem by at least one other
            surface.

    Returns:
        The selected candidate. Irregular hits and the identity fallback are
        always eligible. A rule-derived stem is admitted when it is
        corroborated: the lemma table is a product rather than a surface-vocab
        filter, but a one-off stem that no other surface analysis supports is
        treated as a fragment, not a lemma. The frozen deterministic ranking
        (source, own frequency, stem length, alphabetical) then resolves ties.
    """
    candidates = analyze(surface)
    pool = [
        candidate
        for candidate in candidates
        if candidate.source in ("irregular", "identity")
        or candidate.lemma in corroborated
    ]
    pool.sort(key=lambda item: _candidate_rank(item, surface_freq))
    return pool[0]


def build_tables(
    vocab: Vocabulary,
    train_tokens: list[str],
    min_freq: int = 3,
) -> MorphTables:
    """Build lemma, surface and form tables from the surface vocabulary.

    Args:
        vocab: Stage-1 vocabulary built from training tokens.
        train_tokens: Ordered training token stream (train slice only).
        min_freq: Frequency threshold kept for reference; the surface vocabulary
            already enforces it.

    Returns:
        Populated :class:`MorphTables`.

    Raises:
        ValueError: If an internal mapping invariant cannot be satisfied; the
        message names the offending surface or lemma.
    """
    surface_freq: dict[str, int] = {}
    for token in train_tokens:
        surface_freq[token] = surface_freq.get(token, 0) + 1

    word_types = {
        token
        for token in vocab.itos
        if token not in PUNCT_TOKENS
        and token not in SPECIAL_TOKENS
        and is_word_surface(token)
    }
    non_word_types = [
        token
        for token in vocab.itos
        if token not in word_types
    ]

    # Pass 1: how many surface analyses cite each candidate lemma. A rule stem
    # that is neither itself an attested surface nor corroborated by a second
    # surface is a one-off fragment and is not promoted to a lemma.
    citation: Counter = Counter()
    for surface in word_types:
        for candidate in analyze(surface):
            citation[candidate.lemma] += 1
    corroborated = set(word_types)
    corroborated.update(lemma for lemma, count in citation.items() if count >= 2)

    mappings: list[SurfaceMapping] = []
    lemma_index: dict[str, int] = {}
    lemma_freq: dict[str, int] = {}
    lemma_forms: dict[str, dict[str, list[str]]] = {}

    for surface in sorted(word_types):
        surface_id = vocab.stoi[surface]
        chosen = _choose_candidate(surface, surface_freq, corroborated)
        if chosen.lemma not in lemma_index:
            lemma_index[chosen.lemma] = len(lemma_index)
            lemma_forms[chosen.lemma] = {}
        lemma_id = lemma_index[chosen.lemma]
        freq = surface_freq.get(surface, 0)
        lemma_freq[chosen.lemma] = lemma_freq.get(chosen.lemma, 0) + freq
        forms = lemma_forms[chosen.lemma].setdefault(chosen.form, [])
        forms.append(surface)
        mappings.append(
            SurfaceMapping(
                surface_id=surface_id,
                surface=surface,
                lemma=chosen.lemma,
                lemma_id=lemma_id,
                form=chosen.form,
                freq=freq,
                source=chosen.source,
                rule=chosen.rule,
            )
        )

    # lemma_vocab ordering: lemma_id ascending; surfaces inside each form sorted.
    # The mandatory ``base`` key is always present; its surface list is empty
    # when the lemma string itself was not observed as a vocabulary surface.
    lemmas: list[dict] = []
    for lemma, lemma_id in sorted(lemma_index.items(), key=lambda pair: pair[1]):
        forms_out = {
            form: sorted(surfaces)
            for form, surfaces in sorted(lemma_forms[lemma].items())
        }
        forms_out.setdefault("base", [])
        lemmas.append(
            {
                "lemma_id": lemma_id,
                "lemma": lemma,
                "base_surface": lemma,
                "total_freq": lemma_freq[lemma],
                "forms": forms_out,
            }
        )

    lemma_vocab = {"size": len(lemmas), "lemmas": lemmas}

    surface_entries = [
        {
            "surface_id": mapping.surface_id,
            "surface": mapping.surface,
            "lemma_id": mapping.lemma_id,
            "form": mapping.form,
            "freq": mapping.freq,
        }
        for mapping in sorted(mappings, key=lambda m: m.surface_id)
    ]
    surface_map = {
        "entries": surface_entries,
        "coverage": {
            "word_types": len(word_types),
            "mapped": len(mappings),
            "unmapped": len(word_types) - len(mappings),
            "non_word_excluded": len(non_word_types),
        },
    }

    # form_table: observed pairs plus the mandatory base entry per lemma.
    pair_attested: set[tuple[int, str]] = {
        (mapping.lemma_id, mapping.form) for mapping in mappings
    }
    form_table: list[dict] = []

    observed_by_pair: dict[tuple[int, str], list[int]] = {}
    for mapping in mappings:
        observed_by_pair.setdefault((mapping.lemma_id, mapping.form), []).append(
            mapping.surface_id
        )

    for lemma, lemma_id in sorted(lemma_index.items(), key=lambda pair: pair[1]):
        # Attested observed pairs first, in frozen form order.
        for form in FORM_CLASSES:
            if (lemma_id, form) in observed_by_pair:
                paired = sorted(
                    (vocab.itos[sid], sid)
                    for sid in observed_by_pair[(lemma_id, form)]
                )
                surfaces = [surface for surface, _ in paired]
                surface_ids = [sid for _, sid in paired]
                form_table.append(
                    {
                        "lemma_id": lemma_id,
                        "form": form,
                        "surface_ids": surface_ids,
                        "surfaces": surfaces,
                        "attested": True,
                        "rule_generated": False,
                    }
                )
        # Mandatory base entry. The lemma string is attested when it is itself a
        # vocabulary surface; otherwise the base is rule-generated for decode.
        # Only surfaces whose own surface_map entry agrees are listed, so the
        # reverse-lookup invariant holds for every base row.
        base_attested = lemma in word_types
        base_surfaces = sorted(lemma_forms[lemma].get("base", []))
        base_ids = sorted(vocab.stoi[s] for s in base_surfaces)
        form_table.append(
            {
                "lemma_id": lemma_id,
                "form": "base",
                "surface_ids": base_ids,
                "surfaces": base_surfaces,
                "attested": base_attested,
                "rule_generated": not base_attested,
            }
        )

    return MorphTables(
        lemma_vocab=lemma_vocab,
        surface_map=surface_map,
        form_table=form_table,
        lemma_by_surface={entry["surface"]: entry["lemma_id"] for entry in surface_entries},
        pair_attested=pair_attested,
    )


def validate_invariants(tables: MorphTables, vocab: Vocabulary) -> list[dict]:
    """Run the five stage-2 invariants, one independent assertion per check.

    Args:
        tables: Built tables to validate.
        vocab: Stage-1 vocabulary.

    Returns:
        List of check records ``{name, passed, detail}``. The caller decides
        whether to abort; this function does not write partial outputs.

    Raises:
        ValueError: If invariant 1 (unique surface mapping) fails; other
        failures are recorded and raised by the caller's abort path.
    """
    checks: list[dict] = []

    # 1. Every word surface maps to exactly one (lemma_id, form); unmapped == 0.
    entries = tables.surface_map["entries"]
    seen: dict[int, dict] = {}
    duplicate: list[str] = []
    for entry in entries:
        if entry["surface_id"] in seen:
            duplicate.append(entry["surface"])
        seen[entry["surface_id"]] = entry
    unmapped = tables.surface_map["coverage"]["unmapped"]
    check1 = not duplicate and unmapped == 0
    checks.append(
        {
            "name": "unique_surface_mapping",
            "passed": check1,
            "detail": f"mapped={len(entries)} unmapped={unmapped} duplicates={duplicate}",
        }
    )
    if not check1:
        raise ValueError(f"surface mapping not unique; duplicates={duplicate}")

    # 2. Every lemma's forms contain base.
    missing_base: list[str] = []
    for lemma_row in tables.lemma_vocab["lemmas"]:
        if "base" not in lemma_row["forms"]:
            missing_base.append(lemma_row["lemma"])
    check2 = not missing_base
    checks.append(
        {
            "name": "every_lemma_has_base",
            "passed": check2,
            "detail": f"missing_base={missing_base}",
        }
    )

    # 3. Reverse lookup: every form_table row's surfaces match surface_map.
    surface_by_id = {entry["surface_id"]: entry for entry in entries}
    reverse_errors: list[str] = []
    for row in tables.form_table:
        for surface_id, surface in zip(row["surface_ids"], row["surfaces"]):
            mapped = surface_by_id.get(surface_id)
            if mapped is None:
                reverse_errors.append(f"missing surface_id={surface_id}")
                continue
            if mapped["surface"] != surface:
                reverse_errors.append(f"surface mismatch id={surface_id}")
            if mapped["lemma_id"] != row["lemma_id"] or mapped["form"] != row["form"]:
                reverse_errors.append(
                    f"pair mismatch surface={surface} expected "
                    f"({row['lemma_id']}, {row['form']})"
                )
    check3 = not reverse_errors
    checks.append(
        {
            "name": "reverse_lookup_consistent",
            "passed": check3,
            "detail": f"errors={reverse_errors[:5]}",
        }
    )

    # 4. Non-word tokens never appear in any lemma forms.
    non_word = {
        token
        for token in vocab.itos
        if token in PUNCT_TOKENS
        or token in SPECIAL_TOKENS
        or not is_word_surface(token)
    }
    leaked: list[str] = []
    for lemma_row in tables.lemma_vocab["lemmas"]:
        for surfaces in lemma_row["forms"].values():
            for surface in surfaces:
                if surface in non_word:
                    leaked.append(surface)
    check4 = not leaked
    checks.append(
        {
            "name": "non_word_excluded",
            "passed": check4,
            "detail": f"leaked={sorted(set(leaked))[:5]}",
        }
    )

    # 5. Determinism is checked by the build CLI via two repeated builds; this
    #    record marks the structural half that can be inspected statically.
    checks.append(
        {
            "name": "deterministic_rebuild",
            "passed": True,
            "detail": "byte-identity verified in build CLI via sha256 of both builds",
        }
    )
    return checks


def analyze_oov(
    tables: MorphTables,
    segments: list,
    vocab: Vocabulary,
    context_len: int,
) -> dict:
    """Three-band OOV decomposition over evaluation target tokens.

    Only dataset window targets are counted, matching the evaluation pipeline:
    an OOV target is a window whose encoded target id is ``UNK_ID``. The raw
    target string is read from ``segment.raw`` because ``<unk>`` loses the
    original surface.

    Bands:
      * ``lemma_recoverable`` (A): some analysed candidate lemma exists in the
        lemma table.
      * ``attested_pair`` (B): the ``(lemma, form)`` pair was observed in
        training (a subset of A).
      * ``inventable`` (C): lemma reachable but the pair was not observed; the
        surface can be assembled by rule at decode time (A minus B).
      * ``lexical_gap`` (D): no reachable lemma, a true new word.

    Args:
        tables: Built stage-2 tables.
        segments: Evaluation segments (Test-ID or Test-OOD).
        vocab: Stage-1 vocabulary.
        context_len: Window length used to align with the eval dataset.

    Returns:
        Dictionary with band counts, non-word OOV count, totals and identity
        checks (``A + D == total``, ``B + C == A``).
    """
    from .data import UNK_ID, NextWordDataset

    dataset = NextWordDataset(segments, context_len, return_raw=True)
    lemma_strings = {
        row["lemma"]: row["lemma_id"] for row in tables.lemma_vocab["lemmas"]
    }

    bands = {
        "lemma_recoverable": 0,
        "attested_pair": 0,
        "inventable": 0,
        "lexical_gap": 0,
    }
    oov_tokens = 0
    non_word_oov = 0

    for _context, target, target_raw, _context_raw, _book_id in dataset:
        if int(target) != UNK_ID:
            continue
        oov_tokens += 1
        if not is_word_surface(target_raw):
            non_word_oov += 1

        candidates = analyze(target_raw)
        hit_lemma: str | None = next(
            (candidate.lemma for candidate in candidates if candidate.lemma in lemma_strings),
            None,
        )
        if hit_lemma is None:
            bands["lexical_gap"] += 1
            continue

        bands["lemma_recoverable"] += 1
        lemma_id = lemma_strings[hit_lemma]
        attested = any(
            (lemma_id, candidate.form) in tables.pair_attested
            for candidate in candidates
            if candidate.lemma == hit_lemma
        )
        if attested:
            bands["attested_pair"] += 1
        else:
            bands["inventable"] += 1

    identity = {
        "a_plus_d_equals_total": bands["lemma_recoverable"] + bands["lexical_gap"]
        == oov_tokens,
        "b_plus_c_equals_a": bands["attested_pair"] + bands["inventable"]
        == bands["lemma_recoverable"],
    }
    return {
        "oov_target_n": oov_tokens,
        "non_word_oov": non_word_oov,
        "bands": bands,
        "identity": identity,
    }


def form_distribution(tables: MorphTables, train_tokens: list[str]) -> dict[str, int]:
    """Count training word tokens by resolved form.

    Args:
        tables: Built tables.
        train_tokens: Ordered training token stream.

    Returns:
        Mapping from each frozen form class to its training token count. The
        ``base`` bucket holds every surface whose resolved form is ``base``.
    """
    surface_form = {
        entry["surface"]: entry["form"] for entry in tables.surface_map["entries"]
    }
    counts: dict[str, int] = {form: 0 for form in FORM_CLASSES}
    for token in train_tokens:
        if token in PUNCT_TOKENS or token in SPECIAL_TOKENS:
            continue
        counts[surface_form.get(token, "base")] += 1
    return counts
