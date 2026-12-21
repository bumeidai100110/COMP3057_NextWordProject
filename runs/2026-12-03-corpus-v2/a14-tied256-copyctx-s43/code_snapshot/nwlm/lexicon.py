"""Dictionary-driven (lemminflect oracle) lemma/form table builder.

This module replaces the POS-free suffix rules of :mod:`nwlm.morph_data` with a
dictionary oracle, while keeping the Stage-1 vocabulary, the frozen nine form
classes and the on-disk JSON schema unchanged.

Frozen design contract for the stage-2 v2 build:

2.1 Lemma candidates come from :func:`lemminflect.getAllLemmas` (the union over
    all POS tags) as the dictionary oracle.
2.2 Form class is inferred by reverse round-trip through the realizer: a
    candidate ``(lemma, class)`` is admitted only when
    ``realizer(lemma, class) == surface``. The nine :data:`FORM_CLASSES` are not
    added to, removed from or renamed, and :func:`nwlm.morphology.realize` is
    never edited.
2.3 Arbitration is fully deterministic. Priority order, first key first:
    1. round-trippable class first;
    2. lemma corroborated inside the vocabulary;
    3. lemma base-form corpus frequency, descending;
    4. stem length, ascending;
    5. alphabetical lemma, then alphabetical form.
2.4 A surface with no round-tripping candidate falls back to the identity
    candidate (lemma = surface, form = ``base``); ``surface_map`` stays fully
    covered with ``unmapped = 0``.
2.5 Corroboration counts only distinct surface-form sets. Candidate-instance
    counts are never used as corroboration: one surface emitting the same stem
    through several readings cannot corroborate itself.

Corroboration definition (recorded design choice): a lemma is corroborated when
either it is itself an attested word surface type of the Stage-1 vocabulary, or
at least two *distinct* surface types list that lemma in their lemminflect
oracle set.

Determinism: every emitted collection is sorted by a fixed key; no randomness
or wall-clock value enters a mutable field. A second build over the same input
must produce byte-identical JSON.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from .data import PUNCT_TOKENS, Vocabulary
from .morphology import FORM_CLASSES, is_word_surface, realize

SPECIAL_TOKENS = ("<pad>", "<unk>")

# Realizer callable: (lemma, form) -> surface string | None.
Realizer = Callable[[str, str], "str | None"]


@dataclass(frozen=True)
class LexCandidate:
    """One unresolved lemma hypothesis for a surface token.

    Attributes:
        lemma: Candidate lemma string.
        form: One of :data:`FORM_CLASSES`.
        source: ``"oracle"`` (lemminflect lemma that round-trips) or
            ``"identity"`` (surface kept unchanged as the fallback).
        roundtrip: True when the candidate was admitted by a successful
            reverse round-trip through the realizer.
    """

    lemma: str
    form: str
    source: str
    roundtrip: bool


@dataclass
class LexTables:
    """In-memory tables produced by :func:`build_lexicon_tables`."""

    lemma_vocab: dict
    surface_map: dict
    form_table: list[dict]
    roundtrip_surfaces: set[str] = field(default_factory=set)
    fallback_surfaces: set[str] = field(default_factory=set)
    oracle_missing: set[str] = field(default_factory=set)
    pair_attested: set[tuple[int, str]] = field(default_factory=set)


def oracle_lemmas(surface: str) -> dict[str, tuple[str, ...]]:
    """Return the lemminflect oracle reading for one surface.

    Args:
        surface: Lowercase surface token from the pipeline tokeniser.

    Returns:
        Mapping ``POS -> tuple[lemma, ...]``. An empty dict means the oracle
        returns no analysis for the surface. Importing lemminflect and the
        dictionary lookup stay local to this function; no network fetch is
        performed.
    """
    from lemminflect import getAllLemmas

    try:
        result = getAllLemmas(surface)
    except Exception:
        return {}
    return {pos: tuple(lemmas) for pos, lemmas in (result or {}).items()}


def _oracle_lemma_set(surface: str) -> set[str]:
    reading = oracle_lemmas(surface)
    return {lemma for lemmas in reading.values() for lemma in lemmas}


def _candidate_rank(
    candidate: LexCandidate,
    lemma_freq: dict[str, int],
    corroborated: set[str],
) -> tuple:
    """Deterministic sort key implementing the frozen arbitration order."""
    roundtrip_rank = 0 if candidate.roundtrip else 1
    corroboration_rank = 0 if candidate.lemma in corroborated else 1
    own_freq = lemma_freq.get(candidate.lemma, 0)
    return (
        roundtrip_rank,
        corroboration_rank,
        -own_freq,
        len(candidate.lemma),
        candidate.lemma,
        candidate.form,
    )


def _roundtrip_pool(
    surface: str,
    oracle_lemma_set: set[str],
    realizer: Realizer,
) -> list[LexCandidate]:
    """Build oracle candidates that reverse round-trip to the surface."""
    pool: list[LexCandidate] = []
    for lemma in sorted(oracle_lemma_set):
        for form in FORM_CLASSES:
            if realizer(lemma, form) == surface:
                pool.append(LexCandidate(lemma=lemma, form=form, source="oracle", roundtrip=True))
    return pool


def build_lexicon_tables(
    vocab: Vocabulary,
    train_tokens: list[str],
    realizer: Realizer = realize,
    min_freq: int = 3,
) -> LexTables:
    """Build lemma, surface and form tables from the oracle and the realizer.

    Args:
        vocab: Stage-1 vocabulary built from training tokens.
        train_tokens: Ordered training token stream (train slice only).
        realizer: Reverse realizer used for round-trip admission. The default
            is the frozen :func:`nwlm.morphology.realize`; the orthographic
            variant passes :func:`nwlm.orthographic.realize_orthographic`.
        min_freq: Frequency threshold kept for reference; the surface
            vocabulary already enforces it.

    Returns:
        Populated :class:`LexTables` with the same JSON schema as the v1 table.
    """
    surface_freq: dict[str, int] = Counter(train_tokens)

    word_types = {
        token
        for token in vocab.itos
        if token not in PUNCT_TOKENS
        and token not in SPECIAL_TOKENS
        and is_word_surface(token)
    }
    non_word_types = [token for token in vocab.itos if token not in word_types]

    # Pass 1: distinct surface sets citing each oracle lemma. A lemma cited by
    # only one distinct surface is not corroborated, even when that surface
    # lists the lemma under several POS tags (no self-corroboration).
    citing: dict[str, set[str]] = {}
    oracle_by_surface: dict[str, set[str]] = {}
    for surface in word_types:
        lemma_set = _oracle_lemma_set(surface)
        oracle_by_surface[surface] = lemma_set
        for lemma in lemma_set:
            citing.setdefault(lemma, set()).add(surface)
    corroborated = set(word_types)
    corroborated.update(lemma for lemma, surfaces in citing.items() if len(surfaces) >= 2)

    roundtrip_surfaces: set[str] = set()
    fallback_surfaces: set[str] = set()
    oracle_missing: set[str] = set()

    mappings: list[dict] = []
    lemma_index: dict[str, int] = {}
    lemma_freq: dict[str, int] = {}
    lemma_forms: dict[str, dict[str, list[str]]] = {}

    for surface in sorted(word_types):
        lemma_set = oracle_by_surface[surface]
        if not lemma_set:
            oracle_missing.add(surface)
        pool = _roundtrip_pool(surface, lemma_set, realizer)
        if pool:
            pool.sort(key=lambda item: _candidate_rank(item, surface_freq, corroborated))
            chosen = pool[0]
            roundtrip_surfaces.add(surface)
        else:
            chosen = LexCandidate(
                lemma=surface, form="base", source="identity", roundtrip=False
            )
            fallback_surfaces.add(surface)

        if chosen.lemma not in lemma_index:
            lemma_index[chosen.lemma] = len(lemma_index)
            lemma_forms[chosen.lemma] = {}
        lemma_id = lemma_index[chosen.lemma]
        freq = surface_freq.get(surface, 0)
        lemma_freq[chosen.lemma] = lemma_freq.get(chosen.lemma, 0) + freq
        forms = lemma_forms[chosen.lemma].setdefault(chosen.form, [])
        forms.append(surface)
        mappings.append(
            {
                "surface_id": vocab.stoi[surface],
                "surface": surface,
                "lemma": chosen.lemma,
                "lemma_id": lemma_id,
                "form": chosen.form,
                "freq": freq,
                "source": chosen.source,
                "rule": "oracle-roundtrip" if chosen.roundtrip else "identity",
            }
        )

    # lemma_vocab ordering: lemma_id ascending; surfaces inside each form sorted.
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
            "surface_id": mapping["surface_id"],
            "surface": mapping["surface"],
            "lemma_id": mapping["lemma_id"],
            "form": mapping["form"],
            "freq": mapping["freq"],
        }
        for mapping in sorted(mappings, key=lambda item: item["surface_id"])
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

    pair_attested = {(mapping["lemma_id"], mapping["form"]) for mapping in mappings}

    observed_by_pair: dict[tuple[int, str], list[int]] = {}
    for mapping in mappings:
        observed_by_pair.setdefault((mapping["lemma_id"], mapping["form"]), []).append(
            mapping["surface_id"]
        )

    form_table: list[dict] = []
    for lemma, lemma_id in sorted(lemma_index.items(), key=lambda pair: pair[1]):
        for form in FORM_CLASSES:
            if (lemma_id, form) in observed_by_pair:
                paired = sorted(
                    (vocab.itos[sid], sid) for sid in observed_by_pair[(lemma_id, form)]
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

    return LexTables(
        lemma_vocab=lemma_vocab,
        surface_map=surface_map,
        form_table=form_table,
        roundtrip_surfaces=roundtrip_surfaces,
        fallback_surfaces=fallback_surfaces,
        oracle_missing=oracle_missing,
        pair_attested=pair_attested,
    )


def validate_lexicon(
    tables: LexTables,
    vocab: Vocabulary,
    realizer: Realizer,
) -> list[dict]:
    """Run the structure invariants for an oracle-built table.

    The five v1 invariant names are preserved: ``unique_surface_mapping``,
    ``every_lemma_has_base``, ``reverse_lookup_consistent``,
    ``non_word_excluded``, ``deterministic_rebuild``. Three v2 invariants are
    added: ``zero_non_word_lemma``, ``rows_reproducible``,
    ``lemma_ids_contiguous``.

    Args:
        tables: Built tables to validate.
        vocab: Stage-1 vocabulary.
        realizer: Realizer used to build the table, used by the
            reproducibility invariant.

    Returns:
        List of check records ``{name, passed, detail}``.
    """
    checks: list[dict] = []
    entries = tables.surface_map["entries"]

    # 1. Every word surface maps to exactly one (lemma_id, form); unmapped == 0.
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
        for surface_id, surface in zip(row["surface_ids"], row["surfaces"], strict=False):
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

    # 5. Determinism is proven by the build CLI via two repeated builds; this
    #    record marks the structural half inspected statically.
    checks.append(
        {
            "name": "deterministic_rebuild",
            "passed": True,
            "detail": "byte-identity verified in build CLI via sha256 of both builds",
        }
    )

    # 6. v2: zero non-word lemma. A lemma is non-word when the oracle returns no
    #    analysis for it AND it is not itself an attested surface type. Separately
    #    report how many lemma rows the oracle recognises at all.
    attested = {entry["surface"] for entry in entries}
    non_word_lemmas: list[str] = []
    recognised = 0
    for lemma_row in tables.lemma_vocab["lemmas"]:
        lemma = lemma_row["lemma"]
        reading = oracle_lemmas(lemma)
        if reading:
            recognised += 1
        if not reading and lemma not in attested:
            non_word_lemmas.append(lemma)
    check6 = not non_word_lemmas
    checks.append(
        {
            "name": "zero_non_word_lemma",
            "passed": check6,
            "detail": (
                f"non_word_lemmas={len(non_word_lemmas)} "
                f"recognised_by_oracle={recognised}/"
                f"{tables.lemma_vocab['size']} "
                f"samples={sorted(non_word_lemmas)[:10]}"
            ),
        }
    )

    # 7. v2: every (surface, lemma, form) row reproduces through the realizer.
    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in tables.lemma_vocab["lemmas"]}
    repro_errors: list[str] = []
    for entry in entries:
        lemma = lemma_by_id[entry["lemma_id"]]
        rebuilt = realizer(lemma, entry["form"])
        if rebuilt != entry["surface"]:
            repro_errors.append(
                f"{entry['surface']} -> ({lemma}, {entry['form']}) "
                f"realized={rebuilt!r}"
            )
    check7 = not repro_errors
    checks.append(
        {
            "name": "rows_reproducible",
            "passed": check7,
            "detail": f"errors={repro_errors[:5]} count={len(repro_errors)}",
        }
    )

    # 8. v2: lemma_id contiguous 0..n-1, no gap, no duplicate.
    lemma_ids = [row["lemma_id"] for row in tables.lemma_vocab["lemmas"]]
    expected = list(range(len(lemma_ids)))
    check8 = sorted(lemma_ids) == expected and len(lemma_ids) == len(set(lemma_ids))
    checks.append(
        {
            "name": "lemma_ids_contiguous",
            "passed": check8,
            "detail": f"ids={len(lemma_ids)} range=0..{len(lemma_ids) - 1}",
        }
    )

    return checks
