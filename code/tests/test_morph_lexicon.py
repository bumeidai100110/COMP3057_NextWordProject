"""Unit tests for the dictionary-driven v2 morphology lexicon layer.

Covers: deterministic arbitration on a known ambiguous surface, identity
fallback, the v2 structure invariants, byte-identical rebuild, and the
unified realizer rule behaviour. ``realize`` and ``realize_orthographic`` are
thin aliases of the same unified implementation; the old two-rule-set
agreement tests were removed when the second rule body was deleted.

Run with the project interpreter::

  & 'D:\\Anything\\python\\python.exe' -m pytest code\\tests\\test_morph_lexicon.py -q
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.data import Vocabulary  # noqa: E402
from nwlm.lexicon import (  # noqa: E402
    LexCandidate,
    _candidate_rank,
    build_lexicon_tables,
    oracle_lemmas,
    validate_lexicon,
)
from nwlm.morphology import FORM_CLASSES, realize  # noqa: E402
from nwlm.orthographic import realize_orthographic  # noqa: E402

SURFACES = [
    "go", "goes", "house", "houses", "use", "used", "using", "go",
    "went", "say", "said", "only", "family", "ability", "abilities",
    "stop", "stopped", "run", "running", "zzqx",
]


def _build_vocab() -> Vocabulary:
    itos = ["<pad>", "<unk>", *SURFACES]
    counts = [SURFACES.count(token) for token in itos[2:]]
    return Vocabulary.from_itos(itos, token_counts=[0, 0, *counts])


def _serialize(payload: object) -> bytes:
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")


def _tables(realizer=realize_orthographic):
    vocab = _build_vocab()
    return vocab, build_lexicon_tables(vocab, SURFACES, realizer=realizer)


# --- Frozen contract ------------------------------------------------------- #


def test_form_classes_frozen():
    assert FORM_CLASSES == (
        "base", "s", "ed", "ing", "er", "est", "ly", "'s", "irregular-past"
    )


# --- Arbitration ------------------------------------------------------------ #


def test_arbitration_rank_order_is_deterministic():
    surface_freq = {"go": 5, "house": 1}
    corroborated = {"go"}
    candidates = [
        LexCandidate("house", "s", "oracle", True),
        LexCandidate("go", "s", "oracle", True),
        LexCandidate("gone", "ed", "oracle", True),
        LexCandidate("zzqx", "base", "identity", False),
    ]
    ranked = sorted(candidates, key=lambda c: _candidate_rank(c, surface_freq, corroborated))
    # Round-trip first, then corroborated, then higher frequency, then shorter.
    assert ranked[0].lemma == "go"
    assert ranked[1].lemma == "house"
    assert ranked[2].lemma == "gone"
    assert ranked[3].lemma == "zzqx"
    # Repeated sort is stable in the same order.
    again = sorted(candidates, key=lambda c: _candidate_rank(c, surface_freq, corroborated))
    assert [c.lemma for c in ranked] == [c.lemma for c in again]


def test_orthographic_roundtrip_known_words():
    _vocab, tables = _tables()
    by_surface = {e["surface"]: e for e in tables.surface_map["entries"]}
    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in tables.lemma_vocab["lemmas"]}
    lemma_of = {surface: lemma_by_id[entry["lemma_id"]] for surface, entry in by_surface.items()}

    resolved = {surface: (lemma_of[surface], by_surface[surface]["form"]) for surface in by_surface}
    assert resolved["houses"] == ("house", "s")
    assert resolved["goes"] == ("go", "s")
    assert resolved["used"] == ("use", "ed")
    assert resolved["abilities"] == ("ability", "s")
    assert resolved["stopped"] == ("stop", "ed")
    assert resolved["running"] == ("run", "ing")
    assert resolved["said"] == ("say", "irregular-past")
    assert resolved["went"] == ("go", "irregular-past")


def test_identity_fallback_for_oracle_gap():
    _vocab, tables = _tables()
    by_surface = {e["surface"]: e for e in tables.surface_map["entries"]}
    entry = by_surface["zzqx"]
    assert entry["form"] == "base"
    lemma_row = next(row for row in tables.lemma_vocab["lemmas"] if row["lemma_id"] == entry["lemma_id"])
    assert lemma_row["lemma"] == "zzqx"


# --- v2 invariants ---------------------------------------------------------- #


def test_v2_invariants_pass_on_orthographic_build():
    vocab, tables = _tables()
    checks = {check["name"]: check for check in validate_lexicon(tables, vocab, realize_orthographic)}
    assert checks["zero_non_word_lemma"]["passed"] is True
    assert checks["rows_reproducible"]["passed"] is True
    assert checks["lemma_ids_contiguous"]["passed"] is True
    assert checks["unique_surface_mapping"]["passed"] is True
    assert checks["every_lemma_has_base"]["passed"] is True
    assert checks["reverse_lookup_consistent"]["passed"] is True
    assert checks["non_word_excluded"]["passed"] is True


def test_unified_realizer_roundtrips_irregular_past():
    # The unified realizer assembles irregular preterites from the static map,
    # so "went" resolves to go/irregular-past and every row still reproduces
    # through the realizer.
    vocab = _build_vocab()
    tables = build_lexicon_tables(vocab, SURFACES, realizer=realize)
    checks = {check["name"]: check for check in validate_lexicon(tables, vocab, realize)}
    assert checks["rows_reproducible"]["passed"] is True
    by_surface = {e["surface"]: e for e in tables.surface_map["entries"]}
    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in tables.lemma_vocab["lemmas"]}
    went = by_surface["went"]
    assert lemma_by_id[went["lemma_id"]] == "go"
    assert went["form"] == "irregular-past"


# --- Determinism ------------------------------------------------------------- #


def test_byte_identical_rebuild():
    vocab = _build_vocab()
    first = build_lexicon_tables(vocab, SURFACES, realizer=realize_orthographic)
    second = build_lexicon_tables(vocab, SURFACES, realizer=realize_orthographic)
    payloads_first = [first.lemma_vocab, first.surface_map, first.form_table]
    payloads_second = [second.lemma_vocab, second.surface_map, second.form_table]
    for payload_a, payload_b in zip(payloads_first, payloads_second):
        assert hashlib.sha256(_serialize(payload_a)).hexdigest() == (
            hashlib.sha256(_serialize(payload_b)).hexdigest()
        )


# --- Unified realizer: one shared rule set ---------------------------------- #


PLAIN_LEMMAS = ["retain", "quick", "daughter", "water", "book", "morning"]
CONCAT_FORMS = ["base", "s", "ed", "ing", "er", "est", "ly", "'s"]


def test_realizer_aliases_share_one_rule_set():
    # ``realize`` and ``realize_orthographic`` are aliases of the unified
    # realizer; they must emit identical assemblies for the whole grid.
    grid = sorted(set(SURFACES) | set(PLAIN_LEMMAS))
    for lemma in grid:
        for form in CONCAT_FORMS:
            assert realize_orthographic(lemma, form) == realize(lemma, form), (lemma, form)


def test_orthographic_rules_fire_on_known_cases():
    assert realize_orthographic("use", "ed") == "used"
    assert realize_orthographic("use", "ing") == "using"
    assert realize_orthographic("stop", "ed") == "stopped"
    assert realize_orthographic("run", "ing") == "running"
    assert realize_orthographic("ability", "s") == "abilities"
    assert realize_orthographic("go", "s") == "goes"
    assert realize_orthographic("say", "irregular-past") == "said"
    assert realize_orthographic("make", "irregular-past") == "made"
    # The unified realizer resolves irregular-past through the static map.
    assert realize("say", "irregular-past") == "said"


def test_oracle_empty_for_unknown_token():
    assert oracle_lemmas("zzqx") == {}
