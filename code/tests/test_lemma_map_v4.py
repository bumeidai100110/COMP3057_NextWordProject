"""Tests for the v4 lemma-map domain: two-denominator metric, auditable
exclusions, guarded suffix recovery, -er/-ing disambiguation, no-regression
guard and idempotence."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from nwlm.lexicon_v4 import (  # noqa: E402
    AUX_FAMILY_LEMMAS,
    classify_surface,
    recover_surface,
)

sys.path.insert(0, str(CODE_ROOT / "tools"))
import build_lemma_map_v4 as v4builder  # noqa: E402

_recover = v4builder._recover


def _entry(surface: str, lemma: str, source: str = "identity", freq: int = 10) -> dict:
    return {
        "surface_id": 0,
        "surface": surface,
        "lemma": lemma,
        "v3_lemma": lemma,
        "lemma_id": 0,
        "form": "base",
        "source": source,
        "v3_source": source,
        "decomp": None,
        "freq": freq,
    }


def _recover_surface(
    surface: str,
    word_types: set[str],
    pos: dict[str, set[str]] | None = None,
) -> object:
    return recover_surface(surface, word_types, set(), pos or {})


def test_exclusion_three_classes_are_classified() -> None:
    proper = {"zbarnes"}
    non_word = {"."}
    aux = set()
    assert (
        classify_surface(
            "the", proper_types=proper, non_word_types=non_word,
            aux_family_surfaces=aux,
        )
        == "closed_function_word"
    )
    assert (
        classify_surface(
            "three", proper_types=proper, non_word_types=non_word,
            aux_family_surfaces=aux,
        )
        == "numeral"
    )
    assert (
        classify_surface(
            "zbarnes", proper_types=proper, non_word_types=non_word,
            aux_family_surfaces=aux,
        )
        == "proper_noun"
    )
    assert (
        classify_surface(
            "run", proper_types=proper, non_word_types=non_word,
            aux_family_surfaces=aux,
        )
        is None
    )


def test_be_have_do_base_heads_only_are_kept() -> None:
    # Only the three base heads may keep an identity lemma inside the aux
    # family. Every other supplied member is linked to its head and stays in
    # the inflectable denominator.
    for surface in ("be", "have", "do"):
        cls = classify_surface(
            surface, proper_types=set(), non_word_types=set(),
            aux_family_surfaces={"be", "have", "do"},
        )
        assert cls == "aux_family_kept", surface
    for surface in ("am", "are", "is", "was", "were", "been", "being",
                    "has", "had", "having", "does", "did", "done", "doing"):
        cls = classify_surface(
            surface, proper_types=set(), non_word_types=set(),
            aux_family_surfaces={"be", "have", "do"},
        )
        assert cls is None, surface
    assert AUX_FAMILY_LEMMAS == {"be", "have", "do"}


def test_be_suppletive_and_modal_supplemental_links() -> None:
    entries = [
        _entry("am", "am"), _entry("are", "are"),
        _entry("would", "would"), _entry("could", "could"),
        _entry("should", "should"), _entry("might", "might"),
        _entry("must", "must"), _entry("ought", "ought"),
        _entry("can", "can"), _entry("will", "will"),
        _entry("may", "may"), _entry("shall", "shall"),
    ]
    word_types = {"be", "have", "do", "will", "can", "shall", "may",
                  "am", "are", "would", "could", "should", "might",
                  "must", "ought"}
    _, _, modal_identity = v4builder._apply_supplemental(entries, word_types)
    by_surface = {e["surface"]: e for e in entries}
    assert by_surface["am"]["lemma"] == "be"
    assert by_surface["are"]["lemma"] == "be"
    assert by_surface["would"]["lemma"] == "will"
    assert by_surface["could"]["lemma"] == "can"
    assert by_surface["should"]["lemma"] == "shall"
    assert by_surface["might"]["lemma"] == "may"
    assert by_surface["must"]["lemma"] == "must"
    assert by_surface["ought"]["lemma"] == "ought"
    assert {m["surface"] for m in modal_identity} == {"must", "ought", "can", "will", "may", "shall"}


def test_proper_variant_common_noun_returns_to_denominator() -> None:
    entries = [
        _entry("lady", "lady"), _entry("ladies", "lady", source="oracle"),
        _entry("dorothea", "dorothea"),
    ]
    lemma_by_surface = {"lady": "lady", "ladies": "lady", "dorothea": "dorothea"}
    groups = v4builder._classify_all(
        entries, proper_types={"lady", "dorothea"}, non_word_types=set(),
        aux_family=set(), vocab_surfaces={"lady", "ladies", "dorothea"},
        lemma_by_surface=lemma_by_surface,
    )
    by_surface = {e["surface"]: e for e in entries}
    assert by_surface["lady"]["exclusion"] is None
    assert by_surface["dorothea"]["exclusion"] == "proper_noun"


def test_excluded_audit_rejects_variant_proper_and_non_base_aux() -> None:
    proper_entry = _entry("lady", "lady")
    proper_entry["variants"] = {"s": {"surface": "ladies", "same_head": True}}
    aux_entry = _entry("are", "are")
    aux_entry["variants"] = {}
    groups = {"proper_noun": [proper_entry], "aux_family_kept": [aux_entry]}
    try:
        v4builder._excluded_audit(groups, [], {})
        raise AssertionError("audit should have failed")
    except AssertionError as exc:
        assert "lady" in str(exc)
        assert "are" in str(exc)


def test_seven_buckets_have_guarded_positive_recovery() -> None:
    stems = {
        "stop", "muffle", "work", "fast", "book", "cat", "run", "commit",
        "you", "almost", "bland", "amiable", "cruel", "cheerful",
    }
    pos = {"fast": {"ADJ"}, "commit": {"VERB"}, "run": {"VERB"}}
    cases = {
        "-ed": [("stopped", "stop"), ("muffled", "muffle")],
        "-er": [("worker", "work"), ("faster", "fast")],
        "-s": [("books", "book"), ("cats", "cat")],
        "-ing": [("running", "run"), ("committing", "commit")],
        "contraction": [("yo're", "you"), ("a'most", "almost")],
        "-ly": [("blandly", "bland"), ("amiably", "amiable")],
        "-est": [("cruellest", "cruel"), ("cheerfullest", "cheerful")],
    }
    for bucket, pairs in cases.items():
        assert len(pairs) >= 2, bucket
        for surface, head in pairs:
            recovery = _recover_surface(surface, stems | {surface}, pos)
            assert recovery is not None, f"{bucket}: {surface}"
            assert recovery.lemma == head, f"{bucket}: {surface}"


def test_er_disambiguation_agentive_vs_comparative() -> None:
    stems = {"work", "fast"}
    agentive = _recover_surface("worker", stems | {"worker"}, {})
    comparative = _recover_surface(
        "faster", stems | {"faster"}, {"fast": {"ADJ"}}
    )
    assert agentive is not None and agentive.rule == "er_agentive_noun"
    assert comparative is not None and comparative.rule == "er_comparative"


def test_ing_disambiguation_participle_vs_stem_ending_in_ing() -> None:
    stems = {"run", "some"}
    participle = _recover_surface(
        "running", stems | {"running"}, {"run": {"VERB"}}
    )
    assert participle is not None and participle.rule == "ing_participle"
    # ``something`` is an indefinite pronoun whose stripped stem has no verbal
    # reading; the conservative guard keeps it identity.
    pronoun = _recover_surface(
        "something", stems | {"something"}, {"some": {"NOUN"}}
    )
    assert pronoun is None


def test_noun_only_stems_are_not_read_as_inflected_forms() -> None:
    # A surname-like surface stripped to a noun-only stem must not be read as
    # an -ly adverb, an -er agentive or an -est superlative.
    assert _recover_surface("molly", {"mole", "molly"}, {"mole": {"NOUN"}}) is None
    assert _recover_surface("plummer", {"plum", "plummer"}, {"plum": {"NOUN"}}) is None
    assert _recover_surface("forrest", {"for", "forrest"}, {"for": {"ADP"}}) is None
    # A noun-only past participle stem also keeps identity.
    assert _recover_surface("sprigged", {"sprig", "sprigged"}, {"sprig": {"NOUN"}}) is None


def test_already_admitted_mappings_are_never_changed() -> None:
    entries = [
        _entry("study", "study", source="oracle"),
        _entry("books", "book", source="identity"),
    ]
    word_types = {"study", "books", "book"}
    _recover(entries, word_types, set(), {})
    admitted = next(e for e in entries if e["surface"] == "study")
    assert admitted["lemma"] == "study"
    assert admitted["source"] == "oracle"


def test_recovery_is_idempotent() -> None:
    stems = {"stop", "book"}
    first = recover_surface("stopped", stems | {"stopped"}, set(), {})
    second = recover_surface("stopped", stems | {"stopped"}, set(), {})
    assert first == second

    entries = [_entry("books", "book")]
    word_types = {"books", "book"}
    _recover(entries, word_types, set(), {})
    lemma_after_first = entries[0]["lemma"]
    entries_again = [_entry("books", "book")]
    _recover(entries_again, word_types, set(), {})
    assert entries_again[0]["lemma"] == lemma_after_first


def test_raw_capital_set_threshold_and_min_count() -> None:
    # High-ratio names enter the raw capitalisation proper set; lowercase
    # dominant common words and too-rare tokens do not.
    total = {"barnes": 100, "london": 90, "chapter": 100, "ab": 1}
    upper = {"barnes": 97, "london": 45, "chapter": 3, "ab": 1}
    admitted = v4builder._capital_set(
        total, upper, ratio=v4builder.RAW_CAPITAL_RATIO,
        min_count=v4builder.RAW_CAPITAL_MIN_COUNT,
    )
    assert admitted == {"barnes"}
    assert "london" not in admitted
    assert "chapter" not in admitted
    assert "ab" not in admitted
