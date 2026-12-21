"""Acceptance tests for the v3-r2 lemma/form table run and the held-out guard.

These tests read the built run directory
``runs/2026-12-03-lemma-table-v3-r2`` produced by
``code/tools/build_lexicon_table_v3.py``. They cover:

* target-word mappings for defect classes A / B / C1 / C2 / C3 / C4;
* r2 correction regressions: the three flagged mislinks, the noun-dominant
  flips, zero-form same-base verbs, the -ed adjective set and the verb-head
  link;
* two-build sha256 determinism and manifest hash integrity;
* realizer round-trip membership for every table row;
* the seven table invariants and the lemma attestation / corroboration audit;
* fail-closed held-out separation (books 105 and 1400).

The suite skips when the run directory has not been built yet.

Run::

  & 'D:\\Anything\\python\\python.exe' -m pytest code/tests/test_lexicon_v3.py -q
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent
_RUN_DIR = _REPO_ROOT / "runs" / "2026-12-03-lemma-table-v3-r2"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.realization import realize_all  # noqa: E402
from nwlm import held_out  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (_RUN_DIR / "manifest.json").exists(),
    reason="v3 run directory has not been built yet",
)


def _load() -> tuple[dict, dict, dict, dict]:
    manifest = json.loads((_RUN_DIR / "manifest.json").read_text(encoding="utf-8"))
    surface_map = json.loads(
        (_RUN_DIR / "data" / "surface_map.json").read_text(encoding="utf-8")
    )
    lemma_vocab = json.loads(
        (_RUN_DIR / "data" / "lemma_vocab.json").read_text(encoding="utf-8")
    )
    form_table = json.loads(
        (_RUN_DIR / "data" / "form_table.json").read_text(encoding="utf-8")
    )
    return manifest, surface_map, lemma_vocab, form_table


def _by_surface(surface_map: dict) -> dict[str, dict]:
    return {entry["surface"]: entry for entry in surface_map["entries"]}


def _lemma_by_id(lemma_vocab: dict) -> dict[int, str]:
    return {row["lemma_id"]: row["lemma"] for row in lemma_vocab["lemmas"]}


# --- Target-word mappings ---------------------------------------------------- #

# Class A: closed-class / derivational / non-inflected surfaces stay self/base.
A_BASE = [
    "only", "never", "nothing", "after", "other", "over",
    "sister", "thing", "early", "interest",
]

# Class B: regular conjugation links.
B_LINKED = {
    "stopped": ("stop", "ed"),
    "abilities": ("ability", "s"),
    "abhorred": ("abhor", "ed"),
}

# Class C1: irregular preterites. ``spat`` is the documented unresolved
# homograph (``spit`` is cited by that one surface only, lemma unattested).
C1_LINKED = {
    "fell": ("fall", "irregular-past"),
    "felt": ("feel", "irregular-past"),
    "found": ("find", "irregular-past"),
    "lay": ("lie", "irregular-past"),
    "left": ("leave", "irregular-past"),
    "rose": ("rise", "irregular-past"),
    "shot": ("shoot", "irregular-past"),
}
# Same-form zero-change verbs and noun-dominant homographs keep an identity
# base lemma; the past reading is not representable in this coarse taxonomy.
C1_BASE = {
    "beat": ("beat", "base"),
    "bit": ("bit", "base"),
    "ground": ("ground", "base"),
    "split": ("split", "base"),
    "spread": ("spread", "base"),
}
C1_UNRESOLVED = {"spat": ("spat", "base")}

# r2 correction regressions. These pin the review-driven relinks so a later
# rebuild cannot regress to the v3 mislinks.
R2_CORRECTION = {
    "overcome": ("overcome", "base"),
    "overcame": ("overcome", "irregular-past"),
    "overcoming": ("overcome", "ing"),
    "number": ("number", "base"),
    "numbers": ("number", "s"),
    "ragged": ("ragged", "base"),
    "wicked": ("wicked", "base"),
    "blessed": ("blessed", "base"),
    "aged": ("aged", "base"),
    "learned": ("learn", "ed"),
    "bits": ("bit", "s"),
    "bitten": ("bitten", "base"),
    "grounds": ("ground", "s"),
    "grinding": ("grinding", "base"),
    "beaten": ("beat", "irregular-past"),
    "beating": ("beat", "ing"),
}

# Class C2: past participles mapped to their irregular-past family.
C2_LINKED = {
    "been": ("be", "irregular-past"),
    "done": ("do", "irregular-past"),
    "gone": ("go", "irregular-past"),
    "taken": ("take", "irregular-past"),
    "seen": ("see", "irregular-past"),
    "known": ("know", "irregular-past"),
    "begun": ("begin", "irregular-past"),
    "spoken": ("speak", "irregular-past"),
    "written": ("write", "irregular-past"),
    "given": ("give", "irregular-past"),
    "risen": ("rise", "irregular-past"),
    "fallen": ("fall", "irregular-past"),
    "grown": ("grow", "irregular-past"),
}

# Class C3: auxiliary / linking-verb conjugation. Present non-3sg ``are`` /
# ``am`` have no slot in the nine-class taxonomy and remain base (documented gap).
C3_LINKED = {
    "has": ("have", "s"),
    "being": ("be", "ing"),
    "does": ("do", "s"),
    "was": ("be", "irregular-past"),
    "were": ("be", "irregular-past"),
    "is": ("be", "s"),
    "did": ("do", "irregular-past"),
    "had": ("have", "irregular-past"),
}
C3_BASE = {"are": ("are", "base"), "am": ("am", "base")}

# Class C4: plural-only / denominal nouns stay base; real plural ``feelings``
# links to its attested singular.
C4_BASE = ["bates", "stairs", "amends", "stockings", "glasses"]
C4_LINKED = {"feelings": ("feeling", "s")}

EXTRA_LINKED = {"used": ("use", "ed"), "better": ("well", "er")}


def _expectation(
    by_surface: dict[str, dict], lemma_by_id: dict[int, str]
) -> dict[str, tuple[str, str]]:
    resolved: dict[str, tuple[str, str]] = {}
    for surface, entry in by_surface.items():
        resolved[surface] = (lemma_by_id[entry["lemma_id"]], entry["form"])
    return resolved


def test_class_a_closed_class_surfaces_stay_base():
    _manifest, surface_map, lemma_vocab, _ = _load()
    resolved = _expectation(_by_surface(surface_map), _lemma_by_id(lemma_vocab))
    for surface in A_BASE:
        assert resolved[surface] == (surface, "base"), surface


def test_class_b_regular_conjugation_links():
    _manifest, surface_map, lemma_vocab, _ = _load()
    resolved = _expectation(_by_surface(surface_map), _lemma_by_id(lemma_vocab))
    for surface, expected in B_LINKED.items():
        assert resolved[surface] == expected, surface


def test_class_c1_irregular_preterites_link():
    _manifest, surface_map, lemma_vocab, _ = _load()
    resolved = _expectation(_by_surface(surface_map), _lemma_by_id(lemma_vocab))
    for surface, expected in C1_LINKED.items():
        assert resolved[surface] == expected, surface
    for surface, expected in C1_BASE.items():
        assert resolved[surface] == expected, surface
    for surface, expected in C1_UNRESOLVED.items():
        assert resolved[surface] == expected, surface


def test_r2_correction_regressions():
    _manifest, surface_map, lemma_vocab, _ = _load()
    resolved = _expectation(_by_surface(surface_map), _lemma_by_id(lemma_vocab))
    for surface, expected in R2_CORRECTION.items():
        assert resolved[surface] == expected, surface


def test_r2_no_hyphenated_or_stem_concatenation_lemmas():
    _manifest, surface_map, lemma_vocab, _ = _load()
    lemma_by_id = _lemma_by_id(lemma_vocab)
    for row in lemma_vocab["lemmas"]:
        lemma = lemma_by_id[row["lemma_id"]]
        assert "-" not in lemma, lemma


def test_class_c2_participles_link_to_irregular_family():
    _manifest, surface_map, lemma_vocab, _ = _load()
    resolved = _expectation(_by_surface(surface_map), _lemma_by_id(lemma_vocab))
    for surface, expected in C2_LINKED.items():
        assert resolved[surface] == expected, surface


def test_class_c3_auxiliary_conjugation():
    _manifest, surface_map, lemma_vocab, _ = _load()
    resolved = _expectation(_by_surface(surface_map), _lemma_by_id(lemma_vocab))
    for surface, expected in C3_LINKED.items():
        assert resolved[surface] == expected, surface
    for surface, expected in C3_BASE.items():
        assert resolved[surface] == expected, surface


def test_class_c4_plural_only_and_real_plural():
    _manifest, surface_map, lemma_vocab, _ = _load()
    resolved = _expectation(_by_surface(surface_map), _lemma_by_id(lemma_vocab))
    for surface in C4_BASE:
        assert resolved[surface] == (surface, "base"), surface
    for surface, expected in C4_LINKED.items():
        assert resolved[surface] == expected, surface


def test_extra_target_words():
    _manifest, surface_map, lemma_vocab, _ = _load()
    resolved = _expectation(_by_surface(surface_map), _lemma_by_id(lemma_vocab))
    for surface, expected in EXTRA_LINKED.items():
        assert resolved[surface] == expected, surface


# --- Determinism and manifest integrity -------------------------------------- #


def test_two_builds_are_byte_identical():
    manifest, _sm, _lv, _ft = _load()
    assert manifest["determinism"]["byte_identical"] is True
    for file_name, a_hash in manifest["determinism"]["build_a_sha256"].items():
        b_hash = manifest["determinism"]["build_b_sha256"][file_name]
        assert a_hash == b_hash, file_name


def test_manifest_hashes_match_written_files():
    manifest, _sm, _lv, _ft = _load()
    for file_name, recorded in manifest["files"].items():
        data = (_RUN_DIR / "data" / file_name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == recorded["sha256"], file_name


def test_table_invariants_all_pass():
    manifest, _sm, _lv, _ft = _load()
    for invariant in manifest["invariants"]:
        assert invariant["passed"] is True, invariant["name"]


def test_no_unmapped_words_and_no_duplicate_surface_ids():
    _manifest, surface_map, _lv, _ft = _load()
    entries = surface_map["entries"]
    assert surface_map["coverage"]["unmapped"] == 0
    ids = [entry["surface_id"] for entry in entries]
    assert len(ids) == len(set(ids))


# --- Realizer round-trip ----------------------------------------------------- #


def test_every_row_round_trips_through_unified_realizer():
    _manifest, surface_map, lemma_vocab, _ = _load()
    lemma_by_id = _lemma_by_id(lemma_vocab)
    errors: list[tuple[str, str, str]] = []
    for entry in surface_map["entries"]:
        lemma = lemma_by_id[entry["lemma_id"]]
        if entry["surface"] not in realize_all(lemma, entry["form"]):
            errors.append((entry["surface"], lemma, entry["form"]))
    assert errors == []


# --- Lemma attestation / corroboration audit -------------------------------- #


def test_unattested_corroborated_lemmas_have_citing_surfaces():
    manifest, surface_map, lemma_vocab, _ = _load()
    surfaces = {entry["surface"] for entry in surface_map["entries"]}
    corroborated = manifest["stats"]["unattested_corroborated_lemmas"]
    assert len(corroborated) >= 1
    for record in corroborated:
        assert record["citing_surfaces"], record["lemma"]
        for citing in record["citing_surfaces"]:
            assert citing in surfaces, (record["lemma"], citing)

    # Every lemma either is itself an attested surface or appears in the
    # corroborated list.
    lemma_by_id = _lemma_by_id(lemma_vocab)
    corroborated_names = {record["lemma"] for record in corroborated}
    for row in lemma_vocab["lemmas"]:
        lemma = lemma_by_id[row["lemma_id"]]
        if lemma not in surfaces:
            assert lemma in corroborated_names, lemma


# --- Form distribution sanity ------------------------------------------------ #


def test_form_distribution_matches_manifest():
    manifest, _sm, _lv, _ft = _load()
    shares = manifest["stats"]["form_token_share"]
    # Derivational -ly is excluded by the accepted linguistic line.
    assert shares["ly"] == 0.0
    assert shares["base"] == pytest.approx(0.8398, abs=1e-4)
    assert manifest["stats"]["sizes"]["word_tokens"] == 806849
    # Recorded form tokens must reconcile with the manifest counts.
    expected_tokens = manifest["stats"]["form_tokens"]
    assert sum(expected_tokens.values()) == 806849


# --- Held-out separation ----------------------------------------------------- #


def test_held_out_roles_are_registered_as_test():
    held_out.verify_roles()
    assert held_out.HELD_OUT_IDS == frozenset({105, 1400})


def test_train_stream_rejects_held_out_segment_105():
    segment = SimpleNamespace(book_id=105)
    with pytest.raises(held_out.HeldOutLeakError) as ctx:
        held_out.verify_train_segments([segment])
    assert "105" in str(ctx.value)


def test_train_stream_rejects_held_out_segment_1400():
    segment = SimpleNamespace(book_id=1400)
    with pytest.raises(held_out.HeldOutLeakError) as ctx:
        held_out.verify_train_segments([segment])
    assert "1400" in str(ctx.value)


def test_train_stream_accepts_train_segment():
    train_id = next(iter(held_out.TRAIN_IDS))
    held_out.verify_train_segments([SimpleNamespace(book_id=train_id)])
