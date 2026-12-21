"""Tests for the v3 lemma-map rule packs: contractions, suffix fallback,
be-clitic arbitration, attestation guard and determinism."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from nwlm.data import Vocabulary  # noqa: E402
from nwlm.lexicon_v3 import (  # noqa: E402
    build_lexicon_v3,
    resolve_contraction,
    suffix_fallback_candidate,
)

HEADS = {
    "do", "does", "did", "be", "am", "is", "are", "was", "were", "have", "has",
    "had", "can", "could", "will", "would", "shall", "should", "may", "might",
    "must", "need", "ought", "dare", "i", "you", "he", "she", "it", "we",
    "they", "there", "here", "that", "this", "what", "who", "where", "how",
    "which", "everything", "one", "everybody", "somebody", "nobody", "something",
    "madam", "over", "never", "ever",
}


def _build(words: list[str], contractions: bool = True, fallback: bool = True):
    counts = [10] * len(words)
    vocab = Vocabulary.from_itos(words, token_counts=counts)
    freq = dict(zip(words, counts, strict=True))
    return build_lexicon_v3(
        vocab,
        [],
        proper_types=set(),
        data_dir=None,
        surface_freq=freq,
        contractions=contractions,
        suffix_fallback=fallback,
    )


def _entry(tables, surface: str) -> dict:
    for entry in tables.surface_map["entries"]:
        if entry["surface"] == surface:
            return entry
    raise AssertionError(f"surface missing: {surface}")


def _lemma(tables, lemma_id: int) -> str:
    for row in tables.lemma_vocab["lemmas"]:
        if row["lemma_id"] == lemma_id:
            return row["lemma"]
    raise AssertionError(f"lemma missing: {lemma_id}")


def test_negated_auxiliary_branches() -> None:
    words = sorted(HEADS | {
        "don't", "didn't", "doesn't", "isn't", "aren't", "wasn't", "weren't",
        "haven't", "hasn't", "hadn't", "can't", "couldn't", "won't", "shan't",
        "wouldn't", "shouldn't", "mustn't", "mightn't", "needn't", "oughtn't",
    })
    tables = _build(words)
    expected = {
        "don't": "do", "didn't": "do", "doesn't": "do",
        "isn't": "be", "aren't": "be", "wasn't": "be", "weren't": "be",
        "haven't": "have", "hasn't": "have", "hadn't": "have",
        "can't": "can", "couldn't": "could", "won't": "will", "shan't": "shall",
        "wouldn't": "would", "shouldn't": "should", "mustn't": "must",
        "mightn't": "might", "needn't": "need", "oughtn't": "ought",
    }
    for surface, head in expected.items():
        entry = _entry(tables, surface)
        assert _lemma(tables, entry["lemma_id"]) == head, surface
        assert entry["source"] == "contraction"
        assert entry["decomp"]["clitic"] == "not", surface


def test_pronoun_clitic_branches() -> None:
    words = sorted(HEADS | {
        "i'm", "i'll", "you're", "i've", "he'd", "she'd", "we'll", "they've",
        "there'll", "that'll", "what'll", "who've",
    })
    tables = _build(words)
    expected = {
        "i'm": ("i", "am"), "i'll": ("i", "will"), "you're": ("you", "are"),
        "i've": ("i", "have"), "he'd": ("he", "would|had"),
        "she'd": ("she", "would|had"), "we'll": ("we", "will"),
        "they've": ("they", "have"), "there'll": ("there", "will"),
        "that'll": ("that", "will"), "what'll": ("what", "will"),
        "who've": ("who", "have"),
    }
    for surface, (head, clitic) in expected.items():
        entry = _entry(tables, surface)
        assert _lemma(tables, entry["lemma_id"]) == head, surface
        assert entry["decomp"]["clitic"] == clitic, surface


def test_curly_apostrophe_is_normalized() -> None:
    candidate = resolve_contraction("don\u2019t", {"do"})
    assert candidate is not None
    assert candidate.lemma == "do"
    assert resolve_contraction("don't", {"do"}) == candidate


def test_be_clitic_is_not_possessive() -> None:
    words = sorted(HEADS | {"it's", "that's", "there's", "he's", "she's",
                            "what's", "here's", "where's", "who's", "how's",
                            "everything's", "one's"})
    tables = _build(words)
    for surface in ("it's", "that's", "there's", "he's", "she's", "what's",
                    "here's", "where's", "who's", "how's", "everything's"):
        entry = _entry(tables, surface)
        assert entry["source"] == "contraction", surface
        assert entry["form"] == "contraction", surface
        assert entry["decomp"]["clitic"] == "is|has", surface
    # The indefinite pronoun keeps the possessive link; the contraction
    # resolver must not claim it.
    assert resolve_contraction("one's", HEADS) is None
    entry = _entry(tables, "one's")
    assert entry["form"] == "'s"


def test_affix_chains_oracle_and_fallback() -> None:
    words = sorted({
        "study", "studies", "run", "running", "happy", "happily", "county",
        "counties", "reflection", "reflections", "wrangle", "wrangler",
        "true", "truer", "gallant", "gallantly", "bland", "blandly",
    })
    tables = _build(words)
    expected = {
        "studies": "study", "running": "run", "happily": "happy",
        "counties": "county", "reflections": "reflection",
        "wrangler": "wrangle", "truer": "true", "gallantly": "gallant",
        "blandly": "bland",
    }
    for surface, head in expected.items():
        entry = _entry(tables, surface)
        assert _lemma(tables, entry["lemma_id"]) == head, surface


def test_fallback_rejects_unattested_stem() -> None:
    # The stripped stem must be an attested Stage-1 surface; otherwise the
    # candidate is rejected even when the suffix looks regular.
    assert suffix_fallback_candidate("deteriorating", {"run", "running"}, set()) is None
    assert suffix_fallback_candidate("tantalized", {"run"}, set()) is None


def test_no_lemma_leaves_the_attested_vocabulary() -> None:
    words = sorted(HEADS | {
        "don't", "i'm", "counties", "reflections", "wrangler", "happily",
    })
    vocab = Vocabulary.from_itos(words, token_counts=[10] * len(words))
    tables = _build(words)
    for entry in tables.surface_map["entries"]:
        lemma = _lemma(tables, entry["lemma_id"])
        assert lemma in vocab.itos, lemma


def test_resolution_is_idempotent() -> None:
    heads = {"do", "i", "you", "county", "reflection"}
    for surface in ("don't", "i'm", "you're"):
        first = resolve_contraction(surface, heads)
        second = resolve_contraction(surface, heads)
        assert first == second
    for surface in ("counties", "reflections"):
        first = suffix_fallback_candidate(surface, heads, set())
        second = suffix_fallback_candidate(surface, heads, set())
        assert first == second


def test_double_build_is_byte_identical() -> None:
    words = sorted(HEADS | {"don't", "i'm", "counties", "happily", "wrangler"})
    a = _build(words)
    b = _build(words)
    assert a.surface_map["entries"] == b.surface_map["entries"]
    assert a.lemma_vocab["lemmas"] == b.lemma_vocab["lemmas"]
