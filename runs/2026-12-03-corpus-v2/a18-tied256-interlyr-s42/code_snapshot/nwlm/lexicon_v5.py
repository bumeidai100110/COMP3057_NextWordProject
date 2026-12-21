"""v5 lemma-map rules: dictionary-certified links and the proper-noun guard.

The v5 revision builds on the frozen v4 product and may move only surfaces the
v4 arbiter left as ``identity``. Two guarded rules are added:

* ``oracle_dict_link`` (R1): the lemminflect oracle supplies a lemma that is
  itself an attested vocabulary surface, is not a proper noun, and the surface
  appears inside that lemma's dictionary inflection table (a round-trip
  certificate). Regular suffix guessing is not used here.
* ``proper_guard_close`` (R3): a collector-marked name with no admitted
  same-head inflection variant in the map returns to the proper-noun
  exclusion class. The v4 guard relaxed any collector name that had an
  in-vocabulary spelling, regardless of head; R3 keeps that relaxation only
  for a genuine same-head family member.

Collector over-flags that are common words, interjections or family names
must stay inside the inflectable denominator; they are listed in
:data:`WATCHLIST` and are never closed by R3.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Collector false positives kept inflectable: common ethnonyms, surnames used
#: as common words, interjections and dialect exclamations. R3 must not close
#: these even though a capitalisation collector flagged them.
WATCHLIST: frozenset[str] = frozenset(
    {
        "english",
        "french",
        "christian",
        "brock",
        "cole",
        "perry",
        "gunnery",
        "skint",
        "vive",
        "byass",
        "amen",
        "aha",
        "hullo",
        "hah",
        "heigho",
        "nos",
    }
)


@dataclass(frozen=True)
class V5Recovery:
    """One certified v5 recovery candidate for an identity residual surface."""

    lemma: str
    form: str
    rule: str
    decomp: dict[str, str] | None = None


def _derive_form(pos: str, surface: str, lemma: str, inflections: dict) -> str:
    """Conservative form label from the certified dictionary reading."""
    if pos == "NOUN":
        return "s"
    if pos == "VERB":
        if surface in set(inflections.get("VBD") or []):
            return "irregular-past"
        if surface in set(inflections.get("VBN") or []):
            return "vbn"
        return "ed"
    if pos in ("ADJ", "ADV"):
        if surface in set(inflections.get("EST") or []):
            return "est"
        return "er"
    return "identity"


def oracle_dict_link(
    surface: str,
    word_types: set[str],
    proper_types: set[str],
) -> V5Recovery | None:
    """R1: return a dictionary-certified lemma, or ``None`` when not admitted.

    The lemma must be an attested vocabulary surface, not a proper noun, and the
    surface must occur in the lemma's own dictionary inflection table.
    """
    from lemminflect import getAllInflections, getAllLemmas

    try:
        reading = getAllLemmas(surface)
    except Exception:
        return None

    for pos, lemmas in reading.items():
        for lemma in lemmas:
            if lemma == surface or lemma not in word_types or lemma in proper_types:
                continue
            inflections = getAllInflections(lemma, pos) or {}
            if not any(surface in vals for vals in inflections.values()):
                continue
            form = _derive_form(pos, surface, lemma, inflections)
            decomp = {"head": lemma, "pos": pos, "certificate": "dictionary-roundtrip"}
            return V5Recovery(lemma, form, "oracle_dict_link", decomp)
    return None


def proper_guard_close(
    surface: str,
    proper_types: set[str],
    vocab_surfaces: set[str],
    lemma_by_surface: dict[str, str],
) -> bool:
    """R3: True when the collector name has no admitted same-head variant.

    Watchlist surfaces are exempt: they are common words / interjections the
    collector over-flags and stay inside the denominator.
    """
    if surface not in proper_types or surface in WATCHLIST:
        return False
    from .lexicon_v4 import inflectional_variants

    variants = inflectional_variants(surface, vocab_surfaces, lemma_by_surface)
    return not any(variant["same_head"] for variant in variants.values())
