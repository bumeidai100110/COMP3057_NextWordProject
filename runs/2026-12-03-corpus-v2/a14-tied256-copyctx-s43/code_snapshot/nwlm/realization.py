"""Unified lemma/form realizer: the single implementation shared by table
build validation and training-time decoding.

This module replaces both the old concatenating ``nwlm.morphology.realize``
(``stop + ed -> "stoped"``, irregular-past always ``None``) and the separate
``nwlm.orthographic.realize_orthographic`` counterfactual realizer. There is
exactly one rule set here; every consumer (table builder, validator,
morphological decoder) calls into this module.

The nine frozen form classes are unchanged:
``base``, ``s``, ``ed``, ``ing``, ``er``, ``est``, ``ly``, ``'s``,
``irregular-past``.

Regular orthographic rules implemented here:

* silent-e reduction before ``-ed`` / ``-ing`` / ``-er`` / ``-est``;
* final-consonant doubling on a CVC stem (and stress-final ``-or`` stems);
* ``y`` restoration after a preceding consonant (``-y -> -ies/-ied/-ier/-iest``);
* plural ``-es`` after sibilants and ``-o``.

Irregular forms (irregular preterites, past participles, irregular
plurals / 3sg, irregular comparatives) are owned by the static maps in
:mod:`nwlm.irregular_data`, generated offline from the lemminflect dictionary.
A lemma may map to several irregular surfaces under one form (for example
``be`` -> ``was`` / ``been`` under ``irregular-past``); :func:`realize_all`
returns the full list, while :func:`realize` returns the first surface so
existing single-string callers keep working.
"""

from __future__ import annotations

from . import irregular_data
from .morphology import FORM_CLASSES

_VOWELS = set("aeiou")
_CONSONANTS = set("bcdfghjklmnpqrstvwxyz")


def _vowel_count(lemma: str) -> int:
    return sum(char in _VOWELS for char in lemma)


def _doubling_eligible(lemma: str) -> bool:
    """Return True when the stem doubles its final consonant.

    Covers monosyllabic CVC stems (``stop``, ``run``) and stress-final verbs
    ending in ``-or`` (``abhor``, ``refer``). Multisyllabic CVC-looking stems
    such as ``water`` or ``daughter`` are not doubled; without stress marks
    the realizer conserves the plain concatenation for them.
    """
    if len(lemma) < 3:
        return False
    first, middle, last = lemma[-3], lemma[-2], lemma[-1]
    if not (first in _CONSONANTS and middle in _VOWELS and last in _CONSONANTS):
        return False
    if last in "wxy":
        return False
    if _vowel_count(lemma) == 1:
        return True
    return lemma.endswith("or") and len(lemma) <= 6


def _y_after_consonant(lemma: str) -> bool:
    """Return True when the stem ends in consonant + ``y``."""
    return len(lemma) >= 2 and lemma[-1] == "y" and lemma[-2] in _CONSONANTS


def regular_s(lemma: str) -> str:
    """Regular plural / 3sg surface."""
    if lemma[-1] in "sxz" or lemma.endswith("ch") or lemma.endswith("sh"):
        return lemma + "es"
    if lemma[-1] == "o":
        return lemma + "es"
    if _y_after_consonant(lemma):
        return lemma[:-1] + "ies"
    return lemma + "s"


def regular_ed(lemma: str) -> str:
    """Regular past / past-participle surface."""
    if lemma[-1] == "e":
        return lemma + "d"
    if _y_after_consonant(lemma):
        return lemma[:-1] + "ied"
    if _doubling_eligible(lemma):
        return lemma + lemma[-1] + "ed"
    return lemma + "ed"


def regular_ing(lemma: str) -> str:
    """Regular gerund / present participle surface."""
    if lemma[-1] == "e":
        return lemma[:-1] + "ing"
    if _doubling_eligible(lemma):
        return lemma + lemma[-1] + "ing"
    return lemma + "ing"


def regular_er(lemma: str) -> str:
    """Regular comparative surface."""
    if lemma[-1] == "e":
        return lemma + "r"
    if _y_after_consonant(lemma):
        return lemma[:-1] + "ier"
    if _doubling_eligible(lemma):
        return lemma + lemma[-1] + "er"
    return lemma + "er"


def regular_est(lemma: str) -> str:
    """Regular superlative surface."""
    if lemma[-1] == "e":
        return lemma + "st"
    if _y_after_consonant(lemma):
        return lemma[:-1] + "iest"
    if _doubling_eligible(lemma):
        return lemma + lemma[-1] + "est"
    return lemma + "est"


def realize_all(lemma: str, form: str) -> list[str]:
    """Return every surface the realizer produces for ``(lemma, form)``.

    Args:
        lemma: Lemma string from the lemma table.
        form: One of :data:`FORM_CLASSES`.

    Returns:
        Sorted list of reconstructed surfaces. An empty list means the
        combination cannot be assembled (unknown form, empty lemma, or an
        irregular lemma absent from the static irregular maps).
    """
    if not isinstance(lemma, str) or lemma == "":
        return []
    if form not in FORM_CLASSES:
        return []

    if form == "base":
        return [lemma]
    if form == "s":
        irregular = irregular_data.IRREGULAR_S.get(lemma)
        if irregular:
            return sorted(irregular)
        return [regular_s(lemma)]
    if form == "ed":
        return [regular_ed(lemma)]
    if form == "ing":
        irregular = irregular_data.IRREGULAR_ING.get(lemma)
        if irregular:
            return sorted(irregular)
        return [regular_ing(lemma)]
    if form == "er":
        comparative = irregular_data.IRREGULAR_COMP.get(lemma)
        if comparative and "er" in comparative:
            return [comparative["er"]]
        return [regular_er(lemma)]
    if form == "est":
        comparative = irregular_data.IRREGULAR_COMP.get(lemma)
        if comparative and "est" in comparative:
            return [comparative["est"]]
        return [regular_est(lemma)]
    if form == "ly":
        return [lemma + "ly"]
    if form == "'s":
        return [lemma + "'s"]
    if form == "irregular-past":
        # Keep the generator's preterite-first ordering.
        return list(irregular_data.IRREGULAR_PAST.get(lemma, []))
    return []


def realize(lemma: str, form: str) -> str | None:
    """Assemble one surface string from a lemma and a form.

    Returns the first surface of :func:`realize_all`, or ``None`` when the
    combination cannot be assembled.
    """
    surfaces = realize_all(lemma, form)
    return surfaces[0] if surfaces else None
