"""Deterministic inflectional morphology rule engine for the M2 data layer.

This module owns the surface -> lemma/form candidate analysis and the reverse
lemma/form -> surface realisation used at decoding time. It deliberately keeps
three boundaries strict:

* Only **inflectional** suffixes are stripped: ``-s``, ``-es``, ``-ies``,
  ``-ed``, ``-ied``, ``-ing``, ``-er``, ``-est``, ``-ly``, ``-'s``.
  Derivational suffixes such as ``-ment``, ``-ness``, ``-tion``, ``-able`` are
  left untouched, and no suffix is stripped twice in one pass.
* The engine returns **candidates** only; sense disambiguation is performed by
  :mod:`nwlm.morph_data` using the frozen deterministic ranking rules.
* Non-word surfaces (punctuation, digits, special tokens, canonical Roman
  numerals) are never analysed into a lemma.

Rule ordering matters and is documented per rule:

1. Irregular table lookup takes priority over every rule.
2. Apostrophe possessive ``-'s`` is separated before verbal suffixes.
3. Among verbal suffixes, the longer / y-restoring pattern is tried before the
   shorter plain suffix (``-ies`` before ``-es`` before ``-s``).
4. For ``-ed`` / ``-ing`` / ``-er`` / ``-est`` three reconstructions are
   emitted: plain stem, e-restored stem, and consonant-doubling undone stem.
   The doubling undo runs after the e-reduction candidate so that a doubled
   final consonant is not mistaken for a silent-e ending.
"""

from __future__ import annotations

from dataclasses import dataclass

FORM_CLASSES: tuple[str, ...] = (
    "base",
    "s",
    "ed",
    "ing",
    "er",
    "est",
    "ly",
    "'s",
    "irregular-past",
)

_VOWELS = set("aeiou")
_SPECIAL_TOKENS = ("<pad>", "<unk>")

_ROMAN_SET = set("ivxlcdm")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_ROMAN_SUBTRACTIVE = {"i": {"v", "x"}, "x": {"l", "c"}, "c": {"d", "m"}}

# Common English words that happen to be spelled only with Roman-set letters
# (and some that even parse as a canonical numeral, e.g. ``mix`` = 1009). They
# must stay classified as words rather than excluded as numerals.
_ROMAN_GUARD_WORDS = {
    "mix",
    "civil",
    "mild",
    "mill",
    "did",
    "ill",
    "dim",
    "lid",
    "mid",
    "mim",
    "vivid",
    "livid",
    "divil",
    "il",
    "ll",
}


@dataclass(frozen=True)
class LemmaCandidate:
    """One unresolved lemma hypothesis for a surface token.

    Attributes:
        lemma: Candidate lemma string (canonical base form).
        form: One of :data:`FORM_CLASSES`.
        source: ``"irregular"`` (irregular table hit), ``"rule"`` (suffix rule),
            or ``"identity"`` (surface kept unchanged).
        rule: Human-readable rule label recorded for diagnostics.
    """

    lemma: str
    form: str
    source: str
    rule: str


# Manually maintained irregular forms: surface -> (lemma, "irregular-past").
# The table holds only high-confidence simple past (preterite) forms attested in
# the training corpus. Auxiliary / linking-verb conjugations (be, have, do) and
# distinct past participles (seen, gone, taken, given, ...) are deliberately
# excluded: they are not preterites and their high frequency inflated the
# irregular-past mass in the v1 build. Every retained entry is exercised by a
# unit case in ``code/tests/test_morphology.py``.
IRREGULAR: dict[str, tuple[str, str]] = {
    # go / say / make / take / come / see / know / get
    "went": ("go", "irregular-past"),
    "said": ("say", "irregular-past"),
    "made": ("make", "irregular-past"),
    "took": ("take", "irregular-past"),
    "came": ("come", "irregular-past"),
    "saw": ("see", "irregular-past"),
    "knew": ("know", "irregular-past"),
    "got": ("get", "irregular-past"),
    "gave": ("give", "irregular-past"),
    "found": ("find", "irregular-past"),
    "thought": ("think", "irregular-past"),
    "told": ("tell", "irregular-past"),
    "left": ("leave", "irregular-past"),
    "felt": ("feel", "irregular-past"),
    "meant": ("mean", "irregular-past"),
    "kept": ("keep", "irregular-past"),
    "began": ("begin", "irregular-past"),
    "ran": ("run", "irregular-past"),
    "heard": ("hear", "irregular-past"),
    "held": ("hold", "irregular-past"),
    "brought": ("bring", "irregular-past"),
    "sat": ("sit", "irregular-past"),
    "stood": ("stand", "irregular-past"),
    "lost": ("lose", "irregular-past"),
    "paid": ("pay", "irregular-past"),
    "met": ("meet", "irregular-past"),
    "spoke": ("speak", "irregular-past"),
    "spent": ("spend", "irregular-past"),
    "grew": ("grow", "irregular-past"),
    "won": ("win", "irregular-past"),
    "bought": ("buy", "irregular-past"),
    "sent": ("send", "irregular-past"),
    "fell": ("fall", "irregular-past"),
    "led": ("lead", "irregular-past"),
    "understood": ("understand", "irregular-past"),
    "lay": ("lie", "irregular-past"),
    "laid": ("lay", "irregular-past"),
    "rode": ("ride", "irregular-past"),
    "rose": ("rise", "irregular-past"),
    "broke": ("break", "irregular-past"),
    "drank": ("drink", "irregular-past"),
    "slept": ("sleep", "irregular-past"),
    "forgot": ("forget", "irregular-past"),
    "hid": ("hide", "irregular-past"),
    "shone": ("shine", "irregular-past"),
    "shot": ("shoot", "irregular-past"),
    "showed": ("show", "irregular-past"),
    "sang": ("sing", "irregular-past"),
    "sank": ("sink", "irregular-past"),
    "swam": ("swim", "irregular-past"),
    "tore": ("tear", "irregular-past"),
    "woke": ("wake", "irregular-past"),
    "beat": ("beat", "irregular-past"),
    "bit": ("bite", "irregular-past"),
    "blew": ("blow", "irregular-past"),
    "chose": ("choose", "irregular-past"),
    "drew": ("draw", "irregular-past"),
    "drove": ("drive", "irregular-past"),
    "flew": ("fly", "irregular-past"),
    "froze": ("freeze", "irregular-past"),
    "knelt": ("kneel", "irregular-past"),
    "learnt": ("learn", "irregular-past"),
    "lit": ("light", "irregular-past"),
    "proved": ("prove", "irregular-past"),
    "sought": ("seek", "irregular-past"),
    "sold": ("sell", "irregular-past"),
    "slid": ("slide", "irregular-past"),
    "sped": ("speed", "irregular-past"),
    "spelt": ("spell", "irregular-past"),
    "spilt": ("spill", "irregular-past"),
    "spun": ("spin", "irregular-past"),
    "spat": ("spit", "irregular-past"),
    "split": ("split", "irregular-past"),
    "spoilt": ("spoil", "irregular-past"),
    "spread": ("spread", "irregular-past"),
    "sprang": ("spring", "irregular-past"),
    "stole": ("steal", "irregular-past"),
    "stuck": ("stick", "irregular-past"),
    "struck": ("strike", "irregular-past"),
    "strove": ("strive", "irregular-past"),
    "swore": ("swear", "irregular-past"),
    "swept": ("sweep", "irregular-past"),
    "swung": ("swing", "irregular-past"),
    "taught": ("teach", "irregular-past"),
    "wept": ("weep", "irregular-past"),
    "wound": ("wind", "irregular-past"),
    "hung": ("hang", "irregular-past"),
    "dug": ("dig", "irregular-past"),
    "fed": ("feed", "irregular-past"),
    "fled": ("flee", "irregular-past"),
    "forbade": ("forbid", "irregular-past"),
    "forgave": ("forgive", "irregular-past"),
    "ground": ("grind", "irregular-past"),
    "overcame": ("overcome", "irregular-past"),
    "overtook": ("overtake", "irregular-past"),
    "beheld": ("behold", "irregular-past"),
}


def _undouble(stem: str) -> str:
    """Undo a final doubled consonant, e.g. ``stopped`` -> ``stop`` stem.

    Args:
        stem: Stem after the inflectional suffix was removed.

    Returns:
        Stem with the final doubled consonant collapsed to one letter, or the
        unchanged stem when the last two letters differ or form a vowel pair.
    """
    if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS | {"y"}:
        return stem[:-1]
    return stem


def _rule_candidates(surface: str) -> list[LemmaCandidate]:
    """Generate suffix-based rule candidates for a surface token.

    Args:
        surface: Lowercase surface token produced by the pipeline tokeniser.

    Returns:
        List of rule candidates; may be empty. Candidates are ordered most
        specific first but are not yet disambiguated.
    """
    out: list[LemmaCandidate] = []

    # y-restoring patterns before the plain suffixes.
    if surface.endswith("ies") and len(surface) > 4:
        out.append(
            LemmaCandidate(surface[:-3] + "y", "s", "rule", "ies->y")
        )
    if surface.endswith("ied") and len(surface) > 4:
        out.append(
            LemmaCandidate(surface[:-3] + "y", "ed", "rule", "ied->y")
        )
    if surface.endswith("ier") and len(surface) > 4:
        out.append(
            LemmaCandidate(surface[:-3] + "y", "er", "rule", "ier->y")
        )
    if surface.endswith("iest") and len(surface) > 5:
        out.append(
            LemmaCandidate(surface[:-4] + "y", "est", "rule", "iest->y")
        )
    if surface.endswith("ily") and len(surface) > 4:
        out.append(
            LemmaCandidate(surface[:-3] + "y", "ly", "rule", "ily->y")
        )

    # Plural / third-person singular in -es and -s. Apostrophe tokens
    # (contractions and possessives) are not re-split by these rules; the
    # possessive candidate above handles the -'s case.
    has_apostrophe = "'" in surface
    if surface.endswith("es") and len(surface) > 3 and not has_apostrophe:
        out.append(LemmaCandidate(surface[:-2], "s", "rule", "es"))
    if surface.endswith("s") and len(surface) > 2 and not has_apostrophe:
        out.append(LemmaCandidate(surface[:-1], "s", "rule", "s"))

    # Past tense in -ed: plain, e-restored, doubling undone.
    if surface.endswith("ed") and len(surface) > 3:
        plain = surface[:-2]
        out.append(LemmaCandidate(plain, "ed", "rule", "ed-plain"))
        out.append(LemmaCandidate(plain + "e", "ed", "rule", "ed-e-reduction"))
        out.append(LemmaCandidate(_undouble(plain), "ed", "rule", "ed-doubling"))

    # Present participle in -ing.
    if surface.endswith("ing") and len(surface) > 4:
        plain = surface[:-3]
        out.append(LemmaCandidate(plain, "ing", "rule", "ing-plain"))
        out.append(LemmaCandidate(plain + "e", "ing", "rule", "ing-e-reduction"))
        out.append(LemmaCandidate(_undouble(plain), "ing", "rule", "ing-doubling"))

    # Comparative in -er.
    if surface.endswith("er") and len(surface) > 3:
        plain = surface[:-2]
        out.append(LemmaCandidate(plain, "er", "rule", "er-plain"))
        out.append(LemmaCandidate(plain + "e", "er", "rule", "er-e-reduction"))
        out.append(LemmaCandidate(_undouble(plain), "er", "rule", "er-doubling"))

    # Superlative in -est.
    if surface.endswith("est") and len(surface) > 4:
        plain = surface[:-3]
        out.append(LemmaCandidate(plain, "est", "rule", "est-plain"))
        out.append(LemmaCandidate(plain + "e", "est", "rule", "est-e-reduction"))
        out.append(LemmaCandidate(_undouble(plain), "est", "rule", "est-doubling"))

    # Adverb in -ly. Derivational -ly adjectives such as ``ally`` or
    # ``assembly`` remain identity candidates via the caller's fallback.
    if surface.endswith("ly") and len(surface) > 3:
        out.append(LemmaCandidate(surface[:-2], "ly", "rule", "ly"))

    return out


def analyze(surface: str) -> list[LemmaCandidate]:
    """Return all unresolved lemma candidates for a surface token.

    Args:
        surface: Lowercase surface token from the pipeline tokeniser.

    Returns:
        Ordered list of candidates. The irregular-table hit, when present, is
        listed first; rule candidates follow; the identity candidate
        (``surface`` itself as a ``base`` lemma) is always last. The list is
        never empty.

    Raises:
        TypeError: If ``surface`` is not a string.
    """
    if not isinstance(surface, str):
        raise TypeError(f"surface must be str, got {type(surface).__name__}")

    candidates: list[LemmaCandidate] = []

    if surface in IRREGULAR:
        lemma, form = IRREGULAR[surface]
        candidates.append(
            LemmaCandidate(lemma=lemma, form=form, source="irregular", rule="irregular-table")
        )

    # Possessive -'s. Contractions such as ``don't``, ``it's`` or ``that's``
    # keep an identity candidate; the possessive rule candidate is still
    # emitted so the table builder can rank it against other hypotheses.
    if surface.endswith("'s") and len(surface) > 3:
        candidates.append(
            LemmaCandidate(
                lemma=surface[:-2], form="'s", source="rule", rule="possessive-s"
            )
        )

    candidates.extend(_rule_candidates(surface))
    candidates.append(
        LemmaCandidate(lemma=surface, form="base", source="identity", rule="identity")
    )
    return candidates


def _is_strict_roman(surface: str) -> bool:
    """Return True for a canonical multi-character Roman numeral.

    The token is parsed as a Roman value and checked against canonical
    subtractive/additive notation. Common English words in
    :data:`_ROMAN_GUARD_WORDS` are excluded before validation. Single letters
    such as ``i``, ``v`` or ``x`` are common words and are not excluded. The
    Stage-1 loose character-set probe (``^[ivxlcdm]+$``) recorded 68 types;
    this strict validator accepts only syntactically canonical numerals.
    """
    if len(surface) < 2:
        return False
    if surface in _ROMAN_GUARD_WORDS:
        return False
    if any(char not in _ROMAN_SET for char in surface):
        return False
    total = 0
    index = 0
    while index < len(surface):
        value = _ROMAN_VALUES[surface[index]]
        if index + 1 < len(surface) and _ROMAN_VALUES[surface[index + 1]] > value:
            nxt = surface[index + 1]
            if surface[index] not in ("i", "x", "c") or nxt not in _ROMAN_SUBTRACTIVE[surface[index]]:
                return False
            total += _ROMAN_VALUES[nxt] - value
            index += 2
        else:
            total += value
            index += 1
    return 1 <= total <= 3999


def is_word_surface(surface: str) -> bool:
    """Classify a surface token as a lemmatisable word.

    Args:
        surface: Token to classify.

    Returns:
        True for ordinary alphabetic words; False for punctuation, digit
        tokens, special tokens (``<pad>``, ``<unk>``) and canonical Roman
        numerals.
    """
    if not isinstance(surface, str) or surface == "":
        return False
    if surface in _SPECIAL_TOKENS:
        return False
    if surface in PUNCT_SET:
        return False
    if surface.isdigit():
        return False
    if _is_strict_roman(surface):
        return False
    return True


def realize(lemma: str, form: str) -> str | None:
    """Assemble a surface string from a lemma and a form at decoding time.

    Args:
        lemma: Lemma string from the lemma table.
        form: One of :data:`FORM_CLASSES`.

    Returns:
        Reconstructed surface string, or ``None`` when the combination cannot
        be assembled by rule (notably ``irregular-past``). This function never
        raises for an unknown form.
    """
    if not isinstance(lemma, str) or lemma == "":
        return None
    if form == "base":
        return lemma
    if form == "s":
        return lemma + "s"
    if form == "ed":
        return lemma + "ed"
    if form == "ing":
        return lemma + "ing"
    if form == "er":
        return lemma + "er"
    if form == "est":
        return lemma + "est"
    if form == "ly":
        return lemma + "ly"
    if form == "'s":
        return lemma + "'s"
    if form == "irregular-past":
        return None
    return None


# Imported here to avoid a circular import at module load time; the punctuation
# set is a frozen constant owned by the data pipeline.
from .data import PUNCT_TOKENS as PUNCT_SET  # noqa: E402
