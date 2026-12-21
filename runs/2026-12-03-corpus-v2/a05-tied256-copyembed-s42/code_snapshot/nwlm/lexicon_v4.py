"""v4 lemma-map domain: auditable exclusion classes, guarded suffix recovery,
``-er`` / ``-ing`` disambiguation labels and the two-denominator metric.

The v4 map builds on top of the frozen v3 product: only surfaces the v3
arbiter left as ``identity`` may move. Every v3 admitted mapping is preserved
verbatim (regression guard in the builder and in ``test_lemma_map_v4``).

Metric (written down before any repair):

* Numerator: unresolved identity tokens among **inflectable** words
  (``lemma == surface``, no attested family member in the map).
* Denominator: total inflectable word tokens in the corpus vocabulary.
* Three exclusion classes: closed-class function words, non-word tokens, pure
  proper nouns. ``be / have / do`` full families stay inside the denominator.
"""

from __future__ import annotations

from dataclasses import dataclass

from .morphology import _undouble
from .realization import regular_ed, regular_er, regular_est, regular_ing, regular_s

# ---------------------------------------------------------------------------
# Exclusion classes (auditable, exported to ``closure_exclusions.json``)
# ---------------------------------------------------------------------------

EXCLUSION_REASONS: dict[str, str] = {
    "closed_function_word": (
        "Closed-class function word: the identity lemma is the correct head; "
        "the type has no observed inflectional family in this vocabulary."
    ),
    "numeral": (
        "Cardinal, ordinal, month or day lexical item; no productive "
        "inflectional paradigm is observed in this corpus."
    ),
    "proper_noun": (
        "Proper noun from the capitalisation collector or title-context "
        "surname list; the surface keeps its own name lemma."
    ),
    "non_word": (
        "Punctuation, digit, Roman numeral, special token or other "
        "non-alphabetic token; excluded from the lemma head by Stage-1."
    ),
    "aux_family_kept": (
        "be/have/do suppletive auxiliary form: kept inside the inflectable "
        "denominator but not counted as a resolution failure, because the "
        "coarse nine-class taxonomy has no slot for the supplied present "
        "non-3sg / plural preterite forms."
    ),
}

_CLOSED_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        # articles
        "a", "an", "the",
        # personal / possessive pronouns
        "i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your",
        "yours", "he", "him", "his", "she", "her", "hers", "it", "its",
        "they", "them", "their", "theirs", "thou", "thee", "thine", "ye",
        "myself", "yourself", "himself", "herself", "itself", "ourselves",
        "yourselves", "themselves", "oneself",
        # wh-words / relatives / interrogatives
        "who", "whom", "whose", "which", "what", "whoever", "whatever",
        "whichever", "whomever", "whosoever", "whomsoever", "whosever",
        "where", "when", "why", "how", "however", "wherever", "whenever",
        "hither", "thither", "whither", "hence", "thence", "whence",
        # determiners / indefinite pronouns
        "this", "that", "these", "those", "such", "same", "other",
        "another", "some", "any", "every", "no", "all", "both", "each",
        "either", "neither", "none", "one", "someone", "somebody",
        "anyone", "anybody", "something", "anything", "everyone",
        "everybody", "everything", "nobody", "nothing", "somewhere",
        "anywhere", "everywhere", "many", "much", "few", "little",
        "several", "enough", "half",
        # prepositions
        "of", "in", "on", "at", "to", "for", "with", "from", "by",
        "about", "into", "through", "during", "before", "after", "above",
        "below", "under", "between", "among", "behind", "beside",
        "besides", "near", "off", "out", "up", "down", "over", "against",
        "without", "within", "along", "across", "beyond", "toward",
        "towards", "upon", "per", "via", "till", "until", "unto", "round",
        "past", "amid", "amidst", "amongst", "concerning", "considering",
        "except", "like", "unlike", "than", "as",
        # conjunctions / complementizers
        "and", "but", "or", "nor", "so", "yet", "if", "because",
        "although", "though", "while", "whereas", "unless", "since",
        "that", "lest", "whether",
        # modal auxiliaries (closed; need / dare / used stay verbal)
        "can", "could", "will", "would", "shall", "should", "may", "might",
        "must", "ought",
        # honorifics and interjections
        "mr", "mrs", "ms", "dr", "miss", "oh", "o", "alas", "hello",
        "yes", "no", "indeed",
    }
)

_NUMERAL_WORDS: frozenset[str] = frozenset(
    {
        "one", "two", "three", "four", "five", "six", "seven", "eight",
        "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
        "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
        "forty", "fifty", "sixty", "hundred", "thousand", "first", "second",
        "third", "january", "february", "march", "april", "june", "july",
        "august", "september", "october", "november", "december", "monday",
        "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    }
)

# be/have/do base forms and their supplied present/plural forms that the
# coarse taxonomy leaves identity. Derived contraction members are added by
# the builder from the v3 clusters.
_AUX_BASE_FORMS: frozenset[str] = frozenset(
    {
        "be", "am", "is", "are", "was", "were", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "done",
        "doing",
    }
)

AUX_FAMILY_LEMMAS: frozenset[str] = frozenset({"be", "have", "do"})


def classify_surface(
    surface: str,
    *,
    proper_types: set[str],
    non_word_types: set[str],
    aux_family_surfaces: set[str],
) -> str | None:
    """Return the exclusion class for ``surface``, or ``None`` when it is an
    inflectable word token.

    The lookup order is fixed: non-word, auxiliary family, proper noun,
    closed function word, numeral.
    """
    if surface in non_word_types:
        return "non_word"
    if surface in aux_family_surfaces or surface in _AUX_BASE_FORMS:
        return "aux_family_kept"
    if surface in proper_types:
        return "proper_noun"
    if surface in _CLOSED_FUNCTION_WORDS:
        return "closed_function_word"
    if surface in _NUMERAL_WORDS:
        return "numeral"
    return None


# ---------------------------------------------------------------------------
# Guarded v4 recovery
# ---------------------------------------------------------------------------

# Supplemental irregular comparatives / superlatives missing from the shared
# realizer. Head lemma must itself be an attested Stage-1 surface.
_IRREG_SUPP: dict[str, tuple[str, str]] = {
    "farther": ("far", "er"),
    "furthest": ("far", "est"),
    "elder": ("old", "er"),
    "eldest": ("old", "est"),
    "better": ("good", "er"),
    "best": ("good", "est"),
    "worse": ("bad", "er"),
    "worst": ("bad", "est"),
}

# Dialect / archaic / respelled contraction surfaces recovered to their head
# lemma. ``head`` must be an attested Stage-1 surface; otherwise the caller
# keeps the identity fallback. ``note`` records the dropped or restored
# component for the audit trail.
_DIALECT_HEADS: dict[str, tuple[str, str]] = {
    "yo're": ("you", "are"),
    "yo'r": ("you", "are"),
    "yo'll": ("you", "will"),
    "yo'd": ("you", "would|had"),
    "yo've": ("you", "have"),
    "a'most": ("almost", ""),
    "wi'out": ("without", ""),
    "t'other": ("other", ""),
    "on'y": ("only", ""),
    "i'stead": ("instead", ""),
    "p'rhaps": ("perhaps", ""),
    "nat'ral": ("natural", ""),
    "reg'lar": ("regular", ""),
    "partic'lar": ("particular", ""),
    "gen'leman": ("gentleman", ""),
    "cap'n": ("captain", ""),
    "e'en": ("even", ""),
    "ag'in": ("against", ""),
    "some'at": ("somewhat", ""),
    "for'ard": ("forward", ""),
    "north'ard": ("northward", ""),
    "south'ard": ("southward", ""),
    "dev'lish": ("devilish", ""),
    "mista'en": ("mistaken", ""),
    "know'd": ("know", "ed"),
    "see'd": ("see", "ed"),
    "com'd": ("come", "ed"),
    "gi'en": ("give", "en"),
    "ta'en": ("take", "en"),
    "gi'e": ("give", ""),
    "forgi'e": ("forgive", ""),
    "b'lieve": ("believe", ""),
    "s'pose": ("suppose", ""),
    "pa'son": ("parson", ""),
    "mis'ess": ("mistress", ""),
    "d'ye": ("you", "clitic"),
    "d'you": ("you", "clitic"),
    "thou'rt": ("thou", "are"),
    "thou'lt": ("thou", "will"),
    "thou'st": ("thou", "s"),
    "thee't": ("thee", "clitic"),
    "thee'st": ("thee", "s"),
    "thee'dst": ("thee", "ed"),
    "thee'll": ("thee", "will"),
    "look'ee": ("look", "clitic"),
    "know'st": ("know", "s"),
    "think'st": ("think", "s"),
    "say'st": ("say", "s"),
    "may'st": ("may", "s"),
    "lik'st": ("like", "s"),
    "mean'st": ("mean", "s"),
    "dursn't": ("dare", "not"),
    "musn't": ("must", "not"),
    "havn't": ("have", "not"),
    "doan't": ("do", "not"),
}


@dataclass(frozen=True)
class V4Recovery:
    """One guarded v4 recovery candidate for an identity residual surface."""

    lemma: str
    form: str
    rule: str
    decomp: dict[str, str] | None = None


def _spellings(lemma: str, form: str) -> set[str]:
    """Conservative reconstructed spellings for a recovered (lemma, form).

    Includes the shared realizer output, plain stem concatenation, silent-e
    restoration, y-restoration and a final-consonant doubling reconstruction.
    The reverse side already undoubled the stem; this set only has to prove the
    surface can be regenerated from that stem.
    """
    if form == "s":
        return {regular_s(lemma)}
    if form == "ed":
        spells = {regular_ed(lemma), lemma + "ed", lemma + lemma[-1] + "ed"}
        if lemma.endswith("e"):
            spells.add(lemma + "d")
        if lemma.endswith("y"):
            spells.add(lemma[:-1] + "ied")
        return spells
    if form == "ing":
        spells = {regular_ing(lemma), lemma + "ing", lemma + lemma[-1] + "ing"}
        if lemma.endswith("e"):
            spells.add(lemma[:-1] + "ing")
        return spells
    if form == "er":
        spells = {regular_er(lemma), lemma + "er", lemma + lemma[-1] + "er"}
        if lemma.endswith("e"):
            spells.add(lemma + "r")
        if lemma.endswith("y"):
            spells.add(lemma[:-1] + "ier")
        return spells
    if form == "est":
        spells = {regular_est(lemma), lemma + "est", lemma + lemma[-1] + "est"}
        if lemma.endswith("e"):
            spells.add(lemma + "st")
        if lemma.endswith("y"):
            spells.add(lemma[:-1] + "iest")
        return spells
    if form == "ly":
        spells = {lemma + "ly"}
        if lemma.endswith("e"):
            spells.add(lemma[:-1] + "ly")
        if lemma.endswith("y"):
            spells.add(lemma[:-1] + "ily")
        return spells
    return set()


def _stem_candidates(surface: str, form: str) -> list[tuple[str, str]]:
    """(stem, rule label) pairs stripped for one inflectional suffix."""
    out: list[tuple[str, str]] = []
    if form == "s":
        if surface.endswith("ies") and len(surface) > 4:
            out.append((surface[:-3] + "y", "s-ies"))
        elif surface.endswith("es") and len(surface) > 3:
            out.append((surface[:-2], "s-es"))
        elif surface.endswith("s") and len(surface) > 2:
            out.append((surface[:-1], "s-plain"))
    elif form == "ed":
        if surface.endswith("ied") and len(surface) > 4:
            out.append((surface[:-3] + "y", "ed-y-restore"))
        elif surface.endswith("ed") and len(surface) > 3:
            plain = surface[:-2]
            out.extend(
                [
                    (plain, "ed-plain"),
                    (plain + "e", "ed-e-restore"),
                    (_undouble(plain), "ed-doubling"),
                ]
            )
    elif form == "ing":
        if surface.endswith("ing") and len(surface) > 4:
            plain = surface[:-3]
            out.extend(
                [
                    (plain, "ing-plain"),
                    (plain + "e", "ing-e-restore"),
                    (_undouble(plain), "ing-doubling"),
                ]
            )
    elif form == "er":
        if surface.endswith("ier") and len(surface) > 4:
            out.append((surface[:-3] + "y", "er-y-restore"))
        elif surface.endswith("er") and len(surface) > 3:
            plain = surface[:-2]
            out.extend(
                [
                    (plain, "er-plain"),
                    (plain + "e", "er-e-restore"),
                    (_undouble(plain), "er-doubling"),
                ]
            )
    elif form == "est":
        if surface.endswith("iest") and len(surface) > 5:
            out.append((surface[:-4] + "y", "est-y-restore"))
        elif surface.endswith("est") and len(surface) > 4:
            plain = surface[:-3]
            out.extend(
                [
                    (plain, "est-plain"),
                    (plain + "e", "est-e-restore"),
                    (_undouble(plain), "est-doubling"),
                ]
            )
    elif form == "ly":
        if surface.endswith("ly") and len(surface) > 3:
            plain = surface[:-2]
            out.append((plain, "ly-plain"))
            out.append((plain + "e", "ly-e-restore"))
            out.append((plain + "le", "ly-le-restore"))
            if surface.endswith("ily") and len(surface) > 4:
                out.append((surface[:-3] + "y", "ly-y-restore"))
    return out


def _pos_reading(pos_by_lemma: dict[str, set[str]] | None, lemma: str) -> set[str]:
    if not pos_by_lemma or lemma not in pos_by_lemma:
        return set()
    return set(pos_by_lemma[lemma])


def recover_surface(
    surface: str,
    word_types: set[str],
    proper_types: set[str],
    pos_by_lemma: dict[str, set[str]] | None = None,
) -> V4Recovery | None:
    """Recover one identity residual, or ``None`` when the conservative guard
    keeps the surface identity.

    Admission guard: the recovered lemma is itself an attested Stage-1
    surface, is not a proper noun, clears the length guard and reproduces
    the surface under one of the conservative spellings.
    """
    pos_by_lemma = pos_by_lemma or {}

    # 1. Supplemental irregular comparative / superlative.
    if surface in _IRREG_SUPP:
        lemma, form = _IRREG_SUPP[surface]
        if lemma in word_types and lemma not in proper_types:
            return V4Recovery(lemma, form, "irregular-supplemental")

    # 2. Dialect / archaic contraction head.
    if surface in _DIALECT_HEADS:
        head, note = _DIALECT_HEADS[surface]
        if head in word_types and head not in proper_types:
            decomp = {"head": head}
            if note:
                decomp["clitic"] = note
            return V4Recovery(head, "contraction", "dialect-contraction", decomp)

    # 3. Regular suffix rules.
    for form in ("s", "ed", "ing", "er", "est", "ly"):
        for stem, rule in _stem_candidates(surface, form):
            if stem not in word_types or stem in proper_types:
                continue
            min_len = 3 if form in ("s", "er", "est", "ly") else 2
            if len(stem) < min_len:
                continue
            if surface not in _spellings(stem, form):
                continue

            if form == "er":
                # Disambiguation: adjective/adverb stem with a productive
                # comparative -> comparative; otherwise a denominal /
                # agentive noun in -er. When the stem POS is unattested,
                # keep the agentive label but do not invent a comparative.
                stem_pos = _pos_reading(pos_by_lemma, stem)
                if stem_pos & {"ADJ", "ADV"}:
                    label = "er_comparative"
                else:
                    label = "er_agentive_noun"
                return V4Recovery(stem, "er", label)

            if form == "ing":
                stem_pos = _pos_reading(pos_by_lemma, stem)
                # A bare noun ending in -ing (e.g. ``something``,
                # ``darkling``) is not a participle; keep identity when the
                # stem has no verbal reading in the oracle.
                if stem_pos and "VERB" not in stem_pos:
                    continue
                return V4Recovery(stem, "ing", "ing_participle")

            rule_labels = {
                "s": "s_regular",
                "ed": "ed_regular",
                "est": "est_regular",
                "ly": "ly_adverb",
            }
            return V4Recovery(stem, form, rule_labels[form])

    return None
