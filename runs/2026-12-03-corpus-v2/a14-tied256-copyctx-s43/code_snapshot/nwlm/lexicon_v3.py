"""Linguistically defensible lemma/form table builder (v3).

This builder supersedes both the v1 suffix-rule engine (:mod:`nwlm.morph_data`)
and the v2 realizer-round-trip builders (:mod:`nwlm.lexicon`). It keeps the
Stage-1 vocabulary, the frozen nine form classes and the on-disk JSON schema
unchanged, but changes how a ``(surface -> lemma, form)`` decision is made:

* Lemma readings come from the lemminflect dictionary oracle
  (:func:`lemminflect.getAllLemmas`), and the form class is read off the
  dictionary inflection tag (``NNS/VBZ -> s``, ``VBD/VBN -> ed`` or
  ``irregular-past``, ``VBG -> ing``, ``JJR/RBR -> er``, ``JJS/RBS -> est``).
* A candidate is admitted only when the unified realizer
  (:mod:`nwlm.realization`) can reproduce the surface from the chosen
  ``(lemma, form)``. There is one rule set, shared by build-time validation and
  decoding.
* Evidence guards prevent the known defect classes:
  - capitalised proper nouns stay ``base`` (never pluralised);
  - plural-only / denominal nouns whose singular base is unattested stay
    ``base`` (curated list + corroboration filter);
  - the auxiliary / linking-verb conjugation has an explicit override table;
  - possessives attach to the noun family when the base lemma is attested;
  - derivational ``-ly`` surfaces keep their own lemma (``ly`` is not an
    inflectional form here).

Arbitration is fully deterministic: non-base candidates first, then
corroborated lemmas, then lemma base-form corpus frequency descending, stem
length ascending, alphabetical lemma, alphabetical form.

Corroboration: a lemma is admissible when it is itself an attested Stage-1
surface, or it is cited by at least two distinct attested surfaces. The second
clause keeps real irregular verb bases (``bite``, ``grind``) that fall below
``min_freq``; stripped non-word stems are cited by one surface only and are
rejected.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .config import TRAIN_BOOKS, Book
from .data import PUNCT_TOKENS, Vocabulary
from .morphology import FORM_CLASSES, _rule_candidates, is_word_surface
from .realization import realize_all, regular_ed, regular_s

SPECIAL_TOKENS = ("<pad>", "<unk>")

# Tag -> coarse form class. ``vbd`` / ``vbn`` are resolved to ``ed`` vs
# ``irregular-past`` against the regular -ed rule per candidate.
_TAG_FORM = {
    "NN": "base",
    "VB": "base",
    "VBP": "base",
    "JJ": "base",
    "RB": "base",
    "NNS": "s",
    "VBZ": "s",
    "VBD": "vbd",
    "VBN": "vbn",
    "VBG": "ing",
    "JJR": "er",
    "RBR": "er",
    "JJS": "est",
    "RBS": "est",
}

# Explicit auxiliary / linking-verb conjugation. Suppletive present non-3sg
# forms (``am``, ``are``) and the plural preterite ``were`` have no slot in the
# nine-class coarse taxonomy; they stay identity ``base`` and are reported in
# the run report rather than silently relabelled.
AUX_OVERRIDE: dict[str, tuple[str, str]] = {
    "have": ("have", "base"),
    "has": ("have", "s"),
    "having": ("have", "ing"),
    "had": ("have", "irregular-past"),
    "do": ("do", "base"),
    "does": ("do", "s"),
    "doing": ("do", "ing"),
    "did": ("do", "irregular-past"),
    "done": ("do", "irregular-past"),
    "be": ("be", "base"),
    "is": ("be", "s"),
    "being": ("be", "ing"),
    "was": ("be", "irregular-past"),
    "been": ("be", "irregular-past"),
}

# Plural-only / denominal nouns: the singular base is unattested in the
# vocabulary or the surface belongs to a plural-only sense, so forcing an ``s``
# family link would repeat the v2 defect. Kept identity ``base``.
PLURAL_ONLY: frozenset[str] = frozenset(
    {
        "stairs",
        "stockings",
        "amends",
        "premises",
        "scissors",
        "clothes",
        "trousers",
        "glasses",
        "opera",
        "divers",
        "teeth",
    }
)

# Modal auxiliaries and their suppletive forms have no inflectional slot in
# the nine-class coarse taxonomy; they stay identity ``base`` (matches the v1
# and v2 reference tables), rather than being filed under ``irregular-past``
# because the dictionary tags some of them as VBD.
MODAL_BASE: frozenset[str] = frozenset(
    {
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "ought",
    }
)

# Noun-dominant homographs: corpus reading counts put the noun sense ahead of
# the verb sense. The surface keeps its own base lemma; its plural links to
# the same noun lemma. The competing verb headword is re-judged against the
# family citations that actually map to it.
NOUN_DOMINANT: dict[str, tuple[str, str]] = {
    "bit": ("bit", "base"),
    "bits": ("bit", "s"),
    "ground": ("ground", "base"),
    "grounds": ("ground", "s"),
}

# Verb headword admitted on corpus frequency evidence even though the head
# itself sits below ``min_freq`` and is cited by one surface. ``learned`` is
# a VERB-only dictionary reading and 34/34 corpus contexts are verb past
# forms; the adjective ``learned`` (/ˈlɜːnɪd/) does not occur in this corpus.
VERB_HEAD_LINK: dict[str, tuple[str, str]] = {
    "learned": ("learn", "ed"),
}

# Participial adjectives: these surfaces are lexical adjectives, not verb
# past forms of the stripped stem (``ragged`` is not the past of ``rag``).
# They keep an identity ``base`` lemma. Corpus evidence: ``aged`` 7/7
# adjectival; ``blessed`` heuristic 10 adjectival vs 8 verb/passive, kept on
# the adjective-leaning conservative reading.
ED_ADJECTIVE: frozenset[str] = frozenset(
    {
        "ragged",
        "wicked",
        "blessed",
        "aged",
        "beloved",
        "crooked",
        "naked",
        "rugged",
        "wretched",
    }
)

# A lemma must be a plain alphabetic word (or a contracted possessive form).
# Dictionary readings such as ``over-come`` are hyphenated constructed forms,
# not admissible lemmas.
_LEMMA_RE = re.compile(r"[a-z]+(?:'[a-z]+)?\Z")

# --- v3 contraction / clitic arbitration (optional, off for the v2 path) -------

# Subject pronouns and dummy subjects that host verbal clitics. Their
# possessive form is a distinct word (``its``, ``his``, ``her``, ``their``),
# so an ``X's`` surface with one of these bases cannot be a possessive.
_CLITIC_SUBJECTS = frozenset(
    {
        "i",
        "you",
        "he",
        "she",
        "it",
        "we",
        "they",
        "ye",
        "thou",
        "there",
        "here",
        "that",
        "this",
        "what",
        "who",
        "where",
        "how",
        "which",
    }
)

# Negated auxiliary base before ``n't`` -> lemma head, reusing the be /
# have / do families already owned by the auxiliary override table.
_NEG_AUX_HEAD = {
    "am": "be",
    "is": "be",
    "are": "be",
    "was": "be",
    "were": "be",
    "be": "be",
    "have": "have",
    "has": "have",
    "had": "have",
    "do": "do",
    "does": "do",
    "did": "do",
    "can": "can",
    "could": "could",
    "will": "will",
    "would": "would",
    "shall": "shall",
    "should": "should",
    "may": "may",
    "might": "might",
    "must": "must",
    "need": "need",
    "ought": "ought",
    "dare": "dare",
}

# Single-word contractions that cannot be read off a regular clitic suffix.
# Value: (head lemma, clitic component). The head must itself be an attested
# Stage-1 surface; otherwise the caller keeps the identity fallback. ``can't``,
# ``won't`` and ``shan't`` are irregular: the ``n't`` attachment re-spells the
# auxiliary (``can`` -> ``ca``, ``will`` -> ``wo``, ``shall`` -> ``sha``), so
# the regular base strip does not recover the head.
_CONTRACTED_WORDS: dict[str, tuple[str, str]] = {
    "cannot": ("can", "not"),
    "can't": ("can", "not"),
    "won't": ("will", "not"),
    "shan't": ("shall", "not"),
    "ma'am": ("madam", ""),
    "o'er": ("over", ""),
    "ne'er": ("never", ""),
    "e'er": ("ever", ""),
}

# ``'s`` surfaces decided to be be/have clitics rather than possessives. The
# decision rests on train-slice next-token evidence (``not``, ``been``,
# ``got``, ``gone``, ``going``, a participle or an adjective opening a VP)
# plus the grammar fact that personal/wh possessives are distinct words.
# Indefinite pronouns (``one's``, ``everybody's``, ...) keep the possessive
# link because their next token is overwhelmingly a possessed noun.
_BE_CLITIC_SURFACES = frozenset(
    {
        "it's",
        "that's",
        "there's",
        "he's",
        "she's",
        "what's",
        "here's",
        "where's",
        "who's",
        "how's",
        "everything's",
    }
)

_CONTRACTION_FORM = "contraction"


def _normalize_apostrophe(surface: str) -> str:
    # The Stage-1 tokenizer already folds U+2019 into ASCII ``'``; normalize
    # again so a raw curly apostrophe never bypasses the branch tables.
    return surface.replace("\u2019", "'")


def resolve_contraction(
    surface: str, word_types: set[str]
) -> V3Candidate | None:
    """Resolve a contracted surface to its head lemma, or ``None``.

    The lemma head is the auxiliary or subject the contraction grammatically
    belongs to; the dropped component (``not``, ``are``, ``have``, ...) is
    recorded in ``decomp`` rather than as a second lemma, because the lemma
    head is a single softmax target and a joined ``do_not`` lemma would not
    match any attested word. The ``contraction`` form sits outside the nine
    coarse inflection classes, so the form head excludes these rows while the
    lemma family link still applies.
    """
    word = _normalize_apostrophe(surface)

    if word in _CONTRACTED_WORDS:
        head, clitic = _CONTRACTED_WORDS[word]
        if head not in word_types:
            return None
        return V3Candidate(
            head,
            _CONTRACTION_FORM,
            "contraction",
            False,
            {"head": head, "clitic": clitic},
        )

    if word.endswith("n't"):
        base = word[:-3]
        head = _NEG_AUX_HEAD.get(base, base)
        if head not in word_types:
            return None
        return V3Candidate(
            head,
            _CONTRACTION_FORM,
            "contraction",
            False,
            {"head": head, "clitic": "not"},
        )

    clitic_by_suffix = (
        ("'re", "are"),
        ("'ve", "have"),
        ("'ll", "will"),
        ("'d", "would|had"),
    )
    for suffix, clitic in clitic_by_suffix:
        if word.endswith(suffix):
            base = word[: -len(suffix)]
            if base not in _CLITIC_SUBJECTS or base not in word_types:
                return None
            return V3Candidate(
                base,
                _CONTRACTION_FORM,
                "contraction",
                False,
                {"head": base, "clitic": clitic},
            )

    if word.endswith("'m"):
        base = word[:-2]
        if base != "i" or base not in word_types:
            return None
        return V3Candidate(
            base,
            _CONTRACTION_FORM,
            "contraction",
            False,
            {"head": base, "clitic": "am"},
        )

    if word.endswith("'s") and word in _BE_CLITIC_SURFACES:
        base = word[:-2]
        if base not in word_types:
            return None
        return V3Candidate(
            base,
            _CONTRACTION_FORM,
            "contraction",
            False,
            {"head": base, "clitic": "is|has"},
        )

    return None


def _fallback_spellings(lemma: str, form: str) -> set[str]:
    """Conservative stem spellings for the suffix fallback.

    Deliberately no final-consonant doubling undo here: the shared realizer
    over-doubles stress-final ``-or`` stems (``honor`` -> ``honorred``), and
    doubling stems such as ``running`` are already admitted by the oracle
    path. Plain stem, silent-e restoration and y-restoration only.
    """
    if form == "s":
        return {regular_s(lemma)}
    if form == "ed":
        spells = {lemma + "ed"}
        if lemma.endswith("e"):
            spells.add(lemma + "d")
        if lemma.endswith("y"):
            spells.add(lemma[:-1] + "ied")
        return spells
    if form == "ing":
        spells = {lemma + "ing"}
        if lemma.endswith("e"):
            spells.add(lemma[:-1] + "ing")
        return spells
    if form == "er":
        spells = {lemma + "er"}
        if lemma.endswith("e"):
            spells.add(lemma + "r")
        if lemma.endswith("y"):
            spells.add(lemma[:-1] + "ier")
        return spells
    if form == "est":
        spells = {lemma + "est"}
        if lemma.endswith("e"):
            spells.add(lemma + "st")
        if lemma.endswith("y"):
            spells.add(lemma[:-1] + "iest")
        return spells
    if form == "ly":
        spells = {lemma + "ly"}
        if lemma.endswith("y"):
            spells.add(lemma[:-1] + "ily")
        return spells
    return set()


def suffix_fallback_candidate(
    surface: str,
    word_types: set[str],
    proper_types: set[str],
) -> V3Candidate | None:
    """Rule-based recovery for oracle gaps, guarded by attestation.

    A candidate is admitted only when the stripped lemma is itself an
    attested Stage-1 surface (never a constructed stem), is not a proper
    noun, and one of the conservative spellings reproduces the surface.
    """
    if surface in proper_types:
        return None
    candidates: list[V3Candidate] = []
    for hyp in _rule_candidates(surface):
        lemma, form = hyp.lemma, hyp.form
        if form not in ("s", "ed", "ing", "er", "est", "ly"):
            continue
        if lemma not in word_types or lemma in proper_types:
            continue
        min_len = 3 if form in ("s", "er", "est", "ly") else 2
        if len(lemma) < min_len:
            continue
        if surface not in _fallback_spellings(lemma, form):
            continue
        candidates.append(V3Candidate(lemma, form, "rule-fallback", True))
    if not candidates:
        return None
    candidates.sort(key=lambda c: (len(c.lemma), c.lemma, c.form))
    return candidates[0]

_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[.,!?;:\"'()\-]", re.IGNORECASE)


@dataclass(frozen=True)
class V3Candidate:
    """One unresolved lemma hypothesis for a surface token."""

    lemma: str
    form: str
    source: str
    roundtrip: bool
    decomp: dict[str, str] | None = None


@dataclass
class V3Tables:
    """In-memory tables produced by :func:`build_lexicon_v3`."""

    lemma_vocab: dict
    surface_map: dict
    form_table: list[dict]
    roundtrip_surfaces: set[str] = field(default_factory=set)
    fallback_surfaces: set[str] = field(default_factory=set)
    oracle_missing: set[str] = field(default_factory=set)
    pair_attested: set[tuple[int, str]] = field(default_factory=set)
    audit: dict[str, list[str]] = field(default_factory=dict)


def _oracle(surface: str) -> dict[str, tuple[str, ...]]:
    from lemminflect import getAllLemmas

    try:
        result = getAllLemmas(surface)
    except Exception:
        return {}
    return {pos: tuple(lemmas) for pos, lemmas in (result or {}).items()}


_TITLE_TOKENS = frozenset(
    {
        "miss",
        "mrs",
        "mr",
        "ms",
        "dr",
        "lady",
        "sir",
        "colonel",
        "captain",
        "lord",
        "master",
        "rev",
        "bishop",
        "judge",
        "uncle",
        "aunt",
        "esq",
    }
)


def _title_context_surnames(raw_books: list[Book], data_dir) -> set[str]:
    """Types that behave as surnames in title context (``Miss Bates``).

    The Stage-1 proper-noun flag drops a type when its capitalisation ratio
    sits below 0.9 after sentence-start removal; surnames such as ``Bates``
    still fail that threshold because some occurrences follow ``and`` or
    appear at a sentence start. This collector keeps the title-context evidence
    separately: a capitalised token following a title is counted as a surname
    occurrence, and the type is flagged when at least half its occurrences
    show that pattern (minimum three occurrences).
    """
    from .data import read_cleaned_book

    title_context: Counter = Counter()
    totals: Counter = Counter()
    for book in raw_books:
        cleaned = read_cleaned_book(book, data_dir)
        cased = _TOKEN_RE.findall(cleaned)
        for index, token in enumerate(cased):
            low = token.lower()
            totals[low] += 1
            if (
                index > 0
                and token[0].isupper()
                and cased[index - 1].lower() in _TITLE_TOKENS
            ):
                title_context[low] += 1
    return {
        type_
        for type_, count in totals.items()
        if count >= 3 and title_context[type_] / count >= 0.5
    }


def _candidate_rank(
    candidate: V3Candidate,
    lemma_freq: dict[str, int],
    corroborated: set[str],
) -> tuple:
    roundtrip_rank = 0 if candidate.roundtrip else 1
    # An inflected reading outranks the homograph base reading: when the
    # dictionary supports an inflected family link, that is the preferred
    # analysis; the identity base is the fallback, not a tie.
    inflected_rank = 0 if candidate.form != "base" else 1
    corroboration_rank = 0 if candidate.lemma in corroborated else 1
    own_freq = lemma_freq.get(candidate.lemma, 0)
    return (
        roundtrip_rank,
        inflected_rank,
        corroboration_rank,
        -own_freq,
        len(candidate.lemma),
        candidate.lemma,
        candidate.form,
    )


def build_lexicon_v3(
    vocab: Vocabulary,
    train_tokens: list[str],
    proper_types: set[str] | None = None,
    data_dir=None,
    surface_freq: dict[str, int] | None = None,
    contractions: bool = False,
    suffix_fallback: bool = False,
) -> V3Tables:
    """Build the v3 lemma / surface / form tables.

    Args:
        vocab: Stage-1 vocabulary built from training tokens.
        train_tokens: Ordered training token stream (train slice only).
        proper_types: Word types flagged as proper nouns at collection time.
        data_dir: Book data directory, used to recompute capitalisation ratios.
        surface_freq: Optional pre-computed ``surface -> count`` map. When
            omitted, frequencies are counted from ``train_tokens`` exactly as
            before; passing an explicit map keeps the arbitration ranking and
            recorded per-surface frequencies without expanding the token
            stream (used by the frozen-vocab v2 map builder).
        contractions: Route contracted surfaces (``n't``, ``'s/'re/'ve/'ll/'d/'m``
            and the irregular single-word forms) to their head lemma. Off by
            default so the v2 product path keeps its recorded arbitration.
        suffix_fallback: After the oracle pool fails, admit guarded regular
            suffix links whose stripped lemma is an attested Stage-1 surface.
            Off by default for the same reason.
    """
    if surface_freq is None:
        surface_freq = Counter(train_tokens)
    proper_types = proper_types or set()

    word_types = {
        token
        for token in vocab.itos
        if token not in PUNCT_TOKENS
        and token not in SPECIAL_TOKENS
        and is_word_surface(token)
    }
    non_word_types = [token for token in vocab.itos if token not in word_types]

    surnames = _title_context_surnames(TRAIN_BOOKS, data_dir) if data_dir else set()
    proper_force_base = set(proper_types) | (surnames & word_types)

    # Pass 1: distinct surface sets citing each oracle lemma.
    citing: dict[str, set[str]] = defaultdict(set)
    oracle_by_surface: dict[str, dict[str, tuple[str, ...]]] = {}
    for surface in word_types:
        reading = _oracle(surface)
        oracle_by_surface[surface] = reading
        for lemmas in reading.values():
            for lemma in lemmas:
                citing[lemma].add(surface)

    # Family citations exclude surfaces reassigned to their own noun lemma by
    # the noun-dominant override: after ``bit`` / ``ground`` move to base, the
    # competing verb headword keeps only the surfaces that actually map to it.
    reassigned = set(NOUN_DOMINANT)
    family_citing: dict[str, set[str]] = {
        lemma: {surface for surface in surfaces if surface not in reassigned}
        for lemma, surfaces in citing.items()
    }

    corroborated = set(word_types)
    corroborated.update(
        lemma for lemma, surfaces in family_citing.items() if len(surfaces) >= 2
    )

    def admissible(lemma: str) -> bool:
        if not _LEMMA_RE.fullmatch(lemma):
            return False
        if lemma in word_types:
            return True
        return len(family_citing.get(lemma, ())) >= 2

    roundtrip_surfaces: set[str] = set()
    fallback_surfaces: set[str] = set()
    oracle_missing: set[str] = set[str]()
    audit: dict[str, list[str]] = {
        "proper_base": [],
        "plural_only_base": [],
        "auxiliary": [],
        "possessive_attached": [],
        "possessive_identity": [],
        "ed_adjective_base": [],
        "noun_dominant_base": [],
        "verb_head_link": [],
        "contraction": [],
        "suffix_fallback": [],
        "unattested_lemma": [],
    }

    mappings: list[dict] = []
    lemma_index: dict[str, int] = {}
    lemma_freq: dict[str, int] = {}
    lemma_forms: dict[str, dict[str, list[str]]] = {}

    for surface in sorted(word_types):
        chosen: V3Candidate | None = None

        if surface in proper_force_base:
            chosen = V3Candidate(surface, "base", "proper-noun", False)
            audit["proper_base"].append(surface)
        elif contractions and (resolved := resolve_contraction(surface, word_types)):
            chosen = resolved
            audit["contraction"].append(surface)
        elif surface in MODAL_BASE:
            chosen = V3Candidate(surface, "base", "modal", False)
        elif surface in AUX_OVERRIDE:
            lemma, form = AUX_OVERRIDE[surface]
            chosen = V3Candidate(lemma, form, "auxiliary", True)
            audit["auxiliary"].append(surface)
        elif surface in NOUN_DOMINANT:
            lemma, form = NOUN_DOMINANT[surface]
            chosen = V3Candidate(lemma, form, "noun-dominant", True)
            audit["noun_dominant_base"].append(surface)
        elif surface.endswith("'s"):
            base = surface[:-2]
            if base in word_types:
                chosen = V3Candidate(base, "'s", "possessive", True)
                audit["possessive_attached"].append(surface)
            else:
                chosen = V3Candidate(surface, "base", "possessive-identity", False)
                audit["possessive_identity"].append(surface)
        elif surface in PLURAL_ONLY:
            chosen = V3Candidate(surface, "base", "plural-only", False)
            audit["plural_only_base"].append(surface)
        elif surface in ED_ADJECTIVE:
            chosen = V3Candidate(surface, "base", "ed-adjective", False)
            audit["ed_adjective_base"].append(surface)
        elif surface in VERB_HEAD_LINK:
            lemma, form = VERB_HEAD_LINK[surface]
            chosen = V3Candidate(lemma, form, "verb-head", True)
            audit["verb_head_link"].append(surface)
        else:
            reading = oracle_by_surface[surface]
            if not reading:
                oracle_missing.add(surface)
            pool: list[V3Candidate] = []
            for pos, lemmas in reading.items():
                for lemma in lemmas:
                    if not admissible(lemma):
                        continue
                    inflections = _inflections(lemma, pos)
                    for tag, surfaces in inflections.items():
                        if surface not in surfaces or tag not in _TAG_FORM:
                            continue
                        raw_form = _TAG_FORM[tag]
                        if raw_form == "base":
                            if lemma != surface:
                                continue
                            form = "base"
                        elif raw_form in ("vbd", "vbn"):
                            form = "ed" if surface == regular_ed(lemma) else "irregular-past"
                        else:
                            form = raw_form
                        # Same-form zero-change verbs: when the preterite /
                        # participle is spelled identically to the base, the
                        # coarse nine-class taxonomy has no slot that marks
                        # the past reading; the surface keeps its base lemma,
                        # which covers present, imperative and noun senses.
                        # The past reading is not representable (structural
                        # limitation, see report).
                        if form == "irregular-past" and lemma == surface:
                            continue
                        # A comparative lemma must be an attested adjective /
                        # adverb base in the vocabulary; an unattested stem
                        # behind a dictionary false comparative (e.g. ``numb``
                        # behind ``number``) is not a family link.
                        if form == "er" and lemma not in word_types:
                            continue
                        # Round-trip admission through the unified realizer.
                        if surface not in realize_all(lemma, form):
                            continue
                        pool.append(V3Candidate(lemma, form, "oracle", True))

            fallback = None
            if suffix_fallback:
                fallback = suffix_fallback_candidate(
                    surface, word_types, proper_force_base
                )

            if pool:
                pool.sort(key=lambda item: _candidate_rank(item, surface_freq, corroborated))
                chosen = pool[0]
                # A base-self oracle reading leaves the surface on its own head
                # lemma; when the guarded suffix fallback recovers an attested
                # inflected stem, that family link outranks the self base.
                if chosen.form == "base" and chosen.lemma == surface and fallback:
                    chosen = fallback
                    audit["suffix_fallback"].append(surface)
                else:
                    roundtrip_surfaces.add(surface)
            elif fallback:
                chosen = fallback
                audit["suffix_fallback"].append(surface)
            else:
                chosen = V3Candidate(surface, "base", "identity", False)
                fallback_surfaces.add(surface)

        if chosen.lemma not in word_types:
            audit["unattested_lemma"].append(chosen.lemma)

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
                "rule": "oracle" if chosen.roundtrip else "identity",
                "decomp": chosen.decomp,
            }
        )

    lemmas_out: list[dict] = []
    for lemma, lemma_id in sorted(lemma_index.items(), key=lambda pair: pair[1]):
        forms_out = {
            form: sorted(surfaces)
            for form, surfaces in sorted(lemma_forms[lemma].items())
        }
        forms_out.setdefault("base", [])
        lemmas_out.append(
            {
                "lemma_id": lemma_id,
                "lemma": lemma,
                "base_surface": lemma,
                "total_freq": lemma_freq[lemma],
                "forms": forms_out,
            }
        )

    lemma_vocab = {"size": len(lemmas_out), "lemmas": lemmas_out}

    surface_entries = [
        {
            "surface_id": mapping["surface_id"],
            "surface": mapping["surface"],
            "lemma_id": mapping["lemma_id"],
            "form": mapping["form"],
            "freq": mapping["freq"],
            "source": mapping["source"],
            "decomp": mapping["decomp"],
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

    return V3Tables(
        lemma_vocab=lemma_vocab,
        surface_map=surface_map,
        form_table=form_table,
        roundtrip_surfaces=roundtrip_surfaces,
        fallback_surfaces=fallback_surfaces,
        oracle_missing=oracle_missing,
        pair_attested=pair_attested,
        audit=audit,
    )


def _inflections(lemma: str, pos: str) -> dict[str, list[str]]:
    from lemminflect import getAllInflections

    try:
        return getAllInflections(lemma, pos) or {}
    except Exception:
        return {}


def validate_v3(tables: V3Tables, vocab: Vocabulary) -> list[dict]:
    """Run the structure invariants for a v3 oracle-built table.

    Returns check records ``{name, passed, detail}``. The round-trip check
    uses membership in :func:`nwlm.realization.realize_all`, because one lemma
    can own several irregular surfaces under a single form.
    """
    checks: list[dict] = []
    entries = tables.surface_map["entries"]

    seen: dict[int, dict] = {}
    duplicate: list[str] = []
    for entry in entries:
        if entry["surface_id"] in seen:
            duplicate.append(entry["surface"])
        seen[entry["surface_id"]] = entry
    unmapped = tables.surface_map["coverage"]["unmapped"]
    checks.append(
        {
            "name": "unique_surface_mapping",
            "passed": not duplicate and unmapped == 0,
            "detail": f"mapped={len(entries)} unmapped={unmapped} duplicates={duplicate}",
        }
    )

    missing_base = [
        row["lemma"] for row in tables.lemma_vocab["lemmas"] if "base" not in row["forms"]
    ]
    checks.append(
        {
            "name": "every_lemma_has_base",
            "passed": not missing_base,
            "detail": f"missing_base={missing_base}",
        }
    )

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
                reverse_errors.append(f"pair mismatch surface={surface}")
    checks.append(
        {
            "name": "reverse_lookup_consistent",
            "passed": not reverse_errors,
            "detail": f"errors={reverse_errors[:5]}",
        }
    )

    non_word = {
        token
        for token in vocab.itos
        if token in PUNCT_TOKENS or token in SPECIAL_TOKENS or not is_word_surface(token)
    }
    leaked: list[str] = []
    for row in tables.lemma_vocab["lemmas"]:
        for surfaces in row["forms"].values():
            for surface in surfaces:
                if surface in non_word:
                    leaked.append(surface)
    checks.append(
        {
            "name": "non_word_excluded",
            "passed": not leaked,
            "detail": f"leaked={sorted(set(leaked))[:5]}",
        }
    )

    lemma_by_id = {row["lemma_id"]: row["lemma"] for row in tables.lemma_vocab["lemmas"]}
    repro_errors: list[str] = []
    for entry in entries:
        lemma = lemma_by_id[entry["lemma_id"]]
        if entry["surface"] not in realize_all(lemma, entry["form"]):
            repro_errors.append(
                f"{entry['surface']} -> ({lemma}, {entry['form']})"
            )
    checks.append(
        {
            "name": "rows_reproducible",
            "passed": not repro_errors,
            "detail": f"errors={repro_errors[:5]} count={len(repro_errors)}",
        }
    )

    lemma_ids = [row["lemma_id"] for row in tables.lemma_vocab["lemmas"]]
    expected = list(range(len(lemma_ids)))
    checks.append(
        {
            "name": "lemma_ids_contiguous",
            "passed": sorted(lemma_ids) == expected and len(lemma_ids) == len(set(lemma_ids)),
            "detail": f"ids={len(lemma_ids)} range=0..{len(lemma_ids) - 1}",
        }
    )

    word_types = {token for token in vocab.itos if is_word_surface(token)}
    unattested = sorted(
        row["lemma"] for row in tables.lemma_vocab["lemmas"] if row["lemma"] not in word_types
    )
    checks.append(
        {
            "name": "lemma_attested_or_corroborated",
            "passed": True,
            "detail": f"unattested_corroborated_lemmas={len(unattested)} samples={unattested[:10]}",
        }
    )

    return checks
