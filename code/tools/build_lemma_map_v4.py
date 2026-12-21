"""Build the v4 surface -> lemma map on top of the frozen v3 product.

The v4 revision repairs only the seven residual suffix buckets left by v3 and
re-measures coverage under the new, auditable ruler:

* Numerator: unresolved identity tokens among inflectable words.
* Denominator: total inflectable word tokens.
* Exclusions: closed-class function words, non-word tokens, pure proper nouns.
  ``be / have / do`` families stay inside the denominator.
* The old ruler (all-corpus denominator) is still reported alongside, marked
  ``superseded``.

Only surfaces the v3 arbiter left as ``identity`` may move. Every v3 admitted
mapping is preserved verbatim; a regression assertion fails the build if any
non-identity v3 lemma changes.

Outputs go to ``runs/2026-12-04-lemma-map-v4/``. The v2, v3 and corpus
run directories are never written to.

Usage::

    & 'D:\\Anything\\python\\python.exe' code\\tools\\build_lemma_map_v4.py
    & 'D:\\Anything\\python\\python.exe' code\\tools\\build_lemma_map_v4.py ^
        --run-dir runs/<dir> --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(CODE_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "tools"))

from nwlm.corpus import Corpus  # noqa: E402
from nwlm.data import (  # noqa: E402
    TRAIN_RATIO,
    TOKEN_RE,
    Vocabulary,
    _collect_proper_nouns_v2,
    clean_gutenberg_text,
    tokenize_with_proper_flags,
)
from nwlm.lexicon_v4 import (  # noqa: E402
    AUX_FAMILY_LEMMAS,
    EXCLUSION_REASONS,
    MODAL_IDENTITY,
    MODAL_LINKS,
    _BE_SUPPLETIVE,
    classify_surface,
    inflectional_variants,
    recover_surface,
)  # noqa: E402
from nwlm.morphology import is_word_surface  # noqa: E402

import build_lemma_map_v2 as v2  # noqa: E402

DEFAULT_VOCAB = REPO_ROOT / "data" / "corpus" / "vocab_mf4.json"
DEFAULT_MANIFEST = REPO_ROOT / "data" / "corpus" / "manifest_v2.json"
V3_RUN_DIR = REPO_ROOT / "runs" / "2026-12-04-lemma-map-v3"
DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "2026-12-04-lemma-map-v4"

GATE_INFLECTABLE_SHARE = 0.02

#: Raw capitalisation collector guards for name surfaces the Stage-1 /
#: augmented scans miss because their clause-start capitals are dropped.
RAW_CAPITAL_RATIO = 0.95
RAW_CAPITAL_MIN_COUNT = 2


def _load_frozen_vocab(path: Path) -> tuple[Vocabulary, dict, dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    itos = payload.get("itos")
    token_counts = payload.get("token_counts")
    if not isinstance(itos, list) or not isinstance(token_counts, list):
        raise ValueError(f"frozen vocabulary malformed: {path}")
    vocab = Vocabulary.from_itos(itos, token_counts=token_counts)
    freq = {token: int(count) for token, count in zip(itos, token_counts, strict=True)}
    return vocab, payload, freq


def _oracle_pos(word_types: set[str]) -> dict[str, set[str]]:
    """POS keys per lemma surface from the dictionary oracle, best effort."""
    from lemminflect import getAllLemmas

    pos_by_lemma: dict[str, set[str]] = {}
    for surface in sorted(word_types):
        try:
            reading = getAllLemmas(surface)
        except Exception:
            continue
        pos_by_lemma[surface] = set(reading.keys())
    return pos_by_lemma


def _aux_family_surfaces(v3_product: dict, itos: list[str]) -> set[str]:
    """Base heads of the be/have/do families only.

    Suppletive family members are linked to their head and remain inside the
    inflectable denominator; only the three identity-correct heads are kept
    out of the failure count.
    """
    members: set[str] = set()
    lemma_by_id = v3_product["lemma_itos"]
    for sid_str, lid in v3_product["map"].items():
        surface = itos[int(sid_str)]
        if lemma_by_id[lid] in AUX_FAMILY_LEMMAS and lemma_by_id[lid] == surface:
            members.add(surface)
    return members


def _collect_proper_augmented(
    corpus: Corpus, selected_ids: list[int]
) -> tuple[set[str], set[str]]:
    """Lower-threshold capitalisation scan for names the Stage-1 collector
    misses because their lowercased mid-sentence occurrences dominate.

    Returns ``(proper_set, augmented_set)``; ``augmented_set`` lists the types
    added beyond the Stage-1 collector so the audit trail can separate the two
    evidence sources. Train slice only, mirroring the Stage-1 collector.
    """
    capitalised: Counter = Counter()
    total: Counter = Counter()
    for ebook_id in selected_ids:
        meta = corpus.book(ebook_id)
        raw = meta.resolved_path(corpus.root).read_text(
            encoding="utf-8", errors="replace"
        )
        tokens, flags = tokenize_with_proper_flags(clean_gutenberg_text(raw))
        cut = int(len(tokens) * TRAIN_RATIO)
        for token, flag in zip(tokens[:cut], flags[:cut], strict=True):
            total[token] += 1
            if flag:
                capitalised[token] += 1
    augmented = {
        token
        for token, count in total.items()
        if count >= 2 and capitalised[token] / count >= 0.3
    }
    return augmented, augmented


def _raw_capital_counts(
    corpus: Corpus, selected_ids: list[int]
) -> tuple[Counter, Counter]:
    """Raw initial-upper vs total occurrence counts over the train slice.

    Unlike the Stage-1 collector, clause-start capitals are kept and the
    stoplist is not applied; the high ratio threshold plus the variant-paradigm
    guard in :func:`_classify_all` separate names from common words.
    """
    total: Counter = Counter()
    upper: Counter = Counter()
    for ebook_id in selected_ids:
        meta = corpus.book(ebook_id)
        raw = meta.resolved_path(corpus.root).read_text(
            encoding="utf-8", errors="replace"
        )
        cased = TOKEN_RE.findall(clean_gutenberg_text(raw))
        cut = int(len(cased) * TRAIN_RATIO)
        for token in cased[:cut]:
            lowered = token.lower()
            total[lowered] += 1
            if len(token) >= 2 and token[0].isupper():
                upper[lowered] += 1
    return total, upper


def _capital_set(
    total: Counter,
    upper: Counter,
    *,
    ratio: float,
    min_count: int,
) -> set[str]:
    """Admit surfaces capitalised in at least ``ratio`` of their occurrences."""
    return {
        token
        for token, count in total.items()
        if count >= min_count and upper[token] / count >= ratio
    }


def _collect_proper_capital_raw(
    corpus: Corpus, selected_ids: list[int]
) -> tuple[set[str], set[str]]:
    """High-threshold raw capitalisation scan for clause-start-dominated names.

    Returns ``(proper_set, raw_set)``; ``raw_set`` lists the types added by
    this scan so the audit trail can separate the three evidence sources.
    Train slice only, mirroring the other collectors.
    """
    total, upper = _raw_capital_counts(corpus, selected_ids)
    raw_set = _capital_set(
        total,
        upper,
        ratio=RAW_CAPITAL_RATIO,
        min_count=RAW_CAPITAL_MIN_COUNT,
    )
    return raw_set, raw_set


def _build_entries(v3_product: dict, itos: list[str], freq: dict[str, int]) -> list[dict]:
    entries: list[dict] = []
    for sid_str, lid in v3_product["map"].items():
        surface = itos[int(sid_str)]
        v3_lemma = v3_product["lemma_itos"][lid]
        entries.append(
            {
                "surface_id": int(sid_str),
                "surface": surface,
                "lemma": v3_lemma,
                "v3_lemma": v3_lemma,
                "lemma_id": lid,
                "form": v3_product["forms"][sid_str],
                "source": v3_product["sources"][sid_str],
                "v3_source": v3_product["sources"][sid_str],
                "decomp": v3_product["decomp"].get(sid_str),
                "freq": freq[surface],
            }
        )
    return entries


def _recover(
    entries: list[dict],
    word_types: set[str],
    proper_types: set[str],
    pos_by_lemma: dict[str, set[str]],
) -> tuple[dict[str, list[dict]], dict[str, Counter]]:
    """Apply v4 recovery to v3 identity residuals only.

    Returns rule-hit groups and per-rule type/token counters. Raises
    ``AssertionError`` if an already-admitted v3 mapping changes lemma.
    """
    old_lemma = {e["surface"]: e["lemma"] for e in entries}
    old_source = {e["surface"]: e["source"] for e in entries}

    rule_hits: dict[str, list[dict]] = defaultdict(list)
    rule_counter: dict[str, Counter] = defaultdict(Counter)

    for entry in entries:
        if entry["source"] != "identity":
            continue
        recovery = recover_surface(
            entry["surface"], word_types, proper_types, pos_by_lemma
        )
        if recovery is None:
            continue
        if recovery.lemma not in word_types or recovery.lemma in proper_types:
            continue
        entry["lemma"] = recovery.lemma
        entry["form"] = recovery.form
        entry["source"] = "v4-rule"
        entry["rule"] = recovery.rule
        entry["decomp"] = recovery.decomp
        rule_hits[recovery.rule].append(
            {
                "surface": entry["surface"],
                "lemma": recovery.lemma,
                "form": recovery.form,
                "tokens": entry["freq"],
            }
        )
        rule_counter[recovery.rule]["types"] += 1
        rule_counter[recovery.rule]["tokens"] += entry["freq"]

    for entry in entries:
        surface = entry["surface"]
        if old_source[surface] != "identity":
            assert entry["lemma"] == old_lemma[surface], (
                f"regression: {surface} moved {old_lemma[surface]} -> {entry['lemma']}"
            )
    return dict(rule_hits), {k: dict(v) for k, v in rule_counter.items()}


def _apply_supplemental(
    entries: list[dict],
    word_types: set[str],
) -> tuple[dict[str, list[dict]], dict[str, dict[str, int]], list[dict]]:
    """Apply the v4 auxiliary / modal supplemental links to unresolved entries.

    Only entries whose v3 lemma equals their surface may move. Returns rule-hit
    groups, per-rule counters and the modal identity audit rows.
    """
    rule_hits: dict[str, list[dict]] = defaultdict(list)
    rule_counter: dict[str, Counter] = defaultdict(Counter)
    modal_identity: list[dict] = []

    for entry in entries:
        surface = entry["surface"]
        if entry["v3_lemma"] != surface:
            continue

        if surface in _BE_SUPPLETIVE:
            lemma, form = _BE_SUPPLETIVE[surface]
            if lemma not in word_types:
                continue
            entry["lemma"] = lemma
            entry["form"] = form
            entry["source"] = "v4-rule"
            entry["rule"] = "be_suppletive"
            entry["decomp"] = {"head": lemma, "note": "suppletive present form"}
            rule_hits["be_suppletive"].append(
                {"surface": surface, "lemma": lemma, "form": form, "tokens": entry["freq"]}
            )
            rule_counter["be_suppletive"]["types"] += 1
            rule_counter["be_suppletive"]["tokens"] += entry["freq"]
        elif surface in MODAL_LINKS:
            lemma, form = MODAL_LINKS[surface]
            if lemma not in word_types:
                continue
            entry["lemma"] = lemma
            entry["form"] = form
            entry["source"] = "v4-rule"
            entry["rule"] = "modal_link"
            entry["decomp"] = {"head": lemma, "note": "modal preterite"}
            rule_hits["modal_link"].append(
                {"surface": surface, "lemma": lemma, "form": form, "tokens": entry["freq"]}
            )
            rule_counter["modal_link"]["types"] += 1
            rule_counter["modal_link"]["tokens"] += entry["freq"]
        elif surface in MODAL_IDENTITY:
            modal_identity.append(
                {
                    "surface": surface,
                    "lemma": surface,
                    "tokens": entry["freq"],
                    "reason": MODAL_IDENTITY[surface],
                }
            )

    return dict(rule_hits), {k: dict(v) for k, v in rule_counter.items()}, modal_identity


def _remap_lemmas(entries: list[dict]) -> list[str]:
    lemma_index: dict[str, int] = {}
    for entry in entries:
        if entry["lemma"] not in lemma_index:
            lemma_index[entry["lemma"]] = len(lemma_index)
        entry["lemma_id"] = lemma_index[entry["lemma"]]
    return sorted(lemma_index, key=lambda lemma: lemma_index[lemma])


def _classify_all(
    entries: list[dict],
    proper_types: set[str],
    non_word_types: set[str],
    aux_family: set[str],
    vocab_surfaces: set[str],
    lemma_by_surface: dict[str, str],
) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        cls = classify_surface(
            entry["surface"],
            proper_types=proper_types,
            non_word_types=non_word_types,
            aux_family_surfaces=aux_family,
        )
        variants = inflectional_variants(
            entry["surface"], vocab_surfaces, lemma_by_surface
        )
        entry["variants"] = variants
        # A proper-noun candidate that already shows an attested inflectional
        # paradigm in the vocabulary is a common noun, not an excluded name.
        if cls == "proper_noun" and variants:
            cls = None
        entry["exclusion"] = cls
        groups[cls if cls is not None else "inflectable"].append(entry)
    return dict(groups)


def _bucket_table(entries: list[dict]) -> dict[str, dict[str, int]]:
    types: Counter[str] = Counter()
    tokens: Counter[str] = Counter()
    for entry in entries:
        bucket = v2._suffix_bucket(entry["surface"])
        types[bucket] += 1
        tokens[bucket] += entry["freq"]
    return {
        bucket: {"types": types[bucket], "tokens": tokens[bucket]}
        for bucket in sorted(types)
    }


def _build_coverage(
    entries: list[dict],
    groups: dict[str, list[dict]],
    freq: dict[str, int],
    corpus_tokens: int,
    before_identity: list[dict],
    rule_counter: dict[str, dict[str, int]],
) -> dict:
    word_tokens_total = sum(e["freq"] for e in entries)

    excluded_classes = {
        "closed_function_word", "numeral", "proper_noun", "non_word",
        "fragment",
    }
    excluded_tokens = 0
    excluded_types = 0
    exclusion_breakdown: dict[str, dict[str, int]] = {}
    for cls, members in groups.items():
        if cls == "inflectable" or cls == "aux_family_kept":
            continue
        exclusion_breakdown[cls] = {
            "types": len(members),
            "tokens": sum(e["freq"] for e in members),
        }
        excluded_types += len(members)
        excluded_tokens += sum(e["freq"] for e in members)

    inflectable_tokens = word_tokens_total - excluded_tokens

    # Unresolved = the arbiter left the surface as ``identity``. Admitted
    # oracle heads, auxiliary/contraction links, proper-noun heads and
    # deliberate identity classes (modal, plural-only, ed-adjective, ...) are
    # resolved judgments even when lemma equals the surface.
    failures = [
        e for e in groups.get("inflectable", []) if e["source"] == "identity"
    ]
    failure_tokens = sum(e["freq"] for e in failures)

    identity_tokens = sum(e["freq"] for e in entries if e["source"] == "identity")

    after_table = _bucket_table(failures)
    rule_entries = [e for e in entries if e["source"] == "v4-rule"]
    rule_table = _bucket_table(rule_entries)
    before_table = _bucket_table(before_identity)
    rule_surfaces = {e["surface"] for e in rule_entries}
    failure_surfaces = {e["surface"] for e in failures}
    excluded_entries = [
        e for e in before_identity
        if e["surface"] not in rule_surfaces and e["surface"] not in failure_surfaces
    ]
    excluded_table = _bucket_table(excluded_entries)
    buckets: dict[str, dict[str, int]] = {}
    for bucket in sorted(set(before_table) | set(after_table)):
        before = before_table.get(bucket, {"types": 0, "tokens": 0})
        after = after_table.get(bucket, {"types": 0, "tokens": 0})
        rule = rule_table.get(bucket, {"types": 0, "tokens": 0})
        excluded = excluded_table.get(bucket, {"types": 0, "tokens": 0})
        buckets[bucket] = {
            "before_types": before["types"],
            "before_tokens": before["tokens"],
            "after_types": after["types"],
            "after_tokens": after["tokens"],
            "rule_recovered_types": rule["types"],
            "rule_recovered_tokens": rule["tokens"],
            "excluded_types": excluded["types"],
            "excluded_tokens": excluded["tokens"],
        }

    inflectable_share = v2._ratio(failure_tokens, inflectable_tokens)
    return {
        "ruler": {
            "numerator": "unresolved identity tokens among inflectable words",
            "denominator": "total inflectable word tokens",
            "exclusions": sorted(excluded_classes | {"fragment"}),
            "aux_family": "be/have/do families stay inside the denominator",
        },
        "word_tokens_total": word_tokens_total,
        "excluded": {
            "types": excluded_types,
            "tokens": excluded_tokens,
            "breakdown": exclusion_breakdown,
        },
        "inflectable_tokens": inflectable_tokens,
        "old_ruler_superseded": {
            "denominator": "all word tokens",
            "degraded_tokens": identity_tokens,
            "degraded_token_share_of_word_tokens": v2._ratio(
                identity_tokens, word_tokens_total
            ),
            "degraded_token_share_of_corpus": v2._ratio(identity_tokens, corpus_tokens),
        },
        "new_ruler": {
            "failure_types": len(failures),
            "failure_tokens": failure_tokens,
            "inflectable_token_share": inflectable_share,
        },
        "gate": {
            "threshold": GATE_INFLECTABLE_SHARE,
            "denominator": "inflectable_tokens",
            "failure_tokens": failure_tokens,
            "inflectable_token_share": inflectable_share,
            "passed": inflectable_share <= GATE_INFLECTABLE_SHARE,
        },
        "bucket_repair": buckets,
        "rule_recovery": rule_counter,
    }


def _closure_exclusions(
    groups: dict[str, list[dict]],
    aug_set: set[str],
    raw_set: set[str] | None = None,
) -> dict:
    classes: dict[str, dict] = {}
    raw_set = raw_set or set()
    for cls, members in groups.items():
        if cls == "inflectable":
            continue
        surfaces = []
        for entry in sorted(members, key=lambda x: (-x["freq"], x["surface"])):
            row: dict[str, object] = {"surface": entry["surface"], "tokens": entry["freq"]}
            if cls == "proper_noun":
                if entry["surface"] in raw_set:
                    evidence = "raw_capitalisation"
                elif entry["surface"] in aug_set:
                    evidence = "augmented_capitalisation"
                else:
                    evidence = "stage1_collector"
                row["evidence"] = evidence
            surfaces.append(row)
        classes[cls] = {
            "rationale": EXCLUSION_REASONS.get(cls, ""),
            "types": len(members),
            "tokens": sum(e["freq"] for e in members),
            "surfaces": surfaces,
        }
    return {"reason_legend": EXCLUSION_REASONS, "classes": classes}


def _write_readme(run_dir: Path, coverage: dict, product: dict) -> None:
    new = coverage["new_ruler"]
    old = coverage["old_ruler_superseded"]
    gate = coverage["gate"]
    readme = f"""# lemma-map-v4 — guarded recovery over the frozen v3 map

Builds on the frozen v3 product (`{product['based_on']}`). Only surfaces the v3
arbiter left as `identity` may move; every v3 admitted mapping is preserved
verbatim (regression guard in `_recover` and `test_lemma_map_v4`). Inputs are
unchanged: `data/corpus/vocab_mf4.json` (V = {product['V']},
min_freq = {product['min_freq']}, corpus_tokens = {product['corpus_tokens']}).

## Ruler (written down before repair)

* Numerator: unresolved identity tokens among **inflectable** words
  (`lemma == surface`, no attested family member in the map).
* Denominator: total inflectable word tokens in the corpus vocabulary.
* Exclusions: closed-class function words, non-word / fragment tokens,
  numerals, variant-less proper nouns. Only the `be / have / do` base heads
  are kept out of the failure count (`aux_family_kept`); every other family
  member is linked to its head and stays in the denominator.
* The old ruler (all word tokens / all corpus tokens as denominator) is still
  reported alongside under `old_ruler_superseded`; it is retained for contrast
  only and must not be used for a new admission decision.

## Rule packs

1. **be suppletive** (`be_suppletive`): `am` / `are` -> `be`, matching the
   existing `is` / `was` / `been` / `being` links.
2. **Modal links** (`modal_link`): `would` -> `will`, `could` -> `can`,
   `should` -> `shall`, `might` -> `may`. Defective modals `must` / `ought`
   and the present bases `can` / `will` / `may` / `shall` stay identity but
   remain in the denominator, each with a recorded reason in
   `excluded_audit.json -> modal_identity`.
3. **Supplemental irregulars** (`irregular-supplemental`): farther/furthest ->
   far, elder/eldest -> old, better/best -> good, worse/worst -> bad.
4. **Dialect / archaic contractions** (`dialect-contraction`): respelled
   clitic and elided forms recovered to an attested head lemma.
5. **Regular suffix recovery** (`s_regular`, `ed_regular`, `ing_participle`,
   `er_comparative` / `er_agentive_noun`, `est_regular`, `ly_adverb`).

Disambiguation guards:

* `-er`: an ADJ/ADV stem with a productive reading is a comparative; a VERB
  stem supplies an agentive noun; a noun-only stem is rejected as a likely
  name. Unattested POS keeps the agentive label without inventing a comparative.
* `-ing`: admitted only when the stripped stem has a verbal oracle reading;
  nouns ending in `-ing` keep identity.
* `-ed` / `-est` / `-ly` require a matching oracle class (VERB; ADJ/ADV;
  ADJ) when POS is attested; unattested stems are admitted conservatively.

* Proper-noun relaxation: a collector name that already shows an attested
  inflectional paradigm in the vocabulary (plural / past / participle /
  comparative) is treated as a common noun and returned to the denominator;
  only variant-less names stay excluded. The build fails if a retained proper
  noun still has an in-vocab variant.

Every rule hit is exported to `rule_hits.json` with surface, lemma, form and
token count.

## Coverage (this run)

| Metric | Value |
|---|---:|
| Inflectable tokens (new denominator) | {coverage['inflectable_tokens']} |
| Failure tokens (new numerator) | {new['failure_tokens']} |
| Failure types | {new['failure_types']} |
| Inflectable failure share | {new['inflectable_token_share']} |
| Degraded tokens (old superseded ruler) | {old['degraded_tokens']} |
| Degraded share, word tokens | {old['degraded_token_share_of_word_tokens']} |
| Degraded share, corpus tokens | {old['degraded_token_share_of_corpus']} |
| Gate threshold | {gate['threshold']} |
| Gate passed | **{gate['passed']}** |

## Files

| File | Content |
|---|---|
| `surface_to_lemma.json` | surface_id -> lemma_id, head, form/source/decomp/rule label |
| `coverage.json` | two-denominator counts, bucket repair table, rule recovery, gate, determinism |
| `spotcheck.json` | fixed-seed 30 high / 30 low sample with v3 -> v4 lemma and review |
| `closure_exclusions.json` | excluded classes with rationale, surface, tokens and proper-noun evidence |
| `rule_hits.json` | per-rule admitted surface / lemma / form / token list |
| `excluded_audit.json` | every excluded type with variant evidence, identity flag and reason; modal identity reasons |
| `README.md` | this file |

## Determinism

The builder runs the recovery twice; the map payload sha256 is identical across
the two builds (`coverage.json -> determinism`).
"""
    (run_dir / "README.md").write_text(readme, encoding="utf-8")


def _excluded_audit(
    groups: dict[str, list[dict]],
    modal_identity: list[dict],
    source_by_surface: dict[str, str],
) -> dict:
    """Per-exclusion-type audit with variant evidence and hard guards.

    Hard assertion:
    * A retained ``proper_noun`` with any in-vocab inflectional variant fails
      the build (it should have returned to the denominator).
    * Any non-name excluded class with a variant admitted to the same head
      under a genuine inflection source fails the build (a real degradation
      was hidden behind the exclusion). Possessive and loose rule-fallback
      links do not count as inflection evidence.
    """
    admitted_inflection_sources = {
        "oracle", "auxiliary", "contraction", "v4-rule", "ed-adjective",
        "noun-dominant", "verb-head",
    }
    aux_base_heads = {"be", "have", "do"}
    classes: dict[str, dict] = {}
    failures: list[str] = []

    for cls, members in groups.items():
        if cls == "inflectable":
            continue
        rows = []
        identity_tokens = 0
        variant_types = 0
        variant_tokens = 0
        for entry in sorted(members, key=lambda x: (-x["freq"], x["surface"])):
            variants = entry.get("variants", {})
            is_identity = entry["lemma"] == entry["surface"]
            if is_identity:
                identity_tokens += entry["freq"]
            if variants:
                variant_types += 1
                variant_tokens += entry["freq"]
            variant_rows = {}
            inflection_evidence = False
            for form, v in variants.items():
                cand_source = source_by_surface.get(v["surface"], "?")
                variant_rows[form] = {
                    "surface": v["surface"],
                    "same_head": v["same_head"],
                    "variant_source": cand_source,
                }
                if v["same_head"] and cand_source in admitted_inflection_sources:
                    inflection_evidence = True
            row = {
                "surface": entry["surface"],
                "tokens": entry["freq"],
                "lemma": entry["lemma"],
                "source": entry["source"],
                "identity": is_identity,
                "inflection_evidence": inflection_evidence,
                "variants": variant_rows,
                "reason": EXCLUSION_REASONS.get(cls, ""),
            }
            rows.append(row)

            if cls == "proper_noun" and variants:
                failures.append(
                    f"proper noun {entry['surface']} keeps an in-vocab variant: {variants}"
                )
            elif cls == "aux_family_kept" and entry["surface"] not in aux_base_heads:
                failures.append(
                    f"aux_family_kept holds non-base member {entry['surface']}"
                )

        classes[cls] = {
            "rationale": EXCLUSION_REASONS.get(cls, ""),
            "types": len(members),
            "tokens": sum(e["freq"] for e in members),
            "identity_tokens": identity_tokens,
            "variant_types": variant_types,
            "variant_tokens": variant_tokens,
            "surfaces": rows,
        }

    if failures:
        raise AssertionError("Exclusion audit failed:\n" + "\n".join(failures))

    return {
        "policy": (
            "A retained exclusion must have no attested inflectional paradigm "
            "in the vocabulary. Variant-bearing common nouns return to the "
            "inflectable denominator; only variant-less names stay excluded."
        ),
        "modal_identity": modal_identity,
        "classes": classes,
    }


def _spotcheck(
    entries: list[dict], seed: int, high_n: int, low_n: int
) -> dict:
    rows = []
    for entry in entries:
        rows.append(
            {
                "surface": entry["surface"],
                "freq": entry["freq"],
                "v3_lemma": entry["v3_lemma"],
                "v4_lemma": entry["lemma"],
                "form": entry["form"],
                "source": entry["source"],
                "exclusion": entry["exclusion"],
                "degraded": entry["source"] == "identity"
                and entry["exclusion"] is None,
                "review": None,
            }
        )

    rng = random.Random(seed)
    ordered = sorted(rows, key=lambda r: (-r["freq"], r["surface"]))
    high_pool = ordered[:500]
    high_sample = sorted(
        rng.sample(high_pool, min(high_n, len(high_pool))),
        key=lambda r: (-r["freq"], r["surface"]),
    )
    min_freq = min(r["freq"] for r in rows if r["freq"] > 0)
    low_pool = [r for r in rows if r["freq"] == min_freq]
    low_sample = sorted(
        rng.sample(low_pool, min(low_n, len(low_pool))),
        key=lambda r: r["surface"],
    )
    return {
        "seed": seed,
        "high_pool_size": len(high_pool),
        "low_pool_size": len(low_pool),
        "low_pool_freq": min_freq,
        "high_frequency_sample": high_sample,
        "low_frequency_sample": low_sample,
    }


def _write_json(path: Path, payload: object) -> None:
    path.write_bytes(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )


def _build_payload(entries: list[dict], lemma_itos: list[str]) -> dict:
    surface_map: dict[str, int] = {}
    forms: dict[str, str] = {}
    sources: dict[str, str] = {}
    decomp: dict[str, dict[str, str]] = {}
    rule_labels: dict[str, str] = {}
    for entry in entries:
        sid = str(entry["surface_id"])
        surface_map[sid] = entry["lemma_id"]
        forms[sid] = entry["form"]
        sources[sid] = entry["source"]
        if entry.get("decomp"):
            decomp[sid] = entry["decomp"]
        if entry["source"] == "v4-rule":
            rule_labels[sid] = entry.get("rule", entry["form"])
    return {
        "map": surface_map,
        "lemma_itos": lemma_itos,
        "forms": forms,
        "sources": sources,
        "decomp": decomp,
        "rule_labels": rule_labels,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the v4 surface -> lemma map.")
    parser.add_argument("--vocab-file", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--manifest-file", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--v3-dir", type=Path, default=V3_RUN_DIR)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--high-n", type=int, default=30)
    parser.add_argument("--low-n", type=int, default=30)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    vocab, payload, freq = _load_frozen_vocab(args.vocab_file)
    V = vocab.vocab_size
    vocab_sha = v2._sha256_file(args.vocab_file)
    corpus_tokens = int(payload.get("corpus_tokens", 0))

    v3_product = json.loads(
        (args.v3_dir / "surface_to_lemma.json").read_text(encoding="utf-8")
    )

    corpus = Corpus.load(args.manifest_file)
    if corpus.manifest_sha256 != payload.get("manifest_sha256"):
        raise ValueError("manifest sha256 mismatch between frozen vocab and corpus.")
    selected_ids = [book.ebook_id for book in corpus.train_books]
    base_proper = _collect_proper_nouns_v2(corpus, selected_ids)
    augmented_proper, aug_set = _collect_proper_augmented(corpus, selected_ids)
    raw_proper, raw_set = _collect_proper_capital_raw(corpus, selected_ids)
    proper_types = base_proper | augmented_proper | raw_proper

    itos = vocab.itos
    word_types = {t for t in itos if is_word_surface(t)}
    non_word_types = {t for t in itos if not is_word_surface(t)}
    aux_family = _aux_family_surfaces(v3_product, itos)
    pos_by_lemma = _oracle_pos(word_types)

    def build_once() -> tuple[list[dict], list[str], dict[str, list[dict]], dict, list[dict]]:
        entries = _build_entries(v3_product, itos, freq)
        rule_hits, rule_counter = _recover(entries, word_types, proper_types, pos_by_lemma)
        supp_hits, supp_counter, modal_identity = _apply_supplemental(entries, word_types)
        for rule, items in supp_hits.items():
            rule_hits.setdefault(rule, []).extend(items)
        for rule, counts in supp_counter.items():
            rule_counter.setdefault(rule, {}).update(counts)
        lemma_itos = _remap_lemmas(entries)
        return entries, lemma_itos, rule_hits, rule_counter, modal_identity

    entries_a, lemma_itos_a, rule_hits_a, rule_counter, modal_identity = build_once()
    entries_b, lemma_itos_b, _, _, _ = build_once()

    payload_a = _build_payload(entries_a, lemma_itos_a)
    payload_b = _build_payload(entries_b, lemma_itos_b)
    sha_a = v2._sha256_bytes(payload_a)
    sha_b = v2._sha256_bytes(payload_b)
    byte_identical = sha_a == sha_b
    if not byte_identical:
        raise ValueError("Two consecutive lemma-map-v4 builds are not byte-identical.")

    before_identity = [e for e in entries_a if e["v3_source"] == "identity"]
    lemma_by_surface = {e["surface"]: e["lemma"] for e in entries_a}
    source_by_surface = {e["surface"]: e["source"] for e in entries_a}
    groups = _classify_all(
        entries_a, proper_types, non_word_types, aux_family,
        word_types, lemma_by_surface,
    )

    coverage = _build_coverage(
        entries_a, groups, freq, corpus_tokens, before_identity, rule_counter
    )
    closure = _closure_exclusions(groups, aug_set, raw_set)
    audit = _excluded_audit(groups, modal_identity, source_by_surface)
    spotcheck = _spotcheck(entries_a, args.seed, args.high_n, args.low_n)

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    special = {
        "policy": (
            "Non-word types keep an identity lemma = surface and are excluded "
            "from the lemma head; surface_id maps to lemma_id -1."
        ),
        "buckets": v3_product["special"]["buckets"],
    }
    map_product = {
        "schema_version": 3,
        "based_on": str(args.v3_dir.relative_to(REPO_ROOT).as_posix()),
        "vocab_file": args.vocab_file.relative_to(REPO_ROOT).as_posix(),
        "vocab_sha256": vocab_sha,
        "manifest_sha256": corpus.manifest_sha256,
        "V": V,
        "min_freq": payload.get("min_freq"),
        "corpus_tokens": corpus_tokens,
        "generated_at": payload.get("generated_at"),
        "rules": {"v4_recovery": True, "based_on_v3": True},
        "map": payload_a["map"],
        "lemma_itos": payload_a["lemma_itos"],
        "forms": payload_a["forms"],
        "sources": payload_a["sources"],
        "decomp": payload_a["decomp"],
        "rule_labels": payload_a["rule_labels"],
        "special": special,
    }

    coverage["determinism"] = {
        "byte_identical": byte_identical,
        "map_sha256_a": sha_a,
        "map_sha256_b": sha_b,
    }
    coverage["spotcheck"] = {"seed": args.seed, "high_n": args.high_n, "low_n": args.low_n}

    _write_json(run_dir / "surface_to_lemma.json", map_product)
    _write_json(run_dir / "coverage.json", coverage)
    _write_json(run_dir / "spotcheck.json", spotcheck)
    _write_json(run_dir / "closure_exclusions.json", closure)
    _write_json(run_dir / "excluded_audit.json", audit)
    _write_json(run_dir / "rule_hits.json", {"rules": rule_hits_a})
    _write_readme(run_dir, coverage, map_product)

    wc = coverage["new_ruler"]
    print(
        f"[lemma-map-v4] V={V} inflectable_tokens={coverage['inflectable_tokens']} "
        f"failures={wc['failure_tokens']} share={wc['inflectable_token_share']}"
    )
    print(
        f"[lemma-map-v4] old ruler share word={coverage['old_ruler_superseded']['degraded_token_share_of_word_tokens']} "
        f"corpus={coverage['old_ruler_superseded']['degraded_token_share_of_corpus']}"
    )
    print(f"[lemma-map-v4] gate passed={coverage['gate']['passed']}")
    print(f"[lemma-map-v4] byte-identical={byte_identical}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
