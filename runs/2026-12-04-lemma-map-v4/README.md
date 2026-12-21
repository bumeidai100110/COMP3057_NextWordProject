# lemma-map-v4 — guarded recovery over the frozen v3 map

Builds on the frozen v3 product (`runs/2026-12-04-lemma-map-v3`). Only surfaces the v3
arbiter left as `identity` may move; every v3 admitted mapping is preserved
verbatim (regression guard in `_recover` and `test_lemma_map_v4`). Inputs are
unchanged: `data/corpus/vocab_mf4.json` (V = 28181,
min_freq = 4, corpus_tokens = 8261242).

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
| Inflectable tokens (new denominator) | 3409537 |
| Failure tokens (new numerator) | 75109 |
| Failure types | 2676 |
| Inflectable failure share | 0.022 |
| Degraded tokens (old superseded ruler) | 2460699 |
| Degraded share, word tokens | 0.359 |
| Degraded share, corpus tokens | 0.2979 |
| Gate threshold | 0.02 |
| Gate passed | **False** |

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
