# lemma-map-v3 — surface -> lemma map over the frozen v2 vocabulary

Revision of the v2 map (`runs/2026-12-03-lemma-map-v2`) for the third pillar
(tied + lemma x form dual head). Inputs are unchanged:
`data/corpus/vocab_mf4.json` (V = 28181, min_freq = 4,
corpus_tokens = 8261242).

## Rule packs added on top of v2

1. **Contractions** (`source = contraction`). `n't`, `'s`, `'re`, `'ve`,
   `'ll`, `'d`, `'m` branches plus irregular single-word forms (`cannot`,
   `can't`, `won't`, `shan't`, `ma'am`, `o'er`, `ne'er`, `e'er`).
   - Lemma side: one head lemma only (the auxiliary or subject the
     contraction belongs to). The dropped component (`not`, `are`, `have`,
     `will`, ...) is stored in `decomp[surface_id]`, not as a second lemma.
     A joined `do_not` lemma was rejected: the lemma head is one softmax
     target, and a constructed stem would match no attested word and break
     the attestation guard and the realizer round-trip.
   - Form label `contraction` is outside the nine coarse inflection classes;
     the form head excludes these rows (form label -1) while the lemma family
     link still applies.
   - Apostrophe: the Stage-1 tokenizer already folds U+2019 into ASCII `'`;
     the resolver normalizes a curly apostrophe again defensively.
2. **Suffix fallback** (`source = rule-fallback`). After the oracle pool
   fails, regular `-s / -es / -ies`, `-ed / -ied`, `-ing`, `-er`, `-est`,
   `-ly` links are admitted only when the stripped lemma is itself an
   attested Stage-1 surface, is not a proper noun, and reproduces the surface
   under conservative plain / silent-e / y-restore spellings. Stems below the
   length guard are rejected.

## Be-clitic decision

`X's` surfaces with personal-pronoun, wh-word or dummy-subject bases
(`it's`, `that's`, `there's`, `he's`, `she's`, `what's`, `here's`,
`where's`, `who's`, `how's`, `everything's`) are be/have clitics, not
possessives: their pronoun possessive is a distinct word (`its`, `his`,
`her`, `their`, `whose`), and train-slice next-token evidence (`not`,
`been`, `got`, `gone`, `going`, a participle or an adjective opening a VP)
corroborates the clitic reading. Indefinite pronouns (`one's`,
`everybody's`, `somebody's`, `nobody's`, `something's`) keep the possessive
link: their next token is overwhelmingly a possessed noun.

## Coverage (this run)

| Metric | Value |
|---|---:|
| Word types | 28010 |
| Admitted types | 24154 (0.8623) |
| Degraded identity types | 3856 (0.1377) |
| Degraded tokens | 2488071 |
| Degraded token share (word tokens) | 0.363 |
| Degraded token share (corpus tokens, gate denominator) | 0.3012 |
| Contraction types / tokens | 83 / 48615 |
| Suffix-fallback types / tokens | 1802 / 151311 |
| Reclaimed since v2 (types / tokens) | 667 / 51097 |
| Lemma head size | 17379 |
| Max cluster | be (size 11) |

## Gate

Threshold: degraded tokens / corpus_tokens <= 0.1.
Recorded share: 0.3012.
Passed: **False**.

## Files

| File | Content |
|---|---|
| `surface_to_lemma.json` | surface_id -> lemma_id, head, form/source/decomp, buckets |
| `coverage.json` | counts, ratios, clusters, delta, determinism, gate block |
| `spotcheck.json` | fixed-seed high/low sample with lemma and decomp |
| `README.md` | this file |

## Determinism

The builder runs the arbitration twice; the map payload sha256 is identical
across the two builds (recorded in `coverage.json -> determinism`).
