# P2 Lemma/Form Table Rebuild — Linguistically Defensible v3

> **Status (2026-12-03, r2 correction round).** The v3 run below is the
> pre-fix review record and is retained side-by-side for comparison. Its
> token counts, lemma counts and target-word mappings are **superseded by
> r2** (`runs/2026-12-03-lemma-table-v3-r2/`); see §12 for the correction
> section, the parallel before/after table and the two documented limitation
> sections. Nothing under the v3 run directory was modified during r2.

**Run dir (v3, pre-fix, retained):** `runs/2026-12-03-lemma-table-v3/`
**Run dir (r2, current):** `runs/2026-12-03-lemma-table-v3-r2/`
**Builder:** `code/nwlm/lexicon_v3.py :: build_lexicon_v3`
**Realizer:** `code/nwlm/realization.py :: realize` (single shared rule set for table build and decode)
**Generator:** `code/tools/generate_irregular_data.py` (offline, lemminflect 0.2.3 dictionary)
**Driver:** `code/tools/build_lexicon_table_v3.py`
**Git HEAD:** `93998d69d499afaac2e4478fcc446e32b464d1b8` (recorded in `code_snapshot/manifest.json`; no commit/push performed)
**Toolchain:** Python 3.13.0, torch 2.7.1+cu118, CUDA 11.8, cuDNN 90100
**Date:** 2026-12-03
**Mode:** Offline table rebuild. No training step, no GPU acquired, no checkpoint touched.

---

## 1. Verdict in one paragraph

The v3 table supersedes both the v1 suffix-rule engine and the v2 realizer-round-trip builders. It keeps the Stage-1 vocabulary, the frozen nine form classes and the on-disk JSON schema unchanged, but replaces the two conflicting rule sets (the old concatenating `morphology.realize` and the separate `orthographic.realize_orthographic`) with one unified realizer used by build-time validation and decoding alike. The rebuilt run maps **10,542 surfaces** to **7,217 lemmas** over **806,849 word tokens**, with **0 unmapped words**, **0 duplicate surface ids**, **0 realizer round-trip errors**, and two consecutive builds byte-identical (sha256 match in `manifest.json -> determinism`). All target words in defect classes A / B / C1 / C2 / C3 / C4 resolve as specified, with two documented gaps: `spat` remains base (single-citation homograph), and present non-3sg `am` / `are` remain base (no slot in the nine-class taxonomy).

> **Superseded by r2.** The lemma count, base share, per-class tokens and the
> C1 mappings recorded in this paragraph are the pre-fix v3 figures. The
> corrected r2 figures are in §12.3; this paragraph is retained as the
> pre-fix review record.

## 2. Provenance and reproducibility

| Item | Value | Source |
|---|---|---|
| Lemma vocab | 7,217 lemmas; sha256 `a939974c0ba717bf…` | `data/lemma_vocab.json`, `manifest.json -> files.lemma_vocab.json.sha256` |
| Surface map | 10,542 entries; sha256 `0b720e76f9db73cc…` | `data/surface_map.json`, `manifest.json -> files.surface_map.json.sha256` |
| Form table | sha256 `8ca5c6a6496c481b…` | `data/form_table.json`, `manifest.json -> files.form_table.json.sha256` |
| Determinism | build A sha256 == build B sha256 for all three files; `byte_identical = true` | `manifest.json -> determinism` |
| Code snapshot | `code_snapshot/` with per-file sha256, git HEAD, toolchain, resolved command line | `code_snapshot/manifest.json` |
| Held-out guard | Books 105 (Persuasion) and 1400 (Great Expectations) registered `test`; rejected from the training segment stream | `code/nwlm/held_out.py`, `code/tests/test_lexicon_v3.py` |

**Denominator note.** Every corpus-level share in this report uses the **806,849 word tokens** of the v3 table. The 820,151-token / 683,679-base figures in `runs/2026-11-26-morph/data/morph_stats.json` belong to a different token stream and are **not** mixed into any share below.

### 2.1 Table size and coverage (v3)

| Metric | Value | Source |
|---|---|---|
| Word tokens | 806,849 | `manifest.json -> stats.sizes.word_tokens` |
| Word types | 10,542 | `stats.sizes.word_types` |
| Lemmas | 7,217 | `stats.sizes.lemmas` |
| Surface entries | 10,542 | `stats.sizes.surface_entries` |
| Unmapped words | 0 | `stats.sizes.unmapped` |
| Non-word excluded | 82 | `stats.sizes.non_word_excluded` |
| Round-trip types | 8,863 | `stats.sizes.roundtrip_types` |
| Oracle-missing types | 710 | `stats.sizes.oracle_missing_types` |
| Identity-fallback types | 1,140 | `stats.sizes.fallback_types` |
| Realizer round-trip errors | 0 | `manifest.json -> invariants.rows_reproducible` |

## 3. Accepted linguistic line (unchanged from the defect brief)

* Form classes (frozen): `base`, `s`, `ed`, `ing`, `er`, `est`, `ly`, `'s`, `irregular-past`.
* `-ly` is **derivational**: an `-ly` surface keeps its own lemma and base form; the `ly` inflectional class is not used.
* `'s` is a **clitic**: it attaches to the noun family when the base lemma is attested; it is never promoted to a standalone lemma `father's`.
* Only the nine frozen classes are allowed; no other suffix slot exists.
* Irregular maps are generated offline from the lemminflect dictionary: `IRREGULAR_PAST` 225 lemmas, `IRREGULAR_S` 19, `IRREGULAR_ING` 30, `IRREGULAR_COMP` 9. The generator scans the full vocabulary, not a hand-picked 26-word list (see §6c).

## 4. Target acceptance results (v3 pre-fix; mappings superseded by r2 §12)

All mappings below were read from the v3 run directory, not from the builder in memory. The C1 rows `beat`, `bit`, `ground`, `split`, `spread` and the `ragged` / `wicked` / `blessed` / `aged` / `number` / `overcome` links shown here were corrected in r2; see §12.1 and §12.2 for the before/after record.

### 4.1 Class A — closed-class / derivational / non-inflected surfaces stay self/base

| Surface | Lemma | Form |
|---|---|---|
| only | only | base |
| never | never | base |
| nothing | nothing | base |
| after | after | base |
| other | other | base |
| over | over | base |
| sister | sister | base |
| thing | thing | base |
| early | early | base |
| interest | interest | base |

### 4.2 Class B — regular conjugation links

| Surface | Lemma | Form |
|---|---|---|
| stopped | stop | ed |
| abilities | ability | s |
| abhorred | abhor | ed |

### 4.3 Class C1 — irregular preterites

| Surface | Lemma | Form |
|---|---|---|
| beat | beat | irregular-past |
| bit | bite | irregular-past |
| fell | fall | irregular-past |
| felt | feel | irregular-past |
| found | find | irregular-past |
| ground | grind | irregular-past |
| lay | lie | irregular-past |
| left | leave | irregular-past |
| rose | rise | irregular-past |
| shot | shoot | irregular-past |
| split | split | irregular-past |
| spread | spread | irregular-past |
| spat | spat | base — **documented gap** |

`spat`: oracle offers `spat` / `spit`; `spit` is cited by this one surface only and its lemma is unattested, so corroboration (lemma attested in vocabulary **or** cited by at least two distinct surfaces) fails. The surface keeps itself as a base lemma rather than linking to an unsupported `spit`.

### 4.4 Class C2 — past participles linked to their irregular family

| Surface | Lemma | Form |
|---|---|---|
| been | be | irregular-past |
| done | do | irregular-past |
| gone | go | irregular-past |
| taken | take | irregular-past |
| seen | see | irregular-past |
| known | know | irregular-past |
| begun | begin | irregular-past |
| spoken | speak | irregular-past |
| written | write | irregular-past |
| given | give | irregular-past |
| risen | rise | irregular-past |
| fallen | fall | irregular-past |
| grown | grow | irregular-past |

### 4.5 Class C3 — auxiliary / linking-verb conjugation

| Surface | Lemma | Form |
|---|---|---|
| has | have | s |
| being | be | ing |
| does | do | s |
| was | be | irregular-past |
| were | be | irregular-past |
| is | be | s |
| did | do | irregular-past |
| had | have | irregular-past |
| are | are | base — **documented gap** |
| am | am | base — **documented gap** |

`am` and `are` are present non-3sg forms with no slot in the nine-class coarse taxonomy (the taxonomy distinguishes `s` for 3sg but not plain present). They stay identity base rather than being silently relabelled; the auxiliary override table lists 14 types: `be, been, being, did, do, does, doing, done, had, has, have, having, is, was` (`manifest.json -> stats.audit.auxiliary`).

### 4.6 Class C4 — plural-only nouns and real plurals

| Surface | Lemma | Form |
|---|---|---|
| bates | bates | base |
| stairs | stairs | base |
| amends | amends | base |
| stockings | stockings | base |
| glasses | glasses | base |
| feelings | feeling | s |

The curated plural-only / denominal set held base contains 11 types: `amends, clothes, divers, glasses, opera, premises, scissors, stairs, stockings, teeth, trousers` (`audit.plural_only_base`). `feelings` links to its attested singular `feeling` under `s`.

### 4.7 Extra checks

| Surface | Lemma | Form |
|---|---|---|
| used | use | ed |
| better | well | er |

## 5. Attribution bridge — base-token share OLD → ORTH → LITERAL → v3

### 5.1 Reference distributions (denominator 806,849 word tokens)

Source: `runs/2026-12-03-lemma-table-v2/C_comparison.json`, keys `old` / `b_orthographic` / `a_spec_literal`, field `form_tokens`. Shares are four-decimal; token deltas are against OLD.

| Form class | OLD tokens | OLD share | ORTH tokens | ORTH share | LITERAL tokens | LITERAL share | Δ OLD→ORTH tokens | Δ OLD→ORTH share | Δ OLD→LITERAL tokens | Δ OLD→LITERAL share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 670,377 | 0.8308 | 731,530 | 0.9067 | 760,133 | 0.9421 | +61,153 | +0.0758 | +89,756 | +0.1112 |
| s | 29,779 | 0.0369 | 19,949 | 0.0247 | 18,496 | 0.0229 | −9,830 | −0.0122 | −11,283 | −0.0140 |
| ed | 31,299 | 0.0388 | 25,389 | 0.0315 | 15,191 | 0.0188 | −5,910 | −0.0073 | −16,108 | −0.0200 |
| ing | 22,269 | 0.0276 | 15,172 | 0.0188 | 11,436 | 0.0142 | −7,097 | −0.0088 | −10,833 | −0.0134 |
| er | 21,342 | 0.0264 | 1,397 | 0.0017 | 1,069 | 0.0013 | −19,945 | −0.0247 | −20,273 | −0.0251 |
| est | 1,324 | 0.0016 | 686 | 0.0009 | 524 | 0.0006 | −638 | −0.0007 | −800 | −0.0010 |
| irregular-past | 15,103 | 0.0187 | 12,726 | 0.0158 | 0 | 0.0000 | −2,377 | −0.0029 | −15,103 | −0.0187 |
| ly | 11,061 | 0.0137 | 0 | 0.0000 | 0 | 0.0000 | −11,061 | −0.0137 | −11,061 | −0.0137 |
| 's | 4,295 | 0.0053 | 0 | 0.0000 | 0 | 0.0000 | −4,295 | −0.0053 | −4,295 | −0.0053 |

Check: OLD inflected 136,472 tokens = 0.1691 share; ORTH inflected 75,319 tokens = 0.0933; LITERAL inflected 46,716 tokens = 0.0579. Token deltas above reconcile exactly to the base gain in each reference table.

### 5.2 Per-cause bridge

Each row maps one cause in the defect brief to the reference class that absorbs it. Where the reference aggregate does not split a sub-class (auxiliaries, real plurals, possessives), the v3 audit gives the type-level count; a token-level split would require a per-surface re-scan against v3 and is recorded as a follow-up (§10).

| # | Cause | Reference class / evidence | OLD→ORTH movement | OLD→LITERAL movement | Correction vs loss |
|---|---|---|---|---|---|
| 1 | False `er` from hard suffix stripping of nouns | OLD `er` 21,342 (0.0264). The bulk are denominal nouns (`father`, `manner`, `chapter`, `letter` …); genuine comparatives are only a few thousand tokens. ORTH retains 1,397 (0.0017), LITERAL 1,069 (0.0013). | −19,945 tokens, −0.0247 share | −20,273 tokens, −0.0251 share | **Correction, not loss.** The stripped nouns were misclassified; the retained few thousand real comparatives are preserved. |
| 2 | Derivational `-ly` | OLD `ly` 11,061 (0.0137). Per the accepted line `-ly` is derivational, so the class is zeroed in both counterfactuals. | −11,061 tokens, −0.0137 share | −11,061 tokens, −0.0137 share | **Correction, not loss.** Zeroing the `ly` class is the rule, not a coverage sacrifice. |
| 3 | False `ing` splits | OLD `ing` 22,269 (0.0276) → ORTH 15,172 (0.0188) → LITERAL 11,436 (0.0142). | −7,097 tokens, −0.0088 | −10,833 tokens, −0.0134 | Part correction (false gerunds), part flattening (real gerunds moved to base in the counterfactuals). |
| 4 | False `ed` splits | OLD `ed` 31,299 (0.0388) → ORTH 25,389 (0.0315) → LITERAL 15,191 (0.0188). | −5,910 tokens, −0.0073 | −16,108 tokens, −0.0200 | Same split: false `-ed` stripping corrected; real regular pasts flattened in LITERAL. |
| 5 | Over-pluralization (`s`) | OLD `s` 29,779 (0.0369) → ORTH 19,949 (0.0247) → LITERAL 18,496 (0.0229). | −9,830 tokens, −0.0122 | −11,283 tokens, −0.0140 | Folds both false plural splits and the disconnected-real-plural defect (§6a). |
| 6 | `est` over-generation | OLD `est` 1,324 (0.0016) → ORTH 686 (0.0009) → LITERAL 524 (0.0006). | −638 tokens, −0.0007 | −800 tokens, −0.0010 | Small residual over-superlative class. |
| 7 | Missing irregular-past (C1) and missing participles (C2) | OLD `irregular-past` 15,103 (0.0187). ORTH still cannot assemble irregulars off the static map and drops to 12,726 (0.0158); LITERAL flattens the whole class to 0. | −2,377 tokens, −0.0029 | −15,103 tokens, −0.0187 | The reference tables' irregular-past drop is mostly **flattening, not correction**. v3 re-links the family instead: `irregular-past` 45,959 tokens (0.0570) (§5.3). |
| 8 | Auxiliary / linking-verb errors (C3) | Folded into base / `ed` / `irregular-past` in the reference aggregates; no separate reference bucket. v3 audit: 14 auxiliary types under the explicit override. | Not separable from reference tokens | Not separable from reference tokens | Type-level attribution only; token-level split pending follow-up scan. |
| 9 | Real plurals disconnected from their base (defect a) | Folded into the `s` class movement in row 5. v3 audit: 11 plural-only types held base; `feelings` and other attested singulars link under `s`. | Not separable from reference tokens | Not separable from reference tokens | Type-level attribution only. |
| 10 | `'s` possession surfaces made standalone lemmas (defect b) | OLD `'s` 4,295 (0.0053); both counterfactuals flatten the class to 0. v3 keeps the clitic attached: 3,682 tokens (0.0046) under form `'s`, attached to the noun lemma; 3 surfaces remain identity base. | −4,295 tokens, −0.0053 | −4,295 tokens, −0.0053 | Reference flattening moves possessives to base; v3 does not. Choice and token impact documented in §6b. |

### 5.3 v3 landing row and residual (pre-fix; superseded by r2 §12.3)

| Table | base tokens | base share | inflected share |
|---|---:|---:|---:|
| OLD | 670,377 | 0.8308 | 0.1691 |
| ORTH (counterfactual) | 731,530 | 0.9067 | 0.0933 |
| LITERAL (counterfactual, all-identity) | 760,133 | 0.9421 | 0.0579 |
| **v3 (this rebuild)** | **677,182** | **0.8393** | **0.1607** |

v3 per-class tokens and shares:

| Class | v3 tokens | v3 share |
|---|---:|---:|
| base | 677,182 | 0.8393 |
| s | 27,637 | 0.0343 |
| ed | 27,734 | 0.0344 |
| ing | 17,743 | 0.0220 |
| er | 4,525 | 0.0056 |
| est | 2,387 | 0.0030 |
| ly | 0 | 0.0000 |
| 's | 3,682 | 0.0046 |
| irregular-past | 45,959 | 0.0570 |

**Residual against the reference baselines.**

* v3 vs OLD: base +6,805 tokens, +0.0085 share. This gain comes from the false-`er` / false-`ly` corrections and the evidence guards; v3 does not flatten genuine inflections.
* v3 vs ORTH: base gap 54,348 tokens, 0.0674 share. ORTH moved genuine inflections to base that v3 retains as inflected; this retained morphology is a deliberate design choice, not an unexplained shortfall.
* v3 vs LITERAL: base gap 82,951 tokens, 0.1028 share. LITERAL is all-identity and flattens every inflection; v3 keeps real `s` / `ed` / `ing` / irregular family links.
* **Unexplained residual.** The reference aggregates do not split irregular-past, participles, auxiliaries, real plurals or possessives into separate token buckets. Rows 7–10 therefore carry token-level movement only where a reference class exists; their within-class composition is attributed at type level from the v3 audit. Any remaining token gap after a per-surface re-scan would be reported in the follow-up (§10).

## 6. Defect-class treatment

### 6a. Real plurals flattened to base (direction-not-yet-fixed in ORTH)

The ORTH build has 115 base→non-base corrections, mostly plural nouns such as `stairs`, `stockings`, `amends`, `premises` (correct direction). The reverse defect — a real plural whose attested base lemma exists in the vocabulary but was still recorded as its own lemma + base — is handled in v3 by the round-trip admission: a plural candidate is admitted only when the unified realizer reproduces the surface from the chosen lemma under `s`, and the base lemma is attested or corroborated. Surfaces whose singular base is unattested (plural-only / denominal) stay base via the curated 11-type list plus the corroboration filter. `feelings → feeling / s` is the verified target case.

### 6b. `'s` handling — adopted choice

**Adopted choice: attach the clitic to the noun family, keep form `'s`; do not create a standalone lemma `father's`, and do not flatten the possessive to base.**

* When the stripped base (`surface[:-2]`) is an attested vocabulary type: lemma = base, form = `'s`. Audit: 167 attached types (`audit.possessive_attached`).
* When the base is unattested: identity base fallback. Audit: 3 types — `blacksmith's`, `gray's`, `radcliffe's` (`audit.possessive_identity`).
* Token impact vs OLD: `'s` falls 4,295 tokens (0.0053) to 3,682 tokens (0.0046), a 613-token / 0.0007 share reduction off the clitic class; those 613 tokens resolve to an attested noun lemma rather than a standalone possessive lemma. The 3 identity surfaces sit in base. The counterfactual ORTH / LITERAL tables clear the whole `'s` class to base; v3 does not, because possession is a clitic on the noun, not a new lemma.

### 6c. Full irregular scan, not just the named 26

The generator scans every vocabulary lemma against the lemminflect dictionary offline. The static maps contain 225 irregular-past lemmas, 19 irregular `s` forms, 30 irregular `-ing` forms and 9 irregular comparatives. The 13 irregular-past and 13 participle targets in the brief are the verification sample; the rule applies to the full map, and the round-trip invariant (`surface ∈ realize_all(lemma, form)`) is enforced for every admitted row.

## 7. Audit counts (v3 pre-fix run; r2 audit buckets in §12.2)

| Audit bucket | Count | Meaning |
|---|---:|---|
| auxiliary | 14 types | Explicit auxiliary / linking-verb override entries |
| plural_only_base | 11 types | Plural-only / denominal nouns held base |
| possessive_attached | 167 types | `'s` clitic attached to an attested noun lemma |
| possessive_identity | 3 types | Possessive surface kept as identity base, base unattested |
| proper_base | 334 types | Capitalised / title-context proper noun held base |
| unattested_lemma | 163 surface citations | Chosen lemma not itself an attested surface (citation-level count) |
| unattested_corroborated_lemmas | 81 distinct lemmas | The 163 citations resolve to 81 lemmas each cited by ≥2 distinct surfaces; full list in `manifest.json -> stats.unattested_corroborated_lemmas` |
| ambiguities | 524 surfaces | Surfaces with more than one oracle reading; deterministic arbitration recorded in `stats.ambiguities` |

**Corroboration rule.** A lemma is admissible when it is itself an attested Stage-1 surface, or it is cited by at least two distinct attested surfaces. The second clause retains real irregular verb bases that fall below `min_freq` (e.g. `bite`, `grind`); one-surface-only stripped stems are rejected.

## 8. Invalidated old numbers

The following figures were computed against the deprecated v1/v2 tables and the old frozen realizer. They are retained here as historical context; they **must not** be cited as v3 evidence. Lemma-head figures in particular are checkpoint outputs and have not been re-measured against v3 tables (retraining required).

| Old figure | Value | Source run path | JSON key |
|---|---|---|---|
| Lemma top-1 (trained lemma head), OLD table | 0.2230 (182/816) | `runs/2026-12-03-lemma-table-v2/head-recheck/old_table.json` | `metrics.family_marginal.lemma_top1.rate_str` |
| Form top-1 given gold lemma, OLD table | 0.9620 (785/816) | same `old_table.json` | `metrics.family_marginal.form_top1_gold_lemma.rate_str` |
| Form top-1 given gold lemma, LITERAL table | 0.9792 (799/816) | `runs/2026-12-03-lemma-table-v2/head-recheck/new_literal.json` | `metrics.family_marginal.form_top1_gold_lemma.rate_str` |
| Form top-1 given gold lemma, ORTH table | 0.9755 (796/816) | `runs/2026-12-03-lemma-table-v2/head-recheck/new_orthographic.json` | `metrics.family_marginal.form_top1_gold_lemma.rate_str` |
| Gold base-class sample size, OLD | 673/816 = 0.8248 | `old_table.json` | `metrics.family_marginal.per_class_form.base.n` |
| Gold base-class sample size, LITERAL | 777/816 = 0.9522 | `new_literal.json` | `metrics.family_marginal.per_class_form.base.n` |
| Gold base-class sample size, ORTH | 744/816 = 0.9118 | `new_orthographic.json` | `metrics.family_marginal.per_class_form.base.n` |

The three base-class fractions above are also the **trivial all-base baseline** (always predict `base`): OLD 0.8248, LITERAL 0.9522, ORTH 0.9118. Any v3 form-accuracy claim must be reported next to its matched all-base trivial baseline, not next to a 1.0 ceiling.

## 9. Test reconciliation

### 9.1 Suite result

* Pytest: **110 passed, 1 skipped** (111 collected), 11.46 s.
* Standalone scripts: `test_morph_model.py`, `test_morph_tables.py`, `test_morph_decode.py`, `test_morphology.py` all report `ALL … ASSERTIONS PASSED`.

### 9.2 Assertions changed from the deprecated two-realizer design

Only assertions encoding the old frozen-realizer behaviour were updated; structural, determinism, arbitration and known-word assertions were retained.

| File | Old assertion | New assertion | Reason |
|---|---|---|---|
| `code/tests/test_morph_lexicon.py` | `test_spec_literal_build_rows_are_identity_only_reproducible`: `went` falls back to identity base because the frozen realizer cannot round-trip irregular-past. | `test_unified_realizer_roundtrips_irregular_past`: `went → go / irregular-past`, rows still reproduce through the realizer. | Unified realizer assembles irregular preterites from the static map. |
| `code/tests/test_morph_lexicon.py` | `test_orthographic_realizer_never_loses_concatenating_coverage` and `test_orthographic_realizer_matches_plain_concatenation_path`: agreement between two distinct realizer rule bodies. | `test_realizer_aliases_share_one_rule_set`: `realize` and `realize_orthographic` emit identical assemblies on the full grid. | The second rule body was deleted; only one rule set exists. |
| `code/tests/test_morph_lexicon.py` | `realize("say", "irregular-past") is None` | `realize("say", "irregular-past") == "said"` | Static irregular map backs the assembly. |
| `code/tests/test_morph_decode.py` | `realize("see", "irregular-past") is None`; an irregular-past pair is recorded unassemblable; no assembled irregular-past candidate may appear. | `realize("see", "irregular-past") == "saw"`; the mapped table has no unassemblable pairs; a sparse gap-table with a lemma absent from the irregular map still records its irregular-past pair as unassemblable; attested and map-backed irregular surfaces appear. | Unified realizer resolves irregular-past; the unassemblable path now covers only map gaps. |
| `code/tests/test_morphology.py` | `realize("go", "irregular-past") is None` | `realize("go", "irregular-past") == "went"`; a lemma outside the irregular map still returns `None` for irregular-past. | Same unified-realizer semantics; the map-gap None path is preserved. |

### 9.3 New v3 tests (`code/tests/test_lexicon_v3.py`)

Target-word mappings A / B / C1 / C2 / C3 / C4; two-build sha256 determinism; manifest hash integrity; seven table invariants; zero unmapped words and zero duplicate surface ids; realizer round-trip membership for every row; unattested-corroborated lemma audit; form-distribution sanity (`ly = 0`, base 0.8393, 806,849 tokens); held-out role verification; negative segments for books 105 and 1400 raise `HeldOutLeakError` naming the id; train segment accepted.

## 10. Unresolved homographs and follow-ups

### 10.1 Current arbitration choices (v3 pre-fix; `ground` / `bit` rows superseded by §12.2.4, `better` by §12.5)

The table below records the v3 arbitration snapshot. The `ground` and `bit`
rows were corrected to noun-dominant base in r2; `better` remains the
documented conflict in §12.5.

| Surface | Chosen | Rejected oracle reading | Evidence / note |
|---|---|---|---|
| spat | spat / base | spit | Single-citation; `spit` unattested (§4.3). |
| better | well / er | good | Comparative chosen over adjective reading. |
| ground | grind / irregular-past | ground (noun/verb) | Irregular preterite link. |
| found | find / irregular-past | found ("establish") | Irregular preterite link. |
| left | leave / irregular-past | left (adj/noun) | Irregular preterite link. |
| rose | rise / irregular-past | rose (noun) | Irregular preterite link. |
| shot | shoot / irregular-past | shot (noun) | Irregular preterite link. |
| bit | bite / irregular-past | bit (noun) | Irregular preterite link. |
| fell | fall / irregular-past | fell (verb/adjective) | Irregular preterite link. |
| felt | feel / irregular-past | felt (noun) | Irregular preterite link. |
| lay | lie / irregular-past | lay (verb) | Irregular preterite link. |
| given / known / fallen / done | give / know / fall / do, irregular-past | same surface as adjective/noun | Participle also lexicalised; current choice keeps the verb family. |
| were / am / are | were → be / irregular-past; am, are → base | — | Present non-3sg taxonomy gap (§4.5). |
| bates | bates / base | surname detector fired | Title-context proper-noun guard; revisit if corpus evidence grows. |

### 10.2 Follow-ups

1. Per-surface re-scan to split rows 7–10 of the bridge (irregular-past, participles, auxiliaries, real plurals, possessives) into token-level buckets; close any residual against the ORTH / LITERAL baselines.
2. Re-measure lemma top-1 and form top-1 against v3 tables after retraining; report next to the matched all-base trivial baseline.
3. Extend the nine-class taxonomy to plain present non-3sg (`am`, `are`) if the form head needs to distinguish them.
4. Review the 524 ambiguity surfaces and the 81 corroborated unattested lemmas against a second reading source before any lemma-count compression decision.

## 11. Read-only reference zones

`runs/2026-11-26-morph/` and `runs/2026-12-03-lemma-table-v2/` were treated as read-only during this rebuild. No file under either zone was modified; the v3 run writes only under `runs/2026-12-03-lemma-table-v3/`.

---

## 12. r2 correction round (`runs/2026-12-03-lemma-table-v3-r2/`)

This section records the review-driven correction round. The v3 run directory
was left untouched; r2 is a separate build under its own run directory with
its own `data/`, `manifest.json` and `code_snapshot/`. All r2 figures below
were read from the written r2 run, not from an in-memory builder.

### 12.1 Three flagged mislinks — before → after

| Surface | v3 pre-fix | r2 corrected | Evidence / rule |
|---|---|---|---|
| `overcome` | `over-come` / `irregular-past` | `overcome` / `base` | Plain-word lemma admission; the hyphenated lemminflect reading `over-come` is rejected and the generator skips hyphenated lemmas. |
| `overcame` | `over-come` / `irregular-past` | `overcome` / `irregular-past` | Same lemma as `overcome`; family self-consistent. |
| `overcoming` | `over-come` / `ing` | `overcome` / `ing` | Same lemma as `overcome`; family self-consistent. |
| `number` | `numb` / `er` | `number` / `base` | False comparative: `numb` is not the adjective base behind `number`; the er guard rejects an unattested stem. |
| `numbers` | `number` / `s` | `number` / `s` | Already consistent; unchanged after the `number` relink. |
| `ragged` | `rag` / `ed` | `ragged` / `base` | Participial adjective, not the past of `rag`; curated `-ed` adjective self/base set. |

The hyphenated lemma `over-come` no longer appears anywhere in the r2 table
(scan in §12.2.1). The `numb` family no longer contains `number`; `numbed`
remains `numb` / `ed` (the regular verb past of an attested but low-frequency
stem).

### 12.2 Full-category scans (not only the three named words)

#### 12.2.1 Concatenated / hyphenated lemmas

**Rule.** An admissible lemma must match the plain-word pattern
`[a-z]+(?:'[a-z]+)?`; any lemma carrying a hyphen, or any prefix+verb
concatenation that is not itself an in-vocabulary surface, is rejected. The
offline irregular generator additionally skips hyphenated dictionary
readings when building the static maps.

**Scan scope.** Every lemma in the written lemma vocab, not a hand list.

| Run | Hyphenated / concatenated bad lemmas | Hit list |
|---|---:|---|
| v3 pre-fix | 1 | `over-come` |
| r2 | 0 | — |

#### 12.2.2 `er` false comparatives

**Rule.** An `er` candidate is retained only when its lemma is itself an
attested Stage-1 vocabulary surface (the adjective/adverb base appears in the
vocabulary). The `er` tag itself can only be generated for adjective/adverb
inflections; the guard removes dictionary false comparatives whose stripped
stem is unattested.

**Scan scope.** All rows with form `er`.

| Run | `er` rows | Rows failing the rule | Legit comparatives rejected by the rule (false positives) |
|---|---:|---:|---:|
| v3 pre-fix | 79 | 1 (`number ← numb`) | 0 |
| r2 | 78 | 0 | 0 |

The 78 remaining rows (e.g. `better ← well`, `bigger ← big`,
`younger ← young`) keep an attested adjective/adverb base; the guard produces
**0 false rejections** on this row set.

#### 12.2.3 `-ed` adjectives — ten-word checklist, before → after

| Surface | v3 pre-fix | r2 | Tokens (surface freq) | r2 decision basis |
|---|---|---|---:|---|
| `ragged` | `rag` / `ed` | `ragged` / `base` | 3 | Participial adjective; curated self/base set. |
| `wicked` | `wick` / `ed` | `wicked` / `base` | 43 | Participial adjective; curated self/base set. |
| `blessed` | `bless` / `ed` | `blessed` / `base` | 18 | Corpus: 18 contexts, heuristic ≈10 adjectival vs 8 verb/passive; adjective-leaning conservative base. |
| `learned` | `learn` / `ed` | `learn` / `ed` | 34 | Kept as verb past: 34/34 corpus contexts are verb past; the lemminflect dictionary lists VERB only, the adjective reading /ˈlɜːnɪd/ does not occur in this corpus. Registered in the verb-head audit bucket, not the adjective set. |
| `beloved` | `beloved` / `base` | `beloved` / `base` | 30 | Already correct; unchanged. |
| `aged` | `age` / `ed` | `aged` / `base` | 7 | Corpus: 7/7 contexts adjectival (`middle-aged`, `aged firs`, `aged man` …). |
| `crooked` | `crooked` / `base` | `crooked` / `base` | 7 | Already correct; unchanged. |
| `naked` | `naked` / `base` | `naked` / `base` | 3 | Already correct; unchanged. |
| `rugged` | `rugged` / `base` | `rugged` / `base` | 3 | Already correct; unchanged. |
| `wretched` | `wretched` / `base` | `wretched` / `base` | 49 | Already correct; unchanged. |

**Corroborated-lemma audit (measured from `manifest.json ->
stats.unattested_corroborated_lemmas`).**

* Unattested corroborated lemmas: **81 (v3) → 78 (r2)**; citation rows
  (surface-to-lemma links in that set): **163 → 156**.
* **Three lemmas leave the corroborated set:** `bite` (2 citing surfaces:
  `bit`, `bitten`), `grind` (2: `ground`, `grinding`), `over-come` (1:
  `overcome`).
* **Two lemmas remain in the set but shed one citation each:** `numb`
  `[numbed, number] → [numbed]`; `rag` `[ragged, rags] → [rags]`.
* The citation delta −7 reconciles exactly: −2 (`bite`) −2 (`grind`) −1
  (`over-come`) −1 (`numb`) −1 (`rag`).
* `wick`, `bless`, `age` are attested vocabulary words; they were **never**
  in the unattested corroborated list. Their relink is an `-ed`-adjective
  self/base decision, not a corroboration-set change.

**Surface relinks and lemma-set removals are kept separate.** The six
surface-level relinks in the adjective / noun rows are `ragged` off `rag`,
`wicked` off `wick`, `blessed` off `bless`, `aged` off `age`, `bit` off
`bite`, `ground` off `grind`; the `overcome` family relink to `overcome` /
base is the change that removes the `over-come` lemma from the set. The
remaining unattested rows are regular/irregular pasts of real verb stems
below `min_freq`, corroborated by their own family.

#### 12.2.4 Noun-dominant homographs (`bit`, `ground`) and family re-judge

Corpus reading counts come from the review's main-reading heuristic over the
eight training books; the noun bucket is a lower bound (ambiguous contexts
are conservatively kept out of the noun count).

| Surface | Corpus total | Noun / verb / ambiguous | v3 pre-fix | r2 |
|---|---:|---|---|---|
| `bit` | 94 | 83 / 5 / 6 | `bite` / `irregular-past` | `bit` / `base`; `bits → bit` / `s` |
| `ground` | 129 | 93 / 3 / 33 | `grind` / `irregular-past` | `ground` / `base`; `grounds → ground` / `s` |

**Family re-judge under the same corroboration rule.** After the noun
surfaces move to their own lemma, family citations are recomputed excluding
the reassigned surfaces:

* `bite` was cited by `bit` + `bitten` in v3. With `bit` reassigned, only
  `bitten` remains in the `bite` family (one citation) → `bite` is
  inadmissible and its lemma is removed. `bitten` falls back to
  `bitten` / `base` (3 tokens). No exception was made to keep `bite`.
* `grind` was cited by `ground` + `grinding` in v3. With `ground`
  reassigned, only `grinding` remains (one citation) → `grind` is
  inadmissible and its lemma is removed. `grinding` falls back to
  `grinding` / `base` (4 tokens).

**Pre-fix mislabel magnitude (review-provided, oracle-tagged stream counts).**
`bit` ≈ 70.6383 tokens and `ground` ≈ 71.3721 tokens were on the wrong verb
family before r2. (Surface frequencies in the v3 table are 80 and 99
respectively; the two figures measure different cuts of the stream.)

#### 12.2.5 Zero-inflection verbs (same-form present / past)

**Rule.** When the preterite or participle is spelled identically to the
base, the coarse nine-class taxonomy has no slot that marks the past reading;
the surface keeps its base lemma, which covers the bare infinitive, present
tense, imperative and the noun reading, and is the lemma's citation form.
Any `irregular-past` candidate whose lemma equals the surface is rejected.

**Full scan over the vocabulary.**

| Status | Surfaces (surface freq) |
|---|---|
| Flipped `irregular-past` → `base` in r2 | `split` (5), `spread` (54), `beat` (22) — 81 tokens |
| Already `base` in v3, confirmed by the rule | `cut` (86), `put` (416), `set` (301), `hit` (14), `let` (511), `shut` (92), `hurt` (75), `cost` (26), `read` (254), `rid` (31), `cast` (43), `burst` (54), `shed` (18) |
| Absent from this vocabulary | `slit`, `spit` |

r2 contains **0** same-form `irregular-past` rows (v3: 3). The past-tense
reading of these verbs is **not representable** in the static table; this is a
structural limitation recorded in §12.6, not a mapping error.

#### 12.2.6 `spat` — documented unresolved gap

`spat` is 3/3 verb reading in the corpus. The corroboration test against
`spit`: `spit` is unattested in the Stage-1 vocabulary and is cited by
`spat` alone (one citation), so the headword is inadmissible. `spat` stays
`spat` / `base`. The gap is explicit: **3/3 verb-reading tokens still land on
base** because the competing verb headword cannot be corroborated; linking
`spat → spit` would require relaxing the corroboration rule for a single
surface, which r2 does not do.

### 12.3 Before / after parallel table (v3 pre-fix → r2)

Denominator: 806,849 word tokens. Shares are four-decimal (four decimal
places, not significant figures).

| Metric | v3 pre-fix | r2 | Δ |
|---|---:|---:|---:|
| Lemmas | 7,217 | 7,220 | +3 |
| Surface entries | 10,542 | 10,542 | 0 |
| `(lemma, form)` rows | 17,708 | 17,713 | +5 |
| Unmapped words | 0 | 0 | 0 |

| Form class | v3 tokens | v3 share | r2 tokens | r2 share | Δ tokens |
|---|---:|---:|---:|---:|---:|
| base | 677,182 | 0.8393 | 677,615 | 0.8398 | +433 |
| s | 27,637 | 0.0343 | 27,637 | 0.0343 | 0 |
| ed | 27,734 | 0.0344 | 27,663 | 0.0343 | −71 |
| ing | 17,743 | 0.0220 | 17,739 | 0.0220 | −4 |
| er | 4,525 | 0.0056 | 4,472 | 0.0055 | −53 |
| est | 2,387 | 0.0030 | 2,387 | 0.0030 | 0 |
| ly | 0 | 0.0000 | 0 | 0.0000 | 0 |
| 's | 3,682 | 0.0046 | 3,682 | 0.0046 | 0 |
| irregular-past | 45,959 | 0.0570 | 45,654 | 0.0566 | −305 |
| **Total** | **806,849** | **1.0000** | **806,849** | **1.0000** | **0** |

**Table sha256 (both runs, full digest).**

| File | v3 pre-fix sha256 | r2 sha256 |
|---|---|---|
| `data/lemma_vocab.json` | `a939974c0ba717bf8611eb513088f9b8ab3e7f93a1da61599ceddcacc90cc69c` | `d1f313944bb0395c7272bb0f8ff1d39f4b8f020f0194fe8860610daf824cc45a` |
| `data/surface_map.json` | `0b720e76f9db73ccb8ad940f317c2799297585d8cf97a250bc9d7ed77c0800c2` | `8022990158815b50cdc99699f4ffa275153f1b792b93f00521478b7d51f541f0` |
| `data/form_table.json` | `8ca5c6a6496c481be7d99ad92fd476311e92030fe74140d3a86680aa3544860d` | `bcca8617bbf8f139931c11b354a5a0abb38ea6fea3c85dec4491bb8262ad1cdb` |

### 12.4 Rebuild verification

* **Round-trip, surfaces:** 10,542 / 10,542 surfaces reproduce through the
  unified realizer; 0 errors.
* **Round-trip, `(lemma, form)` pairs:** 17,713 pair rows covering 17,649
  listed pair surfaces; every listed surface ∈ `realize_all(lemma, form)`;
  0 errors.
* **Two-build determinism:** two consecutive r2 builds are byte-identical;
  `manifest.json -> determinism.byte_identical = true`, and build A sha256 ==
  build B sha256 for all three files.
* **Snapshot:** `code_snapshot/` verifies against the copied files and the
  in-tree sources; retention status **VERIFIED** (`provenance.verify_snapshot`).
* **Pytest (time-pointed total, not a fixed figure).** At the
  contemporaneous audit run: **123 collected / 122 passed / 1 skipped**. The
  collected and passed totals drift with the on-disk tree: another agent
  concurrently appended test files during the same day (e.g.
  `test_lease_selfheal.py`, 10 cases), so re-run the suite for the current
  count rather than treating 123 / 122 as a fixed total. The one skipped
  case is `test_equivalence_regression.py` ("Pending next training window:
  real 1-epoch rerun") — an equal-training-window pending case, **not** a
  held-out guard; the books 105 / 1400 held-out guard executes and passes.
  The `code` zone was held by a concurrent `therm-p0` lease during the
  audit; unrelated concurrent tests (control-api state sharing, thermal-p0
  assertions) may flake or fail under that lease and are unrelated to the
  lexicon code.
* **Audit buckets (r2):** auxiliary 14, plural_only_base 11,
  possessive_attached 167, possessive_identity 3, proper_base 334,
  ed_adjective_base 9, noun_dominant_base 4, verb_head_link 1,
  unattested_lemma 156 citations.

**Twelve known-error words, r2 checklist.**

| # | Surface | r2 lemma / form | Status |
|---:|---|---|---|
| 1 | `overcome` | `overcome` / `base` | Fixed. |
| 2 | `number` | `number` / `base` | Fixed. |
| 3 | `ragged` | `ragged` / `base` | Fixed. |
| 4 | `wicked` | `wicked` / `base` | Fixed (added in review round 2). |
| 5 | `blessed` | `blessed` / `base` | Fixed on adjective-leaning evidence. |
| 6 | `aged` | `aged` / `base` | Fixed on 7/7 adjectival evidence. |
| 7 | `learned` | `learn` / `ed` | Retained verb past; VERB-only dictionary, 34/34 verb contexts. |
| 8 | `bit` | `bit` / `base` | Fixed (noun-dominant, 83/5/6). |
| 9 | `ground` | `ground` / `base` | Fixed (noun-dominant, 93/3/33). |
| 10 | `split` | `split` / `base` | Fixed (zero-form). |
| 11 | `spread` | `spread` / `base` | Fixed (zero-form). |
| 12 | `beat` | `beat` / `base` | Fixed (zero-form). |
| — | `better` | `well` / `er` | **Conflict retained B; does not satisfy acceptance ① literal — see §12.5.** |

### 12.5 Conflict: `better → well / er` vs acceptance ① literal requirement

**The conflict.** Acceptance ①'s literal line is that the known-error words
carry lemma = self and form = `base`. `better` currently resolves to
`well` / `er` (comparative family). The two readings cannot both hold in a
single static row.

**口径 A — `better → better / base` (self/base).**

* *Lemma family size:* `well` loses its `er` member; `better` becomes its own
  lemma. `best` remains `well` / `est` under the current arbitration, so the
  `well` family shrinks by one comparative member.
* *Base share:* 653 tokens move from `er` to `base`; base share rises by
  653 / 806,849 ≈ **0.0008**, and the `er` class drops by the same amount.
* *Form-head learnability:* the comparative head `er` loses its most frequent
  in-vocabulary exemplar (`better`, 653 tokens). The `er` rule receives less
  train-time evidence; the token itself still appears, now under `base`.
* *Rule sharing:* `better` can share the single self/base rule with the other
  eleven corrected words; it does not need a comparative-family exception.

**口径 B — `better → well / er` (comparative family, current r2 choice).**

* *Lemma family size:* `well` keeps both `better` (`er`) and `best` (`est`);
  the comparative/superlative family is intact.
* *Base share:* no movement; the 653 tokens stay in `er`.
* *Form-head learnability:* `better` feeds the `er` head as a high-frequency
  comparative exemplar.
* *Rule sharing:* `better` cannot share one rule with the other eleven
  self/base words; it stays under the comparative-family arbitration.

**Decision.** r2 **retains 口径 B** (`well` / `er`). This single item
**does not satisfy acceptance ①'s literal requirement** (lemma ≠ self,
form ≠ `base`). The choice is recorded here explicitly rather than resolved
silently; moving to 口径 A would be a one-line override if the acceptance
line is enforced literally, with the trade-offs listed above.

### 12.6 Known limitation: homographs that share one surface

**Structural reason.** The static table records exactly one `(lemma, form)`
row per surface type. A surface that functions as noun, verb, adjective or
adverb in different contexts is collapsed to whichever reading arbitration
chooses; the other readings have no row. Changing the table schema to hold
multiple readings per type would be a different artifact, and r2 does **not**
restructure the table to force disambiguation.

**Affected magnitude (r2 manifest `stats.ambiguities`).**

* **524** ambiguity types, **27,279** tokens, share **0.0338** of the
  806,849-token stream.
* Representative families:
  * `back` (505), `down` (711), `up` (1,289), `well` (1,632) —
    adverb / preposition / noun / verb mix.
  * `more` (2,121, `much` / `er`), `most` (878, `much` / `est`) —
    quantifier/pronoun vs comparative of `much`.
  * `ground` (99), `bit` (80), `shot` (17), `rose` (141), `lay` (147) —
    noun vs verb preterite; the two noun-dominant flips in §12.2.4 moved the
    main reading to base, but residual verb/noun contexts in the same surface
    remain undifferentiated.
  * `best` (318), `being` (1,255), `thought` (968), `found`, `left`,
    `felt`, `given`, `known`, `fallen`, `done` — adjective/noun/participle
    overlays on a verb family.
* Review-provided pre-fix mislabel magnitudes inside this bucket: `bit`
  ≈ 70.6383 tokens, `ground` ≈ 71.3721 tokens before the r2 noun-dominant
  relink.
* Zero-inflection verbs (§12.2.5) are the complementary gap: their past
  reading cannot be marked at all under the one-row-per-type design.

**What would be required to close this.** Context-sensitive POS tagging at
decode time, selecting among candidate readings per token; it is outside the
scope of a static lemma/form vocabulary table and is listed as a follow-up
(§10.2).

### 12.7 Regression tests

`code/tests/test_lexicon_v3.py` now pins the r2 corrections so a later
rebuild cannot regress:

* `overcome / overcame / overcoming` resolve to the `overcome` family;
* `number / numbers` resolve to the `number` family;
* `ragged`, `wicked`, `blessed`, `aged` are self/base; `learned` stays
  `learn` / `ed`;
* `bit / bits`, `ground / grounds`, `bitten`, `grinding`, `beaten`,
  `beating` match the r2 families in §12.2.4;
* `split`, `spread`, `beat` are self/base; `spat` remains `spat` / `base`;
* no lemma in the vocab contains a hyphen;
* distribution sanity re-anchored to r2: `ly = 0`, base share 0.8398,
  806,849 tokens, recorded form tokens reconcile to the total.

