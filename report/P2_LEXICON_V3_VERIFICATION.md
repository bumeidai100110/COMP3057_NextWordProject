# P2 Lemma/Form Table v3-r2 — Independent Verification Report

> **Scope.** Independent, read-only acceptance audit of the r2 deliverable
> `runs/2026-12-03-lemma-table-v3-r2/`. The auditor recomputed every number
> from the written tables, the corpus tokenizer, the test suite and the file
> hashes; builder self-report figures were treated as clues only and were
> compared against the recomputed values. The v3 pre-fix run, the legacy
> `runs/2026-11-26-morph/` table and the v2 read-only area were not modified.

**Audited run (r2):** `runs/2026-12-03-lemma-table-v3-r2/`
**Pre-fix run (frozen, retained):** `runs/2026-12-03-lemma-table-v3/`
**Audit evidence:** `runs/2026-12-03-lemma-v3-audit/evidence/`
**Audit scripts:** `runs/2026-12-03-lemma-v3-audit/scripts/`
**Git HEAD:** `93998d69d499afaac2e4478fcc446e32b464d1b8` (unchanged; no commit / push)
**Interpreter:** `D:\Anything\python\python.exe` (Python 3.13.0)
**Date:** 2026-12-03
**Mode:** Offline verification. No training step, no GPU acquired, no checkpoint touched.

---

## 1. Eleven-item acceptance scorecard

| # | Item | Verdict | Key recomputed figures | Command / evidence |
|---:|---|:---:|---|---|
| 1 | Structure | **PASS** | surface entries 10,542; lemmas 7,220; form rows 17,713; duplicate surfaces 0; duplicate surface ids 0; unmapped 0; non-word excluded 82; observed forms `base, s, ed, ing, er, est, ly, 's, irregular-past` (ly = 0), all inside the nine-class contract | `scripts/audit_r2.py` → `evidence/r2_audit.json :: structure` |
| 2 | Per-word acceptance | **PASS** (two documented deviations) | Every surface listed in §2 resolved; `better` retained under 口径B; `bitten` / `grinding` are accepted self/base residuals (§6.1) | `evidence/r2_audit.json :: words`; `evidence/r2_homographs.json` |
| 3 | Number self-consistency | **PASS** | Word tokens 806,849 = manifest; base 677,615 / 0.8398; every form token and four-decimal share matches the manifest (§9.4) | `scripts/audit_r2.py` → `evidence/r2_audit.json :: numbers` |
| 4 | Round-trip | **PASS** | Surface level 10,542 / 10,542 reproduce through `realize_all`, 0 failures; pair level 17,713 rows, 17,649 listed cells, 0 failures; 10,542 unique listed surfaces | `scripts/audit_r2.py`; `scripts/audit_r2_pair_roundtrip.py` → `evidence/r2_pair_roundtrip.json` |
| 5 | Two-build determinism | **PASS** | Two fresh rebuilds to `evidence/rebuild_r2_a/`, `evidence/rebuild_r2_b/`; A == B == published manifest sha256 for all three tables (§9.1) | `scripts/audit_r2_determinism.py` → `evidence/r2_determinism.json` |
| 6 | Three named fixes | **PASS** | `over-come` lemma absent from the full vocab; `number` no longer linked to `numb/er`; `ragged` no longer linked to `rag/ed` (§7) | `evidence/r2_audit.json :: fixes, defects` |
| 7 | New residuals `bitten`, `grinding` | **PASS — accepted small structural cost** | `bitten → bitten/base` (3 tokens); `grinding → grinding/base` (4 tokens); combined 7 tokens, raw share 0.00000868, four-decimal share 0.0000 (§6.1) | `evidence/r2_audit.json :: residuals, words` |
| 8 | Arithmetic reconciliation | **FAIL (prose only; table consistent)** | Manifest-measured truth: corroborated unattested lemmas 81 → 78; unattested-lemma citations 163 → 156. Report §12.2.3 prose "85 → 80" and "five removed" do not reconcile to either bucket (§8) | `scripts/audit_r2_unattested_diff.py` |
| 9 | Test suite | **PASS** | Independent full-tree run, twice: 123 collected, 122 passed, 1 skipped, 0 failures / 0 errors; 12.382 s and 12.830 s. No tracked test deleted; tracked diffs identical to the v3-adjudicated changes (§5) | `evidence/r2_pytest1.xml`, `r2_pytest2.xml`; `scripts/audit_r2_tests.py` → `evidence/r2_test_inventory.json` |
| 10 | Held-out guardrail | **PASS** | `pg105` / `pg1400` role = `test`; segment rejection raises `HeldOutLeakError` naming the id; token-stream scan rejects injected distinctive tokens and names the id (§9.2) | `scripts/audit_r2_heldout.py` → `evidence/r2_heldout.json` |
| 11 | No commit; frozen baselines; lease | **PASS** | HEAD still `93998d6`; no new commit / push; legacy morph 3 files, v2 9 files and v3 pre-fix 3 files all match recorded baselines (15/15 MATCH) | `evidence/r2_readonly.json`; `git rev-parse HEAD`; `agentops.py lock list` |

**Overall:** 10 PASS, 1 FAIL confined to the §12.2.3 prose arithmetic; no table-level
blocking defect was found. See §10 for the delivery verdict and ranked open items.

---

## 2. Per-word acceptance table

All surfaces were looked up directly in `data/surface_map.json` against the r2
lemma vocab. Frequencies are surface token counts from the r2 table.

### 2.1 Named mislinks and their families

| Surface | r2 lemma | r2 form | Freq | Verdict |
|---|---|---|---:|---|
| `overcome` | `overcome` | `base` | 42 | Fixed — self/base |
| `overcame` | `overcome` | `irregular-past` | 10 | Family link retained |
| `overcoming` | `overcome` | `ing` | 5 | Family link retained |
| `number` | `number` | `base` | 53 | Fixed — no longer `numb/er` |
| `numbers` | `number` | `s` | 10 | Consistent with `numbers → number/s` |
| `numb` | — | — | — | Surface absent from table |
| `numbed` | `numb` | `ed` | 3 | Real verb inflection retained |
| `ragged` | `ragged` | `base` | 3 | Fixed — no longer `rag/ed` |

### 2.2 `-ed` adjective checklist (ten-word sample)

| Surface | r2 lemma | r2 form | Freq | Verdict |
|---|---|---|---:|---|
| `ragged` | `ragged` | `base` | 3 | Fixed, adjective base |
| `wicked` | `wicked` | `base` | 43 | Fixed, adjective base |
| `blessed` | `blessed` | `base` | 18 | Fixed, adjective-leaning base |
| `aged` | `aged` | `base` | 7 | Fixed, 7/7 adjectival |
| `learned` | `learn` | `ed` | 34 | Retained verb past (VERB-only dictionary; 34/34 verb contexts) |
| `beloved` | `beloved` | `base` | 30 | Already correct, unchanged |
| `crooked` | `crooked` | `base` | 7 | Already correct, unchanged |
| `naked` | `naked` | `base` | 3 | Already correct, unchanged |
| `rugged` | `rugged` | `base` | 3 | Already correct, unchanged |
| `wretched` | `wretched` | `base` | 49 | Already correct, unchanged |

Independent rescan of the r2 `er` class: 78 `er` types, every lemma has a
lemminflect dictionary entry; no residual false comparative stem such as the
old `numb/er` link.

### 2.3 Noun-dominant homograph families

| Surface | r2 lemma | r2 form | Freq | Verdict |
|---|---|---|---:|---|
| `bit` | `bit` | `base` | 80 | Fixed — noun-dominant self/base |
| `bits` | `bit` | `s` | 10 | Plural link retained |
| `bite` | — | — | — | Lemma removed (below corroboration threshold after `bit` reassigned) |
| `bitten` | `bitten` | `base` | 3 | Accepted residual, §6.1 |
| `ground` | `ground` | `base` | 99 | Fixed — noun-dominant self/base |
| `grounds` | `ground` | `s` | 60 | Plural link retained |
| `grind` | — | — | — | Lemma removed (below corroboration threshold after `ground` reassigned) |
| `grinding` | `grinding` | `base` | 4 | Accepted residual, §6.1 |

### 2.4 Zero-inflection verbs and participles

| Surface | r2 lemma | r2 form | Freq | Verdict |
|---|---|---|---:|---|
| `split` | `split` | `base` | 5 | Fixed, zero-form self/base |
| `spread` | `spread` | `base` | 54 | Fixed, zero-form self/base |
| `beat` | `beat` | `base` | 22 | Fixed, zero-form self/base |
| `beaten` | `beat` | `irregular-past` | 7 | Family link retained |
| `beating` | `beat` | `ing` | 11 | Family link retained |
| `spat` | `spat` | `base` | 3 | Known gap: 3/3 verb reading, `spit` unattested; §6.3 |

### 2.5 Auxiliary / be-do-have conjugation

| Surface | r2 lemma | r2 form | Freq | Note |
|---|---|---|---:|---|
| `has` | `have` | `s` | 1,240 | Linked |
| `being` | `be` | `ing` | 1,255 | Linked |
| `does` | `do` | `s` | 442 | Linked |
| `is` | `be` | `s` | 5,521 | Linked |
| `was` | `be` | `irregular-past` | 11,623 | Linked |
| `were` | `be` | `irregular-past` | 3,069 | Linked |
| `did` | `do` | `irregular-past` | 1,632 | Linked |
| `had` | `have` | `irregular-past` | 6,991 | Linked |
| `am` | `am` | `base` | 1,610 | Nine-class gap, §6.2 |
| `are` | `are` | `base` | 2,195 | Nine-class gap, §6.2 |

### 2.6 Twelve known-error words and regular conjugation targets

| Surface | r2 lemma | r2 form | Freq | Verdict |
|---|---|---|---:|---|
| `only` | `only` | `base` | 1,565 | Self/base |
| `never` | `never` | `base` | 1,424 | Self/base |
| `nothing` | `nothing` | `base` | 1,140 | Self/base |
| `after` | `after` | `base` | 1,038 | Self/base |
| `other` | `other` | `base` | 1,031 | Self/base |
| `over` | `over` | `base` | 865 | Self/base |
| `sister` | `sister` | `base` | 571 | Self/base |
| `thing` | `thing` | `base` | 748 | Self/base |
| `early` | `early` | `base` | 182 | Self/base |
| `interest` | `interest` | `base` | 212 | Self/base |
| `used` | `use` | `ed` | 231 | Regular verb past |
| `better` | `well` | `er` | 653 | **Deviation from acceptance ① literal self/base; 口径B retained, §6.4** |
| `stopped` | `stop` | `ed` | 94 | Regular `ed` |
| `abilities` | `ability` | `s` | 24 | Regular `s` |
| `abhorred` | `abhor` | `ed` | 8 | Regular `ed` |
| `feelings` | `feeling` | `s` | 405 | Regular `s` |

---

## 3. Unattested corroborated-lemma classification (v3 → r2)

Classification uses the offline lemminflect dictionary (`getAllInflections`)
plus a non-alphabetic artifact check, applied independently to the manifest's
`stats.unattested_corroborated_lemmas` list.

| Cut | Corroborated lemmas | Citations | Real dictionary headwords | Suffix fragments | Hyphen / non-alpha artifacts |
|---|---:|---:|---:|---:|---:|
| v3 pre-fix | 81 | 163 | 80 | 0 | 1 (`over-come`, hyphen, citing `overcome` freq 42) |
| r2 | 78 | 156 | 78 | 0 | 0 |

Movement v3 → r2 (from `scripts/audit_r2_unattested_diff.py`):

* Lemmas that left the corroborated-unattested set: `bite` (2 citations:
  `bit`, `bitten`), `grind` (2 citations: `ground`, `grinding`), `over-come`
  (1 citation: `overcome`).
* Surviving lemmas that lost one citation each: `numb` 2 → 1 (the `number`
  cite was removed), `rag` 2 → 1 (the `ragged` cite was removed).
* No suffix-fragment headword (`noth`, `sist`, `aft`, `inter`-type) remains
  in r2; the single v3 artifact `over-come` is gone.

---

## 4. Homograph main-reading table (corpus heuristic, eight training books)

Corpus counts reproduce the v3 review's window heuristic: preceding
determiner / preposition → noun; auxiliary / subject or object pronoun /
particle → verb; remaining contexts ambiguous. The noun bucket is a lower
bound. r2 status column is the resolved r2 mapping.

| Surface | Corpus total | Noun / verb / ambiguous | v3 pre-fix mapping | r2 mapping (lemma/form, freq) | r2 status |
|---|---:|---|---|---|---|
| `bit` | 94 | 83 / 5 / 6 | `bite` / irregular-past | `bit` / base, 80 | **Conflict resolved** to noun-dominant base |
| `ground` | 129 | 93 / 3 / 33 | `grind` / irregular-past | `ground` / base, 99 | **Conflict resolved** to noun-dominant base |
| `shot` | 20 | 1 / 7 / 12 | `shoot` / irregular-past | `shoot` / irregular-past, 17 | Verb family retained, no conflict |
| `rose` | 177 | 9 / 94 / 74 | `rise` / irregular-past | `rise` / irregular-past, 141 | Verb family retained |
| `lay` | 183 | 4 / 85 / 94 | `lie` / irregular-past | `lie` / irregular-past, 147 | Verb family retained |
| `fell` | 143 | 3 / 84 / 56 | `fall` / irregular-past | `fall` / irregular-past, 115 | Verb family retained |
| `felt` | 836 | 15 / 571 / 250 | `feel` / irregular-past | `feel` / irregular-past, 632 | Verb family retained |
| `left` | 614 | 19 / 469 / 126 | `leave` / irregular-past | `leave` / irregular-past, 470 | Verb family retained |
| `found` | 604 | 2 / 449 / 153 | `find` / irregular-past | `find` / irregular-past, 475 | Verb family retained |
| `spat` | 3 | 0 / 3 / 0 | `spat` / base | `spat` / base, 3 | Known gap, §6.3 |
| `split` | 5 | 1 / 3 / 1 | `split` / irregular-past | `split` / base, 5 | Moved to zero-form base |
| `spread` | 68 | 5 / 32 / 31 | `spread` / irregular-past | `spread` / base, 54 | Moved to zero-form base |
| `beat` | 28 | 2 / 21 / 5 | `beat` / irregular-past | `beat` / base, 22 | Moved to zero-form base |

The two v3 conflicts (`bit`, `ground`) are the only surfaces where the table
had been following the minority verb reading; both now follow the corpus
main reading. The remaining verb-family links match their verb-dominant or
ambiguous counts and are not mislinks under the heuristic.

---

## 5. Test accounting

### 5.1 Collected-tally chain

| Cut | Collected | Passed | Skipped | Failed | Wall time | Source |
|---|---:|---:|---:|---:|---:|---|
| Earlier snapshot 78 | 78 | — | — | — | — | Historical self-report; files were untracked, git cannot reconstruct |
| Earlier snapshot 93 | 93 | — | — | — | — | Historical self-report; untracked, not recoverable from git |
| v3 pre-fix review | 111 | 110 | 1 | 0 | 11.465 s | v3 audit `evidence/pytest_junit.xml` |
| r2 builder self-report | 113 | 112 | 1 | — | 14.72 s | `P2_LEXICON_V3_REBUILD.md` §12.7 |
| **Independent r2 run 1** | **123** | **122** | **1** | **0** | **12.382 s** | `evidence/r2_pytest1.xml` |
| **Independent r2 run 2** | **123** | **122** | **1** | **0** | **12.830 s** | `evidence/r2_pytest2.xml` |

Reconciliation of the 113 vs 123 difference: the independent full-tree
collection includes the untracked `code/tests/test_lease_selfheal.py` (10
pytest functions), which was absent from the builder's 113-function tally.
123 − 10 = 113; passed 122 − 10 = 112. The builder's passed/skipped split
therefore reproduces once that file is excluded; no test is missing from the
full-tree run.

The single skip in both independent runs is
`test_equivalence_regression.UntiedEquivalenceRegression::test_untied_one_epoch_matches_recorded_arm_within_two_sd`
("Pending next training window: real 1-epoch rerun, not run in audit 03").
Note: §12.7 prose mislabels this skip as the held-out role registration
guardrail; the held-out guardrail tests all execute and pass.

### 5.2 Tracked tests — deletion / weakening check

`git ls-files code/tests` lists 7 tracked test files. Only two are modified
relative to HEAD: `code/tests/test_morph_decode.py`,
`code/tests/test_morphology.py`. Both are standalone scripts with zero pytest
functions at HEAD and in the working tree, so no pytest test was removed. The
r2 working-tree diff still contains the full v3-adjudicated v3-round diffs
(`evidence/test_morph_decode.diff`, `test_morphology.diff` preserved verbatim
inside `evidence/r2_tracked_tests.diff`); no further assertion changes were
made in r2.

Adjudication carried over from the v3 review (reasonable, not a weakening):

* `test_morphology.py`: `realize("go", irregular-past)` expectation changed
  `None → "went"` — the unified realizer now goes through the static
  irregular table (reasonable); a new `zzqx` gap `None` check was added
  (strengthened).
* `test_morph_decode.py`: `see` expectation `None → "saw"` (reasonable); the
  unassemblable count assertion moved from `> 0` to `== 0` on the built table,
  with the gap path preserved under the `zzqx` fixture (reasonable); the old
  "no assembled irregular-past candidate" assertion was relaxed to permit
  `saw` / `went`, because the retired dual-realizer frozen semantics no longer
  apply (reasonable).

### 5.3 Order-dependent flake in `test_control_api`

One order-dependent failure was observed once in the builder's run
(`test_control_api.py::test_start_ok_returns_arm_id_and_resumed`); the v3
review separately saw one `ConnectionAbortedError 10053` in the hold test.
In this audit the file passes 5/5 in isolation, and both full-tree runs pass
cleanly with 0 errors.

Independence from the lexicon code: `test_control_api.py` imports only the
HTTP control plane (`control_api`, `http.client`, `threading`, `unittest.mock`);
it imports no `nwlm` lexicon, realization, morphology or vocab module. The
flake is HTTP socket / shared control-plane state ordering, not a lexicon
regression.

---

## 6. Structural costs and known limitations

### 6.1 Accepted residuals: `bitten/base`, `grinding/base`

| Residual | Tokens | Raw share | Four-decimal share |
|---|---:|---:|---:|
| `bitten → bitten/base` | 3 | 0.00000372 | 0.0000 |
| `grinding → grinding/base` | 4 | 0.00000496 | 0.0000 |
| **Combined** | **7** | **0.00000868** | **0.0000** |

**Cause.** After `bit` and `ground` moved to their own noun-dominant lemmas,
the verb heads `bite` and `grind` were each cited by a single remaining
surface. The ≥2-surface corroboration rule therefore dropped both heads from
the vocab; their remaining participle surfaces fell back to identity base.

**Verdict: acceptable small structural cost, not a blocking defect.** Neither
surface is mislinked to a wrong stem: the lemma equals the surface itself and
the word is a valid retained headword. The only loss is family linkage
(`bitten` would normally sit under the `bite` irregular family; `grinding`
under `grind/ing`). At 7 tokens (0.0000 four-decimal share) the impact on
form-head rule evidence is negligible. If future work needs participle heads
linked, the corroboration rule could be relaxed specifically for participle
forms; this is a follow-up, not a delivery blocker.

### 6.2 Nine-class gap: `am`, `are`

`am` (1,610) and `are` (2,195) remain self/base. The nine static form classes
have no slot for the non-3sg present forms of `be`; `is` links to `be/s`,
`was` / `were` to `be/irregular-past`, `being` to `be/ing`. Closing this
would require either a dedicated `be-present` class or context-sensitive
decode-time POS selection; it is outside the static table's current design.

### 6.3 `spat` — single-citation verb surface at base

`spat` (3 tokens) is 3/3 verb reading in the corpus, but its head `spit` is
unattested and cited by this one surface only, so corroboration fails. The
surface keeps itself as a base lemma rather than linking to an unsupported
`spit`. Same class of single-citation gap as §6.1, smaller in magnitude.

### 6.4 `better` — literal acceptance-line deviation, 口径B retained

`better → well/er` (653 tokens) does **not** satisfy acceptance ①'s literal
line (lemma = self, form = `base`). r2 explicitly retains 口径B (comparative
family intact; `er` head keeps its highest-frequency in-vocabulary exemplar).
The alternative 口径A (`better/base`) would move 653 tokens from `er` to
base, raising base share by ≈ 0.0008, at the cost of shrinking the `well`
comparative family. The trade-off is recorded in `P2_LEXICON_V3_REBUILD.md`
§12.5; this audit confirms the r2 mapping and that the deviation is deliberate
and documented rather than an oversight.

### 6.5 One-row-per-type homograph collapse

524 ambiguity types, 27,279 tokens, share 0.0338 of the 806,849-token
stream. A surface that works as noun / verb / adjective / adverb across
contexts collapses to the arbitration-chosen reading; other readings have no
row. This is a static-table design boundary; context-sensitive POS tagging at
decode time is the listed follow-up (REBUILD §12.6).

### 6.6 Other recorded sizes (manifest `stats.sizes`)

`fallback_types` 1,141; `oracle_missing_types` 710; `roundtrip_types` 8,848;
`non_word_excluded` 82; `unmapped` 0.

---

## 7. Three named fixes — independent verification

| Named fix | v3 pre-fix | r2 recomputed | Verdict |
|---|---|---|---|
| `overcome` | `over-come` / irregular-past; hyphen artifact lemma `over-come` cited by `overcome` | `overcome` / base; `overcame` / irregular-past; `overcoming` / ing; string `over-come` absent from the entire lemma vocab; zero hyphenated lemmas in the full table | **FIXED** |
| `number` | `numb` / `er` | `number` / base; `numbers` / `number/s`; `number` is no longer linked to `numb/er`; `numb` survives only via `numbed` / `numb/ed` | **FIXED** |
| `ragged` | `rag` / `ed` | `ragged` / base; `ragged` is no longer linked to `rag/ed` | **FIXED** |

Defect scan over the full r2 table: zero self-surface irregular-past rows,
zero irregular-past row missing from the static irregular map, zero
hyphenated lemmas (`evidence/r2_audit.json :: defects`).

### `-ed` adjective set result

The ten-word `-ed` sample in §2.2 resolves as listed: nine adjective bases
(`ragged`, `wicked`, `blessed`, `aged`, `beloved`, `crooked`, `naked`,
`rugged`, `wretched`) plus one retained verb past (`learned` → `learn/ed`).
The manifest `audit.ed_adjective_base` bucket lists 9 surfaces;
`audit.verb_head_link` lists 1 (`learned`); both match the recomputed table.

---

## 8. Arithmetic inconsistency in §12.2.3 (prose defect)

The builder report states (§12.2.3): "r2 leaves 80 such unattested-lemma
citations (v3: 85); the five removed were `ragged ← rag`, `wicked ← wick`,
`blessed ← bless`, `aged ← age` and the `ground ← grind` / `bit ← bite` noun
flips".

Recomputed from the two manifests (`scripts/audit_r2_unattested_diff.py`):

| Bucket | v3 pre-fix | r2 | Delta |
|---|---:|---:|---:|
| Corroborated unattested lemmas (`stats.unattested_corroborated_lemmas`) | 81 | 78 | −3 |
| Unattested-lemma citations (`audit.unattested_lemma`, citation-level list) | 163 | 156 | −7 |

What actually moved:

* Three corroborated lemmas left the set: `bite` (2 cites), `grind` (2
  cites), `over-come` (1 cite).
* Two surviving lemmas lost one citation each: `numb` 2 → 1, `rag` 2 → 1.
* `wick`, `bless`, `age` were **never** in the corroborated-unattested list
  on either side; they remain lemmas in the vocab (attested through other
  surfaces) but lost the adjectival surface link.

**Findings.**

1. The prose figures "85 → 80" match neither measured bucket (163 → 156
   citations; 81 → 78 lemmas).
2. "Five removed" enumerates six relinks (`rag`, `wick`, `bless`, `age`,
   `grind`, `bite`); of these only `grind` and `bite` left the unattested
   lemma set, and the `over-come` artifact removal is not listed in that
   sentence at all.
3. The six surface-level relinks themselves did happen and are verified in
   §2.2 / §2.3; the defect is confined to the §12.2.3 summary arithmetic and
   count wording. The written table and manifest are internally consistent.

**Required follow-up:** correct the §12.2.3 prose to "corroborated lemmas
81 → 78, citations 163 → 156; three heads dropped (`bite`, `grind`,
`over-come`), two surviving heads each lost one citation (`numb`, `rag`)".

---

## 9. Guardrail and repository state

### 9.1 Determinism (item 5)

Two independent rebuilds were run from the current tree to
`evidence/rebuild_r2_a/` and `evidence/rebuild_r2_b/` via
`code/tools/build_lexicon_table_v3.py --run-dir <temp>`.

| Table | Published r2 sha256 | Rebuild A | Rebuild B | A == B == published |
|---|---|---|---|:---:|
| `lemma_vocab.json` | `d1f313944bb0395c7272bb0f8ff1d39f4b8f020f0194fe8860610daf824cc45a` | matches | matches | **PASS** |
| `surface_map.json` | `8022990158815b50cdc99699f4ffa275153f1b792b93f00521478b7d51f541f0` | matches | matches | **PASS** |
| `form_table.json` | `bcca8617bbf8f139931c11b354a5a0abb38ea6fea3c85dec4491bb8262ad1cdb` | matches | matches | **PASS** |

### 9.2 Held-out separation (item 10)

* Role check: `verify_roles()` passes; held-out ids are `{105, 1400}`, both
  registered `test`, neither listed as train.
* Segment rejection: injecting `book_id=105` / `1400` raises
  `HeldOutLeakError`:
  * `held-out book pg105.txt reached the training stream`
  * `held-out book pg1400.txt reached the training stream`
* Token-stream scan: a distinctive held-out token injected into the train
  stream raises and names the id:
  * `held-out book pg105.txt tokens leaked into the training stream: ['1760']`
  * `held-out book pg1400.txt tokens leaked into the training stream: ['1867']`

The eight training books were the only books used for any corpus count in
this audit; `pg105` and `pg1400` were never passed to the training or
counting path.

### 9.3 Frozen baselines and repository state (item 11)

* Legacy morph table (`runs/2026-11-26-morph/data/`): 3/3 files match the
  v3-recorded sha256 baselines.
* v2 read-only area (`runs/2026-12-03-lemma-table-v2/`): 9/9 files match
  baselines.
* v3 pre-fix table (`runs/2026-12-03-lemma-table-v3/data/`): 3/3 files match
  the recorded pre-fix hashes.
* `git rev-parse HEAD` = `93998d69d499afaac2e4478fcc446e32b464d1b8`; no new
  commit, no push. Working-tree porcelain matches the v3 review inventory;
  audit outputs live under the audit run dir only.

### 9.4 Form distribution (recomputed)

| Form | Tokens | Share (4 dp) | Types | Manifest match |
|---|---:|---:|---:|:---:|
| `base` | 677,615 | 0.8398 | 7,107 | token + share match |
| `s` | 27,637 | 0.0343 | 1,096 | match |
| `ed` | 27,663 | 0.0343 | 994 | match |
| `ing` | 17,739 | 0.0220 | 830 | match |
| `er` | 4,472 | 0.0055 | 78 | match |
| `est` | 2,387 | 0.0030 | 55 | match |
| `ly` | 0 | 0.0000 | 0 | match |
| `'s` | 3,682 | 0.0046 | 167 | match |
| `irregular-past` | 45,654 | 0.0566 | 215 | match |
| **Total** | **806,849** | **1.0000** | — | match |

---

## 10. Delivery verdict

### 10.1 Conclusion

**The r2 table can be accepted as the "known tokenization / word-form errors
zeroed" deliverable for the reviewed scope.** All verifiable structural,
round-trip, determinism, number-consistency, guardrail and repository-state
checks pass independently. The three named mislinks (`overcome`, `number`,
`ragged`) are fixed; the two v3-confirmed noun-dominant mislabels (`bit`,
`ground`) and the three zero-inflection verbs (`split`, `spread`, `beat`) are
corrected; the `-ed` adjective sample resolves to nine adjective bases plus one
retained verb past; no tracked test was deleted or weakened; frozen legacy
and v2 areas are untouched.

### 10.2 Open items, ranked by severity

**No table-level blocking defect.** Remaining items:

1. **Documentation defect (should fix before sign-off, low table risk).**
   REBUILD §12.2.3 prose arithmetic "85 → 80" / "five removed" must be
   corrected to the measured 163 → 156 citations, 81 → 78 lemmas (§8).
2. **Literal acceptance-line deviation (deliberate, documented).**
   `better → well/er` (653 tokens) does not satisfy acceptance ①'s literal
   self/base line. If that line is enforced literally, switch to 口径A
   (`better/base`) per §12.5; otherwise record the deviation as accepted.
3. **Structural-cost residuals (follow-up, non-blocking).** `bitten/base`
   (3) and `grinding/base` (4) lose verb-family linkage; `spat/base` (3)
   cannot link to unattested `spit`; `am` / `are` (3,805 tokens) have no
   nine-class slot. These are design-boundary gaps, not mislinks to wrong
   stems.
4. **Static-table homograph collapse (already scoped as follow-up).** 524
   types / 27,279 tokens / 0.0338 share require decode-time POS selection to
   disambiguate; outside the static table's current design.
5. **Test-accounting prose note.** §12.7 mislabels the single skip; the skip
   is the pending-training-window equivalence regression, not a held-out
   guardrail.

### 10.3 Evidence index

* `evidence/r2_summary.json` — consolidated recomputed figures.
* `evidence/r2_audit.json` — structure, per-word mappings, numbers, round-trip,
  fixes, residuals, unattested classification, defect scan, file hashes.
* `evidence/r2_pair_roundtrip.json` — pair-level round-trip and listed-surface
  counts.
* `evidence/r2_determinism.json` — two-build sha256 comparison.
* `evidence/r2_unattested_diff.txt` (script `scripts/audit_r2_unattested_diff.py`)
  — v3 → r2 unattested-set movement.
* `evidence/r2_homographs.json` — homograph corpus counts merged with r2
  mappings.
* `evidence/r2_test_inventory.json`, `r2_pytest1.xml`, `r2_pytest2.xml`,
  `r2_tracked_tests.diff` — test accounting and tracked diffs.
* `evidence/r2_heldout.json` — held-out role, segment and token-stream guardrail
  repros.
* `evidence/r2_readonly.json` — legacy / v2 / v3-pre-fix baseline match results.
