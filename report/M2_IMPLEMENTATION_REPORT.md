> **[PRE-V2 HISTORICAL - VOID]** This document predates the v2 corpus contract (manifest_v2.json / vocab_mf4.json / half_4245162_seed42.json). Every number below (V=10,624, 31-book pool, 4,626,029 / 8,490,323 tokens, 20/31/40-book arms, A1 tie) is superseded and must not enter any conclusion table. Current contract: 40 books = 38 train + 2 test, train 8,261,242 / test 554,267 / total 8,815,509, V=28,181 (mf=4), half-corpus budget 4,245,162, untied 16,693,526 / tied 9,479,190. Archive: archive/2026-12-03-pre-v2/.

# M2 Implementation Report — Controlled Comparison, Morphology Diagnosis and Rejected Alternatives

**Run under analysis:** `runs/2026-11-26-morph/` (morphology workstream) and `runs/2026-11-26-attn-morph/` (attention + morphology combination).
**Reference baseline run:** `runs/2026-11-24-four-variant/` (tag `v0-baseline`, read-only).
**Interpreter:** `D:\Anything\python\python.exe` (Python 3.13.0, torch 2.7.1+cu118, CUDA, seed 42).
**Metric convention:** perplexity (ppl) is shown to four decimals in tables; top-1 / top-5 are four-decimal fractions. The headline population is **WORD** targets (punctuation targets excluded). Every quoted cell traces to a named JSON field in the source register (Section 11); no number in this report is recalled from memory.

**Document status — finalized.** The `attn + morph` combination grid (Section 9.1), the `α` interpolation scan (Section 9.2), and a scope-reduced partial seed replication (Section 9.3) are recorded. The planned full multi-seed study was cancelled by scope decision; Section 9.3 states exactly which seeds ran, how many, and which conclusions remain unresolved.

---

## 1. Executive summary

The task remains word-level next-word prediction on the same ten-book Project Gutenberg corpus. This round evaluates controlled configurations on Test-ID and Test-OOD word targets: the four v0-baseline variants (`basic`, `attn`, `copy`, `both`), the morphology-workstream models (`m1` family-regularised flat control, `m2` dual-head lemma × form model), and the `attn + morph` combination trained in `runs/2026-11-26-attn-morph/`.

Measured facts, before the limitations in Section 10:

- The strongest v0-baseline configuration is `both` (attn + copy): Test-ID ppl 122.8137, top-1 0.1728, top-5 0.3849 (`both_metrics.json -> test_id.subsets.word_target`).
- The `m2` dual-head model's retained flat surface head scores Test-ID ppl 127.2285, top-1 0.1710, top-5 0.3819 (`2026-11-26-morph/results/m2_eval.json -> splits.test_id.target_classes.word_target.surface_flat`). Its two-level **composed** surface marginal is materially worse: Test-ID ppl 410.8167, top-1 0.0834 (`surface_composed`).
- The `attn + morph` combination scores Test-ID word-target ppl 127.7670 (seed 42) / 126.4080 (seed 43), top-1 0.1729 / 0.1737, top-5 0.3843 / 0.3842 (`2026-11-26-attn-morph/results/m2_eval.json`, `results/seed43/m2_eval.json -> splits.test_id.target_classes.word_target.surface_flat`). On both seeds its ppl stays worse than the isolated `attn` model (125.0361); the two module benefits do not stack on ppl (Section 8, item 9).
- The scope-reduced partial seed replication (basic n = 3, combo n = 2) shows the combo top-1 interval 0.1729–0.1737 lies outside the basic observed interval 0.1669–0.1690; this is a partial replication, not a statistical robustness test (Section 9.3).
- The `α` interpolation scan selects α = 1.0 (pure flat head) on validation word NLL; the flat endpoint is also best on test word-target ppl and OOV ppl on both splits (Section 9.2). The composed / interpolated path is retained as a diagnostic, not the default decoding path.
- Oracle form-head diagnosis (`oracle_form.json`) shows the form head is reliable on the `base` class (0.9841) but reaches only 0.8031 accuracy on non-base forms; when the lemma is selected correctly, the correct `(lemma, form)` pair receives only 0.3436 of the composed surface mass (Section 5).
- The pointer-copy head does not enter the final module set: OOV-copy top-1 is 0.0901, mean `p_gen` is 0.8916, and the Test-ID word-NLL net improvement is 0.0198 nats (Section 7.2).
- Negative results are listed standalone in Section 8, each with its recorded numbers and a verdict; no result is phrased as a soft gain.

## 2. Naming disambiguation

The strings "Module 1 / Module 2" and "M1 / M2" were reused for three different label sets. The mapping below is fixed before any result is quoted; the three sets must not be mixed.

| Concept | Proposal labels (`report/PROPOSAL_FINAL.md`, `report/PROJECT_OVERVIEW.md`) | v0-baseline code labels (`runs/2026-11-24-four-variant/`) | Morphology-workstream labels (`runs/2026-11-26-morph/`) |
|---|---|---|---|
| Dual-view gated attention readout | **Module 1 (M1)** — two-view attention over token embeddings `E` and LSTM states `H`, gated fusion added to `h_T` | variant `attn`; class `DualViewAttentionReadout`; config flag `use_attention` | Not reimplemented this round; quoted only as the `attn` baseline row in Section 4 |
| Pointer-copy output head | **Module 2 (M2)** — context copy distribution mixed by the `p_gen` gate: `p = p_gen·p_vocab + (1−p_gen)·p_copy` | variant `copy`; class `CopyHead`; config flag `use_copy` | Not reimplemented; rejected on evidence (Section 7.2) |
| Family-regularised flat control | — (not part of the proposal) | — | variant `m1`; class `FamilyRegularizedLM`; flat surface softmax plus an O(V) within-lemma family L2 penalty |
| Dual-head morphology model | — (not part of the proposal) | — | variant `m2`; class `DualHeadLM`; lemma head + form head over the shared LSTM state, flat surface head retained |

Two cautions:

1. The v0-baseline code's internal `M1`/`M2` aliases line up with the proposal: v0 `M1` = attention readout, v0 `M2` = copy head. This workstream reuses the `m1`/`m2` variant strings for the family control and the dual-head model; those strings must not be mapped back onto proposal Module 1 / Module 2.
2. The v0-baseline variant **`both` means `attn` + `copy`** (config `use_attention=true`, `use_copy=true`; `both_metrics.json -> config`). It is **not** `attn + morph`. The `attn + morph` combination reported in Section 9.1 is a separate checkpoint trained with `morph_readout = "attn"`; it must not be conflated with the v0 `both` row.

## 3. Data and evaluation setup

The corpus, tokeniser, splits, vocabulary rule and metrics are inherited from the Stage-1 pipeline and were not redefined this round.

| Quantity | Value | Source |
|---|---:|---|
| Training tokens | 983,219 | `diagnostics/corpus_vocab.json -> checks[train_tokens]` |
| Training word tokens | 820,151 | `corpus_vocab.json -> checks[train_word_tokens]` |
| Training punctuation tokens | 163,068 (16.59%) | `corpus_vocab.json -> checks[train_punct_tokens / train_punct_ratio]` |
| Vocabulary types | 10,624 (10,611 word + 11 punctuation + 2 special) | `diagnostics/vocab_composition.json -> counts`; `corpus_vocab.json -> specials` |
| Test-ID windows / targets | 122,650 | `corpus_vocab.json -> dataset_samples.test_id` |
| Test-OOD windows / targets | 325,122 | `corpus_vocab.json -> dataset_samples.test_ood` |
| Test-ID WORD targets (n) | 102,174 | `diagnostics/punct_word_split.json -> word_target_totals.test_id` |
| Test-OOD WORD targets (n) | 270,385 | `punct_word_split.json -> word_target_totals.test_ood` |

Model configuration shared by the v0 variants: context length 32, `min_freq = 3`, embedding dim 128, hidden dim 256, 2 LSTM layers, dropout 0.3, AdamW lr 5e-4, weight decay 1e-4, batch 128, seed 42. The morph and combo checkpoints record their own epoch budget, patience and `morph_readout` in their respective `config` blocks (the combo run: 22 epochs, patience 8, `morph_readout = "attn"`).

### 3.1 Metric calibers and the interval on the attention delta

Two calibers are in play and they are never mixed in one table. The metric of record is the WORD-target perplexity, computed over the 102,174 targets whose id is not one of the eleven punctuation ids. The total figure over all 122,650 targets includes punctuation, and punctuation is both easy and large: its own perplexity is 7.45 and its top-1 is 0.4964, which supplies 37.20% of all top-1 hits (`runs/2026-11-26-morph/diagnostics/punct_word_split.json -> basic_test_id_punct`). A total that mixes those targets with lexical prediction therefore cannot serve as the headline, and the total rows appear only as an appendix.

Every delta in this report carries a paired percentile bootstrap interval rather than a bare mean difference. One thousand replicates resample the same 102,174 window indices for both variants, so the interval measures the model difference on a fixed split instead of two independent samples. For `attn` against `basic`: 130.2244 to 125.0361, delta −3.9841%, 95% interval [−4.6003, −3.3730], replicate standard deviation 0.3152 points (`runs/2026-11-27-b0/results/bootstrap_attn_vs_basic.json`). The interval lies entirely below zero, so this delta is reported as a resolved result rather than a directional one.

The interval is over test windows, not over training seeds. It answers whether another sample of the same books would reproduce the gap; it says nothing about seed variance, which remains unmeasured for `attn` (n = 1) and is bounded separately in Section 9.3 for `basic`. Deltas that do not clear their own interval are called directional and stay out of the claims (`D-0014`).

## 4. Controlled comparison

All rows below are WORD-target metrics. The primary four-way comparison in Sections 4.1–4.2 puts `basic`, `attn`, `morph` (dual-head flat head) and `attn + morph` side by side; `copy`, `both` and `m1` are kept as reference rows. The `surface_composed` and `lemma` rows are diagnostic calibers of the same checkpoint, not separate trained variants. The four-way table quotes canonical seed 42 checkpoints; the `basic` seed 43 / 44 and combo seed 43 replication cells are reported in Section 9.3, and the seed coverage of each headline claim is bounded in Section 10.

### 4.1 Test-ID, word targets (n = 102,174)

Primary four-way comparison.

| Variant · caliber | Loss (nats) | PPL (4-dp) | Top-1 | Top-5 | Parameters |
|---|---:|---:|---:|---:|---:|
| `basic` — flat LSTM (seed 42; seeds 43 / 44 in §9.3) | 4.8693 | 130.2244 | 0.1676 | 0.3782 | 5,011,840 |
| `attn` — attention readout | 4.8286 | 125.0361 | 0.1721 | 0.3839 | 5,604,608 |
| `m2` morph, flat surface head | 4.8460 | 127.2285 | 0.1710 | 0.3819 | 7,251,527 |
| `attn + morph` combo, flat surface head (seed 42; seed 43 in §9.3) | 4.8502 | 127.7670 | 0.1729 | 0.3843 | 7,844,295 |

Reference rows.

| Variant · caliber | Loss (nats) | PPL (4-dp) | Top-1 | Top-5 | Parameters |
|---|---:|---:|---:|---:|---:|
| `copy` — pointer-copy head | 4.8494 | 127.6663 | 0.1676 | 0.3786 | 5,307,521 |
| `both` — attn + copy | 4.8107 | 122.8137 | 0.1728 | 0.3849 | 5,900,289 |
| `m1` — family-regularised flat | 4.8675 | 129.9920 | 0.1688 | 0.3800 | 5,011,840 |

Diagnostic calibers.

| Checkpoint · caliber | Loss (nats) | PPL (4-dp) | Top-1 | Top-5 | Parameters |
|---|---:|---:|---:|---:|---:|
| morph (2026-11-26-morph) — composed lemma × form | 6.0181 | 410.8167 | 0.0834 | 0.3009 | — |
| morph (2026-11-26-morph) — lemma layer only | 4.5935 | 98.8395 | 0.1945 | 0.4081 | — (n = 100,122) |
| combo (2026-11-26-attn-morph) — composed lemma × form | 6.1510 | 469.1852 | 0.0851 | 0.3036 | — |
| combo (2026-11-26-attn-morph) — lemma layer only | 4.5975 | 99.2333 | 0.1946 | 0.4085 | — (n = 100,122) |

Sources: `runs/2026-11-24-four-variant/results/<variant>_metrics.json -> test_id.subsets.word_target`; `runs/2026-11-26-morph/results/m1_eval.json -> splits.test_id.target_classes.word_target.surface_flat`; `runs/2026-11-26-morph/results/m2_eval.json -> splits.test_id.target_classes.word_target.<caliber>`; `runs/2026-11-26-attn-morph/results/m2_eval.json -> splits.test_id.target_classes.word_target.<caliber>`. Parameter counts: `<variant>_metrics.json -> parameters`, `m1_eval.json -> parameters`, morph `m2_eval.json -> parameters` (7,251,527), combo `m2_eval.json -> parameters` (7,844,295).

### 4.2 Test-OOD, word targets (n = 270,385)

Primary four-way comparison.

| Variant · caliber | Loss (nats) | PPL (4-dp) | Top-1 | Top-5 | Parameters |
|---|---:|---:|---:|---:|---:|
| `basic` — flat LSTM (seed 42; seeds 43 / 44 in §9.3) | 4.9912 | 147.1123 | 0.1677 | 0.3721 | 5,011,840 |
| `attn` — attention readout | 4.9320 | 138.6625 | 0.1695 | 0.3737 | 5,604,608 |
| `m2` morph, flat surface head | 4.9887 | 146.7481 | 0.1698 | 0.3727 | 7,251,527 |
| `attn + morph` combo, flat surface head (seed 42; seed 43 in §9.3) | 4.9809 | 145.6076 | 0.1691 | 0.3723 | 7,844,295 |

Reference rows.

| Variant · caliber | Loss (nats) | PPL (4-dp) | Top-1 | Top-5 | Parameters |
|---|---:|---:|---:|---:|---:|
| `copy` — pointer-copy head | 4.9140 | 136.1767 | 0.1678 | 0.3766 | 5,307,521 |
| `both` — attn + copy | 4.8838 | 132.1327 | 0.1711 | 0.3798 | 5,900,289 |
| `m1` — family-regularised flat | 5.0004 | 148.4652 | 0.1676 | 0.3720 | 5,011,840 |

Diagnostic calibers.

| Checkpoint · caliber | Loss (nats) | PPL (4-dp) | Top-1 | Top-5 | Parameters |
|---|---:|---:|---:|---:|---:|
| morph (2026-11-26-morph) — composed lemma × form | 6.0337 | 417.2377 | 0.0814 | 0.2974 | — |
| morph (2026-11-26-morph) — lemma layer only | 4.7109 | 111.1484 | 0.1928 | 0.4027 | — (n = 255,542) |
| combo (2026-11-26-attn-morph) — composed lemma × form | 6.1587 | 472.8301 | 0.0826 | 0.2961 | — |
| combo (2026-11-26-attn-morph) — lemma layer only | 4.7064 | 110.6528 | 0.1913 | 0.4008 | — (n = 255,542) |

Sources: `runs/2026-11-24-four-variant/results/<variant>_metrics.json -> test_ood.subsets.word_target`; `m1_eval.json -> splits.test_ood.target_classes.word_target.surface_flat`; morph `m2_eval.json -> splits.test_ood.target_classes.word_target.<caliber>`; combo `m2_eval.json -> splits.test_ood.target_classes.word_target.<caliber>`.

The four v0-baseline rows reproduce their original run metrics under the 1e-9 regression tolerance (`2026-11-26-morph/diagnostics/reeval_regression.json -> variants[*].failures`; maximum absolute delta 0.0).

### 4.3 Parameter elasticity

Baseline reference: `basic` = 5,011,840 parameters, Test-ID WORD ppl 130.2244. Parameter deltas are computed against `basic`; ppl deltas are Test-ID WORD ppl against `basic`.

Derivation, applied to every row: parameter Δ = (P_variant − 5,011,840) / 5,011,840; PPL Δ = (ppl_variant − 130.2244) / 130.2244; PPL Δ per +1% parameters = PPL Δ / parameter Δ. Worked example, combo: (7,844,295 − 5,011,840) / 5,011,840 = +56.52%; (127.7670 − 130.2244) / 130.2244 = −1.89%; ratio = −1.89% / 56.52% ≈ −0.03% per +1% parameters.

| Isolated addition | Parameters | Parameter Δ vs `basic` | Test-ID PPL | PPL Δ vs `basic` | PPL Δ per +1% parameters |
|---|---:|---:|---:|---:|---:|
| `attn` | 5,604,608 | +11.83% | 125.0361 | −3.98% | −0.34% |
| `copy` | 5,307,521 | +5.90% | 127.6663 | −1.96% | −0.33% |
| `m2` dual-head (flat head) | 7,251,527 | +44.69% | 127.2285 | −2.30% | −0.05% |
| `m1` family penalty | 5,011,840 | +0.00% | 129.9920 | −0.18% | n/a (no added parameters) |
| `both` (attn + copy, reference row) | 5,900,289 | +17.73% | 122.8137 | −5.69% | −0.32% |
| `attn + morph` combo (flat head) | 7,844,295 | +56.52% | 127.7670 | −1.89% | −0.03% |

**Interpretation.** The attention readout and the copy head each convert roughly 1% of added parameters into about 0.33–0.34% Test-ID ppl reduction. The dual-head morphology model spends 44.69% more parameters than `basic` for a 2.30% flat-head ppl reduction — about 0.05% ppl per 1% parameters. The `attn + morph` combo spends 56.52% more parameters than `basic` for a 1.89% ppl reduction, about 0.03% ppl per 1% parameters: the least parameter-efficient configuration in the table. The family penalty changes no parameter count and returns a −0.18% ppl movement (Section 8, item 2). All elasticity rows are canonical seed 42; §9.3 repeats `basic` n = 3 and the combo n = 2, while `attn`, `copy`, `m1`, `m2` and `both` were not re-run under additional seeds.

## 5. Oracle morphology diagnosis and composed-quality allocation

This section uses `results/oracle_form.json`, which conditions the form head on the true lemma (oracle lemma) and measures form classification plus where the composed surface mass goes. Figures below are Test-ID unless another split is named.

### 5.1 Oracle form-head accuracy

Source: `oracle_form.json -> splits.test_id` (n_mapped = 100,122; n_unmapped = 22,528).

| Quantity | Value | Field |
|---|---:|---|
| Oracle form top-1 | 0.9542 | `form_top1_oracle` |
| Oracle form top-5 | 0.9999 | `form_top5_oracle` |
| `base` class share of mapped targets | 83.45% | `per_class.base.n` / `n_mapped` (83,548 / 100,122) |
| `base` class accuracy | 0.9841 | `per_class.base.accuracy` |
| Non-base accuracy (excluding `base`) | 0.8031 | `non_base_accuracy` (non-base n = 16,574) |

The headline 0.9542 oracle top-1 is pulled up by the 83.45% `base` majority: a classifier that always predicts `base` would already score 0.8345 on this split. The harder signal — non-base accuracy — is 0.8031. The same pattern appears on validation (oracle top-1 0.9556, non-base 0.8081) and Test-OOD (0.9517, non-base 0.7967).

### 5.2 Per-class accuracy, Test-ID

Source: `oracle_form.json -> splits.test_id.per_class.<form>.accuracy`.

| Form class | n | Accuracy |
|---|---:|---:|
| `er` | 2,721 | 0.9412 |
| `ed` | 4,036 | 0.8912 |
| `irregular-past` | 1,885 | 0.8493 |
| `ing` | 2,541 | 0.7946 |
| `ly` | 1,388 | 0.7817 |
| `est` | 183 | 0.6831 |
| `s` | 3,247 | 0.6763 |
| `'s` | 573 | 0.2216 |
| `base` | 83,548 | 0.9841 |

The weakest classes are `'s` (0.2216), `s` (0.6763) and `est` (0.6831); the strongest inflectional class is `er` (0.9412).

### 5.3 Composed mass allocation

The composed surface score is `p(lemma) · p(form | lemma)`. The table below splits the composed mass on windows grouped by whether the lemma was selected correctly.

Source: `oracle_form.json -> splits.<split>.mass_split`.

| Lemma group | Split | n | Correct `(lemma, form)` pair | Same lemma, other form | Other lemma |
|---|---|---:|---:|---:|---:|
| Lemma correct | val | 19,235 | 0.3451 | 0.0027 | 0.6521 |
| Lemma correct | Test-ID | 19,478 | 0.3436 | 0.0028 | 0.6537 |
| Lemma correct | Test-OOD | 49,258 | 0.3271 | 0.0014 | 0.6715 |
| Lemma wrong | Test-ID | 80,644 | 0.0261 | 0.0007 | 0.9732 |
| All mapped | Test-ID | 100,122 | 0.0878 | 0.0011 | 0.9110 |

On Test-ID, among windows whose lemma is correct, only 34.36% of the composed surface mass reaches the correct pair, 0.28% reaches another form of the same lemma, and 65.37% goes to other lemmas.

### 5.4 Two-factor explanation of the flat → composed top-1 drop

The retained flat surface head scores Test-ID top-1 0.1710 (17.10%) against composed top-1 0.0834 (8.34%); flat ppl 127.2285 against composed ppl 410.8167 (`m2_eval.json -> splits.test_id.target_classes.word_target`). The drop is attributable to two stacked factors:

1. **Form-side error on non-base forms.** Even with the true lemma supplied, the form head reaches only 0.8031 accuracy outside `base` (Section 5.1), with the weakest inflectional classes near or below 0.69 (Section 5.2). Roughly one in five inflected targets is assigned the wrong form.
2. **Factorization-side mass dilution.** The composed score multiplies two probability distributions; when the lemma is correct, the correct pair holds only 0.3436 of the composed mass, 0.0028 leaks to another form of the same lemma, and 0.6537 is assigned to other lemmas (Section 5.3). The flat softmax renormalizes directly over the 10,624 surface types; the two-level product splits mass across lemma × form pairs first, so each candidate pair carries a thinner slice.

The oracle record's own allocation (`oracle_form.json -> conclusion`) adds that the largest single missing bucket is other-lemma mass (0.6537 on Test-ID), so lemma-side errors remain the biggest contributor; the two factors above quantify, respectively, the form-side loss and the factorization-side dilution that sit on top of that.

## 6. OOV accounting

The authoritative OOV decomposition is `data/oov_analysis.json`. Bands: A `lemma_recoverable`; B `attested_pair` (subset of A); C `inventable` (A − B); D `lexical_gap` (A + D = total; B + C = A). Only actual counts and actual shares are reported here; design-study reference counts are not reproduced.

### 6.1 Test-ID

Source: `oov_analysis.json -> test_id` (`actual_total = 2,029`; identities `a_plus_d_equals_total = true`, `b_plus_c_equals_a = true`).

| Band | Actual n | Actual share |
|---|---:|---:|
| A — lemma recoverable | 643 | 31.6905% |
| B — attested pair | 0 | 0.0000% |
| C — inventable by rule | 643 | 31.6905% |
| D — lexical gap | 1,386 | 68.3095% |
| **Total** | **2,029** | — |

Non-word OOV tokens excluded from the word bands: 15 (`oov_analysis.json -> test_id.non_word_oov`).

### 6.2 Test-OOD

Source: `oov_analysis.json -> test_ood` (`actual_total = 14,706`; identities hold).

| Band | Actual n | Actual share |
|---|---:|---:|
| A — lemma recoverable | 2,593 | 17.6323% |
| B — attested pair | 11 | 0.0748% |
| C — inventable by rule | 2,582 | 17.5575% |
| D — lexical gap | 12,113 | 82.3677% |
| **Total** | **14,706** | — |

Non-word OOV tokens excluded: 31 (`oov_analysis.json -> test_ood.non_word_oov`).

### 6.3 Why band B is zero on Test-ID — definition difference, not a defect

Band B fires when the recovered lemma already has an observed `(lemma, form)` pair in training for that surface id. Under this implementation's definition, the B count is therefore zero on Test-ID and 11 on Test-OOD (`oov_analysis.json -> band_b_conclusion.actual`). The near-zero B follows from sparse lemma grouping: most lemmas carry a single surface, so an OOV candidate rarely matches an observed same-form pair. The reference study may define B more broadly — for example, counting a pair when the lemma's base surface is attested, or when the lemma + form can be produced from an observed entry — under which part of band C would be counted as B. This narrower pair-observed definition is a scope choice recorded per the data-layer spec; it is **not** a decoder bug and **not** a data defect (`band_b_conclusion.verdict`: "implementation consequence, not a structural necessity").

## 7. Rejected design alternatives

### 7.1 Character-CNN encoder — rejected by design

A char-CNN input encoder was considered and rejected as a module candidate.

- The vocabulary is closed and fixed at 10,624 types (`diagnostics/corpus_vocab.json -> checks[vocab_total_types]`; `vocab_composition.json`).
- A char-CNN changes only the **input-side** representation of tokens and of the `<unk>` row. The **output side** remains a fixed 10,624-class softmax; a surface unseen in training cannot receive probability mass from that output layer regardless of the encoder.
- The controlled comparison framework scores every variant on the same fixed-vocabulary NLL, top-1 and top-5. An input-side representation change cannot move output-side OOV recall, so within this benchmark a char-CNN cannot outperform the flat `basic` head on OOV targets by construction.

This is a recorded design judgment, not a pending work item. Open-vocabulary generation would require a subword or character-level **output** side, which is a separate direction from an input char-CNN.

### 7.2 Pointer-copy head — rejected on evidence

The copy variant (`copy`, `CopyHead`) was evaluated and is not included in the final module set.

| Evidence | Value | Source |
|---|---:|---|
| OOV-copy subset top-1 | 0.0901 (n = 1,187) | `copy_metrics.json -> copy_oov.top1` / `copy_oov.n` |
| Mean `p_gen` gate | 0.8916 | `copy_metrics.json -> copy_diagnostics.mean_p_generate` |
| Test-ID word-NLL net improvement over `basic` | 0.0198 nats | `basic_metrics.json -> test_id.subsets.word_target.loss` 4.8693 vs `copy_metrics.json -> ...word_target.loss` 4.8494 |
| Test-ID WORD ppl | 127.6663 vs `basic` 130.2244 (−1.96%) | `copy_metrics.json -> test_id.subsets.word_target.perplexity` |

The gate routes almost every prediction to vocabulary generation (mean `p_gen` 0.8916), the copy path rescues only 9.01% of OOV-copy targets, and the overall Test-ID NLL gain is 0.0198 nats. On this evidence copy neither addresses OOV prediction nor produces an overall gain that resolves above single-seed variation; it is excluded from the final combination.

## 8. Negative results

Ordered by importance. Figures are quoted as recorded; no item below is phrased as an approximate or marginal gain.

1. **The composed surface marginal is materially worse than the flat head.** Test-ID: composed ppl 410.8167 vs flat 127.2285; composed top-1 0.0834 vs flat 0.1710; composed top-5 0.3009 vs flat 0.3819. Test-OOD: composed ppl 417.2377 vs flat 146.7481; composed top-1 0.0814 vs flat 0.1698; composed top-5 0.2974 vs flat 0.3727 (`m2_eval.json -> splits.<split>.target_classes.word_target.surface_composed / surface_flat`). **Verdict:** the two-level factorization does not yield a usable surface marginal in this implementation; the composed distribution is not deployed as the output distribution. Diagnosis in Section 5.4.
2. **The family-regularised (`m1`) control produces no surface-side payoff.** Test-ID ppl 129.9920 vs `basic` 130.2244 (−0.18%); Test-ID top-1 0.1688 vs 0.1676 (+0.0012). Test-OOD ppl 148.4652 vs `basic` 147.1123 (+0.92%, worse); Test-OOD top-1 0.1676 vs 0.1677 (−0.0001). The control stops at best epoch 2 of a 30-epoch budget (`m1_metrics.json -> best_epoch`), and the family penalty falls from 49.1639 (epoch 1) to 15.0550 (epoch 6) without a corresponding ppl improvement (`m1_metrics.json -> loss_components[*].family_penalty`). **Verdict:** the family L2 penalty is not adopted as a module.
3. **The copy head's overall gain is weak and its OOV rescue is small.** See Section 7.2: OOV-copy top-1 0.0901, mean `p_gen` 0.8916, Test-ID net NLL gain 0.0198 nats. **Verdict:** copy rejected from the final module set.
4. **Rule assembly barely enters the decoded top-5.** Over 1,000 Test-ID windows and 5,000 top-5 entries: entry-weighted assembled share 0.0006, token-weighted 0.0010, argmax share 0.0000 (`rule_assembly.json -> entry_weighted_assembled_share / token_weighted_assembled_share / argmax_assembled_share`). The `irregular-past` class accounts for the structural gap: 18,776 of 20,000 attempts are unassemblable (93.88%), because irregular past forms have no regular rule and are absent from the stage-2 form table by design (`rule_assembly.json -> per_form.irregular-past`; `structural_gap_note`). **Verdict:** the assembled path contributes no top-5 mass; the irregular-past gap is a coverage limitation, not a decoder defect.
5. **The λ ramp was cut short by early stopping.** The schedule ramps to λ = 1.00 by epoch 10, but training early-stopped at epoch 9; the recorded curve ends at 0.85 (`m2_metrics.json -> lambda_history`; nine entries). After the best epoch 5, validation word loss rises from 4.8462 to 4.8688 by epoch 9 (`m2_history.json -> val_word_loss`, epochs 5 and 9). **Verdict:** the auxiliary lemma and form objectives compete with the surface objective; the ramp did not reach its designed ceiling under the surface-only early-stop criterion.
6. **The `m2` flat-head move over `basic` is not resolved against seed spread.** Test-ID ppl 127.2285 vs 130.2244 (−2.30%); Test-ID top-1 0.1710 vs 0.1676 (+0.0034); Test-OOD ppl 146.7481 vs 147.1123 (−0.25%). The morph checkpoint is a single seed 42 run; the partial replication in Section 9.3 re-ran `basic` (n = 3) and the combo (n = 2) but did not re-run the isolated morph checkpoint. **Verdict:** this delta cannot be claimed as a module contribution; the morph-side seed spread is unmeasured, and the comparison against the basic interval in Section 9.3 is only a one-sided check.
7. **Rare observed-word band remains unidentified.** The `freq_3_5` band (training frequency 3–5) scores top-1 0.0000 on both Test-ID (n = 1,449) and Test-OOD (n = 4,503) for the flat head (`m2_eval.json -> subsets.freq_3_5.surface_flat.top1`). The model identifies such a rare target only through the merged `<unk>` band, not as a specific word.
8. **Two reference morphology classes are unreachable by suffix rules.** In the raw token stream the `-ed` suffix bucket holds 33,044 tokens against a reference mass of 60,609, and the `-est` bucket holds 1,476 against 1,769; `strip_ceiling_reaches_reference = false` for both (`form_mass_diff.json -> raw_suffix_ceiling.ed / .est`). **Verdict:** no suffix-stripping engine can reach the reference mass for these two classes from this corpus; the deficit is a corpus-coverage ceiling, not a rule implementation error.
9. **The `attn + morph` combination does not stack the two module benefits.** All percentage deltas below use the fraction (x − baseline) / baseline; parameter deltas use (P − P_baseline) / P_baseline. Test-ID word-target ppl 127.7670 (seed 42) and 126.4080 (seed 43) are both worse than isolated `attn` 125.0361: +2.18% on seed 42, computed as (127.7670 − 125.0361) / 125.0361, and +1.10% on seed 43, computed as (126.4080 − 125.0361) / 125.0361. Against the isolated morph flat head 127.2285, seed 42 is +0.42% worse, seed 43 is −0.64% better; against `basic` 130.2244 the two seeds are −1.89% and −2.93% (the seed-43 figure is (126.4080 − 130.2244) / 130.2244) (`2026-11-26-attn-morph/results/m2_eval.json`, `results/seed43/m2_eval.json -> splits.test_id.target_classes.word_target.surface_flat`; deltas in Section 4.3 and Section 9.1). Test-ID top-1 is 0.1729 / 0.1737, against `attn` 0.1721, `both` 0.1728 and morph flat 0.1710; the combo top-1 interval 0.1729–0.1737 lies outside the basic observed interval 0.1669–0.1690 measured in Section 9.3, so this small top-1 edge cannot be attributed to basic seed variation alone, but n = 2 does not establish statistical significance. Test-OOD word ppl 145.6076 (seed 42) / 143.3355 (seed 43): vs `attn` 138.6625 the two seeds are +5.01% and +3.37%; vs morph flat 146.7481 they are −0.78% and −2.33%; vs `basic` 147.1123 they are −1.02% and −2.57%. Parameter count is 7,844,295 on both seeds: +56.52% over `basic` (7,844,295 − 5,011,840) / 5,011,840, +8.17% over the morph flat head (7,844,295 − 7,251,527) / 7,251,527, +39.96% over `attn` (7,844,295 − 5,604,608) / 5,604,608; parameter elasticity is about −0.03% Test-ID ppl per +1% parameters. The seed-42 combo checkpoint trained 22 epochs, best epoch 11, patience 8, runtime 2,388.10 s, λ reached 1.0 (`2026-11-26-attn-morph/results/m2_metrics.json -> best_epoch / config.patience / runtime_seconds / lambda_history`); seed 43 best epoch 8 (`results/seed43/m2_metrics.json -> best_epoch`). **Verdict:** across the two completed seeds the combo reaches no Test-ID ppl result above the isolated `attn` module; the large parameter purchase does not buy a ppl improvement. This is a partial replication (combo n = 2), not a seed-variance significance test; the combo seed 44 run was interrupted by the scope decision (Section 9.3).
10. **The α interpolation grid does not favor composed / hybrid decoding.** On validation word-target NLL the metric falls monotonically from α = 0.0 (6.1396) to α = 1.0 (4.8466), and `selection.selected_alpha = 1.0` (`combined_alpha_scan.json -> selection`). On Test-ID word targets, ppl runs 469.1852 / 180.3938 / 152.6372 / 136.4072 / 127.7670 across α = 0.0 / 0.25 / 0.5 / 0.75 / 1.0; the only top-1 edge for an intermediate α is 0.1747 at α = 0.25 against 0.1729 at α = 1.0, a +0.0018 top-1 move bought at ppl 180.3938 versus 127.7670. The flat endpoint α = 1.0 is also best on OOV ppl on both splits: Test-ID OOV 81.9545 → 51.6393, Test-OOD OOV 142.0941 → 86.3174 (`combined_alpha_scan.json -> results.<split>.oov_target.<alpha>.perplexity`). The same flat-endpoint conclusion reproduces on the legacy morph checkpoint (`legacy_m2_flat_selfcheck_alpha_scan.json -> selection.selected_alpha = 1.0`). **Verdict:** composed or interpolated decoding does not dominate anywhere on this grid; the retained flat head is the default decoding path, and the composed path is kept as a diagnostic tool only.

## 9. Combination results and decoding scan

### 9.1 `attn + morph` combination

The combination checkpoint is trained in `runs/2026-11-26-attn-morph/` with `morph_readout = "attn"` (`m2_metrics.json -> config.morph_readout`); the LSTM, embedding and flat output weights warm-start from the v0 `basic` checkpoint (`m2_metrics.json -> warm_start.source`). Training record: 22-epoch budget, patience 8, best epoch 11, runtime 2,388.10 s, seed 42; the λ ramp reaches 1.0 at epoch 10 and holds (`m2_metrics.json -> best_epoch`, `config.patience`, `runtime_seconds`, `lambda_history`). Validation summary: word ppl 127.3029, surface top-1 0.2200, lemma top-1 0.1931, form accuracy 0.9580 (`m2_metrics.json -> val_summary`).

Held-out word-target metrics (flat surface head) appear in the primary four-way tables of Sections 4.1–4.2. Headline deltas, recomputed against the recorded JSON fields:

| Comparison (Test-ID WORD) | Combo 127.7670 |
|---|---:|
| vs `basic` 130.2244 | −1.89% ppl |
| vs `attn` 125.0361 | +2.18% ppl (worse) |
| vs morph flat 127.2285 | +0.42% ppl (worse) |
| Top-1 vs `attn` 0.1721 / `both` 0.1728 / morph flat 0.1710 | +0.0008 / +0.0001 / +0.0019 |

Test-OOD word ppl 145.6076 (seed 42): −1.02% vs `basic` 147.1123, +5.01% vs `attn` 138.6625, −0.78% vs morph flat 146.7481. The seed-43 replication cell (Test-ID 126.4080 / 0.1737 / 0.3842; Test-OOD 143.3355 / 0.1707 / 0.3735) appears in Section 9.3. The negative-result verdict is recorded in Section 8, item 9.

### 9.2 α interpolation scan

Decoding interpolation: `p_final = α · p_flat + (1 − α) · p_composed`, scanned over α ∈ {0.0, 0.25, 0.5, 0.75, 1.0} on the combo checkpoint. α = 0.0 is pure composed; α = 1.0 is the pure flat head.

**Validation selection.** Selection metric is validation word-target NLL; Test-ID / Test-OOD splits were not consulted (`combined_alpha_scan.json -> selection.reason`).

| α | Val word NLL |
|---:|---:|
| 0.0 | 6.1396 |
| 0.25 | 5.1947 |
| 0.5 | 5.0267 |
| 0.75 | 4.9135 |
| **1.0** | **4.8466 (selected)** |

**Test-ID, word targets (n = 102,174).** Source: `combined_alpha_scan.json -> results.test_id.word_target.<alpha>`.

| α | PPL | Top-1 | Top-5 |
|---:|---:|---:|---:|
| 0.0 | 469.1852 | 0.0851 | 0.3036 |
| 0.25 | 180.3938 | 0.1747 | 0.3394 |
| 0.5 | 152.6372 | 0.1746 | 0.3607 |
| 0.75 | 136.4072 | 0.1737 | 0.3789 |
| 1.0 | 127.7670 | 0.1729 | 0.3843 |

**Test-ID, OOV targets (n = 2,029).** Source: `results.test_id.oov_target.<alpha>`.

| α | PPL | Top-1 | Top-5 |
|---:|---:|---:|---:|
| 0.0 | 81.9545 | 0.2479 | 0.4214 |
| 0.25 | 70.3326 | 0.2504 | 0.4643 |
| 0.5 | 62.2074 | 0.2499 | 0.4914 |
| 0.75 | 56.1781 | 0.2459 | 0.5062 |
| 1.0 | 51.6393 | 0.2420 | 0.5081 |

**Test-OOD, word targets (n = 270,385).** Source: `results.test_ood.word_target.<alpha>`.

| α | PPL | Top-1 | Top-5 |
|---:|---:|---:|---:|
| 0.0 | 472.8301 | 0.0826 | 0.2961 |
| 0.25 | 200.2648 | 0.1699 | 0.3298 |
| 0.5 | 171.0369 | 0.1704 | 0.3507 |
| 0.75 | 153.8444 | 0.1699 | 0.3668 |
| 1.0 | 145.2949 | 0.1691 | 0.3723 |

**Test-OOD, OOV targets (n = 14,706).** Source: `results.test_ood.oov_target.<alpha>`.

| α | PPL | Top-1 | Top-5 |
|---:|---:|---:|---:|
| 0.0 | 142.0941 | 0.2141 | 0.3426 |
| 0.25 | 120.8727 | 0.2171 | 0.3693 |
| 0.5 | 105.9548 | 0.2171 | 0.3909 |
| 0.75 | 94.8416 | 0.2140 | 0.4074 |
| 1.0 | 86.3174 | 0.2109 | 0.4138 |

**Checks and conclusion.** The α = 1.0 row reduces to the retained flat head; the self-check records `alpha_equals_one_is_flat = true`, and the Test-ID α = 1.0 metrics reproduce the standalone flat-head evaluation exactly (`combined_alpha_scan.json -> self_check`). On Test-OOD, α = 1.0 top-1 / top-5 match the standalone flat-head eval (0.1691 / 0.3723), while the scan ppl (145.2949) differs by 0.31 ppl from the standalone eval flat ppl (145.6076, `2026-11-26-attn-morph/results/m2_eval.json`), a batching-level gap that does not affect the endpoint conclusion. The flat endpoint is best on validation word NLL, test word-target ppl on both splits, and OOV ppl on both splits; the only intermediate-α edge is a +0.0018 Test-ID top-1 at α = 0.25, paid for by ppl 180.3938 versus 127.7670. The legacy morph checkpoint's own scan selects α = 1.0 as well (`legacy_m2_flat_selfcheck_alpha_scan.json -> selection.selected_alpha`). Verdict: Section 8, item 10.

### 9.3 Partial seed replication (scope-reduced)

**Scope decision.** The planned full multi-seed study — three or more seeds per headline variant, reported as mean ± spread — was cancelled by scope decision. The runs below that did complete are real recorded data and are reported as a **partial replication**; this section is not a statistical robustness test. The interrupted seed attempts were stopped before a valid checkpoint; their directories are archived with a `_partial` suffix (data stats only, no checkpoint or metrics) and are not cited in any table here. The pre-fix basic seed-43 run under the code snapshot before `c6b29cc` is the defective artifact described in Section 11.3, item 3, and is excluded from the seed evidence as well.

**Completed runs — `basic`, n = 3.** Word targets: Test-ID n = 102,174, Test-OOD n = 270,385.

| Seed | Test-ID PPL | Top-1 | Top-5 | Test-OOD PPL | Top-1 | Top-5 |
|---:|---:|---:|---:|---:|---:|---:|
| 42 (post-fix rerun) | 130.2244 | 0.1676 | 0.3782 | 147.1123 | 0.1677 | 0.3721 |
| 43 | 131.7863 | 0.1690 | 0.3800 | 151.2409 | 0.1677 | 0.3718 |
| 44 | 132.5369 | 0.1669 | 0.3785 | 150.3860 | 0.1663 | 0.3687 |
| **Mean** | 131.5159 | 0.1678 | 0.3789 | 149.5797 | 0.1672 | 0.3709 |
| **Range** | 130.2244–132.5369 | 0.1669–0.1690 | 0.3782–0.3800 | 147.1123–151.2409 | 0.1663–0.1677 | 0.3687–0.3721 |

**Completed runs — `attn + morph` combo, n = 2.**

| Seed | Test-ID PPL | Top-1 | Top-5 | Test-OOD PPL | Top-1 | Top-5 |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 127.7670 | 0.1729 | 0.3843 | 145.6076 | 0.1691 | 0.3723 |
| 43 | 126.4080 | 0.1737 | 0.3842 | 143.3355 | 0.1707 | 0.3735 |
| **Mean** | 127.0875 | 0.1733 | 0.3843 | 144.4716 | 0.1699 | 0.3729 |
| **Range** | 126.4080–127.7670 | 0.1729–0.1737 | 0.3842–0.3843 | 143.3355–145.6076 | 0.1691–0.1707 | 0.3723–0.3735 |

Sources: `runs/2026-11-26-attn-morph/results/basic_seed42_rerun/basic_metrics.json`, `results/basic_seed43/basic_metrics.json`, `results/basic_seed44/basic_metrics.json -> <split>.subsets.word_target`; combo `results/m2_eval.json`, `results/seed43/m2_eval.json -> splits.<split>.target_classes.word_target.surface_flat`.

**Derived aggregates.** Every Mean cell in the two tables is the arithmetic mean over the listed seeds; the worked formulas are: Test-ID basic ppl (130.2244 + 131.7863 + 132.5369) / 3 = 131.5159; basic top-1 (0.1676 + 0.1690 + 0.1669) / 3 = 0.1678; combo Test-ID ppl (127.7670 + 126.4080) / 2 = 127.0875; combo top-1 (0.1729 + 0.1737) / 2 = 0.1733. The Top-5 and Test-OOD mean cells use the same arithmetic formula over the corresponding listed seeds. Ranges are min–max over the listed seeds; no standard deviation is reported for n = 2.

**Judgments supported by these runs.**

1. **The combo top-1 edge sits outside the basic observed interval.** Combo Test-ID top-1 0.1729–0.1737 (mean 0.1733) lies above the basic interval 0.1669–0.1690 (mean 0.1678); the mean gap is 0.1733 − 0.1678 = +0.0055. The observed basic seed variation cannot by itself reproduce this top-1 level. This is an interval comparison with n = 3 vs n = 2, not a significance test; no standard error, confidence interval or p-value is claimed.
2. **The ppl non-stacking conclusion holds on both combo seeds.** Combo Test-ID ppl 126.4080–127.7670 is worse than isolated `attn` 125.0361 on every seed. Against the isolated morph flat head 127.2285, seed 42 is +0.42% worse, seed 43 is −0.64% better; the combo does not show a consistent ppl advantage over either isolated module.
3. **Seed spread is unmeasured for every other row.** `attn`, `copy`, `m1`, `m2` and `both` have no repeated seed; the combo n = 2 gives no reliable spread estimate. Headline deltas against those rows therefore remain directional, not significance-resolved (Section 10).

**Interrupted work.** The combo seed 44 run was interrupted by the scope decision; no checkpoint or metrics were written, and the archived `_partial` directory is not cited. No further seeds are planned under this workstream.

## 10. Limitations

Each limitation below states which report conclusion its evidence strength bounds. Limitations are recorded openly; they are not used to waive any negative result in Section 8.

| # | Limitation | Coverage actually recorded | Conclusion whose strength is bounded |
|---|---|---|---|
| L-1 | **Partial seed coverage, not a full robustness study.** The replication covers `basic` n = 3 and the `attn + morph` combo n = 2 only; `attn`, `copy`, `m1`, `m2` and `both` are single-seed. No mean ± std, standard error or p-value is reported; the combo n = 2 gives no reliable spread estimate. | Section 9.3 | Every cross-variant delta in Sections 4.1–4.3 and Section 8 items 2, 3, 6, 9 is directional seed evidence, not a seed-variance-resolved significance claim. The top-1 interval comparison in Section 9.3, judgment 1, is an interval comparison only. |
| L-2 | **Combo ppl non-stacking rests on two combo seeds.** On both seeds combo Test-ID ppl is worse than isolated `attn`; against isolated morph flat the two seeds disagree (one worse, one better). | Section 8, item 9; Section 9.3 | The supported claim is "no Test-ID ppl gain over isolated `attn` was observed on the two completed seeds"; a general statement that the combination can never help ppl is not supported. |
| L-3 | **α scan is checkpoint- and grid-specific.** The interpolation grid is α ∈ {0.0, 0.25, 0.5, 0.75, 1.0}, evaluated on one combo checkpoint and one legacy morph checkpoint; selection used validation word NLL only. | Section 9.2; Section 8, item 10 | The conclusion "composed / interpolated decoding does not dominate on this grid and these checkpoints" does not rule out an interpolation that helps on another checkpoint, another α value, or another selection metric. |
| L-4 | **Composed path is demoted to a diagnostic tool.** The composed marginal's weakness is measured on this implementation's lemma head, form head and factorization; the mass dilution in Section 5.3 is specific to these heads. | Section 8, item 1; Section 5.4 | The rejection of the composed surface marginal as the default output path does not imply that any lemma × form factorization is unusable; a better lemma or form head could change the composed marginal. |
| L-5 | **char-CNN rejection is conditional on the closed output vocabulary.** The benchmark keeps a fixed 10,624-class output softmax; an input-side encoder change cannot move output-side OOV recall under that setup. | Section 7.1 | The char-CNN judgment does not carry over to an open-vocabulary, subword or character-level output setting, which was not built or evaluated here. |
| L-6 | **Copy rejection rests on single-seed, weak-metric evidence.** OOV-copy top-1 0.0901 on n = 1,187; mean `p_gen` 0.8916; Test-ID net NLL gain 0.0198 nats. | Section 7.2; Section 8, item 3 | The copy head is excluded from this module set; a different gate regularisation or OOV-heavy split was not tested. |
| L-7 | **Single corpus, single split, small OOV bands.** One ten-book Project Gutenberg corpus; Test-OOD is held-out books, not a new domain; OOV targets are n = 2,029 (Test-ID) and n = 14,706 (Test-OOD). | Section 3; Section 6 | OOV and band-level shares carry small-sample uncertainty; generalisation to other domains or vocabularies is not demonstrated. |
| L-8 | **Isolated morph flat head has no repeated seed.** The morph checkpoint in Section 4 is seed 42 only; Section 9.3 re-ran `basic` and the combo but not the isolated morph model. | Section 8, item 6 | The morph-vs-basic and morph-vs-combo comparisons are one-sided: the morph-side seed spread is unmeasured. |

## 11. Traceability and source register

### 11.1 Provenance

Every metrics JSON attaches the snapshot collected by `code/nwlm/provenance.py`: `git_commit`, `git_dirty`, `python_version`, `torch_version`, `device`, `seed`. The provenance block in each JSON should be checked alongside its numbers.

### 11.2 Source files used in this report

| Report section | Source file(s) |
|---|---|
| Section 4.1, 4.2 (`basic` / `attn` / `copy` / `both`) | `runs/2026-11-24-four-variant/results/<variant>_metrics.json` |
| Section 4.1, 4.2 (`m1`) | `runs/2026-11-26-morph/results/m1_eval.json`, `m1_metrics.json` |
| Section 4.1, 4.2 (`m2` morph flat / composed / lemma) | `runs/2026-11-26-morph/results/m2_eval.json`, `m2_metrics.json`, `m2_history.json` |
| Section 4.1, 4.2, 9.1 (`attn + morph` combo, seed 42) | `runs/2026-11-26-attn-morph/results/m2_eval.json`, `m2_metrics.json` |
| Section 9.3 (basic seeds 42 / 43 / 44) | `runs/2026-11-26-attn-morph/results/basic_seed42_rerun/basic_metrics.json`, `basic_seed43/basic_metrics.json`, `basic_seed44/basic_metrics.json` |
| Section 9.3 (combo seed 43) | `runs/2026-11-26-attn-morph/results/seed43/m2_eval.json`, `seed43/m2_metrics.json` |
| Section 11.3 defects D-09 / D-10 | `runs/2026-11-26-attn-morph/notes/code_changes.md`; logs `runs/tests/logs/TRAIN-02.txt`, `TRAIN-04.txt`; defective archived artifact `results/basic_seed43_invalid_earlystop/` (not cited as seed evidence) |
| Section 9.2 (`α` interpolation scan) | `runs/2026-11-26-attn-morph/results/combined_alpha_scan.json`, `legacy_m2_flat_selfcheck_alpha_scan.json` |
| Section 5 (oracle diagnosis) | `runs/2026-11-26-morph/results/oracle_form.json` |
| Section 6 (OOV bands) | `runs/2026-11-26-morph/data/oov_analysis.json` |
| Section 7.2 (copy diagnostics) | `runs/2026-11-24-four-variant/results/copy_metrics.json` |
| Section 8, item 4 (assembly) | `runs/2026-11-26-morph/results/rule_assembly.json` |
| Section 8, item 8 (suffix ceilings) | `runs/2026-11-26-morph/data/form_mass_diff.json` |
| Section 4.2 regression check | `runs/2026-11-26-morph/diagnostics/reeval_regression.json` |
| Morphology table sizes and class distribution | `runs/2026-11-26-morph/data/morph_stats.json` |
| Combo training curve | `runs/2026-11-26-attn-morph/results/m2_training.png` |

### 11.3 Verification notes

Defects found during verification are recorded below with symptom, fix and verification. The post-fix figures are the ones quoted in this report; any artifact produced before the fix commit `c6b29cc` is SUPERSEDED and is not cited as a result.

1. **Lemma row-space convention.** The evaluator originally compared the predicted lemma row directly against the surface target id; both sides are now compared in the `lemma_id + 2` row space, subtracting `LEMMA_ROW_OFFSET = 2` before lookup. The post-fix convention check passes on independent slices (`m2_eval.json -> lemma_target_convention_check`, all `*_ok = true`).
2. **`assembled` forensic counting.** Candidate scoring originally enumerated only the top-2 forms, dropping novel `(lemma, form)` combinations before scoring; enumeration was widened to all nine form classes. Post-fix shares are those quoted in Section 8, item 4 (`rule_assembly.json`).
3. **D-09: early-stop bookkeeping mismatch (`code/nwlm/training.py`).** The early-stop comparison ran on `tracked_loss` (the word-target surface loss under `early_stop_metric = "word"`), but the best marker was written back as `best_val_loss = val_loss` (the full loss). After epoch 1 the stored best held the full-loss value, so no later word loss could beat it and the patience counter exhausted even while the tracked word loss was still improving. Symptom in the pre-fix basic seed-43 run (TRAIN-02, SUPERSEDED → TRAIN-04): training stopped at epoch 5; its Test-ID word-target metrics 224.1269 / 0.1210 / 0.2932 and Test-OOD 217.3217 / 0.1283 / 0.2961 are defective artifacts, not seed evidence, and the archived directory `results/basic_seed43_invalid_earlystop/` is excluded from Section 9.3. Fix: `best_val_loss = tracked_loss`, with the `best_state` snapshot taken on the tracked-best epoch so patience and restored weights follow the same metric the early stop was configured on. Verification: TRAIN-04 (post-fix) exited code 0, early-stopped at epoch 15 rather than epoch 5, and reproduces the canonical basic seed-42 cells exactly: Test-ID 130.2244 / 0.1676 / 0.3782, Test-OOD 147.1123 / 0.1677 / 0.3721.
4. **D-10: `generation_stats` `NameError` (`code/nwlm/training.py`).** The verbose tail referenced `generation_stats`, a name local to `evaluate_variant()`; `train_variant()` referenced the undefined name after checkpoint and metrics had already been saved, so the process exited non-zero. Symptom in TRAIN-02: `NameError: name 'generation_stats' is not defined` after save. Fix: read `generation = evaluated.get("generation")` and print the distinct-1 / repeated-4gram block only when it is non-empty. Verification: TRAIN-04 exited code 0 and printed the generation-stats block normally. Both D-09 and D-10 were fixed together in commit `c6b29cc`; the morphology training loop was audited and already tracked its own metric correctly (`tracked_loss = val_result["word_loss"]`, `best_val_loss = tracked_loss`), so no change was required there.

### 11.4 Reproduction commands

All commands run from `code/` with the absolute interpreter; paths resolve from `code/nwlm/config.py` anchors.

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

# Rebuild the lemma / form tables
& $py build_morph_data.py --out-dir ..\runs\2026-11-26-morph\data

# Train and evaluate the m2 dual-head model and the m1 family control
& $py train_morph.py --variant m2 --verbose --epochs 30 --patience 4
& $py train_morph.py --variant m1 --verbose --epochs 30 --patience 4
& $py evaluate_morph.py --variant m2 --splits both --verbose
& $py evaluate_morph.py --variant m1 --splits both --verbose

# Train / evaluate the attn+morph combination, then run the alpha scan
& $py train_morph.py --variant m2 --readout attn --seed 42 --epochs 22 --patience 8 --verbose
& $py evaluate_morph.py --variant m2 --readout attn --splits both --verbose
& $py alpha_scan.py --checkpoint ..\runs\2026-11-26-attn-morph\checkpoints\m2.pt --results-dir ..\runs\2026-11-26-attn-morph\results --label combined --verbose

# Partial seed replication (Section 9.3): basic seeds 43 / 44; combo seed 43
& $py train.py --variant basic --seed 43
& $py train.py --variant basic --seed 44
& $py train_morph.py --variant m2 --readout attn --seed 43 --epochs 22 --patience 8

# Decode forensics over the 1,000-window sample
& $py evaluate_decode.py --verbose
```
