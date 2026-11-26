# agent.md — Runs Zone

**Path:** `runs/`
**Owner:** experiment agent
**Last updated:** 2026-11-25

Read `../agent.md` first. This file is the index of every experiment that has been executed, what
each directory contains, how to reproduce it, and which of its numbers are trustworthy. **Run
directories are append-only.** A new configuration, seed or corpus gets a new directory; existing
files are never edited.

---

## 1. Inventory

| Run | Status | Contents | Notes |
|---|---|---|---|
| `2026-11-24-four-variant/` | **canonical** | 4 checkpoints, full metrics, history, plots, training log | every v0 number in the report comes from here |
| `2026-11-26-morph/` | evidence | lemma/form tables, diagnostics, `m1` control, `m2` dual head, decoding forensics, reeval regression | morphology numbers; full tree in §1.1 |
| `2026-11-26-attn-morph/` | evidence | combined `attn+morph` checkpoint, eval groups, α interpolation scan, legacy regression self-check; partial seed replication (basic n=3, combo n=2) | real tree in §1.2; conclusions in §3.8 |
| `smoke/` | disposable | 1 checkpoint, 1 metrics file | one-epoch sanity run from 2026-11-24; never quote it |

### 1.1 `2026-11-26-morph/` tree

| Path | Contents | Kind |
|---|---|---|
| `data/lemma_vocab.json` | lemma id → surface, form ids, irregular flag | evidence; rebuildable via `build_morph_data.py` |
| `data/surface_map.json` | surface token → `(lemma_id, form)`; punctuation specials pass through | evidence |
| `data/form_table.json` | form id → category, suffix, rank; 9 frozen categories | evidence |
| `data/morph_stats.json` | measured table sizes, distribution totals, design-study reference targets | evidence |
| `data/oov_analysis.json` | authoritative OOV band decomposition (recoverable / attested pair / inventable / lexical gap) | evidence |
| `data/form_mass_diff.json` | per-class suffix ceiling, gate status, band-B calibration note | evidence |
| `diagnostics/corpus_vocab.json` | split token counts, type reconciliation vs surface vocabulary | evidence |
| `diagnostics/vocab_composition.json` | special / punctuation / digit / non-word / word type counts | evidence |
| `diagnostics/punct_word_split.json` | punctuation vs word target split on the training stream | evidence |
| `diagnostics/reeval_regression.json` | non-destructive re-evaluation regression vs the canonical baseline (tolerance 1e-9) | evidence |
| `results/m1_metrics.json`, `m1_eval.json`, `m1_history.json`, `m1_training.png` | family-control `m1` metrics, eval groups, training curve | evidence |
| `results/m2_metrics.json`, `m2_eval.json`, `m2_history.json`, `m2_training.png` | dual-head `m2` metrics, flat/composed/lemma groups, training curve | evidence |
| `results/comparison.json` | three-way `basic` / `m1` / `m2` comparison | evidence |
| `results/oracle_form.json` | form-head oracle ceiling, base-class share, non-base accuracy | evidence |
| `results/rule_assembly.json` | decode-time assembly shares, per-form attested/vocab/novel outcomes | evidence |
| `results/edge_cases.json` | empty-context, homograph and irregular-form decode cases | evidence |
| `reeval/{basic,attn,copy,both}_metrics.json` | non-destructive re-measurement of canonical checkpoints | evidence; regenerated from checkpoints, never written back to the canonical results dir |
| `logs/M1-train.txt`, `M2-train.txt` | training stdout for the two morph variants | evidence |
| `checkpoints/m1.pt`, `m2.pt` | trained weights; git-ignored, reproducible from `train_morph.py` | reproducible, not tracked |

### 1.2 `2026-11-26-attn-morph/` tree

```text
2026-11-26-attn-morph/
├── checkpoints/
│   ├── m2.pt                          combo attn+morph weights, seed 42 (git-ignored, reproducible)
│   ├── basic_seed42_rerun/basic.pt    post-fix basic seed 42 (TRAIN-04)
│   ├── basic_seed43/basic.pt          basic seed 43 (TRAIN-06)
│   ├── basic_seed44/basic.pt          basic seed 44 (TRAIN-07)
│   ├── seed43/m2.pt                   combo attn+morph seed 43 (TRAIN-08)
│   ├── basic_seed43_invalid_earlystop/basic.pt  D-09/D-10 defect evidence; SUPERSEDED, not cited
│   └── seed44/ seed44_partial/ basic_seed43_partial/ basic_seed44_partial/  empty dirs, aborted attempts
├── results/
│   ├── m2_metrics.json                combo seed-42 config, parameters, best epoch, lambda history, loss
│   │                                   components, runtime, warm start, provenance, val summary
│   ├── m2_eval.json                   combo seed-42 flat / composed / lemma eval groups, both test splits
│   ├── m2_history.json                combo seed-42 per-epoch training curves
│   ├── m2_training.png                combo seed-42 training curve plot
│   ├── combined_alpha_scan.json       alpha grid over the combo checkpoint; selection + self-check
│   ├── legacy_m2_flat_selfcheck_alpha_scan.json  alpha grid over shipped morph m2.pt (regression)
│   ├── basic_seed42_rerun/            basic seed 42: basic_metrics.json, basic_history.json, basic_training.png, data_stats.json
│   ├── basic_seed43/                  basic seed 43: basic_metrics.json, basic_history.json, basic_training.png, data_stats.json
│   ├── basic_seed44/                  basic seed 44: basic_metrics.json, basic_history.json, basic_training.png, data_stats.json
│   ├── seed43/                        combo seed 43: m2_metrics.json, m2_eval.json, m2_history.json, m2_training.png
│   ├── basic_seed43_invalid_earlystop/ defective pre-fix artifact; SUPERSEDED, not cited
│   ├── basic_seed43_partial/          aborted basic attempt; data_stats.json only, partial, not cited
│   ├── basic_seed44_partial/          aborted basic attempt; data_stats.json only, partial, not cited
│   ├── seed44/                        aborted combo seed 44; no checkpoint or results
│   └── seed44_partial/                aborted combo seed 44 snapshot; no checkpoint or results
├── notes/
│   └── code_changes.md                what the combo run added to the nwlm / train_morph code
└── logs/                              empty; training stdout and .thermal.json records are under runs/tests/logs/
```

| Path | Contents | Kind |
|---|---|---|
| `checkpoints/m2.pt` | combo `attn+morph` weights, seed 42, `morph_readout=attn` | reproducible, git-ignored; not tracked |
| `results/m2_metrics.json` | parameters 7,844,295; best epoch 11; epochs 22 / patience 8; seed 42; runtime 2,388.1 s; λ schedule reaches 1.0; warm start from `basic.pt` | evidence |
| `results/m2_eval.json` | combo seed-42 flat-head eval groups on Test-ID / Test-OOD; composed and lemma groups; subset count cross-checks | evidence |
| `results/m2_history.json` | combo seed-42 per-epoch train/val loss, lemma NLL, form CE, λ, word ppl | evidence; rebuildable from training |
| `results/m2_training.png` | combo seed-42 training curve plot | evidence; regenerated from history |
| `results/combined_alpha_scan.json` | α grid `{0.0, 0.25, 0.5, 0.75, 1.0}` over the combo checkpoint; validation-only selection; per-split buckets; `alpha_equals_one_is_flat` self-check | evidence |
| `results/legacy_m2_flat_selfcheck_alpha_scan.json` | same grid over the shipped morph `m2.pt`; regression that the scan reproduces the flat retained evaluation | evidence |
| `results/basic_seed42_rerun/` | basic seed 42 post-fix rerun: metrics, history, plot, corpus snapshot (TRAIN-04; verifies D-09 / D-10) | evidence |
| `results/basic_seed43/` | basic seed 43: metrics, history, plot, corpus snapshot (TRAIN-06) | evidence |
| `results/basic_seed44/` | basic seed 44: metrics, history, plot, corpus snapshot (TRAIN-07) | evidence |
| `results/seed43/` | combo seed 43: metrics, eval groups, history, plot (TRAIN-08) | evidence |
| `results/basic_seed43_invalid_earlystop/` | defective pre-fix seed-43 artifact; `SUPERSEDED -> TRAIN-04`; D-09 defect evidence, not cited in the report | archived evidence |
| `results/basic_seed43_partial/`, `basic_seed44_partial/` | aborted basic attempts; `data_stats.json` only; partial, not cited | archived |
| `results/seed44/`, `seed44_partial/` | aborted combo seed 44; no checkpoint or results | archived |
| `notes/code_changes.md` | what the combo run added to the `nwlm` / `train_morph` code | evidence |

Related source artifact: `code/diagnostics_stage4.py` (stage-4 morph diagnostics; ledger `EVAL-12`,
log `runs/tests/logs/EVAL-12.txt` — an early failing traceback, historical record only).

Naming convention: `<YYYY-MM-DD>-<short-tag>/`, lowercase, hyphens, no version numbers. Tag says
what distinguishes the run (`four-variant`, `seed-sweep`, `transformer-control`, `corpus-expanded`).

```text
2026-11-24-four-variant/
├── checkpoints/   basic.pt (19.9 MB) attn.pt (22.2 MB) copy.pt (21.0 MB) both.pt (23.3 MB)
├── results/
│   ├── data_stats.json                       corpus statistics at run time
│   ├── baselines.json                        unigram / bigram on both test splits
│   ├── data_inspection.json                  corpus + baselines + proper-noun examples
│   ├── data_inspection_context24_legacy.json superseded 24-token measurement
│   ├── {basic,attn,copy,both}_metrics.json   full evaluation block per variant
│   ├── {basic,attn,copy,both}_history.json   per-epoch train/val loss, ppl, seconds
│   ├── {basic,attn,copy,both}_training.png   loss and validation-ppl curves
│   ├── comparison.json                       all four variants in one file
│   ├── comparison_top1.png / comparison_perplexity.png
│   ├── summary.json                          baselines + variants together
│   ├── readout_probe.json                    truncation + attention diagnostics
│   └── _pre_fix/                             the pre-2026-11-25 measurements, kept for audit
└── run_full.log   the complete training stdout, 103 KB
    reeval.log     re-evaluation run after the metric fix
    inspect.log    regenerated corpus inspection
```

---

## 2. Canonical run configuration

| Item | Value |
|---|---|
| Corpus | 10 books, `../data/agent.md` §2 |
| Train / val / Test-ID / Test-OOD windows | 982,963 / 122,647 / 122,650 / 325,122 |
| Vocabulary | 10,624 types, `min_freq = 3` |
| Context length | **32 tokens** (mean 26.67 words per window, p5 = 22 `[unverified]` — no persisted JSON field; audit-stdout figure) |
| Embedding / hidden | 128 / 256, 2 LSTM layers, inter-layer dropout 0.3 |
| Optimiser | AdamW, lr 5e-4, weight decay 1e-4, grad clip 5.0, batch 128 |
| Schedule | up to 30 epochs, early stopping patience 4 on validation loss, best state restored |
| Seed | 42 (v0 baseline; partial seed replication recorded in §3.8.1) |
| Parameters | basic 5,011,840 · attn 5,604,608 · copy 5,307,521 · both 5,900,289 |
| Best validation loss (nats) | basic 4.4053 · attn 4.3565 · copy 4.3715 · both 4.3372 |
| Cost | ≈ 49 s/epoch for `basic`, ≈ 74 s/epoch for `attn`; `basic`/`attn` stopped at epoch 15, `copy`/`both` at epoch 13 |

The validation column in the metrics JSON is a **loss in nats**, not a perplexity: `e^4.4053 ≈ 81.9`
for `basic`. `report_metrics.py` now labels it "best val loss (metric)" and each checkpoint records
`best_val_metric`, which for this run is `all` — these checkpoints were selected before the switch to
`word` (defect D5), so a future run's validation numbers are not directly comparable to these.

---

## 3. Results — what the canonical run measured

### 3.1 Overall

| Variant | Test-ID ALL ppl | top-1 | top-5 | Test-ID WORD ppl | top-1 | top-5 |
|---|---:|---:|---:|---:|---:|---:|
| bigram (JM) | 174.14 | 15.81 % | 35.19 % | 279.68 | 9.93 % | 26.15 % |
| basic | 80.77 | 22.25 % | 45.44 % | 130.22 | 16.76 % | 37.82 % |
| attn | 77.48 | 22.67 % | 45.91 % | 125.04 | 17.21 % | 38.39 % |
| copy | 78.41 | 22.51 % | 45.67 % | 127.67 | 16.76 % | 37.86 % |
| both | **75.86** | **22.75 %** | **46.15 %** | **122.81** | **17.28 %** | **38.49 %** |

| Variant | Test-OOD ALL ppl | top-1 | top-5 | Test-OOD WORD ppl | top-1 | top-5 |
|---|---:|---:|---:|---:|---:|---:|
| bigram (JM) | 163.76 | 16.49 % | 36.31 % | 262.45 | 10.10 % | 26.79 % |
| basic | 89.57 | 22.72 % | 45.24 % | 147.11 | 16.77 % | 37.21 % |
| attn | 84.36 | 22.83 % | 45.30 % | 138.66 | 16.95 % | 37.37 % |
| copy | 82.57 | 22.90 % | 45.78 % | 136.18 | 16.78 % | 37.66 % |
| both | **80.53** | **22.93 %** | **46.03 %** | **132.13** | **17.11 %** | **37.98 %** |

Relative to `basic`, WORD perplexity moves: `attn` (v0 M1) −3.98 % Test-ID / −5.74 % Test-OOD,
`copy` (v0 M2) −1.96 % / −7.43 %, `both` −5.69 % / −10.18 % (deltas recomputed from
`*_metrics.json` word-target perplexity; naming mapping in `../agent.md` §2.7). Top-1 moves by +0.01
to +0.52 points, i.e. at or below plausible seed variance.

### 3.2 Subsets (Test-ID top-1)

Measured under the corrected frequency buckets (2026-11-25). Sample sizes: `freq 0–2` 2,029 ·
`freq 3–5` 1,449 · `freq 6–20` 4,764 · `freq 21–100` 11,993 · `freq 101+` 102,415 · total 122,650.

| Variant | freq 0–2 (`<unk>`) | freq 3–5 | freq 6–20 | freq 21–100 | freq 101+ | proper noun | early mention | late mention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| basic | **0.268** | 0.000 | 0.001 | 0.011 | 0.260 | 0.073 | 0.102 | 0.059 |
| attn | 0.231 | 0.000 | 0.003 | 0.016 | 0.265 | 0.077 | 0.127 | 0.089 |
| copy | 0.243 | 0.000 | 0.003 | 0.014 | 0.263 | 0.075 | 0.154 | **0.256** |
| both | 0.208 | 0.000 | 0.003 | 0.015 | 0.266 | 0.080 | 0.143 | **0.256** |

`freq_coverage` reports 122,650 covered of 122,650: the buckets now tile the axis exactly.

Three readings that matter for the report:

1. **The 0–2 bucket is the rare mass, and its accuracy is a merged-class accuracy.** Every word seen
   fewer than three times in training collapses into `<unk>`, so 0.208–0.268 is the model's success
   at saying "a rare word comes next", not at naming it. Under the previous `freq 1–5` definition
   these 2,029 targets (1.65 % of the test set) were dropped silently, which is why the old column
   printed 0.000. The sum check is the evidence: old buckets covered 120,621 of 122,650.
2. **`freq 3–5` is the genuine rare in-vocabulary band and it is still ≈ 0.** A word seen three to
   five times in 983 K training tokens is not learnable at this scale, whatever the architecture.
3. **The `late mention` jump for `copy` and `both` is the pointer mechanism working as designed**,
   not evidence of long-range competence: the target was already in the last three context slots.
   `proper noun` (n = 729) is now collected from the training slice only.

### 3.3 Copy module diagnostics

| Variant | OOV-copy n | top-1 | top-5 | mean `p_gen` | copy attention entropy |
|---|---:|---:|---:|---:|---:|
| copy | 1,187 | 9.0 % | 30.4 % | 0.892 | 1.566 |
| both | 1,187 | 7.2 % | 25.5 % | 0.885 | 1.622 |

`p_gen ≈ 0.89` means roughly nine tenths of the mass still comes from the vocabulary head, and
`both` is worse than `copy` alone on this subset. See `../code/agent.md` D6 for the arithmetic that
explains the gate staying high.

### 3.4 Generation

| Variant | distinct-1 | repeated-4-gram | `<unk>` rate | continuation length |
|---|---:|---:|---:|---:|
| basic | 0.7500 | 0.0000 | 0.0000 | 40 |
| attn | 0.6875 | 0.0135 | 0.0000 | 40 |
| copy | 0.6500 | 0.0000 | 0.0000 | 40 |
| both | 0.6500 | 0.0135 | 0.0000 | 40 |

Two prompts per variant, regenerated after the padding fix (D4): the window is the real prompt, not
a PAD-padded one. This measurably changed the output — under the old padded input the `both` model
continued "the old child is a mere truth of his age . the"; it now continues
"mr . weston has been talking of his own . \" \" oh , it is all the matter , \" said emma ; …".
Still illustrations rather than evidence: two prompts cannot support a quality claim.

### 3.7 Diagnostics that needed no retraining (2026-11-25)

`code/probe_readout.py` → `readout_probe.json`. Two probes over the same Test-ID windows.

**Context truncation** — feed the last k tokens of each 32-token window to the same weights, same
targets. WORD-target perplexity:

| k | basic | attn | copy | both |
|---:|---:|---:|---:|---:|
| 4 | **1233.26** | 164.27 | 169.53 | 169.56 |
| 8 | 211.53 | 141.53 | 145.34 | 143.15 |
| 16 | 135.51 | 129.45 | 132.51 | 128.53 |
| 32 | 130.22 | 125.04 | 127.67 | 122.81 |

Read the table for the shape, not the absolute values (short inputs are a length regime no model
trained on). Three facts: (a) `basic` loses 7.5× at k = 4 while `attn` loses only 31 %, so the
attention readout is length-invariant and the raw final state is not; (b) doubling 16 → 32 buys
3.4–4.0 % perplexity, i.e. the effective context is about 16 tokens (~13 words), and the second
half of what the proposal calls "24 words of context" is mostly redundant; (c) the gain from
8 → 16 is 36 %, so the useful signal is concentrated in the last ~13 words.

**Readout statistics** — entropy normalised by the uniform entropy of the window, plus peak weight:

| Variant | lexical entropy/uniform | lexical peak | contextual entropy/uniform | contextual peak | fusion gate |
|---|---:|---:|---:|---:|---:|
| attn | 0.9440 | 0.0937 | 0.9364 | 0.1095 | 0.8893 |
| both | 0.9595 | 0.0842 | 0.9397 | 0.1078 | 0.8941 |

Uniform over 32 keys would be 0.0313. An entropy ratio of 0.94 means the head spreads mass over
roughly 26 of 32 positions: it is close to mean pooling, not to selection. The gate then sends
0.89 of the fused vector to the lexical view, which is the more uniform one. **M1 as trained is
effectively a gated mean-pool of embeddings, added to the LSTM state by a residual connection** —
that is what explains a 4 % perplexity gain with no change in top-1.

**Copy head** — `copy_attention` entropy/uniform 0.4259 (`copy`) and 0.4480 (`both`), peak
0.5208 / 0.4951, while `p_generate` sits at 0.8826 / 0.8764. The pointer itself is sharp and
localised; the gate refuses to use it.

### 3.8 Combined `attn+morph` run and α scan conclusions

Seed 42, `train_morph.py --variant m2 --readout attn` (epochs 22, patience 8, best epoch 11,
runtime 2,388.1 s; `morph_readout=attn`). Headline WORD-target metrics:

| Variant | Parameters | Test-ID ppl | Test-ID top-1 | Test-ID top-5 | Test-OOD ppl | Test-OOD top-1 | Test-OOD top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `basic` | 5,011,840 | 130.22 | 16.76 % | 37.82 % | 147.11 | 16.77 % | 37.21 % |
| `attn` | 5,604,608 | 125.04 | 17.21 % | 38.39 % | 138.66 | 16.95 % | 37.37 % |
| `m2` morph flat | 7,251,527 | 127.23 | 17.10 % | 38.19 % | 146.75 | 16.98 % | 37.27 % |
| `attn+morph` | 7,844,295 | 127.77 | 17.29 % | 38.43 % | 145.61 | 16.91 % | 37.23 % |

**Negative result.** The combined checkpoint does not beat either single module on Test-ID: its
WORD perplexity 127.77 is 2.18 % worse than `attn` (125.04) and 0.42 % worse than the morph flat
head (127.23); its top-1 0.1729 clears `attn` (0.1721) by only 0.0008. On Test-OOD the combination
improves on morph flat (145.61 vs 146.75) but stays well behind `attn` (138.66). Parameter count
rises 2,832,455 over `basic`, a 56.52 % increase, with no corresponding headline gain.

**α interpolation scan** (`results/combined_alpha_scan.json`; blend `p = α·p_flat + (1−α)·p_composed`,
`α = 1` = flat, `α = 0` = composed; chosen on validation word-target NLL only):

| α | val word NLL | Test-ID word ppl | Test-ID OOV ppl | Test-OOD word ppl | Test-OOD OOV ppl |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 6.1396 | 469.19 | 81.95 | 472.83 | 142.09 |
| 0.25 | 5.1947 | 180.39 | 70.33 | 200.26 | 120.87 |
| 0.50 | 5.0267 | 152.64 | 62.21 | 171.04 | 105.95 |
| 0.75 | 4.9135 | 136.41 | 56.18 | 153.84 | 94.84 |
| 1.00 | **4.8466** | **127.77** | **51.64** | **145.29** | **86.32** |

Validation word NLL decreases monotonically across the grid; the scan selects `α = 1.0`, and `α = 1`
is also best on every reported test bucket (Test-ID word and OOV, Test-OOD word and OOV). The
self-check `alpha_equals_one_is_flat = true` confirms `α = 1` reproduces the retained flat
evaluation of the same checkpoint. The legacy regression
(`results/legacy_m2_flat_selfcheck_alpha_scan.json`, shipped morph `m2.pt`) repeats the same result:
it also selects `α = 1.0` (val word NLL 4.8462) and reproduces its retained flat eval.

**Decode-path conclusion:** the flat head is the default and only recommended decode path. The
composed distribution and any α ≠ 1 blend are diagnostic outputs; they are not shipped decoders.
Per-α scan perplexities are scan-side recomputations (e.g. Test-OOD word 145.29 vs retained flat
145.6076 in `m2_eval.json`); headline numbers quote the retained evaluation.

### 3.8.1 Partial seed replication (basic n=3, combo n=2)

The planned full multi-seed study was cancelled by the scope decision; only the partial set below
was completed, all on the post-fix code after `c6b29cc`. This is **partial replication**, not a
complete seed study, and no mean ± std claim is made. Words-only Test-ID / Test-OOD perplexity,
top-1, top-5:

| Variant | Seed | Test-ID ppl | Test-ID top-1 | Test-ID top-5 | Test-OOD ppl | Test-OOD top-1 | Test-OOD top-5 | Source JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `basic` | 42 | 130.2244 | 0.1676 | 0.3782 | 147.1123 | 0.1677 | 0.3721 | `results/basic_seed42_rerun/basic_metrics.json` |
| `basic` | 43 | 131.7863 | 0.1690 | 0.3800 | 151.2409 | 0.1677 | 0.3718 | `results/basic_seed43/basic_metrics.json` |
| `basic` | 44 | 132.5369 | 0.1669 | 0.3785 | 150.3860 | 0.1663 | 0.3687 | `results/basic_seed44/basic_metrics.json` |
| `attn+morph` | 42 | 127.7670 | 0.1729 | 0.3843 | 145.6076 | 0.1691 | 0.3723 | `results/m2_eval.json` |
| `attn+morph` | 43 | 126.4080 | 0.1737 | 0.3842 | 143.3355 | 0.1707 | 0.3735 | `results/seed43/m2_eval.json` |

Observed intervals: basic top-1 0.1669–0.1690; combo top-1 0.1729–0.1737, above the basic interval.
Combo perplexity 126.41–127.77 is still worse than the `attn` single module 125.0361, so the "two
modules do not stack" conclusion holds on the 2 completed combo seeds. The combo seed-44 attempt was
interrupted with no checkpoint or results (TRAIN-09 / TRAIN-10 / TRAIN-11, ledger EVAL-18). The
defective pre-fix seed-43 figures (224.1269 / 217.3217) are archived under
`basic_seed43_invalid_earlystop/`, marked `SUPERSEDED -> TRAIN-04`, and are not seed evidence.

Thermal records for these wrapper-era runs: `TRAIN-06.thermal.json`, `TRAIN-07.thermal.json`,
`TRAIN-08.thermal.json` under `runs/tests/logs/`; temperature and power fields there are tagged
`in-run` or `idle` per ledger §1 rule 10.

---

## 4. File contents

**`{variant}_metrics.json`** — `variant`, `config` (full `Config.to_dict()`), `parameters`,
`best_val_loss`, `test_id`, `test_ood`, `copy_oov`, `copy_diagnostics`, `generation`,
`generation_examples`, `data` (the corpus stats embedded at run time). Each of `test_id` / `test_ood`
holds `n`, `loss`, `perplexity`, `top1`, `top5`, `subsets` (nine accumulators) and
`mention_positions`.

**`{variant}_history.json`** — one record per epoch: `epoch`, `train_loss`, `val_loss`, `val_ppl`,
`seconds`.

**`{variant}.pt`** — `model_state_dict`, `config`, `variant`, `vocab_itos`, `vocab_stoi`,
`token_counts`, `proper_noun_ids`, `stats`, `history`, `metrics`. Self-contained: `predict.py` needs
nothing else.

**`run_full.log`** — per-200-batch loss prints, per-epoch summaries, early-stop messages, the
`[Result]` lines and the four-variant comparison table at the end.

---

## 5. Reproduce

```powershell
Set-Location "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

# corpus statistics and baselines (writes data_inspection.json)
& $py inspect_data.py --results-dir ..\runs\2026-11-24-four-variant\results

# all four variants (~1 h on the 4080)
& $py run_experiments.py `
    --output-dir ..\runs\2026-11-24-four-variant\checkpoints `
    --results-dir ..\runs\2026-11-24-four-variant\results

& $py report_metrics.py --results-dir ..\runs\2026-11-24-four-variant\results
```

Reproduction is not bit-exact across GPUs, but seeding is complete (`random`, `numpy`, `torch`,
cudnn deterministic) and the batch order is identical for all four variants.

---

## 6. Caveats — read before quoting any number

1. **One seed.** `basic` and `both` differ by 0.52 points of WORD top-1 and 7.4 perplexity points.
   The perplexity gap is probably real; the accuracy gap is probably noise. Until §7 item 1 is done,
   no module claim may be phrased as "improves accuracy".
2. **The `config` block inside each metrics JSON records pre-reorganisation relative paths**
   (`"."`, `"checkpoints"`, `"results"`). That is provenance, not a broken reference; do not rewrite it.
3. **`data_inspection_context24_legacy.json` is a superseded measurement.** Every table in `../report/`
   must cite the 32-token file.
4. **The subset tables were re-measured on 2026-11-25.** Overall perplexity and top-1 are unchanged
   (they never depended on the broken buckets), but the frequency columns, the proper-noun column
   and the generation samples are new. The previous files are in `results/_pre_fix/`; the metrics
   JSON also carries `reevaluated_from`, so a stale copy is identifiable. Effective corpus-level
   proper-noun count: 1,016 types, 363 in vocabulary (was 1,121 / 369).
5. **`smoke/` is disposable.** Its metrics come from a 1-epoch, 20 K-token subset and must never be
   compared with the four-variant numbers.
6. **`both` is not proof of module cooperation.** In the current code the copy head never sees the
   attention readout (v0 M1; D3), so `both` currently measures "two modules plus 18 % more
   parameters". Recall `both` means attn+copy only — it never denotes the `attn+morph` model.
7. **Partial seed replication only.** The combo negative result in §3.8 rests on 2 combo seeds
   (42, 43); basic has 3 seeds (42, 43, 44). The planned full multi-seed study was cancelled by the
   scope decision (EVAL-18); report this as partial replication, not as a seed-robust claim, and do
   not quote a mean ± std.

---

## 7. Next work, in order

| # | Task | Cost | Needs retraining |
|---|---|---|---|
| 1 | ~~3 seeds for the headline variants, report mean ± std~~ **cancelled by the scope decision**; partial replication recorded (basic n=3, combo n=2, §3.8.1 / EVAL-18) | cancelled | yes |
| 2 | Weight tying as part of `basic`, applied to all variants | ≈ 1 h | yes |
| 3 | Small Transformer control row (d128 / 4 heads / 2 layers / FFN 512 / tied) | ≈ 30 min | yes |
| 4 | Re-run `both` with `--copy-readout` so the attention readout feeds the copy head | ≈ 1 h | yes |
| 5 | ~~`attn+morph` combined configuration~~ done 2026-11-26, seed 42 (§3.8) | done | yes |
| 6 | ~~α interpolation scan~~ done 2026-11-26; `α = 1.0` selected, flat head kept (§3.8) | done | no |

Done on 2026-11-25 without retraining: bucket tiling (D1), proper-noun slice collection (D2),
unpadded generation (D4), `early_stop_metric` default (D5) — the last one takes effect only in the
next run. All existing checkpoints were re-measured with `re_evaluate.py`.

After any of these, create `runs/<new>/`, then update `CANONICAL_RUN` in
`../code/nwlm/config.py` only if the new run supersedes the old one for **every** headline number.

---

## Test ledger specification

The ledger lives in `runs/tests/TEST_LOG.md`; this section states the rules it enforces. The ledger
file itself is appended to by the execution stages — this document only specifies the format.

1. One row per test. Never delete or rewrite a written row; a superseded test gets a new row marked
   `SUPERSEDED` in the verdict column, pointing at the replacement id.
2. Id format `<AREA>-<NN>`; `AREA` is one of `DIAG`, `DATA`, `MODEL`, `EVAL`, `TRAIN`, `D`,
   `THERMAL`. Ids are never reused.
3. `Command` is the complete copy-pasteable command, including the absolute interpreter path and
   every argument; no abbreviations, no "see above".
4. `Input` names the consumed file(s) or artifact(s) by repository-relative path.
5. `Expected` states the numeric or structural value; ranges and tolerances are stated explicitly.
6. `Actual` is copied from the raw log, not retyped from memory.
7. `Verdict` is exactly one of `PASS`, `FAIL`, `SUPERSEDED`. A `FAIL` row stays in the ledger and
   is reported as a negative result instead of being fixed silently.
8. Raw stdout of each run is saved under `runs/tests/logs/` and committed next to the row that cites
   it.
9. `Commit` records `git rev-parse --short HEAD` at the moment the test ran, with `+dirty` appended
   when the working tree was dirty. The stage commit that ships the code under test is recorded in
   the ledger's stage-commit table, which the orchestrator fills.

## Run directory layout

The morphology workstream writes under `runs/2026-11-26-morph/`; the full per-file inventory is §1.1.
Subdirectories:

| Subdirectory | Contents |
|---|---|
| `diagnostics/` | Re-measured corpus / vocabulary / punctuation baseline outputs: `corpus_vocab.json`, `vocab_composition.json`, `punct_word_split.json`, `reeval_regression.json` |
| `data/` | Lemma and form table JSONs: `lemma_vocab.json`, `surface_map.json`, `form_table.json`, `morph_stats.json`, `oov_analysis.json`, `form_mass_diff.json` |
| `checkpoints/` | `m2` dual-head checkpoint, `m1` control checkpoint; binaries are git-ignored |
| `results/` | Evaluation metrics, decoding outputs, comparison tables, plots for `m1` and `m2` |
| `logs/` | Training and evaluation stdout/stderr logs |
| `reeval/` | Non-destructive re-measurement of canonical checkpoints; never the canonical run's own results dir |

The `runs/2026-11-26-attn-morph/` tree is inventoried in §1.2. Naming follows the existing
convention `<YYYY-MM-DD>-<short-tag>/`, lowercase, hyphens.

## Provenance fields

Every metrics JSON written by a new run must carry these top-level provenance fields:

| Field | Meaning |
|---|---|
| `git_commit` | `git rev-parse --short HEAD` when the run started |
| `git_dirty` | `true` when the working tree was dirty, `false` otherwise |
| `python_version` | Interpreter version string from `sys.version` |
| `torch_version` | Installed torch version |
| `device` | Device used (`cuda` / `mps` / `cpu`) |
| `seed` | Seed passed to the training run |

These fields are collected by the existing `code/nwlm/provenance.py::collect_provenance(seed,
device)` helper; git failures degrade to `"unknown"` with a `git_available: false` flag rather than
raising. A metrics file missing these fields cannot be cited in a report. The canonical
2026-11-24 metrics pre-date this requirement and are not retro-fitted.

## Do not overwrite the canonical run

`runs/2026-11-24-four-variant/` is **read-only**. Its checkpoints, metrics JSONs, history, plots and
logs are the delivered baseline numbers. No new run, re-evaluation, audit or document regeneration
may write into it:

- `re_evaluate.py` and any measurement script must point `--results-dir` at a directory under
  `runs/2026-11-26-morph/` (typically `reeval/`), never at
  `2026-11-24-four-variant/results`.
- Checkpoints are never hand-edited; metric JSONs are never hand-edited.
- The `_pre_fix/` snapshot inside the canonical run is audit material and must stay in place.

## Git workflow

Full rules and the verified commit/tag table live in `../agent.md` §Git workflow. Zone-local notes:

- Call git by absolute path: `& "D:\Desktop\作业\Git\cmd\git.exe"`. `git` is not on `PATH`; the
  registry-era `D:\作业\Git` path is stale and must not be used.
- Remote `origin` is the private HTTPS repository
  `https://github.com/bumeidai100110/COMP3057_NextWordProject.git`, authenticated through the
  bundled Git Credential Manager (helper registered once by the orchestrator before first push).
- Existing commits: `322dd05` v0-baseline, `8a48d15` v1-diagnostics, `11c3709` v2-morph-data,
  `d3ba56e` v3-model, `0dd5efa` intermediate eval, `c6b29cc` defect fix, `7390106` v4-eval.
  `v5-final` will be cut on the document-final commit; resolve it with `git rev-parse
  v5-final^{commit}` once tagged; do not invent its hash.
- `*.pt` / `*.pth` / `*.ckpt`, `__pycache__/`, `*.pyc` and Office lock files are git-ignored; run
  directories commit readable artifacts (JSON, logs, plots) only. Inspect with `git status --short` /
  `git diff --stat`; never `git reset --hard`. The orchestrator performs commits, tags and pushes.

## Test commands for this zone

Commands below are non-destructive: they read the canonical run and write only under
`runs/2026-11-26-morph/`.

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

# read-only summary of the canonical baseline
& $py report_metrics.py --results-dir ..\runs\2026-11-24-four-variant\results

# non-destructive re-measurement of canonical checkpoints into the morph reeval dir
& $py re_evaluate.py `
    --checkpoint-dir ..\runs\2026-11-24-four-variant\checkpoints `
    --results-dir ..\runs\2026-11-26-morph\reeval `
    --variants basic attn copy both

# morphology two variants
& $py train_morph.py --variant m1 --verbose --epochs 30 --patience 4
& $py train_morph.py --variant m2 --verbose --epochs 30 --patience 4
& $py evaluate_morph.py --variant m1 --splits both --verbose
& $py evaluate_morph.py --variant m2 --splits both --verbose

# combined attn+morph run and alpha interpolation scan
& $py train_morph.py --variant m2 --readout attn --verbose --epochs 22 --patience 8
& $py alpha_scan.py --checkpoint ..\runs\2026-11-26-attn-morph\checkpoints\m2.pt `
    --results-dir ..\runs\2026-11-26-attn-morph\results --label combined

# ledger and log directory check (read-only)
Get-ChildItem ..\runs\tests -Recurse
```

- Expected artifacts: `report_metrics.py` prints the four-variant table; `re_evaluate.py` writes
  `{variant}_metrics.json` under `runs/2026-11-26-morph/reeval/`; morph train/eval write under
  `runs/2026-11-26-morph/`; the combo run and scan write under `runs/2026-11-26-attn-morph/`; raw
  stdout is copied to `runs/tests/logs/` for the ledger row.
- Closed: the report-number checker (`EVAL-16`) and the document-consistency checker (`EVAL-17`) both
  ran against the frozen documents and exited 0 (8/8 consistency checks, zero forbidden figures).
  Multi-seed headline runs were cancelled by the scope decision (`EVAL-18`; partial replication
  basic n=3, combo n=2, §3.8.1).
- Ledger: record under the matching stage section in `runs/tests/TEST_LOG.md`. Status is
  `planned` / `see runs/tests/TEST_LOG.md` until the row exists; no test is claimed passed.

## 8. Changelog

| Date | Change |
|---|---|
| 2026-11-24 | Canonical run produced: four variants, one seed, full evaluation block |
| 2026-11-25 | `runs/` created; `checkpoints/` and `results/` moved into `2026-11-24-four-variant/`; `run_full.log` moved with them; smoke artefacts quarantined in `runs/smoke/` |
| 2026-11-25 | Re-evaluated all four checkpoints after the metric fix (D1/D2/D4): sections 3.2 and 3.4 rewritten with new numbers; old measurements preserved in `results/_pre_fix/`; corpus-level proper-noun count 1,121 → 1,016 |
| 2026-11-25 | Test ledger specification, M2 run directory layout, provenance fields, canonical-run read-only rule, Git workflow and zone test commands added |
| 2026-11-26 | Morph run expanded into a per-file inventory (§1.1) with the attn-morph placeholder (§1.2); WORD perplexity deltas recomputed from metrics JSON; Git facts aligned with root; morph train/eval commands and second-pass placeholders added |
| 2026-11-26 | `2026-11-26-attn-morph/` placeholder replaced by the real tree (§1.2); §3.8 adds the four-cell `basic` / `attn` / `m2` flat / `attn+morph` headline table, the α grid and the flat-head default conclusion; §7 items 5–6 marked done; combo single-seed caveat added |
| 2026-11-26 | Finalization: §1.2 tree reconciled to disk (seed cohorts, `_partial` and `invalid_earlystop` archived dirs); §3.8.1 records the partial seed replication (basic n=3, combo n=2) and its scope limit; caveat 7 and §7 item 1 reflect the cancelled full seed study; Git facts aligned to `c6b29cc` and `v4-eval` `7390106`; checkers closed |
| 2026-11-26 | Document freeze: `v5-final` cut on this commit; `EVAL-16` / `EVAL-17` verdicts recorded; ledger commit column closed with the archive-commit convention; interrupted seed-44 runs marked `CANCELLED` rather than `FAIL` |
