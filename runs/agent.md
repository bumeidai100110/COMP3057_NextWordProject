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
| `2026-11-24-four-variant/` | **canonical** | 4 checkpoints, full metrics, history, plots, training log | every number in the report comes from here |
| `smoke/` | disposable | 1 checkpoint, 1 metrics file | one-epoch sanity run from 2026-11-24; never quote it |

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
| Context length | **32 tokens** (mean 26.67 words per window, p5 = 22) |
| Embedding / hidden | 128 / 256, 2 LSTM layers, inter-layer dropout 0.3 |
| Optimiser | AdamW, lr 5e-4, weight decay 1e-4, grad clip 5.0, batch 128 |
| Schedule | up to 30 epochs, early stopping patience 4 on validation loss, best state restored |
| Seed | 42 (single seed — see §6) |
| Parameters | basic 5,011,840 · attn 5,604,608 · copy 5,307,521 · both 5,900,289 |
| Best validation loss (nats) | basic 4.4053 · attn 4.3565 · copy 4.3715 · both 4.3372 |
| Cost | ≈ 49 s/epoch for `basic`, ≈ 74 s/epoch for `attn`; all four early-stopped around epoch 15 |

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

Relative to `basic`: M1 gives −4.1 % WORD perplexity on Test-ID and −5.8 % on Test-OOD; M2 gives
−2.9 % / −7.4 %; both give −6.1 % / −10.2 %. Top-1 moves by +0.01 to +0.52 points, i.e. at or below
plausible seed variance.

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
   M1 readout (D3), so `both` currently measures "two modules plus 18 % more parameters".

---

## 7. Next work, in order

| # | Task | Cost | Needs retraining |
|---|---|---|---|
| 1 | 3 seeds for `basic` and `both` (optionally all four), report mean ± std | ≈ 1 h | yes |
| 2 | Weight tying as part of `basic`, applied to all variants | ≈ 1 h | yes |
| 3 | Small Transformer control row (d128 / 4 heads / 2 layers / FFN 512 / tied) | ≈ 30 min | yes |
| 4 | Re-run `both` with `--copy-readout` so M1 actually feeds the copy head | ≈ 1 h | yes |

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
2. Id format `<AREA>-<NN>`; `AREA` is one of `DIAG`, `DATA`, `MODEL`, `EVAL`. Ids are never reused.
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

The M2 workstream writes under `runs/2026-11-26-morph/`. The `diagnostics/` outputs below are
already present from the `v1-diagnostics` stage; `data/`, `checkpoints/`, `results/`, `logs/` are
created by their owning stages, and `reeval/` holds non-destructive re-measurement. Subdirectories:

| Subdirectory | Contents |
|---|---|
| `diagnostics/` | Re-measured corpus / vocabulary / punctuation / OOV baseline outputs: `corpus_vocab.json`, `vocab_composition.json` (written by `code/tools/build_corpus_diagnostics.py`) |
| `data/` | Lemma and form table JSONs: `lemma_vocab.json`, `surface_map.json`, `form_table.json`, `morph_stats.json`, `oov_analysis.json` |
| `checkpoints/` | M2 dual-head checkpoint, M1 control checkpoint; binaries are git-ignored |
| `results/` | Evaluation metrics, decoding outputs, comparison tables, plots for the M2 model |
| `logs/` | Training and evaluation stdout/stderr logs |
| `reeval/` | Non-destructive re-measurement of canonical checkpoints; never the canonical run's own results dir |

Naming follows the existing convention `<YYYY-MM-DD>-<short-tag>/`, lowercase, hyphens.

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

- Single `main` branch, linear history; one commit per verifiable stage plus an annotated tag
  (`v1-diagnostics`, `v2-morph-data`, `v3-model`, `v4-eval`).
- Commit messages English, subject ≤ 50 characters.
- `*.pt` / `*.pth` / `*.ckpt` and Office lock files are ignored by `.gitignore`; run directories
  commit readable artifacts (JSON, logs, plots) only.
- No push: no remote is configured. Inspect with `git status` / `git diff --stat`; do not use
  `git reset --hard`. The orchestrator performs commits and tags.

## Test commands for this zone

Commands below are non-destructive: they read the canonical run and write only under
`runs/2026-11-26-morph/`.

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

# read-only summary of the canonical baseline
& $py report_metrics.py --results-dir ..\runs\2026-11-24-four-variant\results

# non-destructive re-measurement of canonical checkpoints into the M2 reeval dir
& $py re_evaluate.py `
    --checkpoint-dir ..\runs\2026-11-24-four-variant\checkpoints `
    --results-dir ..\runs\2026-11-26-morph\reeval

# ledger and log directory check (read-only)
Get-ChildItem ..\runs\tests -Recurse
```

- Expected artifacts: `report_metrics.py` prints the four-variant table; `re_evaluate.py` writes
  `{variant}_metrics.json` under `runs/2026-11-26-morph/reeval/`; raw stdout is copied to
  `runs/tests/logs/` for the ledger row.
- Ledger: record under the matching stage section in `runs/tests/TEST_LOG.md`. Status is
  `planned` / `see runs/tests/TEST_LOG.md` until the row exists; no test is claimed passed.

## 8. Changelog

| Date | Change |
|---|---|
| 2026-11-24 | Canonical run produced: four variants, one seed, full evaluation block |
| 2026-11-25 | `runs/` created; `checkpoints/` and `results/` moved into `2026-11-24-four-variant/`; `run_full.log` moved with them; smoke artefacts quarantined in `runs/smoke/` |
| 2026-11-25 | Re-evaluated all four checkpoints after the metric fix (D1/D2/D4): sections 3.2 and 3.4 rewritten with new numbers; old measurements preserved in `results/_pre_fix/`; corpus-level proper-noun count 1,121 → 1,016 |
| 2026-11-25 | Test ledger specification, M2 run directory layout, provenance fields, canonical-run read-only rule, Git workflow and zone test commands added |
