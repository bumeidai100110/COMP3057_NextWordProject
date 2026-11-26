# agent.md — Code Zone

**Path:** `code/`
**Owner:** code agent
**Last updated:** 2026-11-25

Read `../agent.md` first. This file is the complete map of the implementation: layout, dependency
graph, every public entry point, the tensor flow, path conventions, and the defects that anyone
editing this code must know about.

---

## 1. Layout

```text
code/
├── nwlm/                 the package (no CLI code inside)
│   ├── __init__.py       re-exports BOOKS, TRAIN_BOOKS, TEST_BOOKS, Config
│   ├── config.py         path anchors, book registry, Config dataclass
│   ├── data.py           download, clean, tokenise, split, vocabulary, datasets
│   ├── models.py         LSTM + v0 attention readout + v0 copy head
│   ├── baselines.py      smoothed unigram, Jelinek-Mercer bigram
│   ├── evaluation.py     metrics, subsets, copy diagnostics, generation stats
│   ├── generation.py     checkpoint loading, top-5 prediction, autoregressive sampling
│   ├── training.py       variant dispatch, training loop, post-training evaluation
│   ├── morphology.py     inflectional rule engine, irregular table, candidate lemmas
│   ├── morph_data.py      lemma / form table construction and consistency validation
│   ├── morph_model.py     m1 family control and m2 dual-head model
│   ├── morph_decode.py    lemma x form candidate combination, surface lookup, ranking
│   ├── provenance.py      environment snapshot attached to every metrics JSON
│   └── utils.py          seeding, device, JSON, parameter count, plotting
├── train.py              train one v0 variant or all variants
├── run_experiments.py    baselines + all variants + summary.json
├── inspect_data.py       corpus statistics + baselines -> data_inspection.json
├── predict.py            top-5 and generation demo from a checkpoint
├── re_evaluate.py        re-measure saved checkpoints without retraining
├── probe_readout.py      context-truncation and attention-entropy diagnostics, no training
├── report_metrics.py     four-variant comparison table (no torch needed)
├── build_morph_data.py    build lemma / form table JSONs under morph/data/
├── train_morph.py        train m1 family control or m2 dual head (warm start)
├── evaluate_morph.py     evaluate m1 / m2 on both splits
├── evaluate_decode.py    decode forensics: assembly shares, per-form outcomes, edge cases
├── diagnostics_stage4.py stage-4 morph diagnostics over the checkpoint
├── alpha_scan.py         evaluation-time α interpolation scan over an m2 checkpoint
└── tools/                standalone audits; must run without torch, never import nwlm
    ├── _paths.py         __file__-derived DATA/BOOKS/CANDIDATES anchors + book_path()
    ├── audit_corpus.py   token composition, words per window, punctuation targets
    ├── audit_proper_nouns.py  precision of the proper-noun rule
    ├── verify_corpus_additions.py  integrity check of candidate books
    ├── expand_corpus.py  measured effect of adding the six candidates
    ├── build_corpus_diagnostics.py  corpus / vocabulary / punctuation baseline JSONs
    ├── build_punct_split.py  punctuation vs word target split evidence
    ├── build_reeval_regression.py  re-evaluation regression vs canonical metrics
    ├── build_comparison.py  three-way basic / m1 / m2 comparison artifact
    ├── verify_stage3_artifacts.py  stage-3 artifact self-check
    ├── verify_stage4_artifacts.py  stage-4 artifact self-check
    ├── gpu_thermal_log.py  thermal sidecar: wraps a training subprocess, samples the whole run, passes the exit code through
    ├── verify_report_numbers.py  report-number checker: every prose decimal traces to a runs JSON
    └── verify_doc_consistency.py  cross-document consistency: naming, git facts, retired OOV figures, tag coverage
```

The split is deliberate: `nwlm/` holds logic and never parses arguments; every CLI is a thin
`argparse` shell that builds a `Config` and calls one package function. Adding a flag means editing
one CLI, never the package.

### 1.1 Variant and module naming

The full rule lives in `../agent.md` §2.7. Code-side summary:

- The three label sets are: the frozen proposal (Module 1 / Module 2), the v0 baseline
  (`models.py`: attention readout = v0 M1, copy head = v0 M2), and the morphology round
  (`morph_model.py`: `m1` family control, `m2` dual head).
- Formal result tables use the neutral names `basic` / `attn` / `copy` / `both` / `m1` / `m2` /
  `attn+morph`.
- `both` is the v0 attn+copy combination only. The future attention-on-dual-head model is
  `attn+morph`; do not reuse `both` for it.
- `VARIANT_FLAGS` in `training.py` and the morph `--variant` choices (`m1`, `m2`) are the single
  source of the CLI names; documentation must match these choices exactly.

---

## 2. Dependency graph

No cycles. `config.py` is the only leaf (stdlib + `pathlib` only), and `tools/` is fully detached
from the package so audits run on any interpreter, including one without torch.

```text
config.py ──────────────────────────────┐
   ↑                                    │
data.py ──────────────┐                 │
   ↑                  │                 │
models.py ────────────┼─────────────────┤
   ↑                  │                 │
baselines.py ─────────┘                 │
   ↑                                    │
evaluation.py ────────┘                 │
   ↑                                    │
generation.py ──────────────────────────┤
   ↑                                    │
training.py ────────────────────────────┘
   ↑
utils.py  (numpy, torch, matplotlib lazily)

CLIs: train.py        -> config, data, training, utils
      run_experiments.py -> baselines, config, data, training, utils
      inspect_data.py -> baselines, config, data, utils
      predict.py      -> config (CANONICAL_RUN), generation, utils
      report_metrics.py -> config (CANONICAL_RUN) + json      [no torch]
      tools/*         -> _paths only                          [no torch, no nwlm]
```

| Module | Imports from the package | Exports |
|---|---|---|
| `config.py` | — | `PROJECT_ROOT`, `BOOKS_DIR`, `CANDIDATES_DIR`, `RUNS_DIR`, `CANONICAL_RUN`, `DEFAULT_CHECKPOINT_DIR`, `DEFAULT_RESULTS_DIR`, `Book`, `BOOKS`, `TRAIN_BOOKS`, `TEST_BOOKS`, `BOOK_BY_ID`, `Config` |
| `data.py` | `config` | `PAD_ID` (0), `UNK_ID` (1), `PUNCT_TOKENS`, `Segment`, `DataBundle`, `Vocabulary`, `clean_gutenberg_text`, `tokenize`, `tokenize_with_proper_flags`, `punctuation_ids`, `prepare_data`, `NextWordDataset`, `make_loader`, `download_books` |
| `models.py` | `config`, `data.PAD_ID` | `DualViewAttentionReadout`, `CopyHead`, `LSTMLanguageModel`, `build_model` |
| `baselines.py` | `data.PAD_ID`, `data.Segment` | `SmoothedUnigram`, `InterpolatedBigram`, `build_baselines`, `evaluate_baselines` |
| `evaluation.py` | `data.UNK_ID` | `Accumulator`, `evaluate_model`, `evaluate_copy_oov`, `evaluate_mention_positions`, `copy_diagnostics`, `generation_metrics` |
| `generation.py` | `config`, `data`, `models` | `load_checkpoint`, `encode_prompt`, `predict_top5`, `generate_text` |
| `training.py` | `data`, `evaluation`, `generation`, `models`, `utils` | `VARIANT_FLAGS`, `apply_variant`, `train_variant`, `run_all_variants` |
| `utils.py` | — | `set_seed`, `get_device`, `ensure_dir`, `save_json`, `load_json`, `count_parameters`, `format_seconds`, `plot_training_history`, `plot_comparison` |

---

## 3. Module reference

### 3.1 `config.py`

- `PROJECT_ROOT = Path(__file__).resolve().parents[2]` — the repository root, derived from the file
  location, so **no command depends on the working directory**. Everything else hangs off it:
  `DATA_DIR`, `BOOKS_DIR`, `CANDIDATES_DIR`, `RUNS_DIR`, `CANONICAL_RUN`.
- `Book(book_id, title, author, role)` — frozen dataclass; `filename` → `pg<id>.txt`;
  `download_url` → gutenberg cache URL; `page_url`.
- `BOOKS` — the 10 primary books (8 `train`, 2 `test`). `TRAIN_BOOKS` / `TEST_BOOKS` / `BOOK_BY_ID`
  are derived tuples/dicts. **Adding a book means editing `BOOKS`, which changes the corpus and
  invalidates all results** (see `../data/agent.md` §6).
- `Config` — one dataclass holding everything: paths, `context_len=32`, `min_freq=3`,
  `embed_dim=128`, `hidden_dim=256`, `num_layers=2`, `dropout=0.3`, `attention_heads=4`,
  `batch_size=128`, `lr=5e-4`, `weight_decay=1e-4`, `epochs=30`, `patience=4`, `grad_clip=5.0`,
  `seed=42`, generation settings, the two module switches, and the smoke-test limits.
  `variant_name` maps the two switches to `basic` / `attn` / `copy` / `both`; `to_dict` / `from_dict`
  make it checkpoint-round-trippable.
  Two fields control the fixed behaviours: `early_stop_metric` (`"word"` by default, `"all"` to
  reproduce the 2026-11-24 run) and `copy_reads_readout` (`False` by default, so the canonical
  `both` checkpoint still runs the published path).

### 3.2 `data.py`

- `clean_gutenberg_text(raw)` — strips the START/END markers, removes `[Illustration: …]`,
  maps curly quotes / en-dash / em-dash / ellipsis to ASCII, collapses spaces and blank lines.
- `tokenize(text)` — `TOKEN_RE.findall` then lower-case. The regex keeps punctuation **as tokens**:
  `[a-z]+(?:'[a-z]+)? | \d+ | [.,!?;:'"()\-]`. Punctuation is 16.59 % of training-stream tokens
  (163,068 / 983,219, `corpus_vocab.json`); the audit tool's corpus-wide figure over all ten books
  is 16.65 %.
- `Vocabulary(tokens, min_freq)` — `itos = ["<pad>", "<unk>"] + kept`, `stoi`, `vocab_size`,
  and `token_counts` (a per-id frequency tensor used by the evaluation buckets). `<unk>` keeps
  count 0, which is why the buckets must treat count 0 as the rare band rather than skip it (D1).
- `punctuation_ids(vocab)` — ids of the tokens in `PUNCT_TOKENS`, used to separate ALL from WORD.
- `_collect_proper_nouns(data_dir)` — types capitalised in ≥ 90 % of occurrences, collected from
  **the first 80 % of each training book only**, so validation and Test-ID windows cannot leak
  capitalisation evidence (D2).
- `_build_segments(cfg, data_dir)` — per training book: contiguous 80 / 10 / 10 split into
  train / val / Test-ID segments; each test book becomes one Test-OOD segment.
- `prepare_data(cfg, download, verbose)` → `DataBundle(vocab, train/val/test_id/test_ood segments,
  proper_noun_ids, stats, token_counts)`.
- `NextWordDataset(segments, context_len, return_raw)` — index is `[(segment, start)]` for
  `start in range(len(ids) - context_len)`, so the final window's target is the segment's last
  token. Returns `(context, target)` or `(context, target, target_raw, context_raw, book_id)`.
- `make_loader(dataset, batch_size, shuffle, seed, pin_memory)` — a seeded `torch.Generator` makes
  the batch order identical across variants, which is what makes the ablation a controlled one.

### 3.3 `models.py`

- `LSTMLanguageModel.encode(context)` → `(token_embeddings, lstm_states, final_state)`.
  Every module downstream consumes this triple, so shapes are fixed once: `[B, T, E]`,
  `[B, T, H]`, `[B, H]`.
- `LSTMLanguageModel.forward_with_aux(context)` → `(log_probs, aux)`; `aux` carries attention
  weights, the M1 gate, and every copy-head intermediate. `forward` returns log-probs only.
- `DualViewAttentionReadout` — two `nn.MultiheadAttention` views whose query is a projection of
  `final_state`; lexical view attends over token embeddings (dim E), contextual view over LSTM
  states (dim H). An element-wise sigmoid gate of width H fuses them, then a residual + LayerNorm
  against `final_state`. `view` selects `both` / `lexical` / `contextual` for the M1 ablation.
- `CopyHead` — additive (Bahdanau-style) attention over the context, `p_gen` from
  `[final_state; copy_context; last_embedding]`, then `p = p_gen·p_vocab + (1−p_gen)·p_copy`
  where `p_copy` is scattered onto vocabulary ids by `scatter_add_` and renormalised.
- `build_model(vocab_size, cfg)` — instantiates the modules according to `use_attention` /
  `use_copy`.

### 3.4 `baselines.py`

- `SmoothedUnigram(token_counts, vocab_size, smoothing=0.1)` — add-0.1 smoothing, `top_ids` for
  prediction.
- `InterpolatedBigram(segments, vocab_size, unigram, lam=0.5, candidate_unigrams=200)` —
  Jelinek-Mercer interpolation to the unigram. Top-k is computed over observed successors unioned
  with the 200 most frequent unigram types, so no V × V matrix is materialised.
- `evaluate_baselines(segments, context_len, unigram, bigram, punct_ids)` — one pass produces
  both the ALL block and the `word` sub-block.

### 3.5 `evaluation.py`

- `Accumulator` — loss sum, count, top-1 and top-5 counters; `result()` renders loss, perplexity
  (capped at `exp(20)`), and both accuracies.
- `evaluate_model(model, loader, device, train_counts, proper_noun_ids, punct_ids)` — the main
  pass. Nine accumulators: overall, `word_target`, four frequency buckets, `proper_noun`,
  `oov_context`, `oov_target`.
- `evaluate_mention_positions` — early-mention (target in the first half of the context) versus
  late-mention (target in the last three positions) accuracy; a proxy for long-range retrieval.
- `evaluate_copy_oov` — builds a per-example extended vocabulary containing raw OOV context tokens
  and recomputes the rank of an OOV target under the mixture.
- `copy_diagnostics` — mean `p_gen`, mean peak copy attention, mean copy attention entropy over
  50 batches.
- `generation_metrics` — distinct-1/2, repeated-4-gram ratio, `unk`/`pad` rate.

### 3.6 `generation.py`

- `load_checkpoint(path, device)` → `(model, vocab, cfg, checkpoint)`; the checkpoint carries its
  own config, vocabulary and token counts, so loading never depends on current defaults.
- `encode_prompt(prompt, vocab, context_len)` — tokenises, truncates to the last 32 ids, and
  **does not pad** (D4): the returned window is exactly as long as the prompt, and an empty prompt
  raises `ValueError`. A short prompt is still a mild length shift relative to training windows,
  which the docstring states; priming with a long real prefix is the workaround (there is no
  prefix-augmentation training mode in the code).
- `predict_top5(...)` — one forward pass, `PAD`/`UNK` masked to `-inf`, top-k.
- `generate_text(...)` — 40-step autoregressive loop, window slides by one id, temperature on
  log-probs then top-k softmax then `multinomial`.

### 3.7 `training.py`

- `VARIANT_FLAGS` — `basic (F,F)`, `attn (T,F)`, `copy (F,T)`, `both (T,T)`.
- `apply_variant(cfg, variant)` — `dataclasses.replace` on the two switches.
- `train_variant(cfg, data, variant, verbose)` — build loaders, build model, AdamW, `NLLLoss`,
  loop with early stopping on the configured validation loss (`tracked_loss`: `val_word_loss`
  under the default `early_stop_metric="word"`, `val_loss` when `--early-stop-metric all`),
  restore the best state, then run the whole
  post-training evaluation block and write `checkpoints/<variant>.pt` + `results/<variant>_metrics.json`.
- `run_all_variants(...)` — loops the four variants, then writes `comparison.json` and two bar
  charts.

### 3.8 `utils.py`

Seeding (`random`, `numpy`, `torch`, cudnn deterministic), device selection (cuda → mps → cpu),
directory/JSON helpers, parameter counting, and matplotlib plotting with a lazy import so plotting
never blocks a run.

---

## 4. Tensor flow (B = 128, T = 32, V = 10,624, E = 128, H = 256)

| Step | Operation | Shape |
|---|---|---|
| input | `context` | `[B, T]` |
| embed | `Embedding(V, E, padding_idx=0)` | `[B, T, E]` |
| encode | `LSTM(E→H, 2 layers, inter-layer dropout 0.3)` | `[B, T, H]` |
| last state | `lstm_states[:, -1]` | `[B, H]` |
| M1 lexical | `Linear(H→E)` query, MHA(E, 4 heads) over embeddings | `[B, 1, E]` → `Linear(E→H)` → `[B, H]` |
| M1 contextual | `Linear(H→H)` query, MHA(H, 4 heads) over states | `[B, 1, H]` → `[B, H]` |
| M1 fuse | `sigmoid(Linear(2H→H))` gate, residual, LayerNorm | `[B, H]` |
| head | `Dropout(0.3)` → `Linear(H→V)` | `[B, V]` |
| M2 copy attn | `tanh(W_k states + W_q state)` → `Linear(H→1)` → softmax | `[B, T]` |
| M2 gate | `p_gen = sigmoid(MLP([H; H; E]))` | `[B]` |
| M2 mix | `p_gen·softmax(logits) + (1−p_gen)·p_copy` → log | `[B, V]` |
| loss | `NLLLoss(log_probs, target)` | scalar |

The vocabulary head is the largest parameter block: `256 × 10,624 = 2.72 M` of `5.01 M`. There is
no weight tying (defect D8).

---

## 5. Path conventions

All defaults are absolute and derived from `config.py`. Relative paths are still accepted on the
command line and resolve against the **current working directory**, so prefer explicit absolute
paths in scripts and documentation.

| Purpose | Default |
|---|---|
| corpus | `<root>/data/books` |
| candidate corpus | `<root>/data/candidates` |
| canonical run | `<root>/runs/2026-11-24-four-variant` |
| scratch checkpoints | `<root>/runs/current/checkpoints` |
| scratch results | `<root>/runs/current/results` |

`CANONICAL_RUN` is a single constant precisely so that "which run backs the report" is one edit in
one place. When a new run supersedes the old one, change it there and nowhere else.

---

## 6. CLI reference

| Command | Key flags | Writes |
|---|---|---|
| `train.py` | `--variant basic/attn/copy/both/all`, `--attention-view`, `--early-stop-metric word/all`, `--copy-readout`, `--smoke-test`, `--epochs`, `--seed`, `--context-len`, `--min-freq`, `--output-dir`, `--results-dir` | checkpoints, metrics, history, plots |
| `run_experiments.py` | same minus `--variant`/`--variant all` semantics; adds baseline stage | `data_stats.json`, `baselines.json`, per-variant outputs, `comparison.json`, `summary.json` |
| `inspect_data.py` | `--data-dir`, `--results-dir`, `--context-len`, `--min-freq`, `--smoke-test` | `data_inspection.json` |
| `predict.py` | `--checkpoint` (default canonical `both.pt`), `--prompt`, `--generate`, `--max-len`, `--temperature`, `--top-k` | stdout only |
| `report_metrics.py` | `--results-dir` (default canonical run) | stdout only |
| `re_evaluate.py` | `--checkpoint-dir`, `--results-dir`, `--variants` | overwrites `{variant}_metrics.json` under the target results dir |
| `probe_readout.py` | `--checkpoint-dir`, `--variants`, `--contexts`, `--attention-batches`, `--output` | `readout_probe.json`: WORD perplexity per truncated context length, attention entropy/peak, fusion gate, `p_generate` |
| `build_morph_data.py` | `--out-dir`, `--min-freq`, `--data-dir`, `--verbose` | five table JSONs under `morph/data/` |
| `train_morph.py` | `--variant m1/m2`, `--readout flat/attn`, `--checkpoint-dir`, `--results-dir`, `--epochs`, `--patience`, `--seed`, `--warm-start`, `--no-warm-start`, `--family-beta`, `--smoke-test`, `--verbose` | morph checkpoint, metrics, history, plot |
| `evaluate_morph.py` | `--variant m1/m2`, `--checkpoint`, `--data-dir`, `--results-dir`, `--splits test_id/test_ood/both`, `--top-k`, `--verbose` | `{m1,m2}_eval.json` |
| `evaluate_decode.py` | `--checkpoint`, `--data-dir`, `--results-dir`, `--sample-size`, `--verbose` | `rule_assembly.json`, `edge_cases.json` |
| `diagnostics_stage4.py` | `--checkpoint`, `--data-dir`, `--results-dir`, `--verbose` | stage-4 diagnostics JSON under `results/` |
| `alpha_scan.py` | `--checkpoint`, `--results-dir`, `--label`, `--alphas`, `--data-dir`, `--verbose` | α blend `p = α·p_flat + (1−α)·p_composed` scan; selection on validation word NLL; scan JSON under the target results dir (§M2.12) |
| `tools/gpu_thermal_log.py` | `--interval`, `--label`, `--out`, `-- <cmd> ...` | Thermal sidecar: launches the child command, samples at the interval over the whole child lifetime, writes the `.thermal.json` record, and returns the child exit code verbatim (a crash is never recorded as PASS) |
| `tools/verify_report_numbers.py` | `--files`, `--json-glob`, `--max-review` | Report-number checker: every prose decimal must round to a value in a runs JSON whitelist; deprecated OOV figures are a hard FAIL |
| `tools/verify_doc_consistency.py` | `--git-exe`, `--gcm-exe`, `--origin`, `--skip-git` | Cross-document consistency: zone docs present, naming discipline, git executable + GCM + origin, retired OOV figures absent, ledger covers EVAL-13…EVAL-17, cited hashes resolve, tags documented |
| `tools/audit_corpus.py` | none | stdout |
| `tools/audit_proper_nouns.py` | none | stdout |
| `tools/verify_corpus_additions.py` | none | stdout |
| `tools/expand_corpus.py` | none | stdout |

---

## 7. Verification checklist

Run all four after any change to `config.py`, `data.py`, `models.py`, `training.py` or the CLIs.
Each takes seconds except the second.

```powershell
Set-Location "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

# 1. path anchors and corpus visibility  -> data_dir exists, 10 books
& $py -c "from nwlm.config import Config; c=Config(); print(c.data_dir, c.data_dir.exists(), len(list(c.data_dir.glob('pg*.txt'))))"

# 2. pipeline end to end on a small slice  -> prints vocabulary size, OOV rates
& $py -c "from nwlm.config import Config; from nwlm.data import prepare_data; c=Config(); c.smoke_test=True; d=prepare_data(c); print(d.vocab.vocab_size)"

# 3. checkpoint loads, predicts, generates  -> top-5 list and a continuation
& $py predict.py --prompt "it is a truth universally acknowledged that" --generate --max-len 12

# 4. metric files still parse as expected  -> four variants
& $py report_metrics.py
```

A change to the tokenizer, the vocabulary rule or the split rule requires more than this: delete
nothing, create a new run, and re-measure baselines with `inspect_data.py`.

A change to a **metric definition** needs no retraining: run `re_evaluate.py`, which recomputes the
whole evaluation block from the saved weights and refuses to run if the vocabulary rebuilt from the
corpus no longer matches the checkpoint.

---

## 8. Known defects and stale spots

Anyone editing this code must read this list first. Each item states the exact site and the
consequence, so a fix is a local decision rather than a rediscovery.

| # | Site | Problem | Status (2026-11-25) |
|---|---|---|---|
| **D1** | `evaluation.py::evaluate_model`, frequency masks | buckets indexed `counts_tensor[target]`; `<unk>` has count 0, so every OOV target fell outside all four buckets, and `freq_1_5` silently meant "in-vocabulary words seen 3–5 times" | **fixed.** Buckets now tile the axis: `freq_0_2` (everything collapsed into `<unk>`, which is the genuinely rare mass), `freq_3_5`, `freq_6_20`, `freq_21_100`, `freq_101_plus`. Every result also carries `freq_coverage: {covered, total}`; if they are not equal, a target fell through a gap |
| **D2** | `data.py::_collect_proper_nouns` | read the whole file of each training book, including its val and Test-ID slices | **fixed.** Only the first `TRAIN_RATIO` of each book's tokens is scanned, so no capitalisation evidence comes from evaluation windows |
| **D3** | `models.py::LSTMLanguageModel.forward_with_aux` | `CopyHead` received `final_state`, never the M1 `readout`, so in `both` the vocabulary distribution was attention-corrected while the copy distribution and `p_gen` were not | **available, off by default.** `Config.copy_reads_readout` + `--copy-readout` route the readout into the copy head. Default stays `False` so the 2026-11-24 `both` checkpoint still reproduces its published numbers; enable it for the next run and then re-measure |
| **D4** | `generation.py::encode_prompt` | left-padded short prompts to 32 ids with `PAD_ID`, an input pattern never seen in training; M1's `key_padding_mask` never fired during training | **fixed.** The window is now the real prompt, never padded; an empty prompt raises instead of producing a padded one. A short prefix is still a mild length shift, which `generation.py` documents |
| **D5** | `training.py::train_variant` | early stopping monitored the ALL-target validation loss while the reported headline is WORD | **fixed.** `Config.early_stop_metric` defaults to `word`; history records both `val_loss` and `val_word_loss`. `--early-stop-metric all` reproduces the 2026-11-24 selection |
| **D6** | `models.py::CopyHead.forward` | `p_copy` is zero off the context, so a non-copyable target pays `−log p_gen` | **not a bug.** With `p_gen ≈ 0.89` that is 0.114 nats on most examples, and it is the explanation for copy's flat overall top-1. Analysis material, not a fix |
| **D7** | `tools/*.py` | re-implement cleaning/tokenising without importing `nwlm` | **by design.** Audit counts differ from pipeline counts by about 1 % (Middlemarch 382,837 vs 379,147); `prepare_data` is the canonical source |
| **D8** | `models.py` | embeddings and output matrix are untied | **open.** The output matrix alone is 2.72 M of 5.01 M parameters; tying is a likely free perplexity win, but it is an improvement rather than a defect |
| **D9** | `training.py` old lines 286–288 | early-stop bookkeeping mismatch: the comparison used `tracked_loss` (val word loss under `early_stop_metric="word"`) but wrote the full `val_loss` back into `best_val_loss`; after epoch 1 the stored best held the full-loss 4.9046, so no later word loss could beat it and patience was guaranteed to exhaust | **fixed in `c6b29cc`.** `best_val_loss = tracked_loss`; `best_state` is snapshotted at the tracked-best epoch. Verified by the post-fix TRAIN-04 rerun (exit 0; early stop no longer pinned at epoch 5) |
| **D10** | `training.py` old line 360 | `generation_stats` existed only in the `evaluate_variant()` local scope; `train_variant()` referenced the undefined name, raising `NameError` after checkpoint and metrics were already saved | **fixed in `c6b29cc`.** `generation = evaluated.get("generation")`; the distinct-1 / repeated-4gram block prints only when non-empty. Verified by TRAIN-04 exit 0 with generation stats printed normally |

Documentation mismatches, not defects: the M1 gate is an H-dimensional **vector** gate (the
proposal text says "learned gate"), and the modules are named `DualViewAttentionReadout` /
`CopyHead` while the proposal calls them "Hierarchical Multi-Head Attention" /
"Character-Level CNN Encoder". The code is the truth; the documents are stale.

---

## 9. Invariants when editing

1. `PAD_ID = 0` and `UNK_ID = 1` are used as mask constants in three modules. Do not renumber.
2. `context_len` is embedded in window counts, in the checkpoint, and in every baseline number.
   Changing it means re-running `inspect_data.py` before anything else.
3. The checkpoint payload keys (`model_state_dict`, `config`, `variant`, `vocab_itos`, `vocab_stoi`,
   `token_counts`, `proper_noun_ids`, `stats`, `history`, `metrics`) are a contract with
   `generation.load_checkpoint` and `report_metrics.py`. Add keys if needed; never remove.
4. A new variant needs four coordinated edits: `VARIANT_FLAGS`, `build_model`, the CLI `choices`
   lists in `train.py` and `run_experiments.py`, and the `VARIANTS` list in `report_metrics.py`.
5. Anything under `tools/` must keep working with a bare interpreter: no torch, no numpy, no `nwlm`
   import.
6. Plotting stays lazy-imported so a headless run never fails on matplotlib.

---

## Morphology architecture contract (M2)

This section is the cross-stage contract for the dual-head morphology model. It freezes module
boundaries, the lemma criteria, the form categories, the table schemas, the head I/O, the loss and
λ schedule, the warm start, the decoding path, and the boundary cases. The Ownership column records
the stage that shipped each file; files are listed there by provenance, not by a future creation step.

### M2.1 Module boundaries and file ownership

| File | Ownership | Responsibility |
|---|---|---|
| `code/nwlm/morphology.py` | `v2-morph-data` | Rule engine: inflectional suffix stripping, e-reduction, consonant doubling, irregular table, candidate lemma generation |
| `code/nwlm/morph_data.py` | `v2-morph-data` | Lemma table / form table construction and consistency validation |
| `code/nwlm/morph_model.py` | `v3-model` | `m2` dual head; `m1` word-family L2 pull-together regularization |
| `code/nwlm/morph_decode.py` | `v4-eval` | Decoding path: candidate lemma × form combination, surface lookup, ranking |
| `code/nwlm/provenance.py` | existing module; reused by `v3-model` | Existing provenance collector: `collect_provenance(seed, device)` returns `git_commit`, `git_dirty`, `python_version`, `torch_version`, `device`, `seed`; every new metrics JSON attaches this snapshot |
| `code/build_morph_data.py` | `v2-morph-data` | CLI: build the five table JSONs under `runs/2026-11-26-morph/data/` |
| `code/train_morph.py` | `v3-model` | CLI: warm-started dual-head training and the `m1` control |
| `code/evaluate_morph.py` | `v4-eval` | CLI: morph eval groups for `m1` / `m2` |
| `code/evaluate_decode.py` | `v4-eval` | CLI: decode forensics over a 1,000-window sample; assembly shares and edge cases |
| `code/diagnostics_stage4.py` | `v4-eval` | Stage-4 morph diagnostics over the checkpoint |
| `code/tests/test_morphology.py` | `v2-morph-data` | Rule-engine unit cases (irregular forms, doubling, e-reduction, boundary cases) |
| `code/tests/test_morph_tables.py` | `v2-morph-data` | Table schema and invariant checks |
| `code/tests/test_morph_model.py` | `v3-model` | Morph layer unit cases: λ schedule, head dims, warm start, penalty gradients |
| `code/tests/test_morph_decode.py` | `v4-eval` | Decode path unit cases: table hit, rule fallback, ranking, normalization |
| `code/tests/test_diagnostics.py` | `v1-diagnostics` | Baseline / OOV regression checks against the re-measured diagnostics |
| `code/tools/build_corpus_diagnostics.py` | existing tool, run by `v1-diagnostics` | Stage-1 corpus / vocabulary diagnostics; writes `runs/2026-11-26-morph/diagnostics/corpus_vocab.json` and `vocab_composition.json`; measurement only, no training, no writes into the canonical run |

Every test file runs standalone and exits nonzero on failure; no test depends on another test's
side effects.

### M2.2 Lemma criteria

- A lemma is obtained by stripping **only** inflectional suffixes: `-s`, `-es`, `-ies`, `-ed`,
  `-ied`, `-ing`, `-er`, `-est`, `-'s`, then applying e-reduction, consonant doubling undo, and the
  irregular table.
- **Derivational suffixes are never stripped:** `-ment`, `-ness`, `-tion`, `-able` remain part of
  the surface token.
- When stripping yields several candidate lemmas, choose the candidate that occurs in the lemma
  table and has the highest training frequency.
- Every surface token maps to exactly one `(lemma_id, form)`.
- Every lemma's form set must contain a `base` entry.
- **Why prefix clustering was rejected:** a prefix-based clusterer groups by shared prefix, so
  `happen` and `happy` would fall into one cluster (shared `hap-`) although they are unrelated,
  while `go` and `went` would stay apart although they are the same lemma. Prefix overlap is neither
  necessary nor sufficient for lemma identity; the inflectional rule + irregular table is the
  adopted criterion.

### M2.3 Form categories (frozen)

The category list below is frozen; its order **is** the output order of the form head (index 0 … 8):

`base`, `s`, `ed`, `ing`, `er`, `est`, `ly`, `'s`, `irregular-past` — 9 categories.

### M2.4 Table structures and JSON schemas

These files are the cross-stage interface. Schemas below describe field names and shapes; measured
sizes are recorded in `morph_stats.json` (`sizes` block), and the design-study reference targets are
recorded there in `size_reference` (see `data/agent.md` §Lemma table specification).

- `runs/2026-11-26-morph/data/lemma_vocab.json`

  ```json
  {
    "size": "int",
    "lemmas": [
      {
        "lemma_id": "int",
        "lemma": "string",
        "base_surface": "string",
        "total_freq": "int",
        "forms": { "<form>": ["<surface>", "..."] }
      }
    ]
  }
  ```

- `runs/2026-11-26-morph/data/surface_map.json`

  ```json
  {
    "entries": [
      {
        "surface_id": "int",
        "surface": "string",
        "lemma_id": "int",
        "form": "string",
        "freq": "int"
      }
    ],
    "coverage": { "..." : "..." }
  }
  ```

- `runs/2026-11-26-morph/data/form_table.json`

  ```json
  [
    {
      "lemma_id": "int",
      "form": "string",
      "surface_ids": ["int", "..."],
      "surfaces": ["string", "..."],
      "attested": "bool",
      "rule_generated": "bool"
    }
  ]
  ```

- `runs/2026-11-26-morph/data/morph_stats.json` — table sizes, form-category distribution, and the
  consistency-check results (mapping uniqueness, `base` presence, reverse lookup, non-word
  exclusion, determinism).
- `runs/2026-11-26-morph/data/oov_analysis.json` — four-band OOV decomposition (recoverable / attested pair / inventable / lexical gap).

### M2.5 Head inputs and outputs

- **Lemma head:** `Linear(256 → lemma_vocab + 2)`. The two extra rows follow the `Vocab.itos`
  order: row 0 = `<pad>`, row 1 = `<unk>`; real lemma rows begin at index 2.
- **Form head:** input `[h_t ; E_lemma]`, hidden layer 128, 9-class softmax output matching the
  category order in M2.3.
- `E_lemma` is an independent `lemma_vocab × 64` embedding table; it is not tied to the surface
  token embedding.

### M2.6 Loss and λ schedule

- `L = NLL_lemma + λ(t) · CE_form`.
- `CE_form` is computed **only** on samples whose target lemma is in the table. Targets masked out
  of `CE_form`: `<unk>` targets, punctuation targets, digit tokens.
- λ schedule: epochs 1–4 = 0.1; epochs 5–10 linear ramp to 1.0; afterwards fixed at 1.0. λ must
  **not** start from 0 — a zero initial weight leaves the form head with no gradient signal early,
  and it dies cold.
- The λ value used at each epoch is recorded in the metrics JSON so the curve is reproducible.

### M2.7 Warm start

- Initialize from `runs/2026-11-24-four-variant/checkpoints/basic.pt` (canonical baseline,
  read-only).
- Lemma-head initial values: average the baseline's surface output rows that belong to the same
  lemma; the averaged vector becomes that lemma's row in the new lemma head. Other embedding and
  recurrent weights carry over from the baseline checkpoint.

### M2.8 Decoding path

1. Lemma top-20 × form top-2 candidate combination.
2. Look the combination up in `form_table.json`.
3. Resolve the surface string from the table; rank candidates by `p(lemma) · p(form)`, take top-5.
4. When the `(lemma, form)` combination is absent from the table, assemble the surface by rule and
   flag the entry as rule-generated. The share of rule-assembled surfaces is reported in the
   evaluation results (`v4-eval`).

The composed ranking above is the diagnostic path described in §M2.12; the shipped decode path is
the flat surface head. The composed numbers in the evaluation results must not be quoted as the
headline decoder.

### M2.9 Boundary cases that must be handled explicitly

| Case | Example | Treatment |
|---|---|---|
| Homonyms | `left`, `saw`, `rose` | One surface may map to different lemmas by sense; the surface_map keeps the context-independent mapping, and unresolved sense ambiguity is reported, not guessed |
| Digit tokens | `156` | Not a lemma; excluded from lemma and form losses, treated as non-word |
| Roman numerals | `lvi` | Tokenized as alphabetic; must be classified and counted explicitly in the OOV / non-word analysis rather than silently lemmatized |
| Proper-noun possessive | `bennet's` | Possessive `-'s` stripped only where the base is an attested lemma; proper-noun bases stay flagged |
| Empty context | empty prompt | Decoding rejects an empty window, matching the existing generation behavior (D4) |

### M2.10 `m1` contrastive control

The `m1` control keeps the flat surface softmax of the baseline; the only added term is an L2
pull-together regularization on the output rows of surfaces that share a lemma. Its role is the
fallback control for `m2`: it has no second layer and therefore no second-layer failure mode, so any
gain attributable to the dual-head structure cannot be explained away as extra regularization alone.

### M2.11 Readout selection (`--readout` / `morph_readout`)

- Config field: `Config.morph_readout: str = "flat"`; CLI: `train_morph.py --readout {flat,attn}`.
- `flat`: the last-step LSTM hidden state feeds the morph heads directly. This is the existing M2
  behaviour; the weight keys, parameter count and published numbers of the shipped morph checkpoints
  are unchanged under it.
- `attn`: the hidden state routes through the dual-view attention readout before the morph heads.
  This readout wiring defines the `attn+morph` combined configuration (neutral name, §1.1); it is
  not the old v0 `both` variant.
- Parameter counts (verified in the metrics JSON `parameters` field): flat `m2` 7,251,527;
  `attn+morph` 7,844,295; baseline `basic` 5,011,840. The readout path adds the difference between
  the two morph counts.

### M2.12 Default decode path and the α interpolation scan

**Default decode path: the flat surface head (`p_flat`).** The composed distribution
(`p_composed`, the lemma × form joint mass aggregated onto surfaces, with the flat head's non-token
mass passed through) and any α blend over the two are diagnostic outputs. They are retained for
analysis and reported in the evaluation results, but they are not the shipped decoder.

`code/alpha_scan.py` evaluates, for one trained M2 checkpoint, the mixed surface distribution

    p_alpha = α · p_flat + (1 − α) · p_composed

over the grid `{0.0, 0.25, 0.5, 0.75, 1.0}`. `α = 1` reduces to `p_flat`; `α = 0` reduces to
`p_composed`. The mixing weight is chosen on the **validation word-target NLL only**; Test-ID /
Test-OOD numbers are reported afterwards, with no test-set tuning.

CLI:

| Flag | Meaning |
|---|---|
| `--checkpoint` | trained M2 checkpoint (required) |
| `--results-dir` | output directory for the scan JSON (required) |
| `--label` | cohort tag embedded in the JSON: `combined` for the `attn+morph` checkpoint, `legacy_m2_flat_selfcheck` for the shipped morph `m2.pt` regression check |
| `--alphas` | override the default five-point grid |
| `--data-dir`, `--verbose` | data anchors and logging |

Evidence for the `combined` checkpoint (`results/combined_alpha_scan.json`): validation word-target
NLL falls monotonically across the grid — 6.1396 (α=0.0), 5.1947 (0.25), 5.0267 (0.5), 4.9135
(0.75), 4.8466 (1.0) — and the scan selects `α = 1.0`. At `α = 1.0` the blend is also best on
Test-ID word-target perplexity (127.77) and OOV-target perplexity (51.64), and on Test-OOD
word-target perplexity (145.29) and OOV-target perplexity (86.32). The self-check
`alpha_equals_one_is_flat = true` records that `α = 1` reproduces the retained flat evaluation of
the same checkpoint. Headline retained flat numbers come from `m2_eval.json`; the per-α scan
perplexities are scan-side recomputations and may differ by a small margin.

The legacy self-check (`results/legacy_m2_flat_selfcheck_alpha_scan.json`, checkpoint
`runs/2026-11-26-morph/checkpoints/m2.pt`) repeats the same grid on the shipped morph checkpoint:
it also selects `α = 1.0` (val word NLL 4.8462) and reproduces its retained flat evaluation,
confirming the scan itself is not the source of the flat preference.

**Conclusion:** on every measured dimension the flat head beats the composed distribution and every
intermediate blend. The composed path stays a diagnostic; no future run should ship an α ≠ 1
decoder without new evidence.

### M2.13 Thermal sidecar (`tools/gpu_thermal_log.py`)

The wrapper wraps the training subprocess and samples the whole child lifetime. It does not retrain,
score or evaluate anything; it records temperature and power around the child and returns the child's
exit code unchanged, so a crash is never recorded as PASS.

```powershell
& 'D:\Anything\python\python.exe' 'code\tools\gpu_thermal_log.py' --interval 10 --label <run> `
  --out 'runs\tests\logs\<TRAIN-xx>.thermal.json' -- `
  'D:\Anything\python\python.exe' train.py --variant basic --seed <n> --epochs 30 --patience 4
```

| Flag | Meaning |
|---|---|
| `--interval` | sampling interval in seconds over the whole child run |
| `--label` | cohort tag embedded in the record (`basic_seed43`, `combo_seed43`, …) |
| `--out` | output `.thermal.json` record path |
| `-- <cmd>` | the child command and its arguments, passed through verbatim |

JSON record: `idle_before`, `idle_after`, `exit_code`, `interval_s`, `duration_s`, and
`in_run.peak_temp_c`, `in_run.mean_temp_c`, `in_run.min_temp_c`, `in_run.peak_power_w`,
`in_run.mean_power_w`, `in_run.samples`, `in_run.peak_clock_mhz`.

**Thermal field discipline.** Every temperature or power figure in documentation must be tagged
`(in-run, wrapper JSON)` or `(idle)`; the two must never be mixed. A reading taken before launch or
after the child exited is idle, not training temperature. Only `(in-run, wrapper JSON)` values from a
`.thermal.json` may support reproducibility-condition claims; pre-wrapper runs have no recorded
in-run peak.

## Git workflow

Full rules and the verified commit/tag table live in `../agent.md` §Git workflow. Zone-local notes:

- Call git by absolute path: `& "D:\Desktop\作业\Git\cmd\git.exe"`. `git` is not on `PATH`, and the
  registry-era `D:\作业\Git` path is stale; do not use it.
- The remote `origin` is the private HTTPS repository `https://github.com/bumeidai100110/COMP3057_NextWordProject.git`,
  authenticated through the bundled Git Credential Manager (helper configured once by the
  orchestrator before the first push).
- Existing commits: `322dd05` v0-baseline, `8a48d15` v1-diagnostics, `11c3709` v2-morph-data,
  `d3ba56e` v3-model, `0dd5efa` intermediate eval, `c6b29cc` defect fix, `7390106` v4-eval.
  `v5-final` will be cut on the document-final commit; do not invent its hash.
- This zone commits source, tests and docs only; `*.pt` / `*.pth` / `*.ckpt`, `__pycache__/`,
  `*.pyc` and Office lock files are git-ignored. Inspect with `git status --short` / `git diff --stat`;
  never `git reset --hard`. The orchestrator performs all git write commands.

## Test commands for this zone

All commands use the absolute interpreter `D:\Anything\python\python.exe`; first `Set-Location` into
`code/`. Default paths derive from `code/nwlm/config.py` file locations and do not depend on cwd.

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

# Stage-1 corpus / vocabulary diagnostics (writes morph/diagnostics/)
& $py tools\build_corpus_diagnostics.py

# Unit tests, one script at a time (each exits nonzero on failure)
& $py tests\test_morphology.py      # rule engine: inflection, reductions, doubling, irregular table
& $py tests\test_morph_tables.py    # table schema, five invariants, distribution reconciliation
& $py tests\test_morph_model.py     # lambda schedule, head dims, warm start, penalty gradients
& $py tests\test_morph_decode.py    # table hit, rule fallback, ranking, simplex normalization
& $py tests\test_diagnostics.py     # Stage-1 diagnostics / re-evaluation regression assertions

# Build the lemma / form tables (writes runs/2026-11-26-morph/data/*.json)
& $py build_morph_data.py --out-dir ..\runs\2026-11-26-morph\data

# Non-destructive baseline regression: re-measure canonical checkpoints into the morph reeval dir
& $py re_evaluate.py `
    --checkpoint-dir ..\runs\2026-11-24-four-variant\checkpoints `
    --results-dir ..\runs\2026-11-26-morph\reeval `
    --variants basic attn copy both

# Morphology training and evaluation
& $py train_morph.py --variant m1 --verbose --epochs 30 --patience 4
& $py train_morph.py --variant m2 --verbose --epochs 30 --patience 4
& $py evaluate_morph.py --variant m1 --splits both --verbose
& $py evaluate_morph.py --variant m2 --splits both --verbose

# Combined attn+morph run (morph_readout=attn) and the alpha interpolation scan
& $py train_morph.py --variant m2 --readout attn --verbose --epochs 22 --patience 8
& $py alpha_scan.py --checkpoint ..\runs\2026-11-26-attn-morph\checkpoints\m2.pt `
    --results-dir ..\runs\2026-11-26-attn-morph\results --label combined

# Document self-checkers (EVAL-16 / EVAL-17; run after the document freeze)
& $py tools\verify_report_numbers.py --files ..\report\M2_IMPLEMENTATION_REPORT.md ..\agent.md ..\README.md
& $py tools\verify_doc_consistency.py --git-exe 'D:\Desktop\作业\Git\cmd\git.exe' `
    --gcm-exe 'D:/Desktop/作业/Git/mingw64/bin/git-credential-manager.exe'
```

Why `--results-dir` must never point back to `runs/2026-11-24-four-variant/results`: that directory
holds the delivered baseline metrics; `re_evaluate.py` overwrites `{variant}_metrics.json` under its
target results dir, so pointing it at the canonical run would clobber delivered numbers. The
`reeval/` directory under `runs/2026-11-26-morph/` is the only allowed target for a non-destructive
re-measurement.

> Document checks are closed (`EVAL-16`, `EVAL-17`, both exit 0). The
> `--readout` choices are `flat` / `attn`; `alpha_scan.py` flags are `--checkpoint`, `--results-dir`,
> `--label`, `--alphas`, `--data-dir`, `--verbose` (§M2.12); the thermal wrapper is §M2.13.

- Expected artifacts: `build_corpus_diagnostics.py` writes `corpus_vocab.json` and
  `vocab_composition.json` under `runs/2026-11-26-morph/diagnostics/`; test files exit 0;
  `build_morph_data.py` writes the five table JSONs under `runs/2026-11-26-morph/data/`;
  `re_evaluate.py` writes `{variant}_metrics.json` under `runs/2026-11-26-morph/reeval/`.
- Ledger: record each command in `runs/tests/TEST_LOG.md` under the matching stage section
  (`DIAG` / `DATA` / `MODEL` / `EVAL` area). Status is `planned` / `see runs/tests/TEST_LOG.md` until
  the ledger row exists; do not claim a test has passed.

## 10. Changelog

| Date | Change |
|---|---|
| 2026-10-25 | Package written: config, data, models, baselines, evaluation, generation, training, utils |
| 2026-11-24 | Added `PUNCT_TOKENS` / `punctuation_ids` and the `word_target` accumulator; proper-noun rule tightened to ≥ 90 % capitalisation over training books; `context_len` 24 → 32; `evaluate_baselines` rewritten to emit a `word` block |
| 2026-11-25 | Zone split: files moved under `code/`; `config.py` given absolute path anchors and `CANONICAL_RUN`; CLI defaults rewired to those anchors; `report_metrics.py` gained `--results-dir`; `tools/_paths.py` added and all four tools rewired to it; `audit_corpus.py` `CONTEXT_LEN` 24 → 32 |
| 2026-11-25 | **Metric revision.** D1 fixed: buckets retiled to `freq_0_2 … freq_101_plus` plus a `freq_coverage` guard. D2 fixed: proper-noun flags from the train slice only. D4 fixed: `encode_prompt` no longer pads. D5 fixed: `early_stop_metric` defaults to `word`. D3 made available behind `copy_reads_readout` / `--copy-readout`. Added `re_evaluate.py` and extracted `evaluate_variant` so measurement can be redone without retraining |
| 2026-11-25 | M2 morphology architecture contract added: module boundaries, lemma criteria, 9 frozen form categories, table schemas, dual-head I/O, loss and λ schedule, warm start, decoding path, boundary cases, M1 control; Git workflow and zone test commands |
| 2026-11-26 | Layout and CLI reference brought up to date (morph modules/CLIs, `diagnostics_stage4.py`); naming-discipline pointer (§1.1); Git facts aligned with root; test commands split into the five unit scripts plus morph train/eval; `build_morph_data.py` flag corrected to `--out-dir` |
| 2026-11-26 | Readout selection documented (`--readout flat/attn`, `Config.morph_readout`); §M2.12 records the flat-head default decode path, the `alpha_scan.py` blend semantics and the α=1.0 selection evidence; combo train/eval/scan commands added to the zone block |
| 2026-11-26 | Finalization: defect records D-09 / D-10 added to the defect table; `gpu_thermal_log.py` wrapper, both checkers listed in layout and CLI reference; §M2.13 records wrapper flags, JSON fields, exit-code passthrough and the in-run / idle thermal discipline; Git facts aligned to `c6b29cc` and `v4-eval` `7390106` |
