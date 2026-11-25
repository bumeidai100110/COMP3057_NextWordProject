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
│   ├── models.py         LSTM + M1 attention readout + M2 copy head
│   ├── baselines.py      smoothed unigram, Jelinek-Mercer bigram
│   ├── evaluation.py     metrics, subsets, copy diagnostics, generation stats
│   ├── generation.py     checkpoint loading, top-5 prediction, autoregressive sampling
│   ├── training.py       variant dispatch, training loop, post-training evaluation
│   └── utils.py          seeding, device, JSON, parameter count, plotting
├── train.py              train one variant or all variants
├── run_experiments.py    baselines + all variants + summary.json
├── inspect_data.py       corpus statistics + baselines -> data_inspection.json
├── predict.py            top-5 and generation demo from a checkpoint
├── re_evaluate.py        re-measure saved checkpoints without retraining
├── probe_readout.py      context-truncation and attention-entropy diagnostics, no training
├── report_metrics.py     four-variant comparison table (no torch needed)
└── tools/                standalone audits; must run without torch, never import nwlm
    ├── _paths.py         __file__-derived DATA/BOOKS/CANDIDATES anchors + book_path()
    ├── audit_corpus.py   token composition, words per window, punctuation targets
    ├── audit_proper_nouns.py  precision of the proper-noun rule
    ├── verify_corpus_additions.py  integrity check of candidate books
    └── expand_corpus.py  measured effect of adding the six candidates
```

The split is deliberate: `nwlm/` holds logic and never parses arguments; every CLI is a thin
`argparse` shell that builds a `Config` and calls one package function. Adding a flag means editing
one CLI, never the package.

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
  `[a-z]+(?:'[a-z]+)? | \d+ | [.,!?;:'"()\-]`. Punctuation is 16.65 % of tokens corpus-wide.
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

## 10. Changelog

| Date | Change |
|---|---|
| 2026-10-25 | Package written: config, data, models, baselines, evaluation, generation, training, utils |
| 2026-11-24 | Added `PUNCT_TOKENS` / `punctuation_ids` and the `word_target` accumulator; proper-noun rule tightened to ≥ 90 % capitalisation over training books; `context_len` 24 → 32; `evaluate_baselines` rewritten to emit a `word` block |
| 2026-11-25 | Zone split: files moved under `code/`; `config.py` given absolute path anchors and `CANONICAL_RUN`; CLI defaults rewired to those anchors; `report_metrics.py` gained `--results-dir`; `tools/_paths.py` added and all four tools rewired to it; `audit_corpus.py` `CONTEXT_LEN` 24 → 32 |
| 2026-11-25 | **Metric revision.** D1 fixed: buckets retiled to `freq_0_2 … freq_101_plus` plus a `freq_coverage` guard. D2 fixed: proper-noun flags from the train slice only. D4 fixed: `encode_prompt` no longer pads. D5 fixed: `early_stop_metric` defaults to `word`. D3 made available behind `copy_reads_readout` / `--copy-readout`. Added `re_evaluate.py` and extracted `evaluate_variant` so measurement can be redone without retraining |
