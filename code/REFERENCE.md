# REFERENCE.md — Code zone technical reference

Static technical reference for the `code/` tree. Rules and engineering discipline
live in `agent.md` (repo root); recorded experience lives in `../LESSONS.md`.
The changelog is retired (not moved anywhere); historical specs are archived
alongside the archived code-zone spec at
`archive/governance-2026-12-06/code/agent.md`. This file keeps only what is needed
to read the code and run the verified commands.

Verification: `source` = flag confirmed in the argparse definition by reading
source; `path` = referenced path exists on disk (`Test-Path`); `not executed` =
command was not run this round; no training step or GPU action was started.

## 1. Directory layout

```text
code/
├── nwlm/                  package; no argparse code inside
│   ├── config.py          path anchors, legacy book registry, Config dataclass
│   ├── data.py            clean, tokenize, split, vocabulary, datasets, loaders
│   ├── models.py          embedding, LSTM stack, readouts, heads, build_model
│   ├── baselines.py       smoothed unigram, interpolated bigram
│   ├── evaluation.py      metric accumulator, subset splits, copy/generation diagnostics
│   ├── generation.py       checkpoint load, prompt encode, top-5, sampling
│   ├── training.py         variant dispatch, train loop, resume, post-train evaluation
│   └── utils.py            seeding, device, JSON IO, param count, formatting, plots
├── train.py               CLI: train one arm against the v2 corpus
├── tools/                 control-plane, audit and sidecar helpers; no torch import
└── tests/                 pytest unit tests, one file per module
```

Other root CLIs (predict/re_evaluate/report_metrics/inspect_data/run_experiments,
morph/BPE/probe scripts) are older v0 entry points; their archived prose CLI list
is `archive/governance-2026-12-06/code/agent.md` §6.

## 2. Dependency graph, roles and exports

`config.py` is the leaf (stdlib + `pathlib` only). `tools/` imports only its own
`_paths` anchors, never the package, so audits run without torch.

| Module | Imports | Role | Key exports |
|---|---|---|---|
| `config.py` | — | Root-relative paths, legacy 10-book registry, `Config` dataclass | `Book`, `BOOKS`, `TRAIN_BOOKS`, `TEST_BOOKS`, `Config` |
| `data.py` | `config` | Cleanup, tokenise, split, vocab build/reload, windowing, loaders | `PAD_ID=0`, `UNK_ID=1`, `NextWordDataset`, `make_loader`, `prepare_data_v2` |
| `models.py` | `config`, `data.PAD_ID` | Embedding, two-layer LSTM stack, readout, copy/lemma/doc heads, tied/untied projection | `LSTMLanguageModel`, `build_model`, `CopyHead` |
| `baselines.py` | `data.PAD_ID`, `data.Segment` | Smoothed unigram and interpolated bigram over the same segments | `SmoothedUnigram`, `InterpolatedBigram`, `build_baselines` |
| `evaluation.py` | `data.UNK_ID` | NLL/perplexity accumulator, frequency/proper-noun/OOV subsets, copy and generation diagnostics | `Accumulator`, `evaluate_model`, `generation_metrics` |
| `generation.py` | `config`, `data`, `models` | Strict checkpoint reload, prompt encode, top-5 ranking, autoregressive sampling | `load_checkpoint`, `predict_top5`, `generate_text` |
| `training.py` | `data`, `evaluation`, `generation`, `models`, `utils` | Variant dispatch, resume resolution, optimizer, epoch loop with ASGD, atomic checkpoints, post-train eval | `apply_variant`, `train_variant`, `run_all_variants` |
| `utils.py` | — | RNG seeding, device, dir/JSON helpers, param count, formatting, plots | `set_seed`, `get_device`, `save_json`, `load_json`, `count_parameters` |

## 3. Tensor shapes and data flow

One dataset item: context ids length `T` plus one target id; batching yields:

| Stage | Symbol | Shape |
|---|---|---|
| context batch | `context` | `[B, T]` long |
| target batch | `target` | `[B]` long |
| token embedding | `embedding(context)` | `[B, T, E]` |
| LSTM states | `lstm_states` | `[B, T, H]` |
| final state | `lstm_states[:, -1, :]` | `[B, H]` |
| output logits / log-probs | head readout → projection | `[B, V]` |
| loss | `NLLLoss(log_probs, target)` | scalar |

Active v2 arm record: `T = 32`, `E = H = 256`, `num_layers = 2`, `dropout = 0.3`,
`attention_heads = 4`, `batch_size = 128`, lr `5e-4`, weight decay `1e-4`,
patience `4`, `<= 30` epochs. `Config` defaults differ (`embed_dim = 128`); widths
are overridden per arm via CLI, so read the resolved arm spec, not the default.
Parameter totals in v2 metrics JSONs: untied **16,693,526**, tied **9,479,190**.

## 4. Path conventions

Current v2 corpus artifacts (verified on disk):

| Purpose | Path |
|---|---|
| Book manifest: 38 train + 2 OOD test (145 *Middlemarch*, 153 *Jude the Obscure*) | `data/corpus/manifest_v2.json` |
| Frozen vocabulary, `min_freq = 4`, `V = 28,181` | `data/corpus/vocab_mf4.json` |
| Half-library subset, seed 42, budget 4,245,162 tokens | `data/corpus/subsets/half_4245162_seed42.json` |

Manifest tokens: train 8,261,242; Test-OOD 554,267; total 8,815,509.

Per-arm output contract under `runs/<run>/<arm>/`: `checkpoints/` (`epoch_NN.pt`, best snapshot); `results/` (`both_metrics.json`, `both_history.json`, `rank_stats.json`, `data_stats.json`); `thermal/thermal-attemptNN.json`; `keep_awake/`; `code_snapshot/` + `manifest.json`; `launch_contract.json`, `supervisor.exit.txt`.

Legacy `data/books` 10-file registry and `runs/2026-11-24-four-variant` belong to
the archived v0 contract; the eight-book four-arm vocab (`V = 10,624`) is retired
under `archive/2026-12-03-pre-v2`.

## 5. Morphology (M2) contract — spec pointers

The full prose version is archived at
`archive/governance-2026-12-06/code/agent.md`; this section keeps executable
pointers only. No measured table sizes or book counts are restated here.

- **File ownership.** Rule stripping and irregular lookup: `nwlm/morphology.py#analyze`, `#LemmaCandidate`; lemma/surface table build and invariant validation: `nwlm/morph_data.py#build_tables`, `#validate_invariants`, `#SurfaceMapping`; lexicon candidate recovery: `nwlm/lexicon_v3.py#build_lexicon_v3`, `#validate_v3`, `nwlm/lexicon_v4.py#recover_surface`, `#inflectional_variants`; generated irregular forms: `nwlm/irregular_data.py#IRREGULAR_PAST`; regular inflection realization: `nwlm/realization.py#realize_all`, `#realize`; dual-head model and m1 family control: `nwlm/morph_model.py#DualHeadLM`, `#FamilyRegularizedLM`; decode/assembly: `nwlm/morph_decode.py#decode_step`, `#compose_distribution`, `nwlm/morph_assembly.py#decode_step_new`, `#resolve_closure`; family-marginal recheck: `nwlm/head_recheck.py#score_family`.
- **Lemma criteria.** Inflectional suffixes only (`-s/-es/-ies/-ed/-ied/-ing/-er/-est/-'s`) plus e-reduction, doubling undo and the irregular table; derivational suffixes are never stripped. Frequency-based candidate pick: `nwlm/morph_data.py#_choose_candidate`.
- **Form categories (frozen).** `nwlm/morphology.py#FORM_CLASSES` — 9 classes; index order is the form-head output order.
- **Table schemas.** Stage-2 JSONs (`lemma_vocab.json`, `surface_map.json`, `form_table.json`) load/validate through `nwlm/morph_model.py#load_morph_tables`; builder-side invariants: `nwlm/morph_data.py#validate_invariants`, `nwlm/lexicon_v3.py#validate_v3`.
- **Head I/O.** `DualHeadLM.forward(context)`: context `(B, T)` long; returns `surface_logits (B, V)`, `lemma_logits (B, lemma_size+2)`, `form_logits (B, len(FORM_CLASSES))`; the form head consumes `hidden` plus the lemma embedding lookup (`#form_logits_for_lemma`).
- **Loss and λ.** Form-loss weight per epoch: `nwlm/morph_model.py#lambda_at_epoch`; within-lemma group-variance regularizer: `nwlm/morph_model.py#FamilyRegularizedLM`.
- **Warm start.** `nwlm/morph_model.py#warm_start_from_basic` — strict=False baseline load; lemma rows initialized from mapped surface output rows, special rows copied from pad/unk; lemma embedding and form head freshly initialized.
- **Readout selection.** `config.py#Config.morph_readout` (default `flat`); CLI `train_morph.py --readout {flat,attn}`; `DualHeadLM` rejects any other value.
- **Tests.** Model/heads/readout: `tests/test_morph_model.py`; A13 lemma-form arm: `tests/test_lemma_form_head.py`; decode: `tests/test_morph_decode.py`; lexicon: `tests/test_morph_lexicon.py`, `tests/test_lexicon_v3.py`, `tests/test_lemma_map_v4.py`; morphology rules: `tests/test_morphology.py`; table invariants: `tests/test_morph_tables.py`.

## 6. CLI reference

### 6.1 `code/train.py` — train one arm

Flags below are `source`-verified; none executed this round.

- **Corpus/paths:** `--data-dir`, `--output-dir`, `--results-dir`, `--subset-file`, `--corpus-manifest`, `--vocab-file`, `--extra-train-ids`, `--extra-data-dir`, `--min-freq`, `--download`, `--smoke-test`, `--dry-run`.
- **Model:** `--variant`, `--embed-dim`, `--hidden-dim`, `--tie-weights`, `--interlayer-attn`, `--attn-temperature`, `--attn-pos`, `--attn-gate-l2`, `--copy-readout`, `--copy-embed-score`, `--copy-embed-residual`, `--copy-ctx-key`, `--copy-aux-loss`, `--lemma-form`, `--lemma-vocab-size`, `--doc-mixture`, `--weight-drop`, `--embedding-dropout`, `--variational-dropout`, `--nt-asgd`, `--randomized-bptt`, `--ar-weight`, `--tar-weight`, `--tied-output-init`, `--learnable-logit-scale`, `--optimizer-param-groups`, `--asgd-exclude-norm-bias`, `--zero-copy-pad`.
- **Training:** `--epochs`, `--patience`, `--batch-size`, `--context-len`, `--seed`, `--num-workers`, `--early-stop-metric`, `--resume`.

### 6.2 Control-plane and sidecar tools

Scripts under `code/tools/`; flags `source`-verified, paths `path`-verified,
`not executed in this round`.

| Command | Flags |
|---|---|
| `agentops.py state-index` | rebuild state indexes |
| `agentops.py sync-facts [--check]` | render or check GENERATED blocks |
| `agentops.py gate g0\|g1\|g2` | run a quality gate |
| `agentops.py task-audit <task>` | check a task stayed inside its globs |
| `agentops.py pid <register\|list\|kill\|sweep> [--pid N] [--task T] [--command C] [--run-dir D]` | process registry |
| `agentops.py lock <claim\|release\|list\|renew\|sweep> [--zone Z] [--agent A] [--task T] [--hours H] [--pid N] [--apply] [--force-set]` | zone leases |
| `preflight_arm.py --arm <id> [--json]` | read-only preflight for one queued arm |
| `train_queue.py start` | launch the first pending arm |
| `train_queue.py stop --now` | kill the active process tree now |
| `train_queue.py stop --after-epoch` | stop after the current epoch persists |
| `train_queue.py run` | drain the queue sequentially |
| `gpu_thermal_log.py --out <json> [--interval 10] [--label L] [--lock-mhz N] [--thermal-warn-c 78] [--thermal-crit-c 85] [--thermal-crit-strikes 3] [--thermal-crit-window 6] [--thermal-crit-hits 3] [--thermal-grace-s 900] [--train-log F] -- <child cmd> ...` | thermal sidecar wrapping a training subprocess |
| `keep_awake.py --log <f> --requests-dir <dir> [--interval 60] [--assert-interval 600] [--initial-grace 30]` | long-lived power holder with runtime DISPLAY assertion |
| `eval_from_checkpoint.py --run-dir <dir> [--checkpoint <f>] [--metrics-name both_metrics.json]` | backfill Test-ID / Test-OOD metrics from checkpoint |
| `metric_suite.py --checkpoint <pt> [--splits test_id,test_ood] --out <json> [--bootstrap 1000] [--bootstrap-seed N] [--batch-size 64] [--data-dir D] [--limit-batches N]` | checkpoint-only quality metrics with bootstrap CIs |
| `status_snapshot.py [--once] [--watch] [--verify]` | queue / run directory snapshot renderer |
| `snapshot_run_code.py --run-dir <dir> [--check] [--gate]` | per-run code snapshot + provenance manifest |

## 7. Telemetry limits and exit codes (read-only facts)

On this WDDM host, `nvidia-smi --query-compute-apps` is not a reliable occupancy
source (graphical processes are counted as compute), `power.limit` reports
`[N/A]`, and `nvidia-smi -pl` is refused at the BIOS layer; the thermal sidecar
reads temperature / utilisation / memory only and never issues a power-limit
command. Exit-code ladder for the queue and terminal-state derivation: `0` clean
finish, `10` controlled pause after epoch, `1` wrapper / unexpected error,
`2` preflight refusal.
