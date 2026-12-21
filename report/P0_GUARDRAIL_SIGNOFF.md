# P0 Guardrail Signoff — Pre-Training Hard Gates

- Date: 2026-12-02 (Asia/Hong_Kong, UTC+08:00)
- Repository: `D:\Desktop\作业\COMP3057\3057Project`; git HEAD `93998d6`; working tree dirty, **no commit, no push, no lease forced**.
- Boundary: no training process was started, no GPU lock/clock write; all checks ran on CPU with a synthetic tiny vocabulary.
- Evidence log: `runs/tests/logs/PROTO-12-p0-guardrail.txt`.
- Scope note: morph files (`morph_model.py`, `morph_decode.py`, `morphology.py`) were not touched; they belong to the parallel P1 agent.

## Verdict summary

| Gate | Item | Verdict |
|---|---|---|
| P0-1 | Initialization: tied small-scale init; C0/C1 same scheme; std-ratio assertion | **PASS** |
| P0-2 | Config recording: resolved `embed_dim`; derived-dimension assertions | **PASS** |
| P0-3 | Snapshot + launch refusal: pre-epoch snapshot, complete manifest, arbitrary run dir | **PASS** |
| P0-4 | Six contract tests green; full suite pass count | **PASS** (51 passed) |

---

## P0-1 Initialization

### What was done

- The `tied_output_init` switch (default `"default"`) gains an explicit `uniform_01` scheme: AWD-LSTM `U(-0.1, 0.1)` on whichever matrix feeds the output head.
- **Same scheme on both arms.** Under `uniform_01`, the tied shared embedding and the untied `nn.Linear` output weight are both drawn from `U(-0.1, 0.1)`, so C0 (untied@256) and C1 (tied@256) differ only in sharing. The tied PAD row is re-pinned to zero after initialization.
- `learnable_logit_scale` remains **default off**; it is not exercised this round.
- The switch is opt-in only: `default` reproduces the historical N(0,1) / Kaiming path exactly.
- New CLI exposure: `--tied-output-init {default,uniform_01}`, `--learnable-logit-scale`, `--optimizer-param-groups`, `--asgd-exclude-norm-bias`, `--zero-copy-pad` in `code/train.py`; all default off/None.
- Assertion added: tied@256 and untied@256 under `uniform_01` have initial logit std within one order of magnitude (band `[0.5, 2.0]`); the failure message carries both std values and the measured ratio.

### Evidence

- Command: `& 'D:\Anything\python\python.exe' -m pytest tests/test_audit_contract.py -q`
- Output: `10 passed in 4.93s`.
- Probe measurement (synthetic V=16, H=8, seed 42, `uniform_01`): tied logit std `0.182835`, untied `0.181927`, **ratio `1.0050`** (band `[0.5, 2.0]`).
- Files: `code/nwlm/config.py` (`tied_output_init`, `learnable_logit_scale` defaults), `code/nwlm/models.py` (init block, untied-head match), `code/train.py` (CLI flags + overrides), `code/tests/test_audit_contract.py` (`test_08`, `test_10`).
- Default-off check: `Config().tied_output_init == "default"`, `Config().learnable_logit_scale is False` (`test_10`).

### Verdict: **PASS**

## P0-2 Config recording and derived dimensions

### What was done

- `Config.to_resolved_dict()` now writes the **resolved** embedding width into `embed_dim`; the raw configured width is preserved as `raw_embed_dim`, and `resolved_embed_dim` is kept for traceability. A consumer reading `config.embed_dim` sees the actually built width.
- The model asserts, at construction, that every derived layer consumes the resolved embedding width:
  - `embedding.embedding_dim == resolved_embed_dim`;
  - `lstm.input_size == resolved_embed_dim`;
  - `readout.lexical_query` in=`hidden_dim`, out=`resolved_embed_dim`; `readout.lexical_projection` in=`resolved_embed_dim`, out=`hidden_dim`;
  - `copy_head.generation_gate[0].in_features == 2*hidden_dim + resolved_embed_dim`.
- Each assertion prints both the built dimension and the expected resolved value (with `resolved_embed_dim` and `hidden_dim`) on failure.

### Evidence

- Probe: tied config `embed_dim=128, hidden_dim=256` → resolved dict `embed_dim=256`, `raw_embed_dim=128`, `resolved_embed_dim=256`; untied `embed_dim=128` unchanged.
- Test: `test_09_derived_layers_match_resolved_width` builds the attn+copy variant and checks every readout/copy-head dimension against the resolved width.
- Files: `code/nwlm/config.py` (`to_resolved_dict`), `code/nwlm/models.py` (`_check_resolved_dims`), `code/tests/test_audit_contract.py` (`test_09`).

### Verdict: **PASS**

## P0-3 Snapshot and launch refusal

### What was done

- Pre-launch order in `code/train.py`: startup lock check → out-of-tree path refusal → `collect_snapshot(run_dir)` before any data load or model work. A snapshot that cannot be written refuses to start (exit 2); any configured `data_dir` / `output_dir` / `results_dir` / `extra_data_dir` resolving outside the repository root refuses to start.
- Snapshot manifest (`code_snapshot/manifest.json`) records per file: `sha256`, `bytes`; plus `git_commit` (HEAD), `toolchain` (python, torch, CUDA, cuDNN), full `command_line`. After model build, resolved config, per-module parameter counts, GPU model, variant and seed are merged into the same manifest via `attach_snapshot_extras`.
- The snapshot tool works on **any** run directory, not only training arms: `code/tools/snapshot_run_code.py --run-dir <dir>`; `--check` verifies the snapshot against the copied files and the in-tree tree.
- Negative coverage: out-of-tree path refusal and tampered/missing snapshot cases are covered by `code/tests/test_provenance_and_launch.py`.

### Evidence

- Non-training probe directory `.p0_probe_nontraining`: snapshot wrote **19 files**; `--check` returned `passes: true, reasons: []`.
- Manifest keys: `command_line`, `files`, `git_commit`, `run`, `schema_version`, `toolchain`; file entry keys `bytes`, `sha256`; extras keys `config`, `parameters`, `seed`, `toolchain`, `variant`.
- Probe values: `git_commit=93998d69d4…`, `torch=2.7.1+cu118`, `cuda=11.8`, `cudnn=90100`; GPU name carried in `toolchain.gpu_name`.
- The probe directory was removed after evidence capture; no stray run artifact remains.
- Files: `code/nwlm/provenance.py` (`collect_snapshot`, `attach_snapshot_extras`, `config_paths_outside_tree`), `code/nwlm/training.py` (extras attach after manifest build), `code/train.py` (pre-launch ordering), `code/tools/snapshot_run_code.py`.

### Verdict: **PASS**

## P0-4 Six contract tests

| # | Contract | Test | Result |
|---|---|---|---|
| 1 | Tied weight shares one memory block (`data_ptr` equal; no `output.weight` key; `output_bias` present) | `test_01_tied_output_aliases_embedding_storage` | PASS |
| 2 | PAD row norm stays 0 after init and after 5 optimizer steps, tied and untied | `test_02_pad_row_zero_after_init_and_after_steps` | PASS |
| 3 | Tied/untied parameter counts equal the analytic formula, per module, tolerance 0 | `test_03_parameter_counts_match_analytic_formula` | PASS |
| 4 | Initial logit std in band: legacy tied inflated (>2.0); `uniform_01` fixed in `(0.05, 0.8)`; cross-arm ratio `[0.5, 2.0]` | `test_04_initial_logit_std_falls_in_switch_band`, `test_08_tied_untied_share_init_scale_band` | PASS |
| 5 | `tied=True` forward matches explicit `F.linear(h, E.T) + bias + PAD mask` bit-for-bit | `test_05_tied_forward_matches_explicit_linear` | PASS |
| 6 | Single repeated batch overfits to loss < 0.1; shared embedding receives a non-zero gradient | `test_06_single_batch_overfit_keeps_gradient_path` | PASS |

Supporting tests: `test_07` BPTT slice alignment, `test_09` derived dimensions, `test_10` audit switches default off, plus provenance/launch/sentinel/job-detachment tests in `test_provenance_and_launch.py`.

### Evidence

- Command: `& 'D:\Anything\python\python.exe' -m pytest tests/ -q --ignore=tests/test_equivalence_regression.py`
- Output: **`51 passed in 6.61s`** (48 pre-existing + 3 new P0 contract tests).
- The equivalence-regression test remains skipped by design; it runs at the next training window.

### Verdict: **PASS**

---

## Did anything change silently?

No default behavior was changed. Itemized:

1. **`tied_output_init` default stays `"default"`.** The historical N(0,1) tied path and Kaiming untied path are untouched unless an arm passes `uniform_01` explicitly (CLI flag or config override).
2. **`learnable_logit_scale` default stays `False`**; no scalar temperature parameter is created by default.
3. **`optimizer_param_groups`, `asgd_exclude_norm_bias`, `zero_copy_pad` default `False`**; the flat AdamW decay path, full-parameter ASGD average and copy-scatter path are unchanged by default.
4. **Opt-in-only behavior added:** under `uniform_01`, the untied head now also receives U(±0.1) to match the tied scheme. This branch is unreachable under the default setting; no historical arm numerics move.
5. **Snapshot/config format change:** `to_resolved_dict()` overwrites `embed_dim` with the resolved width and adds `raw_embed_dim`. This affects manifest/config snapshots only; it does not alter training forward/backward numerics.
6. **New CLI flags** all default to off/None; existing command lines behave as before.
7. No learning rate, dropout, weight decay, batch size, seed, corpus slice or other hyperparameter was changed. No historical checkpoint load path was altered.

Impact on historical arms: none under defaults. Any C0/C1 comparison arm must enable `uniform_01` explicitly and record it in the run manifest.

## C0 vs C1 unique-variable check

Target comparison arms (same variant, same corpus slice, same seed 42, same toolchain, retained snapshot):

| Field | C0 (untied@256) | C1 (tied@256) |
|---|---|---|
| `tie_weights` | `False` | `True` |
| `embed_dim` (configured) | 256 | 256 |
| `resolved_embed_dim` | 256 | 256 |
| `hidden_dim` | 256 | 256 |
| `tied_output_init` | `uniform_01` | `uniform_01` |
| `learnable_logit_scale` | `False` | `False` |
| `num_layers` | 2 | 2 |
| `dropout` | 0.3 | 0.3 |
| `batch_size` | 128 | 128 |
| `lr` | 5e-4 | 5e-4 |
| `context_len` | 32 | 32 |
| `seed` | 42 | 42 |
| `num_workers` | 0 | 0 |
| `early_stop_metric` | `word` | `word` |
| Attention / copy variant | matched at arm launch | matched at arm launch |
| Extra train ids / corpus slice | matched | matched |
| Output head | `nn.Linear(256 → V)` weight + bias | shared `E` alias + `output_bias` only |
| Parameter count | larger: separate output matrix | smaller: output matrix removed; difference is the unavoidable consequence of sharing |

The only deliberate model difference is whether the output matrix shares the embedding storage. The parameter-count difference follows mechanically from that choice and is recorded per module in the run manifest.

## Open items carried forward (not P0 blockers)

- Equivalence-regression 1-epoch reproduction: written, skipped, pending next training window.
- #8 cuDNN/native backend attribution: BLOCKED on a GPU profiler pass.
- Golden-standard 50-step loss freeze and any structural refactor start only after this P0 signoff, in the staged order agreed for the engineering-quality standard.
