# NEEDS CODE CHANGE — T-0028 predict CLI gaps

Task: T-0028 prompt output comparison across the v2 ten arms. This task did **not**
modify `code/`; the driver in this directory calls the existing `nwlm` Python API
directly to work around the CLI gaps listed below. Items below are filed for the
code unit; they are recorded here so the workaround is auditable.

## Environment used

- Interpreter: `D:\Anything\python\python.exe`
- torch `2.7.1+cu118`, CUDA available, device `cuda` (RTX 4080 Laptop GPU)
- Driver: `runs/2026-12-06-prompt-compare/run_prompt_compare.py`

## What `code/predict.py` already supports

- `--checkpoint`, `--prompt`, `--generate`, `--max-len`, `--temperature`, `--top-k`
- Top-5 next words with probabilities (stdout, 6-decimal print)
- Continuation text via `--generate`
- Greedy decoding: `temperature <= 0` takes the argmax branch in
  `nwlm.generation.generate_text`; `--top-k` is ignored on that branch

## Gaps found

### 1. No seed control for sampled decoding

- CLI surface: no `--seed` flag; `generate_text` exposes no seed parameter.
- Requirement: sampled column must run prompt 1 with `temperature 0.8`,
  `top-k 10`, fixed `seed 1234`; results must be reproducible.
- Current workaround: the driver calls `nwlm.utils.set_seed(1234)` immediately
  before the sampled loop for each arm. This is an API-level workaround, not a
  CLI exposure.
- Requested change: add a `--seed` (or `do_sample` / `--sample` with seed) flag
  to `predict.py` and thread it into the generation loop.

### 2. `mean_p_generate` is not surfaced

- The copy head returns `p_generate` in its aux dict
  (`models.py` copy head forward), and `forward_with_aux` propagates it, but
  `generate_text` does not collect or return it, and `predict.py` never prints it.
- Requirement: copy arms need `mean_p_generate` per prompt (gate opening
  probability, averaged over the prompt forward step and continuation steps).
- Current workaround: the driver reads `aux["p_generate"]` at the prompt forward
  and at every greedy continuation step, then averages.
- Requested change: return per-step `p_generate` (and its mean) from
  `generate_text`; optionally print a `mean_p_generate` line in `predict.py`.

### 3. Copy-attention argmax position and token are not surfaced

- The copy head returns `copy_attention` `[B, T]` over context positions, but
  neither `generate_text` nor `predict.py` exposes the argmax position, its
  surface token, its weight, or the mass on a named context token.
- Requirement: per prompt, record copy-attention argmax position, token, weight,
  and the mass on the target context token (for prompt 3, the `casaubon` slot).
- Note: `casaubon` is OOV in this vocab and is encoded as `<unk>`; the driver
  matches the slot by prompt-token position, and records both the surface token
  and the decoded `<unk>` id.
- Current workaround: the driver reads `aux["copy_attention"]`, takes
  `argmax(dim=1)`, and indexes the prompt token list / `context_ids`.
- Requested change: expose copy-attention diagnostics from the generation/predict
  path (argmax position, token, weight, optional named-token mass).

### 4. No structured JSON output

- `predict.py` prints human-readable stdout only; there is no `--json` that
  returns top-5 words and probabilities, continuation tokens, and diagnostics in
  one record.
- Requirement: per-arm raw records with top-5 (word + 4-decimal probability),
  continuation tokens, copy diagnostics, and the executed command line.
- Current workaround: the driver builds the JSON records itself.
- Requested change: add a `--json` output mode to `predict.py` (or a library
  helper) that returns the same structure the driver currently assembles.

## Arm-level copy-head classification

All ten v2 checkpoints load `use_copy=True` and `use_attention=True` in their
manifest config; `model.copy_head is not None` for every successful arm. Arm
differences are the copy-score mechanism switches, recorded per arm in the arm
JSON: `copy_embed_score` (a05), `copy_embed_residual` (a06, failed to load),
`copy_ctx_key` (a11, a14), `interlayer_attn` (a07, a08), standard MLP copy score
otherwise. No arm in this set lacks a copy head.

## Failed arm

- `a06-tied256-copyresid-s42`: `checkpoints/both.pt` is missing. Only
  `epoch_01.pt` … `epoch_11.pt` are present; the best-state export (`both.pt`)
  was never written. Per the task contract the driver did **not** silently
  substitute an epoch checkpoint. Failure record with traceback is in
  `a06-tied256-copyresid-s42.json`.
