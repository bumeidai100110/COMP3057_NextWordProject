# Code Changes — attn + morph Combined Cell and Seed Robustness

All code, comments, docstrings, logs and notes in this round are English.
No existing checkpoint or original result JSON was overwritten; every new
result was written into a new directory under `runs\2026-11-26-attn-morph\`.

## 1. Morph readout switch (feature, default behaviour unchanged)

### New configuration field
- `nwlm/config.py`: added `morph_readout: str = "flat"` to `Config`. Accepted
  values: `flat` (default) and `attn`. The field flows through
  `Config.to_dict()` / `Config.from_dict()` unchanged, so it round-trips
  through checkpoint configs.

### Model (`nwlm/morph_model.py`, `DualHeadLM`)
- Imported `DualViewAttentionReadout` from `nwlm/models.py`.
- A readout submodule is constructed **only** when `morph_readout == "attn"`.
  With the default `flat`, `self.readout is None` and no extra parameters or
  state-dict keys are introduced.
- Split the encoder into:
  - `encode_parts(context)`: returns `(token_embeddings, lstm_states, final_state)`.
  - `encode(context)`: kept for backward compatibility, returns the last-step
    LSTM hidden state only.
  - `readout_hidden(context)`: hidden state consumed by the heads. `flat`
    returns the last-step state; `attn` routes embeddings + LSTM states through
    the dual-view attention readout fused onto the final state.
- `forward()` now heads the dropout-wrapped `readout_hidden` instead of the raw
  `encode()` output.
- An invalid `morph_readout` value raises `ValueError`.

### CLI wiring
- `train_morph.py`: new `--readout {flat,attn}` (default `flat`), passed into
  the `Config`; the chosen value is stored in the checkpoint config.
- `evaluate_morph.py`: new optional `--readout {flat,attn}`. The model is
  rebuilt from the checkpoint config (`Config.from_dict(checkpoint["config"])`)
  so an `attn` checkpoint reconstructs its readout automatically; an explicit
  `--readout` overrides the stored value. Head-facing hidden in the eval loop
  now comes from `readout_hidden()`. The hard-coded lemma convention reference
  check is skipped for the `attn` readout (those references were calibrated on
  the flat M2 checkpoint) and recorded as `skipped` in the eval JSON.
- `nwlm/morph_decode.py`: `encode()` prefers `readout_hidden()` when the model
  exposes one, otherwise falls back to the legacy `encode()`.

### Default-path invariance (verified)
- Flat `DualHeadLM` state-dict keys match the legacy M2 checkpoint exactly
  (18 keys), and the flat parameter count is reproduced as **7,251,527**.
- The legacy `m2.pt` reloads with `readout is None` and 7,251,527 parameters.
- The combined `attn+morph` checkpoint has 7,844,295 parameters
  (= 7,251,527 + the 592,768-parameter readout delta already measured between
  basic and attn Stage-1 variants).

### New unit tests
- `tests/test_morph_model.py`, section 8 ("Morph readout switch"):
  default `flat`; flat model has no readout submodule; flat state-dict keys
  match the legacy set; `attn` builds the readout and returns the correct
  hidden/forward shapes; config round-trips `morph_readout`; invalid value
  raises `ValueError`.

## 2. Defects fixed in this round

### 2.1 Early-stop bookkeeping mismatch (`nwlm/training.py`)
- Defect: the early-stop comparison used `tracked_loss` (word-target surface
  loss when `early_stop_metric == "word"`) but wrote the best marker back as
  `best_val_loss = val_loss` (the full loss). After epoch 1, subsequent word
  losses could no longer beat the stored full-loss value, so the patience
  counter ran to `patience` and training stopped early even while the tracked
  word loss was still improving.
- Fix: `best_val_loss = tracked_loss`; the `best_state` snapshot is taken on
  the tracked-best epoch, so patience and the restored weights follow the same
  metric the early stop was configured on. The default `early_stop_metric`
  (`"word"`) is unchanged.
- Evidence: the first basic seed-43 run under the old code stopped at epoch 5
  while val word PPL was still dropping (222 -> 141), and its Test-ID word
  PPL came out at 224.13 / top-1 0.1210. That run was archived without being
  used as a result:
  `checkpoints/basic_seed43_invalid_earlystop/`,
  `results/basic_seed43_invalid_earlystop/`; raw log `TRAIN-02.txt`.
  A second, interrupted seed-44 attempt (no checkpoint written) was archived
  as `basic_seed44_invalid_interrupted/`.

### 2.2 Verbose generation-stats `NameError` (`nwlm/training.py`)
- Defect: the verbose tail referenced `generation_stats`, a variable local to
  `evaluate_variant`, so the process exited non-zero after checkpoint/metrics
  were saved.
- Fix: read `generation = evaluated.get("generation")` and print the
  distinct-1 / repeated-4gram block only when it is non-empty; the process now
  exits 0 after saving artifacts.

### 2.3 Morph training loop audit (`train_morph.py`)
- The M2 loop tracks its own metric correctly: `tracked_loss =
  val_result["word_loss"]`, `is_best = tracked_loss < best_val_loss`, and
  `best_val_loss = tracked_loss` with the state snapshot taken on the same
  improvement. No change was required there.

## 3. Alpha interpolation scan (`code/alpha_scan.py`)
- New standalone script: on one M2 checkpoint, evaluates
  `p_alpha = alpha * p_flat + (1 - alpha) * p_composed` over
  `alpha in {0, 0.25, 0.5, 0.75, 1}` on val / test_id / test_ood, with the
  word-target, OOV-target, frequency-band and OOV-band accumulators matching
  `evaluate_morph.py`. The selected alpha minimises validation word-target
  NLL only; Test-ID / Test-OOD are reported afterwards.
- Endpoint handling: at `alpha = 1` the flat log-softmax is used directly (no
  exp/log round-trip), so the endpoint reproduces the retained flat head
  exactly; at `alpha = 0` the composed log-probabilities are used directly.

## 4. Reproduction conditions (thermal)
- GPU clock lock applied via `nvidia-smi -lgc 1600,1800`; power/thermal
  readings for every run are recorded in the header of its `runs/tests/logs/`
  entry. Runs are strictly serial: one training process at a time, with a
  5+ minute cooldown between heavy runs. Epoch counts and batch sizes were not
  reduced for time.
