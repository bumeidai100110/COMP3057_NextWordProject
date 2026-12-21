# Proposal: module-isolation arms (basic / attn / copy)

> **Proposal only. This is not approved for the queue and occupies no GPU.**
> No arm below may be enqueued, launched, or allocated GPU time until an
> explicit approval decision is recorded.

## Purpose

A01 (`A01_tied256_base_s42`) ships the `both` configuration: attention
readout and copy head are both present. To separate which module carries the
observed behavior, three isolation arms toggle one module at a time against the
same A01 backbone, data contract and hyperparameters.

## Baseline alignment (every arm inherits these from A01)

- Tied weights, hidden/resolved embedding width 256; `--tie-weights`,
  `--tied-output-init uniform_01`.
- Seed 42; `--early-stop-metric all`; epochs 30; `--num-workers 0`.
- v2 data contract: `half_4245162_seed42.json` subset, `manifest_v2.json`,
  `vocab_mf4.json`, `--min-freq 4`; frozen vocabulary V=28,181.
- No interlayer attention, no copy auxiliary loss, no residual/ctx-key copy
  mechanism flags on these arms.

## Arms and variant switches

Switch table verified against `code/nwlm/registry.py` (`apply_flags`, lines
161-166; variant specs 63-90).

| Arm | `--variant` | `use_attention` | `use_copy` | What is open |
|---|---|---|---|---|
| ISO-basic | `basic` | False | False | Plain LSTM readout only; neither module. |
| ISO-attn | `attn` | True | False | Attention readout on top of the LSTM; copy head off. |
| ISO-copy | `copy` | False | True | Copy head over the final LSTM state; attention readout off. |

A01 itself remains `both` (`use_attention=True, use_copy=True`) and is **not
rerun**. The three arms are compared against the existing A01 checkpoint and
metrics.

## Expected parameter counts

- Reference anchor (shipped A01, tied @256, V=28,181): **9,479,190**
  (`arm_spec.ANCHORS[(True, 256)]`, reconciled against the shipped checkpoint).
- The registry exposes only the attention/copy switches, not per-variant
  parameter totals. Per-arm totals for ISO-basic / ISO-attn / ISO-copy are
  **preflight 后填**: they must be read from a preflight
  `build_model(vocab_size, cfg)` build (`param_breakdown()` summed over
  `numel`), not estimated here. No placeholder count is recorded below.

| Arm | Expected params | Source |
|---|---|---|
| ISO-basic | preflight 后填 | preflight build, tied @256, V=28,181 |
| ISO-attn | preflight 后填 | preflight build, tied @256, V=28,181 |
| ISO-copy | preflight 后填 | preflight build, tied @256, V=28,181 |

## Order and gating

1. ISO-basic, then ISO-attn, then ISO-copy (strict order).
2. Each arm must pass `post_arm_gate` before the next arm starts; a hold or
   refusal halts the sequence and waits for a human decision.
3. Estimated total GPU time: **three times the A01 single-arm measured
   duration**; A01 early stopped at epoch 12 (best epoch 8). Per-arm wall-clock
   is taken from the A01 measured 13-epoch run; this proposal does not break
   the budget into days or weeks.

## Risk: single-seed comparison

These arms and A01 are a **single-seed** comparison (seed 42). If a module's
mechanism effect is smaller than the seed noise band, the difference is not
decidable from this set. The seed-noise reference bounds already recorded in
this project are ID **0.2555** and OOD **0.3731**; a measured gap inside that
band must be reported as inconclusive, not as a module win or loss. Additional
seeds would be required to separate a smaller mechanism effect from seed
variance, and that is a separate approval decision.
