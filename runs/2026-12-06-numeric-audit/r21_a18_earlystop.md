# T-0025 R21 — A18 early_stop_epoch backfill

## Change

Queue-only (`state/training_queue.json`), arm `A18_tied256_interlyr_s42`:

- `early_stop_epoch`: **12 -> 16** (hook had copied `best_epoch=12`).
- `best_epoch=12`, `checkpoint=epoch_12.pt`, status, args, history and every
  other field unchanged.
- Trace recorded in `early_stop_epoch_trace` (prior 12, corrected to 16,
  reason, source, timestamp).

Evidence: `results/basic_history.json` has 16 rows; E12 best val_loss
4.321962; E13 4.322351, E14 4.325910, E15 4.323745, E16 4.325663 — four
consecutive non-improving epochs, early stop at epoch 16.

## Read-only cross-checks (no change)

- A16: done, best 7, `early_stop_epoch=11` — correct.
- A17: done, best 13, `early_stop_epoch=17` — correct.
- A13: FAILED, `early_stop_epoch=null` (0 epochs) — correct.
- A19: running, non-terminal, left untouched.

## Verification

- Backup: `state/training_queue.json.r21-bak-20261207T201939.json`
- Order preserved; diff vs backup shows only A18 `early_stop_epoch` and the new
  `early_stop_epoch_trace` field.
- `reconcile_state.py --check`: exit 0, `drift_count=0`.
- `pytest test_arm_registry.py test_status_snapshot.py`: 41 passed.

A19 not touched, A13 not retried, no commit, no GPU action.
