# T-0025 R15 — A16 early_stop_epoch correction

## Change

`state/training_queue.json`, arm `A16_tied256_attn_s42`:

- `early_stop_epoch`: **7 -> 11**
- `best_epoch=7`, `checkpoint=epoch_07.pt`, status, args, history rows and
  every other field unchanged.
- Trace recorded in `early_stop_epoch_trace` (prior 7, corrected to 11,
  reason, source, timestamp).

Evidence: `results/attn_history.json` has 11 rows; E07 best val_loss
4.287563; E08 4.289311, E09 4.295457, E10 4.293883, E11 4.304273 — four
consecutive non-improving epochs, early stop at epoch 11. The hook had copied
the best epoch (7) into the early-stop field.

## A15 check

`A15_tied256_basic_s42` `early_stop_epoch=18` (best 14, 18 history rows) —
already correct, **no change**.

## Scan

All other done arms have `early_stop_epoch == history row count`; A16 was the
only mismatch.

## Verification

- Backup: `state/training_queue.json.r15-bak-20261207T013444.json`
- Order preserved; diff vs backup shows only A16 `early_stop_epoch` and the new
  `early_stop_epoch_trace` field.
- `pytest test_arm_registry.py test_status_snapshot.py`: 37 passed.
- `reconcile_state.py --check`: **exit 1, 1 drift** —
  `A16_tied256_attn_s42` registry `pending` vs expected `done` (queue already
  done). This registry-status lag pre-existed the epoch fix (registry was
  pending in the R14 backup); it is not caused by this correction and was not
  applied in this round. `state/serve.pid.json` untouched; queue order/status
  unchanged; no commit, no GPU action.
