# T-0025 R17 — A17 close-out

## Changes

### Queue `state/training_queue.json` — `A17_tied256_copy_s42`

- `early_stop_epoch`: **13 -> 17** (hook had copied `best_epoch=13`).
- `best_epoch=13`, `checkpoint=epoch_13.pt`, status, args, history
  (PAUSED then done), `pause_count=1` and every other field unchanged.
- Trace recorded in `early_stop_epoch_trace` (prior 13, corrected to 17,
  reason, source, timestamp).

Evidence: `results/copy_history.json` has 17 rows; E13 best val_loss
4.299086; E14 4.301129, E15 4.306269, E16 4.304032, E17 4.307801 — four
consecutive non-improving epochs, early stop at epoch 17.

### Registry `state/arm_registry.json` — `A17_tied256_copy_s42`

- `status`: **pending -> done**
- `exit_code`: added `0` (done-arm schema, matching A15/A16)
- `note`: trace pointing to `supervisor.exit.txt` (`wrapper exit 0 (source:
  child)`) and `results/copy_metrics.json` (`variant=copy`,
  `best_val_loss=4.299085704197154`), plus queue facts exit 0,
  `checkpoint=epoch_13.pt`, `best_epoch=13`, `early_stop_epoch=17`.

## Protection

- A18 (`running`) was read for safety but never written; registry A18 remains
  `pending`. `state/serve.pid.json` untouched. No commit, no GPU action, no
  running process touched.

## Verification

- Backups:
  - `state/training_queue.json.r17-bak-20261207T160041.json`
  - `state/arm_registry.json.r17-bak-20261207T160041.json`
- Order preserved; diff vs backups shows only A17 fields in each file.
- `reconcile_state.py --check`: exit 0, `drift_count=0`.
- `pytest test_arm_registry.py test_status_snapshot.py`: 41 passed.
