# T-0025 R16 — A16 registry status sync (closing drift)

## Change

`state/arm_registry.json`, arm `A16_tied256_attn_s42`:

- `status`: **pending -> done**
- `exit_code`: added `0` (done-arm schema, matching A15)
- `note`: trace pointing to `supervisor.exit.txt` (`wrapper exit 0 (source:
  child)`) and `results/attn_metrics.json` (`variant=attn`,
  `best_val_loss=4.287563146075048`), plus queue facts exit 0,
  `checkpoint=epoch_07.pt`, `best_epoch=7`, `early_stop_epoch=11`.

No other registry entry changed; queue untouched; `state/serve.pid.json`
untouched; no commit; no GPU action.

## Verification

- Backup: `state/arm_registry.json.r16-bak-20261207T013627.json`
- Order preserved; diff vs backup shows only A16 `status`, `exit_code`, `note`.
- `reconcile_state.py --check`: exit 0, `drift_count=0` (queue / registry /
  disk agree).
- `pytest test_arm_registry.py test_status_snapshot.py`: 37 passed.
