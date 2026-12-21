# T-0025 R18 — A18 registry sync to PAUSED

## Change

Registry-only (`state/arm_registry.json`), arm `A18_tied256_interlyr_s42`:

- `status`: **pending -> PAUSED**
- `exit_code`: added `10`
- `paused_epoch`: added `4`
- `controlled_variable`: appended the reconciler's PAUSED suffix
  (`当前 PAUSED 于 epoch 04（exit 10），可从 epoch_04.pt 续跑`)
- `note`: trace pointing to the three disk evidence sources.

### Evidence

- `supervisor.exit.txt`: `wrapper exit 10 (source: child)`
- `thermal/finished.json`: `exit_code=10`,
  `finished_at=2026-12-07T16:11:13+08:00`, `clock_released=true`
- `results/basic_history.json`: 4 rows; E04 best val_loss 4.415007
- Queue side (read-only): PAUSED, `exit_code=10`, `best_epoch=4`,
  `stopped_at_epoch=4`, checkpoint `epoch_04.pt`, `pause_count=1`.

## Protection

- Queue file not written; `state/control/stop_all.flag` retained untouched.
- A13 and A19 registry entries remain `pending`; no start/resume triggered;
  no commit; no GPU action.

## Verification

- Backup: `state/arm_registry.json.r18-bak-20261207T162416.json`
- Order preserved; diff vs backup shows only the A18 entry fields above.
- `reconcile_state.py --check`: exit 0, `drift_count=0`.
- `pytest test_arm_registry.py test_status_snapshot.py`: 41 passed.
