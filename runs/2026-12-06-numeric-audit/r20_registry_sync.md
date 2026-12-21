# T-0025 R20 — Registry terminal-state sync (A18 done, A13 FAILED)

## Changes

Registry-only (`state/arm_registry.json`). Queue file, `serve.pid.json`,
A19 entry and all other arms untouched.

### A18_tied256_interlyr_s42: PAUSED -> done

- `status`: PAUSED -> done; `exit_code`: 10 -> 0
- Dropped `paused_epoch=4` and `resume_from`; stripped the reconciler's
  `当前 PAUSED 于 epoch 04（exit 10）...` suffix from `controlled_variable`.
- Note appended with evidence: `supervisor.exit.txt` (`wrapper exit 0 (source:
  child)`), `basic_metrics.json` (`variant=basic`, best_val_loss
  4.3219617768682586), `basic_history.json` (16 rows, best epoch 12),
  checkpoint `epoch_12.pt`.

### A13_tied256_lemmaform_s42: pending -> FAILED

- `status`: pending -> FAILED; `exit_code`: added `1`
- Note appended: FAILED (exit 1, 0 training epochs, no checkpoint) — code bug
  at `code/nwlm/training.py:475`; the run manifest carried `WindowsPath`
  objects into `save_json`/`json.dump`, raising
  `TypeError: Object of type WindowsPath is not JSON serializable`.
  Code serialization defect; not a machine/thermal problem, not a config
  error. Reset/retry deferred to the GPU seat after A19.
- Evidence: `supervisor.exit.txt` (`wrapper exit 1 (source: child)`),
  `wrapper.err.log` traceback, `thermal/finished.json` (exit_code 1,
  finished_at 2026-12-07T19:06:56+08:00).

## Protection

- A19 (`running`) registry entry left `pending`; not retried, not touched.
- A13 not retried; reset deferred per instruction.
- No commit; no GPU action; queue ledger not modified.

## Verification

- Backup: `state/arm_registry.json.r20-bak-20261207T200931.json`
- Order preserved; diff vs backup shows only A18/A13 registry fields.
- `reconcile_state.py --check`: exit 0, `drift_count=0`.
- `pytest test_arm_registry.py test_status_snapshot.py`: 41 passed.

## Out-of-scope observation (not changed this round)

- A18 queue `early_stop_epoch=12` equals `best_epoch=12` while
  `basic_history.json` has 16 rows — same hook-mismatch pattern as A16/A17.
  Flagged for a later queue-side correction; not touched here.
