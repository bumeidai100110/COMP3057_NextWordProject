# T-0025 Round 8 — Variant-aware reconciler + A15 backfill

## Change (runs/tools/reconcile_state.py only)

The reconciler previously hardcoded `both_metrics.json` / `both_history.json`,
so a `variant=basic` arm read empty evidence and filled `best_epoch=None`,
`early_stop_epoch=None`.

New resolution ladder (`_resolve_artifact`, line 118), no guessing:

1. legacy `both_<kind>.json` (both arms, unchanged path);
2. `<variant>_<kind>.json` (variant parsed from the queue args);
3. single non-both `*_<kind>.json` glob match;
4. missing or ambiguous multi-match -> `None` (unknown), never a guess.

Other status / exit-code / evidence-conflict rules are unchanged.

## A15 backfill (`--apply`, evidence from disk)

| field | value |
|---|---|
| status / exit_code | done / 0 |
| exit_source | `supervisor.exit.txt` (preserved, not downgraded) |
| best_epoch | 14 (val_loss 4.3362813) |
| early_stop_epoch | 18 |
| checkpoint | `checkpoints/epoch_14.pt` (best epoch, not last epoch) |
| finished_json | `thermal/finished.json` |
| pause_count | 0 (unchanged) |
| history | 1 row, not duplicated |

The prior closure hook wrongly recorded `epoch_17.pt` (last epoch). The
top-level checkpoint and the single done history row now point to `epoch_14.pt`;
the prior value is kept in the history `corrections` trace, `pre_r8_a15.json`,
and the r8 queue backup.

- Metrics: `results/basic_metrics.json`
- History: `results/basic_history.json` (18 rows)
- Registry A15: `pending -> done`, exit_code 0; anchor 8,295,189 and parent
  `A01_tied256_base_s42` preserved.

## Verification

- `reconcile_state.py --check`: exit 0, **drift 0**.
- Sample A08 (`both` arm): still done, best 9 / early 13,
  `epoch_09.pt`, exit_source `child`, pause_count 1, 2 history rows; field-level
  identical to the pre-apply backup.
- A01/A02/A03/A04/A05/A06/A07/A11/A14 unchanged; A12 and A16–A19 pending,
  untouched.

## Known code-side follow-up (not modified here)

One test still fails:
`test_arm_registry.py:138-139` `test_finished_arm_metrics_config_dirs_exist`.
It hardcodes `both_metrics.json` for every done arm; A15 ships
`basic_metrics.json` only. The evidence file exists with valid
`config.output_dir` / `config.results_dir`; the test needs the same
variant-aware resolution. This is the code zone, owned by the code unit.

Full pytest: 557 collected, 1 failure (above), 0 errors, 1 skipped.

## Backups

- `state/training_queue.json.r8-bak-20261206T232949.json`
- `state/arm_registry.json.r8-bak-20261206T232949.json`
- `runs/2026-12-06-numeric-audit/pre_r8_a15.json`
