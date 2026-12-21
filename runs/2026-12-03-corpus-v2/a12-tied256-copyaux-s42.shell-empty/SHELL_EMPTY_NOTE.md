# A12 empty shell — quarantined under T-0025 (2026-12-06)

Arm: `A12_tied256_copyaux_s42` (seed 42, A11 structure plus copy auxiliary
loss lambda 0.5).

## What happened

The original directory `a12-tied256-copyaux-s42` was renamed to
`a12-tied256-copyaux-s42.shell-empty`. Nothing was deleted.

## Disk evidence at quarantine time

- `checkpoints/` — empty; no `epoch_*.pt`, no `both.pt`.
- `results/` — empty; no `both_metrics.json`, no `both_history.json`, no
  `rank_stats.json`, no `data_stats.json`.
- No `supervisor.exit.txt`, no `thermal/` record, no `launch.pid.json`, no
  `queue-launcher.log`.

## Verdict

This directory is an empty shell that never held a training attempt. It must
not be reported as a finished, failed or live arm.

## What happens next

A12 remains `pending` in the training queue. When it launches, the launcher
creates a fresh canonical directory `a12-tied256-copyaux-s42`. This
quarantined directory is evidence only: do not reuse it, do not write into it,
and do not count its contents as a run.
