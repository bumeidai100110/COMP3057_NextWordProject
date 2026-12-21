# A08 empty shell — quarantined under T-0025 (2026-12-06)

Arm: `A08_tied256_interlyr_s43` (seed 43, interlayer attention, replica of A07).

## What happened

The original directory `a08-tied256-interlyr-s43` was renamed to
`a08-tied256-interlyr-s43.shell-empty`. Nothing was deleted.

## Disk evidence at quarantine time

- `checkpoints/` — empty; no `epoch_*.pt`, no `both.pt`.
- `results/` — empty; no `both_metrics.json`, no `both_history.json`, no
  `rank_stats.json`, no `data_stats.json`.
- No `supervisor.exit.txt`, no `thermal/` record, no `launch.pid.json`, no
  `queue-launcher.log`.

## Verdict

This directory is an empty shell that never held a training attempt. It must
not be reported as a finished, failed or live arm. The A07→A08 gate record
that mislabeled the launch is corrected in
`state/gates/A07_tied256_interlyr_s42__A08_tied256_interlyr_s43.CORRECTION.md`;
the arm that gate actually launched was A14, not A08.

## What happens next

A08 remains `pending` in the training queue. When it launches, the launcher
creates a fresh canonical directory `a08-tied256-interlyr-s43`. This
quarantined directory is evidence only: do not reuse it, do not write into it,
and do not count its contents as a run.
