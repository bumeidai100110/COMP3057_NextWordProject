# Partial eval note: A08 paused after epoch 2

> **SUPERSEDED — do not cite.** Superseded by the 13-epoch terminal metrics
> (exit 0); the 2-epoch paused values 97.1407 / 103.4887 are retained as
> evidence only and must not be cited. Terminal metrics live in
> `results/both_metrics.json` (Test-ID ppl 90.7652, Test-OOD ppl 100.2190).

- Arm: `A08_tied256_interlyr_s43`
- Run directory: `runs/2026-12-03-corpus-v2/a08-tied256-interlyr-s43`
- Machine-readable marker: `results/partial_eval.json`

## Status

The arm was paused by the `state/control/stop_after_epoch.flag` sentinel,
which was hit after epoch 02. It completed **2 of 30 planned epochs** and the
wrapper exited **10** (`supervisor.exit.txt`: `wrapper exit 10 (source:
child)`). Exit 10 here is a controlled pause, **not a training failure**: no
traceback, no OOM, no thermal trip. The queue/registry terminal-state
write-back for this pause is handled by the T-0025 reconciliation pass once the
terminal-state derivation tool lands; this note records the disk evidence.

Retained checkpoints: `checkpoints/epoch_01.pt`, `checkpoints/epoch_02.pt`,
`checkpoints/both.pt`.

## What is partial

The eval in `results/both_metrics.json` was run against the 2-epoch paused
checkpoint. The following keys are partial and must not be read as a converged
arm result: `best_val_loss`, the `test_id` / `test_ood` `n`, `loss`,
`perplexity`, `top1`, `top5`, every `subsets.*` figure, `copy_diagnostics` and
`generation`. The machine-readable list lives in
`results/partial_eval.json` → `keys_that_are_partial`.

Headline partial values (four decimals, from `both_metrics.json`):

| Split | Perplexity | Top-1 | Top-5 |
|---|---:|---:|---:|
| Test-ID | 97.1407 | 0.2319 | 0.4618 |
| Test-OOD | 103.4887 | 0.2248 | 0.4512 |

**These two eval numbers must not enter any conclusion table, comparator,
paired bootstrap, rank table or gate verdict.** They describe an under-trained
pause checkpoint only.

## Provenance

- `results/both_history.json`: epochs 1 and 2 only.
- `results/both_metrics.json`: `"paused": true`.
- `supervisor.exit.txt`: `wrapper exit 10 (source: child)`.
- `thermal/finished.json`: `exit_code: 10`, `clock_released: true`.
- `state/control/stop_after_epoch.flag`: requested 2026-12-06T03:13+08:00 for
  this arm.
- In-run thermal record: `thermal/thermal-attempt01.json` (113 samples, peak
  83.68 C, mean 80.63 C, peak power 86.78 W, lock 1900 MHz requested / 1905
  actual, acquired and released).

## Supersession

`superseded_by`: the resume run will overwrite `both_metrics.json` and the
checkpoints; keep this note as the pause record. Until the resume completes,
the A08 eval figures above stay marked partial.
