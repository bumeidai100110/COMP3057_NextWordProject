# T-0025 R19 — A18 top-level path repoint

## Changes

Queue-only (`state/training_queue.json`), arm `A18_tied256_interlyr_s42`.
Three top-level strings repointed from the R7 pre-rename segment
`a18-tied256-basic-interlyr-s42` to `a18-tied256-interlyr-s42`:

1. `args[27]` `--output-dir`
   -> `...\a18-tied256-interlyr-s42\checkpoints`
2. `args[29]` `--results-dir`
   -> `...\a18-tied256-interlyr-s42\results`
3. `expected_snapshot`
   -> `...\a18-tied256-interlyr-s42\code_snapshot\manifest.json`

Prior values recorded in `path_fix_trace` along with reason and targets.

## Deliberately untouched

- `history[0]/args`: frozen audit record, retains the old paths as fact.
- A18 status stays `PAUSED`, `exit_code=10`; `checkpoint` stays the repo-
  relative POSIX path `runs/2026-12-03-corpus-v2/a18-tied256-interlyr-s42/
  checkpoints/epoch_04.pt`.
- Old-name directory's retained `results/preflight.json` kept in place
  (R7 rename trace asset); nothing deleted.
- A13, A19 and every other queue arm untouched; no training started;
  no commit; no GPU action.

## Flag observation (not altered by this seat)

At verification time `state/control/stop_all.flag` was absent. `serve.log`
records `2026-12-07T17:34:49+08:00 | - | resume_prep | flags_cleared |
stop_after_epoch.flag and stop_all.flag removed before supervise resume` —
the flag was cleared by the serve/supervisor path before this R19 write;
this seat did not delete it and did not recreate it. No `active_run.json`;
pid 36120 (supervisor) and stale pid 7840 are both not alive; no queue arm
is `running`.

## Verification

- New dir checkpoints: `basic.pt`, `epoch_01.pt`..`epoch_04.pt` present.
- New snapshot `code_snapshot/manifest.json` exists (9910 B).
- Post-write scan: top-level `args` and `expected_snapshot` contain no
  `a18-tied256-basic-interlyr-s42`; the old segment remains only in the
  frozen `history[0]` args.
- Backup: `state/training_queue.json.r19-bak-20261207T175204.json`
- `reconcile_state.py --check`: exit 0, `drift_count=0`.
- `pytest test_arm_registry.py test_status_snapshot.py`: 41 passed.
