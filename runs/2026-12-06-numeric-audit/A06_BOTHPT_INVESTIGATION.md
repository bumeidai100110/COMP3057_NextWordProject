# A06 missing `both.pt` investigation (T-0025 round 6)

Arm: `A06_tied256_copyresid_s42`
Run dir: `runs/2026-12-03-corpus-v2/a06-tied256-copyresid-s42`
Scope: read-only disk audit; no training launched, no clock lock, no code/state
edit. Lease taken and released within the audit window.

## Verdict in one line

The epoch loop **completed normally** (early stop at epoch 12, best epoch 8),
but the original child process **disconnected during the post-training
Test-ID / Test-OOD evaluation**, before the final-bundle write step was
reached. This is **not** a nonzero training exit and **not** an in-process
exception that was logged; the `exit_code: 0` in `thermal/finished.json` is a
backfilled convention written later by `eval_from_checkpoint`, not the original
child's exit code.

**A06 is not a failed arm.** Its Test metrics are usable
(Test-ID PPL 89.8518 / n 824,923; Test-OOD PPL 99.1439 / n 554,203, from
`results/both_metrics.json`). Only the reproducible final bundle
`checkpoints/both.pt` is missing; the best-state snapshot `epoch_08.pt` is
present. Do **not** delete A06 from any results table on this account.

## Evidence on disk

### Exit / thermal records

- `supervisor.exit.txt`: **absent** for this arm (unlike a clean closeout that
  records `wrapper exit 0 (source: child)`).
- `thermal/finished.json`:
  - `exit_code: 0`, `finished_at: 2026-12-05T16:31:35+08:00`
  - `finished_by: eval_from_checkpoint`, `backfilled: true`
  - `exit_reason: training_completed_then_disconnected_during_eval`
  - `checkpoint: epoch_08.pt`, `best_val_loss: 4.259528700692616`
  - note: "Backfilled after the post-training evaluation disconnect; this file
    was not written by the original training process."
- `thermal/heartbeat.json`: child pid 29124, `t_s 5098.3`, thermal `ok`,
  crit strikes 0; heartbeat stops there.
- `wrapper.err.log`: 0 bytes (no Python traceback captured).

### Metrics and history

- `results/both_history.json`: 12 epochs; best epoch 8 (val_loss
  4.259528700692616); epochs 9–12 no improvement, early stop after 4.
- `results/both_metrics.json`: `paused: false`, Test-ID PPL 89.8518
  (n 824,923), Test-OOD PPL 99.1439 (n 554,203). Written by the later
  `eval_from_checkpoint` backfill from `epoch_08.pt`.
- `training.log` tail:

  ```
  Epoch 12/30 | train 4.1504 | val 4.2839 | val ppl 72.52 | word ppl 116.59 | 6m 58s
  [Early stopping] No improvement for 4 epochs.
  [Eval] Test-ID
  [Eval] Test-OOD
  ```

  The log ends after the Test-OOD eval print. There is no `[Save] Checkpoint`
  line and no traceback.

### Checkpoints on disk

- Present: `epoch_01.pt` … `epoch_11.pt` (11 epoch snapshots).
- Absent: `epoch_12.pt`, `both.pt`; no `*.tmp` sibling left behind.
- `epoch_12.pt` is absent by loop design: the early-stop `break` fires before
  the epoch checkpoint is serialized (see code line map below).

### Queue / registry terminal fields

- Queue A06: `status done`, `exit_code 0`, `exit_source thermal/finished.json`,
  `checkpoint .../epoch_08.pt`, `early_stop_epoch 12`, `best_epoch 8`,
  `pause_count 0`. The queue note already records that the run died between
  the eval prints and the metrics write, that metrics were restored from
  `epoch_08.pt` via `eval_from_checkpoint`, and that the arm must not be
  relaunched.
- Registry A06: `status done`, `exit_code 0`; `paused_epoch` / `resume_from`
  cleared.

## Where `both.pt` is written, and the condition

Code map (live `code/`, read-only):

| Step | Location | Behavior |
|---|---|---|
| Early-stop break | `code/nwlm/training.py:616-619` | On patience exhaustion the loop `break`s before the epoch checkpoint payload is built. |
| Epoch snapshot save | `code/nwlm/training.py:637-638` | `epoch_NN.pt` written after the break check; an early-stop break skips this for the final epoch. |
| Restore best state | `code/nwlm/training.py:653-654` | `model.load_state_dict(best_state)` after the loop. |
| History / plot | `code/nwlm/training.py:656-658` | History JSON and training plot persisted. |
| Post-training eval | `code/nwlm/training.py:660-662` | `evaluate_variant(...)` runs Test-ID then Test-OOD. |
| **Final bundle save** | `code/nwlm/training.py:678-694` | `torch.save({...}, both.pt)` — reached only after `evaluate_variant` returns. |
| Metrics JSON save | `code/nwlm/training.py:695-696` | `both_metrics.json` written after the bundle. |

The `both.pt` write condition is therefore: **the trainer must finish
`evaluate_variant` without the process dying**; the bundle is serialized on the
normal completion path, after eval. It is not written on the pause break, and
it is not written if the process disconnects during eval.

Why A06 did not satisfy it: training reached the eval phase (both eval prints
appear in the log), but the child disconnected before `evaluate_variant`
returned, so execution never reached `training.py:679`. The later
`eval_from_checkpoint` backfill only rewrites `both_metrics.json` and
`thermal/finished.json` (`code/tools/eval_from_checkpoint.py:228-264`,
`182-209`); it deliberately does **not** repack `both.pt`.

## Is this a single-point accident or a common cause?

Survey of the 10 v2 main arms:

| Arm | `both.pt` | Size (B) | mtime |
|---|---|---:|---|
| A01 tied256 base s42 | present | 38,720,655 | 12-03 22:33:48 |
| A02 untied256 base s42 | present | 67,579,980 | 12-03 20:46:58 |
| A03 untied128 base s42 | present | 51,444,300 | 12-04 15:47:22 |
| A04 tied256 base s43 | present | 38,720,463 | 12-04 17:18:41 |
| A05 tied256 copyembed s42 | present | 38,456,725 | 12-04 18:57:42 |
| **A06 tied256 copyresid s42** | **missing** | — | — |
| A07 tied256 interlyr s42 | present | 39,246,275 | 12-04 21:35:18 |
| A08 tied256 interlyr s43 | present | 39,246,723 | 12-06 13:36:33 |
| A11 tied256 copyctx s42 | present | 39,049,984 | 12-05 21:01:20 |
| A14 tied256 copyctx s43 | present | 39,050,176 | 12-06 00:49:18 |

- Among the nine other main arms, **all have `both.pt`**; A06 is the only
  main arm missing the bundle.
- The other missing-bundle directories are non-arm scratch/failed attempts
  (`a11...attempt01-polluted` 0 epoch snapshots, `attempt02-nullarm` 5
  snapshots, `s1a/s1b/s2/s4` empty shells). They have no `finished.json` and no
  done metrics; they are **not** a second "exit-0 done arm without bundle".
- Instance-wise this is a single hit, but the exposure is latent and shared:
  because the bundle save sits after the expensive eval, **any** arm that
  disconnects or is killed during eval loses its `both.pt` even though
  training completed. A06 is the first arm to hit that ordering gap.

## Fix judgment (no change made here)

- Root ordering issue: final bundle persistence (`training.py:678-694`) happens
  after `evaluate_variant` (`training.py:660-662`). An eval-phase disconnect
  leaves no bundle.
- Candidate change for the code owner: persist the best-state bundle before
  eval (right after the best-state restore at `training.py:653-654`), or write
  the bundle once before eval and again after eval; do not rely on a
  post-eval-only save.
- Retroactive impact on already-finished arms: none from reordering the code;
  existing bundles are untouched. A06's bundle could be repacked offline from
  `epoch_08.pt` (its payload carries `best_state_dict`) if a reproducible
  bundle is required; whether to do that backfill is the owner's decision.
- This investigation did not modify `code/`, `state/`, `data/`, or any
  results file outside this audit directory.
