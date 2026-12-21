## A04_tied256_base_s43

| 字段 | 值 |
| --- | --- |
| status | done |
| attempt | 2 |
| exit_code | 0 |
| started_at | 2026-12-04T15:55:11+08:00 |
| ended_at | 2026-12-04T17:30:35+08:00 |
| wall_clock_s | 5724.8381 |
| standby_events | 6 |
| params | 9479190 |
| expected_params | 9479190 |
| best_val_ppl | 70.9467 |
| best_epoch | 7 |
| test_id_ppl | 89.9983 |
| test_id_top1 | 0.2410 |
| test_id_word_ppl | 152.0686 |
| test_ood_ppl | 98.2480 |
| test_ood_top1 | 0.2319 |
| test_ood_word_ppl | 162.3310 |
| seed | 43 |
| resumed | false |
| lock_mhz | 1900 |
| note | epoch timing inflated by S0 standby; not a throughput datum; attempts=2 |

## A05_tied256_copyembed_s42

| 字段 | 值 |
| --- | --- |
| status | done |
| attempt | 2 |
| exit_code | 0 |
| started_at | 2026-12-04T17:33:08+08:00 |
| ended_at | 2026-12-04T20:11:45+08:00 |
| wall_clock_s | 9517.0538 |
| standby_events | 0 |
| params | 9413398 |
| expected_params | 9413398 |
| best_val_ppl | 72.2343 |
| best_epoch | 8 |
| test_id_ppl | 92.3758 |
| test_id_top1 | 0.2391 |
| test_id_word_ppl | 157.0536 |
| test_ood_ppl | 101.2420 |
| test_ood_top1 | 0.2307 |
| test_ood_word_ppl | 167.8978 |
| seed | 42 |
| resumed | false |
| lock_mhz | 1900 |
| note | attempts=2 |

## A06_tied256_copyresid_s42

| 字段 | 值 |
| --- | --- |
| status | done (Test metrics usable; final bundle `both.pt` missing) |
| attempt | null |
| exit_code | 0 in `thermal/finished.json` — backfilled convention written later by `eval_from_checkpoint`, not the original child's exit code; `supervisor.exit.txt` absent, `wrapper.err.log` 0 bytes (run root) |
| started_at | 2026-12-04T22:53:21+08:00 (`thermal/started.json#started_at`) |
| ended_at | 2026-12-05T16:31:35+08:00 (`thermal/finished.json#finished_at`, backfilled) |
| wall_clock_s | null (heartbeat `t_s` 5098.3 stops at disconnect; no exit record) |
| standby_events | 0 (heartbeat crit strikes 0) |
| params | 9544728 |
| expected_params | 9544728 |
| best_val_ppl | 70.7766 |
| best_epoch | 8 |
| test_id_ppl | 89.8518 |
| test_id_top1 | 0.2425 |
| test_id_word_ppl | 151.6115 |
| test_ood_ppl | 99.1439 |
| test_ood_top1 | 0.2331 |
| test_ood_word_ppl | 163.6175 |
| seed | 42 |
| resumed | false |
| lock_mhz | null |
| note | copy-residual arm (`--copy-embed-residual`, variant both). The epoch loop completed normally: early stop epoch 12 (patience 4), best epoch 8, `best_val_loss` 4.2595; no nonzero exit and no in-process traceback (`wrapper.err.log` 0 bytes; `supervisor.exit.txt` absent). The child disconnected during the post-training Test-ID / Test-OOD evaluation, before the final bundle write: `torch.save(both.pt)` (`code/nwlm/training.py:678-694`) runs only after `evaluate_variant` (`training.py:660-662`) returns. The `exit_code: 0` in `thermal/finished.json` was backfilled later by `eval_from_checkpoint` (`finished_by: eval_from_checkpoint`, `backfilled: true`, `exit_reason: training_completed_then_disconnected_during_eval`); it is not the original child's real exit code — a queue exit 0 here does not mean the training process exited cleanly. `epoch_12.pt` is also absent by loop design: the early-stop `break` (`training.py:616-619`) fires before the epoch snapshot is serialized (`training.py:637-638`). A06 is the only one of the ten main v2 arms missing `both.pt`; `eval_from_checkpoint.py:228-264` (metrics) and `:182-209` (finished.json) backfill metrics and the thermal record only and do not repack the bundle. A06 is not a failed arm: Test metrics are usable (Test-ID 89.8518 / n 824,923; Test-OOD 99.1439 / n 554,203, `both_metrics.json`), `epoch_08.pt` is present, and the arm must not be removed from any results table. Audit: `runs/2026-12-06-numeric-audit/A06_BOTHPT_INVESTIGATION.md`. Prompt comparison: arm absent for lack of the bundle, see `report/PROMPT_COMPARISON.md` Notes and failures. |

## A07_tied256_interlyr_s42

| 字段 | 值 |
| --- | --- |
| status | done |
| attempt | 3 |
| exit_code | 0 |
| started_at | 2026-12-04T20:14:17+08:00 |
| ended_at | 2026-12-04T22:50:51+08:00 |
| wall_clock_s | 9394.7733 |
| standby_events | 0 |
| params | 9610263 |
| expected_params | 9610263 |
| best_val_ppl | 70.4054 |
| best_epoch | 7 |
| test_id_ppl | 88.9766 |
| test_id_top1 | 0.2423 |
| test_id_word_ppl | 148.8936 |
| test_ood_ppl | 97.8080 |
| test_ood_top1 | 0.2343 |
| test_ood_word_ppl | 160.1616 |
| seed | 42 |
| resumed | false |
| lock_mhz | 1900 |
| note | attempts=3; inter-layer arm, paired same-seed review against A01 in the Inter-layer pair verdict of `report/ARM_SUMMARY.md`. |

## A11_tied256_copyctx_s42

| 字段 | 值 |
| --- | --- |
| status | done |
| attempt | null |
| exit_code | null |
| started_at | null |
| ended_at | null |
| wall_clock_s | null |
| standby_events | null |
| params | 9561112 |
| expected_params | 9561112 |
| best_val_ppl | 70.8964 |
| best_epoch | 7 |
| test_id_ppl | 89.8176 |
| test_id_top1 | 0.2427 |
| test_id_word_ppl | 151.8039 |
| test_ood_ppl | 97.3773 |
| test_ood_top1 | 0.2350 |
| test_ood_word_ppl | 160.5991 |
| seed | 42 |
| resumed | null |
| lock_mhz | null |
| note | copyctx arm (`copy_ctx_key: true`). Same-seed pair vs A01: Test-ID +0.0748 worse, Test-OOD −1.2438 lower on seed 42 only; the OOD move does not reproduce on seed 43 (see A14). Result: not reproduced. Metrics: `runs/2026-12-03-corpus-v2/a11-tied256-copyctx-s42/results/both_metrics.json` (`best_val_loss`, `test_id.perplexity`, `test_id.top1`, `test_id.subsets.word_target.perplexity`, `test_ood.perplexity`, `test_ood.top1`, `test_ood.subsets.word_target.perplexity`, `parameters`); best epoch from `both_history.json`; operational timeline in `report/PIPELINE_AUTOMATION.md` §9.5. Rank fields in `results/rank_stats.json` (`records[]`). |

## A14_tied256_copyctx_s43

| 字段 | 值 |
| --- | --- |
| status | done |
| attempt | null |
| exit_code | null |
| started_at | null |
| ended_at | null |
| wall_clock_s | null |
| standby_events | null |
| params | 9561112 |
| expected_params | 9561112 |
| best_val_ppl | 70.7096 |
| best_epoch | 9 |
| test_id_ppl | 90.4118 |
| test_id_top1 | 0.2419 |
| test_id_word_ppl | 153.1208 |
| test_ood_ppl | 99.3417 |
| test_ood_top1 | 0.2323 |
| test_ood_word_ppl | 164.3416 |
| seed | 43 |
| resumed | null |
| lock_mhz | null |
| note | copyctx arm (`copy_ctx_key: true`), A11 rerun on seed 43. Same-seed pair vs A04: Test-ID +0.4135 worse, Test-OOD +1.0937 worse. Result: not reproduced. Metrics: `runs/2026-12-03-corpus-v2/a14-tied256-copyctx-s43/results/both_metrics.json` (`best_val_loss`, `test_id.perplexity`, `test_id.top1`, `test_id.subsets.word_target.perplexity`, `test_ood.perplexity`, `test_ood.top1`, `test_ood.subsets.word_target.perplexity`, `parameters`); best epoch from `both_history.json`. Rank fields in `results/rank_stats.json` (`records[]`, checkpoint `epoch_09.pt`): id overall n 821,108 / median 6.0000 / MRR 0.3529; id word n 684,360 / median 10.0000 / MRR 0.2894; ood overall n 541,736 / median 7.0000 / MRR 0.3445; ood word n 454,920 / median 11.0000 / MRR 0.2830. |

## A08_tied256_interlyr_s43

| 字段 | 值 |
| --- | --- |
| status | done |
| attempt | null |
| exit_code | 0 |
| ended_at | 2026-12-06T13:36:37+08:00 (`thermal/finished.json` `finished_at`; `clock_released: true`) |
| wall_clock_s | null |
| standby_events | null |
| params | 9610263 |
| expected_params | 9610263 |
| best_val_ppl | 70.5507 |
| best_epoch | 9 |
| test_id_ppl | 90.7652 |
| test_id_top1 | 0.2416 |
| test_id_word_ppl | 153.8597 |
| test_ood_ppl | 100.2190 |
| test_ood_top1 | 0.2325 |
| test_ood_word_ppl | 166.1031 |
| seed | 43 |
| resumed | null |
| lock_mhz | null |
| note | interlayer arm (`interlayer_attn: true`), A07 rerun on seed 43. Same-seed pair vs A04: Test-ID +0.7669 worse, Test-OOD +1.9710 worse. Paired with A07 − A01 (Test-ID −0.7662, Test-OOD −0.8132), the ID differences are near-mirror and opposite in sign; the inter-layer result is **not reproduced**. Val-versus-test anomaly: `best_val_loss` 4.2563 is second-lowest among completed tied arms (only A07 4.2543 lower), yet Test-ID ppl 90.7652 is above its same-seed baseline A04 (+0.7669); it is not the whole-set worst — A05 is 92.3758, and "worse" holds only in this A08–A04 pair; val cannot select among mechanism variants — early stopping follows val, conclusions are read on test. Metrics: `runs/2026-12-03-corpus-v2/a08-tied256-interlyr-s43/results/both_metrics.json` (`best_val_loss`, `test_id.perplexity`, `test_id.top1`, `test_id.subsets.word_target.perplexity`, `test_ood.perplexity`, `test_ood.top1`, `test_ood.subsets.word_target.perplexity`, `parameters`); best epoch and 13-epoch history from `both_history.json` (e9 minimum; e10–e13 no improvement, patience 4 early stop). Rank records: `results/rank_stats.json#records[]` (checkpoint `epoch_09.pt`), ID overall median 6.0000 / MRR 0.3529, OOD overall median 7.0000 / MRR 0.3445; full overall/word rows in `ARM_RANK_TABLE.md`. The earlier 2-epoch paused-checkpoint eval (Test-ID 97.1407, Test-OOD 103.4887; `results/partial_eval.json`, `results/PARTIAL_EVAL_NOTE.md`) is superseded by these final metrics and must not be cited as an A08 result. |

