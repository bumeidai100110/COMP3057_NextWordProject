# A14 attempt03 (2026-12-05 23:10:23 start, 2026-12-06 00:49:26 finish)

Status: DONE. `wrapper exit 0`; early stop @epoch 13 (best epoch 09,
best_val_loss 4.258580870150914); in-run peak 82.71 C.

## Run

- Seed 43 copy-context replica of A11 (`--copy-ctx-key`), tied@256,
  uniform_01 init, v2 corpus contract.
- Trained 13 epochs, early stop fired after 4 epochs without improvement; best
  checkpoint `checkpoints/epoch_09.pt`.
- Thermal record: 591 samples, peak 82.71 C, mean 80.13 C, min 55.96 C,
  peak power 87.24 W, peak clock 1905.0 MHz; `warning` empty. Clock lock
  requested 1900 MHz, actual 1905 MHz, acquired and released in `finally`.
- Wall time: 2026-12-05T23:10:23+08:00 to 2026-12-06T00:49:26+08:00,
  5943.5 s.

## Result figures (`results/both_metrics.json`)

- Test-ID: ppl 90.4118133896976, Top-1 0.24185045149668513,
  Top-5 0.47694148423549837, n 824923.
- Test-OOD: ppl 99.3417313840298, Top-1 0.23229755161917204,
  Top-5 0.46287371234006314, n 554203.
- `copy_diagnostics.mean_p_generate` 0.8398299378156662; parameters 9,561,112.

## Thermal record file naming

The thermal wrapper's local attempt counter wrote
`thermal/thermal-attempt01.json`. The arm history numbers this run attempt03
(queue entry `attempt: 3`), matching the A11 convention. The file was renamed
in place to `thermal/thermal-attempt03.json`; content was not modified.
SHA256 before and after:
`77ABD33B033CF2BA910D5F4B413CBB0FAA4ECB347B3F02D9620B36378F1DF4B4`.

## Scope note

Single seed (43), single run. These figures are one snapshot and must not be
read as evidence that the copy-context mechanism helps or hurts on its own.
