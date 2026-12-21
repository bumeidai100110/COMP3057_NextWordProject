# A15–A19 serial arms: verified command plan

Approved for the GPU unit to launch. This document only records verified CLI
spellings and the three-step flow per arm; it does not start training, hold a
GPU clock, or edit the queue ledger itself.

## Verified flag spellings (from `code/train.py` argparse and source)

| Intent | Exact flag(s) | Notes |
|---|---|---|
| Variant `basic` | `--variant basic` | `use_attention=False, use_copy=False` |
| Variant `attn` | `--variant attn` | `use_attention=True, use_copy=False` |
| Variant `copy` | `--variant copy` | `use_attention=False, use_copy=True` |
| Variant `both` | `--variant both` | `True, True` |
| Tie output to embedding | `--tie-weights` | Store-true. There is no `--tie`, `--no-tie`, `--untie` or `--no-tie-weights`. |
| Untied output | omit `--tie-weights` | No negation flag exists. |
| Tied/untied head init | `--tied-output-init uniform_01` | Applies to both tied and untied heads. |
| Inter-layer attention | `--interlayer-attn` | Store-true. |
| Embedding width | `--embed-dim 256` | Required explicitly for the untied arm; tied resolves embed=hidden. |
| Hidden width | `--hidden-dim 256` | |

### Inter-layer legality (A18)

- `--interlayer-attn` does **not** require `use_attention=True`. The readout
  attention branch (`self.readout`) and the inter-layer branch (`self.interlayer`)
  are constructed independently (`models.py:512`, `550`).
- The only hard constraint is `num_layers == 2` (`config.py:361-362`,
  `models.py:517-522`); the default is 2, so A18 keeps the default.
- Alpha (`models.py:436`) is an `nn.Parameter` initialized to zero and enters
  the residual as `h_upper + alpha * attended` (`models.py:451`), so it has a
  gradient path from the first step; the zero value at init is what the probe
  must watch against staying zero.

### Shape self-consistency

- Tied: resolved embed width equals hidden width; `hidden_dim=256` is self-consistent
  with the tied output projection.
- Untied: the output head is a free `Linear(hidden -> V)`; embedding width is
  independent. A19 mirrors A02 with `--embed-dim 256 --hidden-dim 256`.

## Shared v2 data contract (fixed subset, no reseed)

- subset: `D:\Desktop\作业\COMP3057\3057Project\data\corpus\subsets\half_4245162_seed42.json`
  (sha256 prefix `E8F8D36E`)
- manifest: `D:\Desktop\作业\COMP3057\3057Project\data\corpus\manifest_v2.json`
  (sha256 prefix `521d0fbc`)
- vocab: `D:\Desktop\作业\COMP3057\3057Project\data\corpus\vocab_mf4.json`,
  `--min-freq 4`, `V=28181`
- The subset path is passed explicitly; no seed is handed to subset selection.

## Per-arm flow

Queue registration has **no CLI**: `train_queue.py` exposes only `start`,
`stop`, `run`, `record-outcome`; `control_api.py` exposes no enqueue endpoint.
The registration step below is therefore a minimal manual JSON append to
`state/training_queue.json` (the queue controller never hand-edits its own
ledger through this tooling). Preflight reads the queue, so registration must
happen before preflight.

### A15 — `A15_tied256_basic_s42`

run_dir: `runs\2026-12-03-corpus-v2\a15-tied256-basic-s42`

1. Preflight:

```powershell
& "D:\Anything\python\python.exe" code\tools\preflight_arm.py --arm A15_tied256_basic_s42
```

2. Register (no CLI; append this entry to the `queue` array in
   `state/training_queue.json`):

```json
{
  "id": "A15_tied256_basic_s42",
  "script": "code/train.py",
  "run_dir": "runs/2026-12-03-corpus-v2/a15-tied256-basic-s42",
  "args": [
    "--variant", "basic",
    "--seed", "42",
    "--early-stop-metric", "all",
    "--epochs", "30",
    "--num-workers", "0",
    "--hidden-dim", "256",
    "--tie-weights",
    "--tied-output-init", "uniform_01",
    "--subset-file", "D:\\Desktop\\作业\\COMP3057\\3057Project\\data\\corpus\\subsets\\half_4245162_seed42.json",
    "--corpus-manifest", "D:\\Desktop\\作业\\COMP3057\\3057Project\\data\\corpus\\manifest_v2.json",
    "--vocab-file", "D:\\Desktop\\作业\\COMP3057\\3057Project\\data\\corpus\\vocab_mf4.json",
    "--min-freq", "4",
    "--output-dir", "runs\\2026-12-03-corpus-v2\\a15-tied256-basic-s42\\checkpoints",
    "--results-dir", "runs\\2026-12-03-corpus-v2\\a15-tied256-basic-s42\\results"
  ],
  "expected_snapshot": "runs\\2026-12-03-corpus-v2\\a15-tied256-basic-s42\\code_snapshot\\manifest.json",
  "status": "pending",
  "lock_mhz": 1900
}
```

3. Start (queue picks the first pending arm; there is no `--arm` flag):

```powershell
& "D:\Anything\python\python.exe" code\tools\train_queue.py start
```

### A16 — `A16_tied256_attn_s42`

run_dir: `runs\2026-12-03-corpus-v2\a16-tied256-attn-s42`

1. Preflight:

```powershell
& "D:\Anything\python\python.exe" code\tools\preflight_arm.py --arm A16_tied256_attn_s42
```

2. Register: same schema as A15, with `--variant attn`, run_dir
   `runs/2026-12-03-corpus-v2/a16-tied256-attn-s42`, and output/results dirs
   under `a16-tied256-attn-s42`.

3. Start:

```powershell
& "D:\Anything\python\python.exe" code\tools\train_queue.py start
```

### A17 — `A17_tied256_copy_s42`

run_dir: `runs\2026-12-03-corpus-v2\a17-tied256-copy-s42`

1. Preflight:

```powershell
& "D:\Anything\python\python.exe" code\tools\preflight_arm.py --arm A17_tied256_copy_s42
```

2. Register: same schema as A15, with `--variant copy`, run_dir
   `runs/2026-12-03-corpus-v2/a17-tied256-copy-s42`, and output/results dirs
   under `a17-tied256-copy-s42`.

3. Start:

```powershell
& "D:\Anything\python\python.exe" code\tools\train_queue.py start
```

### A18 — `A18_tied256_basic_interlyr_s42`

run_dir: `runs\2026-12-03-corpus-v2\a18-tied256-basic-interlyr-s42`

This is `basic + interlayer`, **not** a rerun of A07/A08. A07/A08 are
`both + interlayer` (both readout and copy present plus the third pathway);
they must not be reported under the 1.1.2 isolation heading.

1. Preflight:

```powershell
& "D:\Anything\python\python.exe" code\tools\preflight_arm.py --arm A18_tied256_basic_interlyr_s42
```

2. Register: same schema as A15, with `--variant basic`, `--interlayer-attn`,
   run_dir `runs/2026-12-03-corpus-v2/a18-tied256-basic-interlyr-s42`, and
   output/results dirs under `a18-tied256-basic-interlyr-s42`.

3. Start:

```powershell
& "D:\Anything\python\python.exe" code\tools\train_queue.py start
```

### A19 — `A19_untied256_basic_s42`

run_dir: `runs\2026-12-03-corpus-v2\a19-untied256-basic-s42`

1. Preflight:

```powershell
& "D:\Anything\python\python.exe" code\tools\preflight_arm.py --arm A19_untied256_basic_s42
```

2. Register: same schema, but **omit** `--tie-weights` and add
   `--embed-dim 256`; keep `--tied-output-init uniform_01`:

```json
{
  "id": "A19_untied256_basic_s42",
  "script": "code/train.py",
  "run_dir": "runs/2026-12-03-corpus-v2/a19-untied256-basic-s42",
  "args": [
    "--variant", "basic",
    "--seed", "42",
    "--early-stop-metric", "all",
    "--epochs", "30",
    "--num-workers", "0",
    "--embed-dim", "256",
    "--hidden-dim", "256",
    "--tied-output-init", "uniform_01",
    "--subset-file", "D:\\Desktop\\作业\\COMP3057\\3057Project\\data\\corpus\\subsets\\half_4245162_seed42.json",
    "--corpus-manifest", "D:\\Desktop\\作业\\COMP3057\\3057Project\\data\\corpus\\manifest_v2.json",
    "--vocab-file", "D:\\Desktop\\作业\\COMP3057\\3057Project\\data\\corpus\\vocab_mf4.json",
    "--min-freq", "4",
    "--output-dir", "runs\\2026-12-03-corpus-v2\\a19-untied256-basic-s42\\checkpoints",
    "--results-dir", "runs\\2026-12-03-corpus-v2\\a19-untied256-basic-s42\\results"
  ],
  "expected_snapshot": "runs\\2026-12-03-corpus-v2\\a19-untied256-basic-s42\\code_snapshot\\manifest.json",
  "status": "pending",
  "lock_mhz": 1900
}
```

3. Start:

```powershell
& "D:\Anything\python\python.exe" code\tools\train_queue.py start
```

## Order and gating

Strict order A15 → A16 → A17 → A18 → A19. Each arm must pass
`post_arm_gate` before the next `start`; `record-outcome` advances the queue
between arms.
