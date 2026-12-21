# INCIDENT — A16 holder misdetect (wrapper refusal, not a training failure)

- Arm: `A16_tied256_attn_s42`
- Run dir: `runs/2026-12-03-corpus-v2/a16-tied256-attn-s42`
- Recorded: 2026-12-06 23:44 +08:00
- Classification: **tooling false positive in the live-holder mutex**. The real
  `train.py` training process was **never spawned**. Exit 2 came from the wrapper
  refusing to launch, **not** from a training run and **not** from a parameter /
  anchor mismatch.

## Verdict

- `train.py` never loaded the corpus, vocabulary or model. No `run_manifest.json`,
  no metrics, no checkpoint was produced.
- `parameters.total = 9,150,741` and the config switches
  (`use_attention=true / use_copy=false / tie_weights=true`) could therefore **not**
  be verified from a manifest. The wrapper command line does carry the expected
  arguments (`--variant attn`, `--tie-weights`); see thermal record below.
- The queue entry was bookkept `FAILED / exit_code 2` by the exit-time hook. This
  status reflects the wrapper refusal and must be reset through the sanctioned
  `retry` path once the code fix lands; do not hand-edit the JSON.

## Timeline

| Time (+08:00) | Event |
|---|---|
| 23:39:47 | Detached launcher started; supervisor pid 33664; run-dir claim taken |
| 23:39:50 → 23:41:50 | Pre-launch cooldown, 3 samples at 60 s interval, threshold 70 °C, **passed** (52.02 / 52.41 / 58.00 °C) |
| 23:41:52 | Wrapper holder check refused to start the child (`wrapper.err.log`) |
| 23:42:00 | `supervisor.exit.txt` = `wrapper exit 2 (source: child)`; `thermal/finished.json` written; clock released |

## Process tree at launch

| Role | pid | Source |
|---|---|---|
| Supervisor (`arch_arm.ps1`, powershell) | 33664 | `launch.pid.json` |
| `keep_awake.py` | 8636 | `keep_awake/keep_awake.pid`; stopped in launcher cleanup |
| Wrapper (`gpu_thermal_log.py`) | 8336 | CIM enumeration, parent 33664 |
| Heartbeat recorded child pid | 31324 | `thermal/heartbeat.json` (`t_s 0.1`); no persisted train.py pid |
| Real `train.py` | **none** | never spawned |

## Evidence (verbatim)

### `wrapper.err.log`

```
[Error] refusing to start: an existing run holder was detected:
  - live training process pid=28964 command="D:\Anything\python\python.exe"  "C:\Users\ROG\AppData\Local\Temp\tmp9embzf1_\fake_train.py" code\train.py --variant both --seed 42 --early-stop-metric all --output-dir C:\Users\ROG\AppData\Local\Temp\tmp9embzf1_\run\checkpoints --results-dir C:\Users\ROG\AppData\Local\Temp\tmp9embzf1_\run\results --extra-train-ids 0 --extra-data-dir D:\Desktop\作业\COMP3057\3057Project\data\candidates\_cache
  - live training process pid=33784 command=D:\Anything\python\python.exe C:\Users\ROG\AppData\Local\Temp\tmp0g8l583m\fake_train.py
Set NWLM_RUN_FORCE=1 to bypass this check explicitly.
```

Both listed pids are pytest fixture doubles under `%TEMP%` (`fake_train.py`).
They were no longer alive at 23:44:20. They are **not** training holders.

### `supervisor.exit.txt`

```
wrapper exit 2 (source: child)
```

### `thermal/finished.json`

```json
{
  "exit_code": 2,
  "finished_at": "2026-12-06T23:42:00+08:00",
  "clock_released": true,
  "warning": ""
}
```

### `launch.pid.json`

```json
{
  "pid": 33664,
  "started_at": "2026-12-06T23:39:47+08:00",
  "command": [
    "C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.EXE",
    "-NoProfile",
    "-ExecutionPolicy",
    "Bypass",
    "-File",
    "D:\\Desktop\\作业\\COMP3057\\3057Project\\code\\tools\\arch_arm.ps1"
  ],
  "job_detached": true,
  "detach_channel": "breakaway-flag-or-scheduled-task",
  "breakaway": { "requested": true, "applied": true, "degraded": false, "reason": null }
}
```

### `thermal/thermal-attempt01.json` — resolved command

```json
{
  "label": "A16_tied256_attn_s42",
  "command": [
    "D:\\Anything\\python\\python.exe",
    "code\\train.py",
    "--variant", "attn",
    "--seed", "42",
    "--early-stop-metric", "all",
    "--output-dir", ".../a16-tied256-attn-s42/checkpoints",
    "--results-dir", ".../a16-tied256-attn-s42/results",
    "--epochs", "30",
    "--num-workers", "0",
    "--hidden-dim", "256",
    "--context-len", "32",
    "--tied-output-init", "uniform_01",
    "--tie-weights",
    "--subset-file", ".../half_4245162_seed42.json",
    "--corpus-manifest", ".../manifest_v2.json",
    "--vocab-file", ".../vocab_mf4.json",
    "--min-freq", "4"
  ],
  "exit_code": 2,
  "duration_s": 10.2,
  "total_duration_s": 130.5,
  "clock_lock": { "requested_mhz": 1900, "actual_mhz": 1905, "acquired": true, "released": true },
  "thermal_events": [],
  "warning": ""
}
```

## Root cause (tooling side, to be fixed by the code unit)

- The holder detector matches the train entry by the substring `train.py`;
  `fake_train.py` matches that substring.
- The fixture command line carries no `--dry-run`, so the dry-run exclusion branch
  does not apply.
- The fixture lives under `%TEMP%`; no Temp-path exclusion exists.
- Intended fix: exact basename match on `train.py`, exclude `%TEMP%` fixture paths,
  and provide a sanctioned `train_queue.py retry` path that resets a
  `FAILED → pending` arm. No `NWLM_RUN_FORCE` was used or will be used.

## Preservation state

- `checkpoints/`: empty (no `.pt` written).
- `results/preflight.json`: kept untouched (1167 bytes, 2026-12-06 18:10:57).
- No trace, log or prior arm file was deleted. No commit, no hand-edited JSON.
- GPU released after the refusal: idle 210 MHz, util 0 %.

## Pending before relaunch

1. Code fix for the holder misdetect lands.
2. A sanctioned retry resets A16 `FAILED → pending`.
3. Pre-start self-check: no `pytest` process alive, no `fake_train.py` residual,
   `check_startup_blockers()` empty, GPU idle, disk free ≥ 6 GiB.
4. Then the minimal path: `-lgc 1900,1900` → `train_queue.py start` (no force) →
   read `results/run_manifest.json` and confirm
   `variant=attn`, `parameters.total=9,150,741`,
   `use_attention=true`, `use_copy=false`, `tie_weights=true`.
