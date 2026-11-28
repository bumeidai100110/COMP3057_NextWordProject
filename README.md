# COMP3057 Next Word Prediction

Word-level next-word language model for HKBU COMP3057 Topic 6, "What is the next
word in this book?" Student: Wang Feiran (24262366).

The delivered baseline compares an LSTM (`basic`), attention readout (`attn`),
pointer-copy (`copy`) and their combination (`both`). Later morphology and BPE
paths are optional experiments, not replacements for the canonical checkpoints.

## Start here

- Live state and next action: `state/STATE.md`
- New-agent handoff: `report/NEXT_AGENT_HANDOFF.md`
- Evidence review and recommendations: `report/PROJECT_RECOMMENDATIONS.md`
- Shared rules: `agent.md`
- Experiment ledger: `runs/tests/TEST_LOG.md`

## Canonical results

Source: `runs/2026-11-24-four-variant/results/comparison.json`, seed 42. These
are non-punctuation WORD-target results; `both` is the best of the four canonical
variants on both splits, not `attn` alone.

| Variant | Parameters | Test-ID ppl | Test-ID top-1 | Test-ID top-5 | Test-OOD ppl | Test-OOD top-1 | Test-OOD top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `basic` | 5,011,840 | 130.2244 | 16.7596% | 37.8198% | 147.1123 | 16.7720% | 37.2081% |
| `attn` | 5,604,608 | 125.0361 | 17.2118% | 38.3865% | 138.6625 | 16.9484% | 37.3704% |
| `copy` | 5,307,521 | 127.6663 | 16.7557% | 37.8589% | 136.1767 | 16.7835% | 37.6604% |
| `both` | 5,900,289 | **122.8137** | **17.2823%** | **38.4941%** | **132.1327** | **17.1063%** | **37.9832%** |

The table is a single-seed retained evaluation. Do not convert small accuracy
differences into multi-seed claims. B0's paired bootstrap concerns `attn` versus
`basic`; it is not a confidence interval for `both` versus every other variant.

## Repository layout

| Folder | Contents | Detail |
|---|---|---|
| `code/` | `nwlm/` package, CLIs, tests and audit tools | `code/agent.md` |
| `data/` | Ten primary novels and candidate provenance | `data/agent.md` |
| `runs/` | Append-only experiments, metrics, logs and plots | `runs/agent.md` |
| `report/` | Reports, course files and project recommendations | `report/agent.md` |
| `state/` | Live state, decisions, task cards and registries | `state/README.md` |
| `archive/` | Superseded prototype, read-only | `archive/agent.md` |

## Environment and reproduction

Use the absolute project interpreter; bare `python` does not have torch.

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
$py = "D:\Anything\python\python.exe"
& $py -m pip install -r requirements.txt

# Read the canonical table without retraining.
& $py code\report_metrics.py --results-dir runs\2026-11-24-four-variant\results

# Run the thermal-wrapper unit tests; no GPU training is started.
& $py code\tests\test_gpu_thermal_log.py

# Train a new variant only after a task card and L3 approval exist.
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
& $py train.py --variant both --output-dir ..\runs\<new>\checkpoints --results-dir ..\runs\<new>\results
```

Never point re-evaluation at the canonical results directory. New data, seed or
configuration means a new `runs/<date>-<label>/` directory.

## Data and metric contract

- Eight books supply contiguous 80/10/10 train/validation/Test-ID segments.
- Persuasion and Great Expectations are fully held out as Test-OOD.
- Vocabulary: training slices only, `min_freq=3`, 10,624 types including specials.
- Context: 32 tokens; windows do not cross books or splits.
- Report ALL and WORD metrics; WORD excludes punctuation and is the headline.
- B3 has selected 40 additional books (8,891,179 tokens) but has not wired them
  into training. B4's two BPE arms were rejected (`D-0016`).

Canonical metrics and histories are under
`runs/2026-11-24-four-variant/results/`. Morphology evidence is under
`runs/2026-11-26-morph/` and `runs/2026-11-26-attn-morph/`. B3/B4 evidence and
later analyses are linked from `state/STATE.md` and `report/B4_B3_LANDING.md`.

## Training hardware guard

Use `code/tools/gpu_thermal_log.py` for every training run. It checks immediately
and then once per minute until the GPU passes the launch threshold, which follows
the most recent active decision: currently strictly below 70 C (`D-0025`,
superseding `D-0023`); a reading equal to the threshold does not pass. It locks the
SM clock at 1950 MHz, samples every 10 seconds, and releases the lock in
`finally`. A 60-minute cooldown timeout prevents the child from starting.
Training is serial; stop on 85 C sustained for ten minutes and record the event.

See `D-0017`, `D-0018` and the exact command in `report/NEXT_AGENT_HANDOFF.md`.

## Governance and verification

A task card is required for non-trivial work. Training and external effects are
L3 and need explicit prior approval. Gates fail closed:

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
& "D:\Anything\python\python.exe" code\tools\agentops.py state-index
& "D:\Anything\python\python.exe" code\tools\agentops.py gate g0
& "D:\Anything\python\python.exe" code\tools\agentops.py gate g1
& "D:\Anything\python\python.exe" code\tools\agentops.py gate g2
```

Git is `D:\Desktop\作业\Git\cmd\git.exe`. Origin is
`https://github.com/bumeidai100110/COMP3057_NextWordProject.git` (private), using
HTTPS and `D:/Desktop/作业/Git/mingw64/bin/git-credential-manager.exe`.
Existing tags are `v0-baseline`, `v1-diagnostics`, `v2-morph-data`, `v3-model`,
`v4-eval` and `v5-final`.

## Document status

`report/M2_IMPLEMENTATION_REPORT.md` and submitted proposals are frozen.
`report/PROJECT_OVERVIEW.md` is retained as superseded planning material under
`D-0009`; its TBD tables and 24-token prose are not current evidence. Current
conclusions must cite metrics JSON or the active decision records, not that old
planning document.
