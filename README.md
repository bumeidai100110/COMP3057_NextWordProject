# COMP3057 Individual Capstone — Next Word Prediction

Word-level next-word language model over a 10-book Project Gutenberg corpus. The delivered v0
baseline carries an attention readout and a pointer-copy head; the morphology workstream adds a
lemma/form dual-head model and a word-family control. The combined `attn+morph` checkpoint (seed 42)
and its α interpolation scan are complete; the scan selects `α = 1.0`, so the flat head remains the
decode path.

Student: Wang Feiran (24262366). Topic 6, "What is the next word in this book?"

> Naming: three overlapping "M1 / M2" label sets exist (frozen proposal, v0 baseline code, morphology
> round). Formal tables use the neutral names `basic / attn / copy / both / m1 / m2 / attn+morph`;
> `both` means attn+copy only. The full mapping is in `agent.md` §2.7.

---

## Repository layout

| Folder | Contents | Documentation |
|---|---|---|
| `code/` | `nwlm/` package, CLI scripts, audit tools | `code/agent.md` |
| `data/` | `books/` (10 primary novels), `candidates/` (6 standby novels) | `data/agent.md` |
| `runs/` | one directory per experiment: checkpoints, metrics, plots, logs | `runs/agent.md` |
| `report/` | proposal, report source, course PDFs, document generator | `report/agent.md` |
| `state/` | decision log, live state, task cards, naming registry, fact map | `state/README.md` |
| `.github/workflows/` | CI gate that repeats G0 on every push | `agent.md` §0.5 |
| `archive/` | superseded prototype, kept for provenance only | `archive/agent.md` |
| root | `agent.md` (architecture map and invariants), this README, `requirements.txt` | — |

## Environment

PyTorch 2.0+ with CUDA is recommended. On this machine the project interpreter is
`D:\Anything\python\python.exe` (Python 3.13, torch 2.7.1+cu118). The bare `python` on PATH
resolves to a sandbox runtime without torch — always use the absolute path.

```powershell
& "D:\Anything\python\python.exe" -m pip install -r requirements.txt
```

## Quick start

The project interpreter is `D:\Anything\python\python.exe` (Python 3.13, torch 2.7.1+cu118). The
bare `python` on PATH is a sandbox runtime without torch — always use the absolute path. Default
paths derive from the file location in `code/nwlm/config.py`, so they do not depend on the working
directory; `code/` is still where the CLI scripts live.

Two primary entries:

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

# 1. Corpus statistics and smoothed baselines (writes data_inspection.json)
& $py inspect_data.py --results-dir ..\runs\current\results

# 2. Baselines + all four variants into a new run directory
& $py run_experiments.py --output-dir ..\runs\<name>\checkpoints --results-dir ..\runs\<name>\results
```

Secondary demo commands:

```powershell
& $py train.py --variant both --smoke-test          # one-epoch sanity check
& $py predict.py --prompt "it is a truth universally acknowledged that" --generate
& $py report_metrics.py                             # four-variant comparison table
```

## Variants

| Variant | M1 attention | M2 copy head | Parameters |
|---|---|---|---|
| `basic` | no | no | 5,011,840 |
| `attn` | yes | no | 5,604,608 |
| `copy` | no | yes | 5,307,521 |
| `both` | yes | yes | 5,900,289 |

### Headline WORD-target results (seed 42)

| Variant | Parameters | Test-ID ppl | Test-ID top-1 | Test-ID top-5 | Test-OOD ppl | Test-OOD top-1 | Test-OOD top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `basic` | 5,011,840 | 130.22 | 16.76 % | 37.82 % | 147.11 | 16.77 % | 37.21 % |
| `attn` | 5,604,608 | 125.04 | 17.21 % | 38.39 % | 138.66 | 16.95 % | 37.37 % |
| `m2` morph flat | 7,251,527 | 127.23 | 17.10 % | 38.19 % | 146.75 | 16.98 % | 37.27 % |
| `attn+morph` | 7,844,295 | 127.77 | 17.29 % | 38.43 % | 145.61 | 16.91 % | 37.23 % |

The combination does not beat either single module on Test-ID: 127.77 perplexity is 2.18 % worse than
`attn` and 0.42 % worse than morph flat; top-1 clears `attn` by only 0.0008. The α scan over the
combo checkpoint (`p = α·p_flat + (1−α)·p_composed`) selects `α = 1.0` on validation word NLL, and
`α = 1` is also best on every test bucket; the composed path stays a diagnostic. Seed replication is
partial only (basic n=3, combo `attn+morph` n=2; the planned full seed study was cancelled by the
scope decision); the headline table above remains the seed-42 retained evaluation. Full grid and the
partial seed table: `runs/agent.md` §3.8 and EVAL-18.

## Data and protocol

- 10 novels: 8 for training, 2 held out completely (*Persuasion* = unseen book, *Great Expectations*
  = unseen author and unseen book).
- Every training book is split contiguously 80 / 10 / 10 into train / validation / Test-ID.
- Vocabulary: training 80 % only, `min_freq = 3`, 10,624 types, explicit `<unk>`.
- Context: 32 tokens, mean 26.67 words `[unverified]` (audit-stdout figure, no persisted JSON); windows never cross a book or split boundary.
- Metrics: perplexity, top-1 and top-5 accuracy, reported in two families — ALL (punctuation
  targets included) and WORD (punctuation excluded, the headline).
- Baselines: add-0.1 unigram and Jelinek-Mercer interpolated bigram on the same test sets.

## Where the numbers live

- **Baseline numbers:** `runs/2026-11-24-four-variant/results/` (canonical run, read-only).
  `runs/agent.md` §3 holds the result tables and §6 lists the caveats (single-seed baseline; partial
  seed replication; fixed metric defects).
- **Morphology numbers:** `runs/2026-11-26-morph/results/`; table artefacts in
  `runs/2026-11-26-morph/data/`, diagnostics in `runs/2026-11-26-morph/diagnostics/`. The combined
  `attn+morph` checkpoint, eval groups and α scan are in `runs/2026-11-26-attn-morph/`.
- **Test evidence:** `runs/tests/` — `TEST_LOG.md` ledger plus raw stdout under `runs/tests/logs/`.

No figure in any document may come from a location not listed here.

## Project status

Seven commits exist on `main`; five annotated tags are cut through `v4-eval`. `v5-final` will be cut on
the document-final commit and must be resolved with `git rev-parse v5-final^{commit}` once tagged.

| Stage | Commit | Tag | Scope | Status |
|---|---|---|---|---|
| 0 | `322dd05` | `v0-baseline` | Five-zone snapshot, four-variant baseline delivered | closed |
| 1 | `8a48d15` | `v1-diagnostics` | Docs refresh; corpus / vocabulary / punctuation / OOV baseline re-measurement, `re_evaluate.py` regression | closed; diagnostics under `runs/2026-11-26-morph/diagnostics/` |
| 2 | `11c3709` | `v2-morph-data` | Morphology rules; lemma and form tables | closed; table JSONs under `runs/2026-11-26-morph/data/` |
| 3 | `d3ba56e` | `v3-model` | Dual-head `m2` model and `m1` word-family control, warm start from `basic.pt` | closed; checkpoints + metrics under `runs/2026-11-26-morph/` |
| 4 | `0dd5efa` | — (intermediate) | Decoding, three-way comparison, implementation report | closed; untagged intermediate |
| — | `c6b29cc` | — (defect fix) | Early-stop bookkeeping (D-09) and guarded generation print (D-10); only `code/nwlm/training.py` | closed; defect rows D-09 / D-10 in the ledger |
| 5 | `7390106` | `v4-eval` | Combo train/eval, α scan, oracle-form diagnosis, partial seed replication, thermal wrapper and document checkers | closed |
| 6 | the commit tagged `v5-final` | `v5-final` | Final submission snapshot: implementation report, six zone documents, ledger closure | closed; resolve with `git rev-parse v5-final^{commit}` |

Stage dates and ledger rows are recorded by the orchestrator in `runs/tests/TEST_LOG.md` §2.

## Git workflow

- `git` is **not** on `PATH`; call it by absolute path:
  `& "D:\Desktop\作业\Git\cmd\git.exe"`. The registry-era path `D:\作业\Git` is stale and must not be
  used.
- There is no `gh` CLI and no SSH key. The remote `origin`
  (`https://github.com/bumeidai100110/COMP3057_NextWordProject.git`, private) is reached over HTTPS
  with the bundled Git Credential Manager. Before the first push, register the helper locally:

  ```powershell
  & "D:\Desktop\作业\Git\cmd\git.exe" config --local credential.helper `
    "D:/Desktop/作业/Git/mingw64/bin/git-credential-manager.exe"
  ```

- Single `main` branch, linear history; one commit per verifiable stage plus an annotated tag.
  Commit messages are English; subject line ≤ 50 characters.
- Model binaries (`*.pt`, `*.pth`, `*.ckpt`), `__pycache__/`, `*.pyc` and Office lock files (`~$*`)
  are ignored by `.gitignore`; the repository tracks readable artifacts only. `git status --short`
  must be clean apart from the files a stage intends to ship.
- Inspect with `git status --short` / `git diff --stat`; do not use `git reset --hard`. Commits,
  tags and pushes are created by the orchestrator.

## Test commands for this zone

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
$py = "D:\Anything\python\python.exe"
$git = "D:\Desktop\作业\Git\cmd\git.exe"

# repository hygiene (read-only)
& $git status --short
& $git rev-parse --short HEAD

# canonical baseline summary, read-only
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
& $py report_metrics.py --results-dir ..\runs\2026-11-24-four-variant\results

# unit tests, one script at a time (see code/agent.md for the full list)
& $py tests\test_morphology.py

# document self-checkers (run after the document freeze; ledger rows EVAL-16 / EVAL-17)
& $py tools\verify_report_numbers.py --files ..\report\M2_IMPLEMENTATION_REPORT.md ..\agent.md ..\README.md
& $py tools\verify_doc_consistency.py --git-exe 'D:\Desktop\作业\Git\cmd\git.exe' `
  --gcm-exe 'D:/Desktop/作业/Git/mingw64/bin/git-credential-manager.exe'
```

GPU clock lock for heavy training: `nvidia-smi -lgc 1600,1800` before the run, `nvidia-smi -rgc` after;
`-pl` (power limit) is unsupported by the BIOS and was not set. Wrapper-era training records thermal
readings to a `.thermal.json`; see `runs/tests/TEST_LOG.md` §1 rule 10.

Expected: the status check lists only changed documentation files; the metrics command prints the
four-variant table from the canonical run. Record any verification row in `runs/tests/TEST_LOG.md`;
test status remains `planned` / `see runs/tests/TEST_LOG.md` until the ledger row exists.

## Documentation set

`agent.md` at the root is the entry point for anyone (human or agent) working in this repository:
it defines the work zones, the invariants, and the read order. Each zone has its own `agent.md`
with the detail for that zone.

## Documents

`report/PROJECT_OVERVIEW.md` is the report skeleton; its `.docx` and `.pdf` are regenerated from it
by `report/make_docs.py`. The submitted one-page proposal
(`report/COMP3057_Project_Proposal_Final.pdf`) is frozen and must not be edited. `report/agent.md`
records the version history, the requirement ledger and the stale claims that still need fixing
before submission.
