# COMP3057 Individual Capstone — Next Word Prediction

Word-level next-word language model over a 10-book Project Gutenberg corpus, with two custom
modules: **M1 Dual-View Gated Attention Readout** and **M2 Pointer-Copy Output Head**.

Student: Wang Feiran (24262366). Topic 6, "What is the next word in this book?"

---

## Repository layout

| Folder | Contents | Documentation |
|---|---|---|
| `code/` | `nwlm/` package, CLI scripts, audit tools | `code/agent.md` |
| `data/` | `books/` (10 primary novels), `candidates/` (6 standby novels) | `data/agent.md` |
| `runs/` | one directory per experiment: checkpoints, metrics, plots, logs | `runs/agent.md` |
| `report/` | proposal, report source, course PDFs, document generator | `report/agent.md` |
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

## Data and protocol

- 10 novels: 8 for training, 2 held out completely (*Persuasion* = unseen book, *Great Expectations*
  = unseen author and unseen book).
- Every training book is split contiguously 80 / 10 / 10 into train / validation / Test-ID.
- Vocabulary: training 80 % only, `min_freq = 3`, 10,624 types, explicit `<unk>`.
- Context: 32 tokens, mean 26.67 words; windows never cross a book or split boundary.
- Metrics: perplexity, top-1 and top-5 accuracy, reported in two families — ALL (punctuation
  targets included) and WORD (punctuation excluded, the headline).
- Baselines: add-0.1 unigram and Jelinek-Mercer interpolated bigram on the same test sets.

## Where the numbers live

- **Baseline numbers:** `runs/2026-11-24-four-variant/results/` (canonical run, read-only).
  `runs/agent.md` §3 holds the result tables and §6 lists the caveats (single seed, known metric
  defects).
- **M2 morphology numbers:** `runs/2026-11-26-morph/results/` (created by the `v3-model` /
  `v4-eval` stages; does not exist yet). Table artefacts land in `runs/2026-11-26-morph/data/`.
- **Test evidence:** `runs/tests/` — `TEST_LOG.md` ledger plus raw stdout under `runs/tests/logs/`.

No figure in any document may come from a location not listed here.

## Project status

Baseline snapshot is tagged `v0-baseline` (commit `322dd05`). The M2 morphology workstream runs in
four staged increments; each stage closes with a clean tree and an annotated tag.

| Stage | Tag | Scope | Acceptance criterion |
|---|---|---|---|
| 0 | `v0-baseline` | Five-zone snapshot, four-variant baseline delivered | closed; checkpoint at `322dd05` |
| 1 | `v1-diagnostics` | Docs refresh; corpus / vocabulary / punctuation / OOV baseline re-measurement, `re_evaluate.py` regression | diagnostics artefacts under `runs/2026-11-26-morph/diagnostics/`; ledger rows in Stage 1 |
| 2 | `v2-morph-data` | Morphology rules; lemma and form tables | five table JSONs under `runs/2026-11-26-morph/data/`; table tests exit 0 |
| 3 | `v3-model` | M2 dual-head model and M1 word-family control, warm start from `basic.pt` | checkpoints + metrics with provenance under `runs/2026-11-26-morph/` |
| 4 | `v4-eval` | Decoding, three-way comparison, implementation report | comparison results under `results/`; `report/M2_IMPLEMENTATION_REPORT.md` |

Stage commits and dates are filled by the orchestrator in `runs/tests/TEST_LOG.md` §2; status here
is `planned` until a ledger row records the result.

## Git workflow

- Single `main` branch, linear history; one commit per verifiable stage plus an annotated tag.
- Commit messages are English; subject line ≤ 50 characters.
- Model binaries (`*.pt`, `*.pth`, `*.ckpt`) and Office lock files (`~$*`) are ignored by
  `.gitignore`; the repository tracks readable artifacts only.
- No remote is configured and no push is permitted. Inspect problems with `git status` and
  `git diff --stat`; do not use `git reset --hard`. Commits and tags are created by the orchestrator.

## Test commands for this zone

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
$py = "D:\Anything\python\python.exe"

# repository hygiene (read-only)
git status --short
git rev-parse --short HEAD

# canonical baseline summary, read-only
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
& $py report_metrics.py --results-dir ..\runs\2026-11-24-four-variant\results
```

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
