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

```powershell
Set-Location "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

& $py inspect_data.py                 # corpus statistics and baselines
& $py train.py --variant both --smoke-test    # one-epoch sanity check
& $py run_experiments.py --output-dir ..\runs\<name>\checkpoints --results-dir ..\runs\<name>\results
& $py predict.py --prompt "it is a truth universally acknowledged that" --generate
& $py report_metrics.py               # four-variant comparison table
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

`runs/2026-11-24-four-variant/` is the canonical run. `runs/agent.md` §3 holds the result tables and
§6 lists the caveats (single seed, known metric defects). No figure in any document may come from
anywhere else.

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
