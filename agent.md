# agent.md — Repository Map and Agent Architecture

**Project:** COMP3057 Individual Capstone, Topic 6 "What is the next word in this book?"
**Student:** Wang Feiran (24262366), HKBU
**Repository root:** `D:\Desktop\作业\COMP3057\3057Project`
**Last updated:** 2026-11-26

**freeze_status:** `frozen` | **owner:** main | **last_gate:** G0 pass, 2026-11-26 | **lease:** `state/locks/` | **naming_registry:** `state/naming.yaml`

The header line above is machine-checked. A change to a frozen document is refused by
the pre-commit gate unless an active decision supersedes a document-binding decision,
which is the edit window; see `state/decisions/D-0005.md` and `D-0008.md`.

This file is the entry point for any agent working in this repository. It defines the work zones,
who owns each zone, what may be changed, and the invariants that hold everywhere. Zone-level detail
lives in each zone's own `agent.md`; this file never duplicates it.

---

## 0. State in one paragraph

A word-level next-word language model on a 10-book Project Gutenberg corpus (983,219 training tokens,
vocabulary 10,624, 32-token context). The v0 baseline ships four variants (`basic` / `attn` / `copy` /
`both`), one seed each, with all metrics on disk under `runs/2026-11-24-four-variant/`. The morphology
workstream has produced the lemma/form tables, the dual-head model (`m2`) and the word-family control
(`m1`), evaluated under `runs/2026-11-26-morph/`. The combined `attn+morph` checkpoint (seed 42) and
its α interpolation scan are under `runs/2026-11-26-attn-morph/`; the scan selects `α = 1.0`, so the
flat head remains the decode path. Seed replication is partial only: basic n=3, combo `attn+morph`
n=2; the planned full multi-seed study was cancelled by the scope decision (EVAL-18). Both document
checkers ran before the freeze (`EVAL-16`, `EVAL-17`) and exited 0. Six extra novels are
downloaded and audited but deliberately not wired into the primary corpus.

> Naming caution: the repository carries three overlapping "M1 / M2" label sets at once. Always use the
> neutral variant names in result tables; see §2.7 before writing any module or variant label.

---

## 0.5 Operating protocol

Most actions are tiered by how much must be read, not by how large the task feels.
One tier is tiered by consequence instead: L3, which starts a training run or takes
effect outside the repository.

| Tier | Trigger | Required artefacts |
|---|---|---|
| **L0** | touches one file, reads under ~2k tokens, edits at most a few lines, no training, no publication | the main agent edits directly; no task card; G0 if the change is committed |
| **L1** | spans two to four files | task card with owned globs, one worker, G0 before commit |
| **L2** | spans zones, tags, deletions, or three or more parallel lines | task card, G0, G1, G2; no approval |
| **L3** | starts a training run, takes effect outside the repository (push, publish, release), or is irreversible beyond a plain file deletion (history rewrite, force push, data purge) | task card, G0, G1, G2, and an explicit approval recorded before the action |

An action can occupy two tiers: a cross-zone push is L2 by breadth and L3 by
effect. The stricter tier governs. `D-0012`.

### Sequence

1. `state/STATE.md` first. It says the phase, the gate, what is running and what is next.
   An agent that skips it repeats work that is already on disk.
2. A task card before any work: `state/tasks/T-####.md` with `scope`, `owned`,
   `forbidden`, `acceptance`, `outputs`, `budget`, `expiry`, `base_commit`. No card, no
   spawn. `state/agents.md` is generated from the cards; nobody writes it.
3. Work only inside `owned`. The acceptance command is run before reporting done.
4. `python code/tools/agentops.py task-audit T-00xx` intersects what was touched with
   the owned globs; a violation is a failure even if the work looks correct.
5. Close: update `STATE.md`, append the ledger row, then commit citing the decision id.

### Gates

| Gate | Runs | Refuses when |
|---|---|---|
| **G0** | pre-commit hook, and CI on every push | syntax error, placeholder token, staged checkpoint, a ledger table row that breaks its column count, a stamp carrying seconds, a frozen document edited without an open window, a task card whose base commit does not exist, a stale GENERATED block |
| **G1** | before any tag | G0 fails, report numbers do not resolve, or the document-consistency checker fails |
| **G2** | before any push | G1 fails, the tree is dirty, or the remote is unreachable |

Gates fail closed: a missing artefact is a failure, not a skip. `--no-verify` needs a
decision record, because a gate that can be skipped quietly is worse than no gate.
`code/tools/agentops.py gate g0|g1|g2` runs each one; the hook template lives at
`code/tools/hooks/pre-commit`.

### Numbers

Figures in documents come from `<!-- BEGIN:GENERATED:name -->` blocks rendered by
`agentops.py sync-facts` out of metrics JSON, declared in `state/facts.yaml`. Transcribing
a number by hand is the defect this removes: 48 manual-review items and one
idle-temperature reading both came from hand-copied figures.

### Timestamps

A recorded moment is written to the minute, with a local offset:
`YYYY-MM-DDTHH:MM+08:00`. No seconds, because seconds imply a measurement that
this field is not. Applies to the `updated` field of `STATE.md`, a decision
`date`, `Last updated` and `last_gate` in a zone header, a lease `expires`, and
the process registry. Durations and sample offsets stay in seconds. Historical
day-only values (`D-0001` to `D-0009`, the frozen zone headers) are left
coarse, because their minute was never captured. `D-0011`.

### Processes

A run is registered before it starts:

```powershell
& 'D:\Anything\python\python.exe' code\tools\agentops.py pid register --pid $($p.Id) --task T-0002 --run-dir runs/2026-11-27-x
```

Cancellation is five steps, in order: freeze new actions, kill the registered process
tree, confirm the GPU is idle, record `CANCELLED` in the ledger, update `STATE.md`.
`pid sweep` lists repository Python processes that were never registered; killing an
agent without killing its children is how roughly forty minutes of GPU time was lost
in the previous workstream.

### Workers

Agents are kept by domain, not created per task: `code-worker` for code and training,
`eval-worker` for evaluation and the ledger, `doc-worker` for documents. A second request
goes to the same worker by message, because its context is already warm. An Organizer
is added only when three or more lines run in parallel or the work exceeds two hours;
below that it is an extra hop. One writer per zone at a time, leases in `state/locks/`,
and at most two lines in flight, because a single GPU serialises training anyway. A brief
that exceeds ~1.5k tokens means the split is wrong and the tasks should merge.

An interrupted task resumes before it restarts: wake the worker that owns the work, and
only if that fails create a new one whose first action is reading `STATE.md`. A fresh
agent spends five to ten thousand tokens before it does anything useful and cannot see
the files its predecessor already wrote.

```powershell
& 'D:\Anything\python\python.exe' code\tools\agentops.py lock claim --zone report --agent doc-worker --task T-0002 --hours 8
& 'D:\Anything\python\python.exe' code\tools\agentops.py lock list
```


### Naming

Variant labels resolve through `state/naming.yaml`: canonical name, code symbols, run
labels, deprecated aliases. A document may not introduce a label without a decision
that maps it to a canonical variant. Three concurrent M1/M2 schemes cost a whole report
section the last time this rule was absent.

---

## 1. Work zones

| Zone | Path | Contents | Owner role | Entry doc |
|---|---|---|---|---|
| **code** | `code/` | `nwlm/` package, baseline and morph CLIs, audit tools | code agent | `code/agent.md` |
| **data** | `data/` | `books/` (10 primary), `candidates/` (6 standby) | data agent | `data/agent.md` |
| **runs** | `runs/` | per-experiment checkpoints, metrics, logs, plots | experiment agent | `runs/agent.md` |
| **report** | `report/` | proposal, overview, course PDFs, doc generator, requirement ledger | report agent | `report/agent.md` |
| **archive** | `archive/` | pre-`nwlm` prototype and scratch scripts, frozen | nobody | `archive/agent.md` |

Root-level files: this `agent.md`, `README.md` (human quickstart), `requirements.txt` (env deps).

The zones are **not** independent: `code` reads `data`, writes `runs`; `report` reads `runs`. That is
the only legal direction of flow. Nothing writes into `data` except a corpus decision, and nothing
writes into `report` except a document revision.

---

## 2. Agent roles

### 2.1 code agent — `code/`

Owns the implementation. May edit any `.py` file, may add modules, may add tests. Must not:
move files out of `code/`, change the tokenizer or vocabulary rule without flagging a full re-run,
change `PAD_ID` / `UNK_ID`, or alter a metric definition silently.

Required before claiming a change works: the verification checklist in `code/agent.md` §7.

### 2.2 data agent — `data/`

Owns corpus composition and corpus statistics. May add books to `candidates/`, may run audits, may
write measured statistics into `data/agent.md`. Must not add a book to `books/` or to
`BOOKS` in `code/nwlm/config.py` without a decision recorded in `data/agent.md` §6, because corpus
composition changes invalidate every reported number.

### 2.3 experiment agent — `runs/`

Owns training and evaluation runs. Creates one directory per configuration, writes results there,
and never edits an existing run. Every claim in the report must trace to a file inside a run
directory. Adding a variant or a seed means a new run directory, not an edit of the old one.

### 2.4 report agent — `report/`

Owns the requirement ledger, the document versions, and the md → docx/pdf pipeline. May rewrite
`PROJECT_OVERVIEW.md` and regenerate the derived files; `PROPOSAL_FINAL.md` and its PDF are frozen.
Must check every number against `runs/` before it enters a document, and must append to the
requirement ledger when the user confirms or changes a requirement.

### 2.5 archive — `archive/`

Frozen. Read-only for everyone. Never import from it, never benchmark against it, never copy code
out of it. It exists for provenance only.

### 2.6 Morphology workstream roles

The morphology work (dual-head lemma + form model) runs as a short staged workstream. Roles below
are role-based, not personal; the `docs` role owns this document set, and the `main` role performs
the commits and tags listed in §3.7.

| Role | Responsibility | File ownership (directory level) | Deliverables | Acceptance command |
|---|---|---|---|---|
| `main` | Orchestration, acceptance gate, commits and annotated tags | repository root; no exclusive zone | stage plan, tag sequence, acceptance sign-off | `git status --short` clean at stage end; `git tag -l` matches the plan in §3.7 |
| `docs` | This document set: root and zone `agent.md`, `README.md` | all `**/agent.md`, `README.md` | incremental English docs, ledger pointers | required headings present in every zone doc (see `## Test commands for this zone`) |
| `diagnostics` | Corpus / vocabulary / punctuation / OOV baseline re-measurement and `re_evaluate.py` regression | `code/tools/build_corpus_diagnostics.py` (existing), reads `data/`, `code/nwlm/data.py`, `code/nwlm/evaluation.py`; writes `runs/2026-11-26-morph/diagnostics/` | `corpus_vocab.json`, `vocab_composition.json`; four-band OOV decomposition (`oov_analysis.json`); non-destructive re-evaluation outputs in `reeval/` | `code/tools/build_corpus_diagnostics.py` plus `code/re_evaluate.py`; rows recorded in `runs/tests/TEST_LOG.md` Stage 1 |
| `morph-data` | Morphology rules and lemma / form tables | `code/nwlm/morphology.py`, `code/nwlm/morph_data.py`, `code/build_morph_data.py`, `code/tests/test_morphology.py`, `code/tests/test_morph_tables.py` | five table JSONs under `runs/2026-11-26-morph/data/` | `code/build_morph_data.py` plus table tests exit 0 |
| `model` | `m2` dual-head training and the `m1` word-family contrastive control | `code/nwlm/morph_model.py`, `code/nwlm/morph_decode.py`, `code/train_morph.py`; reuses existing `code/nwlm/provenance.py`; checkpoints under `runs/2026-11-26-morph/checkpoints/` | warm-started dual-head checkpoint, `m1` control checkpoint | `code/train_morph.py`; metrics JSON carries the provenance fields in `runs/agent.md` §Provenance |
| `eval` | Decoding, three-way comparison, implementation report | `code/evaluate_morph.py`, `report/M2_IMPLEMENTATION_REPORT.md`; results under `runs/2026-11-26-morph/results/` | decoded top-5, surface lookup, rule-assembled share, report | `code/evaluate_morph.py`; every comparison number traces to a metrics JSON |

Files listed above were shipped by stages `v1-diagnostics`, `v2-morph-data`, `v3-model`, `v4-eval`.
The `attn+morph` combination run, the α scan and the partial seed replication are recorded in the
ledger Stage 5; the planned full multi-seed study was cancelled by the scope decision (EVAL-18).

### 2.7 Variant and module naming (discipline)

Three "M1 / M2" label sets coexist in this repository. Do not mix them inside one table or sentence.

| Label set | "M1" | "M2" | Where it appears |
|---|---|---|---|
| Proposal (frozen, submitted) | Module 1: hierarchical multi-head attention (as drafted) | Module 2: character-level CNN encoder (as drafted) | `report/PROPOSAL_FINAL.md` — frozen, do not edit |
| v0 baseline code | attention readout (`DualViewAttentionReadout`) | pointer-copy head (`CopyHead`) | `runs/2026-11-24-four-variant/`, `code/nwlm/models.py` |
| Morphology round | word-family L2 pull-together control (flat surface softmax) | dual-head lemma + form model | `runs/2026-11-26-morph/`, `code/nwlm/morph_model.py` |

Neutral names below are the only labels allowed in formal result tables, report prose and comparison
artifacts:

| Neutral name | Meaning |
|---|---|
| `basic` | v0 baseline: no attention, no copy head |
| `attn` | v0 baseline + attention readout (v0 M1) |
| `copy` | v0 baseline + pointer-copy head (v0 M2) |
| `both` | v0 baseline + attention **and** copy head. `both` means attn+copy only; it must never denote the final attn+morph combination |
| `m1` | morphology-round word-family regularization control |
| `m2` | morphology-round dual-head lemma/form model |
| `attn+morph` | final combined configuration (attention readout on top of the dual-head model; `--readout attn`); trained at seed 42 under `runs/2026-11-26-attn-morph/` |

Rules:

1. Every result table uses the neutral names above. Prose may name the v0 module only after this
   mapping table has been cited.
2. `both` is reserved for the v0 attn+copy combination. The final combined model is `attn+morph`,
   never `both`; do not use `both` to refer to the attention + morph combination.
3. The proposal's "Module 1 / Module 2" names describe submitted prose, not the implemented code.
   When the report reconciles proposal against implementation, quote both names side by side; do not
   rename code to match the proposal.
4. Comparison artifacts (`code/tools/build_comparison.py`, `comparison.json`) carry the neutral names
   in their variant keys.

---

## 3. Handoff protocol

1. **Read order:** this file → the target zone's `agent.md` → the specific file or JSON.
2. **Numbers are cited, never recalled.** Any figure written into a document names its source path
   and JSON key. If the source cannot be named, the figure does not go in.
3. **Every edit appends a changelog line** in the zone's own `agent.md`. An edit touching two zones
   appears in both changelogs, with the other zone named.
4. **Ask the user before:** changing corpus membership, changing a metric definition, deleting a run
   directory, regenerating a document that has already been submitted, or running anything that
   writes outside this repository.
5. **Never write into a populated run directory.** New configuration, new seed, or new corpus →
   new directory under `runs/`.
6. **Do not restate zone detail here.** If information belongs to a zone, it lives in that zone's doc
   and this file only points at it.

### 3.7 Morphology stage handoff protocol

Stage order: `docs ∥ diagnostics → morph-data → model → eval`.

1. **Upstream handoff contents.** Before a stage closes, the upstream stage records, for every
   artefact it produces: the absolute path, the meaning of each JSON field, and the known pitfalls
   (edge cases the rule or model already fails on). The handoff lives in the owning zone's
   `agent.md` and in the metrics JSON itself.
2. **No re-estimation downstream.** Downstream stages must not re-derive or re-estimate a figure
   that an upstream stage has already fixed (corpus size, vocabulary size, frequency thresholds,
   table schemas). They cite the upstream path instead.
3. **Clean tree and tag at each stage end.** A stage closes only when the working tree is clean and
   the stage is tagged: `v1-diagnostics`, `v2-morph-data`, `v3-model`, `v4-eval`. The `main` role
   performs the commit and the annotated tag; see `## Git workflow`.
4. **Negative conclusions travel verbatim.** Any negative result from a stage (rule coverage gap,
   head that does not converge, decoding failure) enters `report/` as recorded. It must not be
   polished, rephrased as a gain, or dropped.

---

## 4. Global invariants

Violating any of these makes every reported number invalid, not just the affected one.

1. The two test books (Persuasion 105, Great Expectations 1400) never enter training data, the
   vocabulary, or hyper-parameter selection.
2. The vocabulary is built from the training 80 % of the eight training books only, `min_freq = 3`,
   with explicit `<pad>` = 0 and `<unk>` = 1.
3. Sliding windows never cross a book boundary and never cross a split boundary.
4. Every headline v0 number comes from `runs/2026-11-24-four-variant/`; every morphology number comes
   from `runs/2026-11-26-morph/`. Any other run must be labelled with its own path when quoted.
5. Two metric families are reported everywhere: **ALL** (punctuation included) and **WORD**
   (punctuation targets excluded). **WORD is the headline.** ALL may appear as a footnote only.
6. The project interpreter is `D:\Anything\python\python.exe` (torch 2.7.1+cu118, CUDA). The bare
   `python` on PATH resolves to a sandbox runtime **without torch** and will fail.
7. Run directories are append-only. Checkpoints and metric JSON are never hand-edited.
8. Document text must match the run it cites: 32-token context, vocabulary 10,624, 983,219 training
   tokens. A document that still says 24 words is stale.
9. The six candidate books stay in `data/candidates/` until a recorded decision moves them.
10. No performance claim is made from a single seed; differences smaller than seed spread are
    reported as unresolved, not as improvements.
11. The OOV band decomposition (lemma-recoverable / attested pair / rule-inventable / lexical gap) is
    sourced only from `runs/2026-11-26-morph/data/oov_analysis.json`. The design-study reference
    percentages stored alongside the actuals in that JSON are not current measurements and must not
    be quoted as results.

---

## 5. Standard commands

All commands assume `Set-Location` into `code/` and the absolute interpreter
`D:\Anything\python\python.exe` (the bare `python` on PATH is a sandbox runtime without torch).
Nothing depends on the working directory — `code/nwlm/config.py` derives every default path from the
repository layout — but `code/` is where the scripts live.

### 5.1 Unit tests (standalone, exit nonzero on failure)

Five scripts under `code/tests/`, run one at a time:

```powershell
Set-Location "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

& $py tests\test_morphology.py      # rule engine: inflection, e-reduction, doubling, irregular table
& $py tests\test_morph_tables.py    # lemma/form table schema, five invariants, reconciliation
& $py tests\test_morph_model.py     # morph layer: lambda schedule, head dims, warm start, penalty
& $py tests\test_morph_decode.py    # decode path: table hit, rule fallback, ranking, normalization
& $py tests\test_diagnostics.py     # Stage-1 diagnostics / re-evaluation regression assertions
```

### 5.2 Baseline and morphology CLIs

```powershell
# Corpus statistics and smoothed baselines (writes data_inspection.json)
& $py inspect_data.py --results-dir ..\runs\current\results

# Train one v0 variant, or all four: basic / attn / copy / both / all
& $py train.py --variant both --smoke-test
& $py train.py --variant basic --output-dir ..\runs\<new>\checkpoints --results-dir ..\runs\<new>\results

# Re-measure saved v0 checkpoints without retraining.
# NEVER point --results-dir at the canonical results dir: re_evaluate.py overwrites
# {variant}_metrics.json there. Write to a scratch or morph/reeval directory only.
& $py re_evaluate.py `
    --checkpoint-dir ..\runs\2026-11-24-four-variant\checkpoints `
    --results-dir <tmp-or-morph-reeval-dir> `
    --variants basic attn copy both

# Morphology two variants: m1 (family control) / m2 (dual head)
& $py train_morph.py --variant m2 --verbose --epochs 30 --patience 4
& $py evaluate_morph.py --variant m2 --splits both --verbose
& $py evaluate_morph.py --variant m1 --splits both --verbose

# Combined attn+morph run and alpha interpolation scan
& $py train_morph.py --variant m2 --readout attn --verbose --epochs 22 --patience 8
& $py alpha_scan.py --checkpoint ..\runs\2026-11-26-attn-morph\checkpoints\m2.pt `
    --results-dir ..\runs\2026-11-26-attn-morph\results --label combined

# Prediction / generation demo
& $py predict.py --prompt "it is a truth universally acknowledged that" --generate
& $py report_metrics.py --results-dir ..\runs\2026-11-24-four-variant\results
```

> Document checks are closed: `EVAL-16` (report-number checker) exits 0 with zero forbidden figures and
> 49 items flagged for manual review; `EVAL-17` (document-consistency checker) passes 8/8. The combined
> run, α scan and partial seed replication are complete (see `runs/agent.md` §3.8 and EVAL-18).

`report/` regenerates documents with the same interpreter:

```powershell
Set-Location "D:\Desktop\作业\COMP3057\3057Project\report"
& "D:\Anything\python\python.exe" make_docs.py                   # md -> docx + pdf source
```

### 5.3 GPU clock lock (reproduction conditions)

Heavy training runs are strictly serial: one training process at a time, with a 5+ minute cooldown
between heavy runs. The GPU clock is pinned for the run window:

```powershell
nvidia-smi -lgc 1600,1800     # lock GPU clock range before training
nvidia-smi -rgc               # release the clock lock after the runs finish
```

`nvidia-smi -pl` (power limit) is not supported by this machine's BIOS and was not applied. Thermal
and power readings for wrapper-era runs are stored in `.thermal.json` records under
`runs/tests/logs/`; see the thermal discipline in `runs/tests/TEST_LOG.md` §1 rule 10.

---

## 6. Open work, by zone

| # | Task | Zone | Status |
|---|---|---|---|
| 1 | Frequency buckets so `<unk>` targets are counted (D1) | code | **done 2026-11-25** — buckets retiled, coverage verified 122,650/122,650 |
| 2 | Proper-noun flags from the train slice only (D2) | code | **done 2026-11-25** — corpus count 1,121 → 1,016 |
| 3 | Unpadded generation input (D4) | code | **done 2026-11-25** — samples regenerated |
| 4 | Early stopping aligned with the WORD headline (D5) | code | **done**, takes effect in the next training run |
| 5 | Attention readout (v0 M1) feeding the copy head (D3) | code | available behind `--copy-readout`, needs a `both` retrain |
| 6 | Morphology tables, `m1` control and `m2` dual-head, decoding comparison | runs | **done 2026-11-25** — artifacts under `runs/2026-11-26-morph/` |
| 7 | `attn+morph` combined configuration training | runs | **done 2026-11-26**, seed 42 — `runs/2026-11-26-attn-morph/`; no headline gain over `attn` or morph flat |
| 8 | α interpolation scan (`code/alpha_scan.py`) | runs | **done 2026-11-26** — selects `α = 1.0`; flat head kept as the decode path |
| 9 | Multi-seed runs for the headline variants | runs | **cancelled by scope decision** — partial replication recorded: basic n=3, combo `attn+morph` n=2 (EVAL-18); no mean ± std claim is made |
| 10 | Small Transformer as an architecture control row | runs | open, high value |
| 11 | Regenerate proposal / overview to 32 token, new baselines, real results | report | open — blocks submission |
| 12 | Decide whether the six candidate books enter the corpus | data | open — user decision |

---

## Repository map

Five zones, one line each, then the code entry points.

| Zone | One-line responsibility |
|---|---|
| `code/` | `nwlm/` package, CLIs, audit tools; all implementation lives here |
| `data/` | Primary and standby corpus, splits, vocabulary statistics, corpus decision record |
| `runs/` | Append-only experiment directories: checkpoints, metrics, logs, plots, test ledger |
| `report/` | Requirement ledger, report source documents, md → docx/pdf pipeline, frozen proposal |
| `archive/` | Superseded prototype and scratch scripts, frozen for provenance only |

Baseline entry points (canonical v0 run):

| Entry | Role |
|---|---|
| `code/run_experiments.py` | Baselines + all four variants + `comparison.json` / `summary.json` |
| `code/re_evaluate.py` | Re-measure saved checkpoints without retraining; refuses if the rebuilt vocabulary drifts |
| `code/train.py` | Train one v0 variant (`basic` / `attn` / `copy` / `both`) |
| `code/predict.py` | Top-5 prediction and autoregressive generation from a checkpoint |
| `code/report_metrics.py` | Four-variant comparison table; runs without torch |

Morphology entry points (present since stages `v2-morph-data` … `v4-eval`):

| Entry | Role |
|---|---|
| `code/build_morph_data.py` | Build the lemma / form table JSONs under `runs/2026-11-26-morph/data/` |
| `code/train_morph.py` | Train `m1` (family control) or `m2` (dual head), warm-started from `basic.pt`; `--readout flat/attn` selects the backbone readout |
| `code/evaluate_morph.py` | Evaluate `m1` / `m2` on Test-ID / Test-OOD; flat, composed and lemma groups |
| `code/evaluate_decode.py` | Decode forensics over a 1,000-window sample; assembly shares and edge cases |
| `code/diagnostics_stage4.py` | Stage-4 diagnostics over the morph checkpoint (see ledger `EVAL-12`) |
| `code/alpha_scan.py` | α interpolation scan between flat and composed distributions over one M2 checkpoint; validation-only selection |
| `code/probe_readout.py` | Context-truncation and attention-entropy probe over the v0 checkpoints |

Morphology artifacts live under `runs/2026-11-26-morph/`: tables in `data/`, diagnostics in
`diagnostics/`, metrics / decoding / comparison in `results/`, non-destructive re-measurement in
`reeval/`, training logs in `logs/`. The combined `attn+morph` checkpoint, its eval groups and the α
scan live under `runs/2026-11-26-attn-morph/`. Full per-file inventories (evidence vs reproducible) are
`runs/agent.md` §1.1 and §1.2.

## Non-negotiable invariants

1. `runs/2026-11-24-four-variant/` is read-only. Nothing overwrites its checkpoints, metrics, logs
   or plots; it is the delivered baseline numbers.
2. Every new morphology experiment writes under `runs/2026-11-26-morph/`; the combined `attn+morph`
   run writes under `runs/2026-11-26-attn-morph/`. No new configuration, seed or corpus shares a
   directory with an existing run.
3. Every new run's metrics JSON carries the provenance fields listed in
   `runs/agent.md` §Provenance fields. A number without provenance does not enter a report.
4. Code, comments and logs are all English. This document set stays English too.
5. New defaults must not change existing behavior. A new feature goes behind a switch or a new CLI
   argument; the canonical checkpoints must still reproduce their published numbers.

## Git workflow

### Executable and environment

- `git` is **not** on `PATH`. Always call it by absolute path:
  `& "D:\Desktop\作业\Git\cmd\git.exe"`. The registry-era path `D:\作业\Git` is a stale,
  non-existent installation — do not write it into any command or document.
- There is no `gh` CLI and no SSH key on this machine. Authentication to GitHub is HTTPS plus the
  Git Credential Manager (GCM) bundled with the local Git install.
- The remote `origin` is the private repository
  `https://github.com/bumeidai100110/COMP3057_NextWordProject.git`.
- Before the first push, register the GCM helper locally (one-time, repository-scoped):

  ```powershell
  & "D:\Desktop\作业\Git\cmd\git.exe" config --local credential.helper `
    "D:/Desktop/作业/Git/mingw64/bin/git-credential-manager.exe"
  ```

### History so far (verified against `.git/logs/HEAD` and `refs/tags/`)

| Commit | Tag | Date | Stage scope |
|---|---|---|---|
| `322dd05` | `v0-baseline` | 2026-11-25 | Five-zone snapshot, four-variant baseline delivered |
| `8a48d15` | `v1-diagnostics` | 2026-11-25 | Morphology contracts and diagnostics baseline |
| `11c3709` | `v2-morph-data` | 2026-11-25 | Lemma and form tables with morphology rules |
| `d3ba56e` | `v3-model` | 2026-11-25 | Dual-head `m2` and family-control `m1` |
| `0dd5efa` | — (intermediate) | 2026-11-25 | Decoding and three-way comparison |
| `c6b29cc` | — (defect fix) | 2026-11-26 | Early-stop bookkeeping (D-09) and guarded generation print (D-10); only `code/nwlm/training.py` |
| `7390106` | `v4-eval` | 2026-11-26 | Combo train/eval, α scan, oracle-form diagnosis, partial seed replication, thermal wrapper and document checkers |
| the commit tagged `v5-final` | `v5-final` (annotated) | 2026-11-26 | Final submission snapshot of code, documents and ledger; resolve with `git rev-parse v5-final^{commit}` |

Tags `v0-baseline` … `v4-eval` are annotated tags; resolve through `^{commit}` to reach the commit.
`v5-final` is cut on the document-final commit; do not invent its hash before the tag exists.

### Discipline

- One `main` branch, linear history. No feature branches for this workstream.
- One commit per verifiable stage, followed by an annotated tag. Commit messages are English; the
  subject line is ≤ 50 characters, imperative mood.
- `*.pt`, `*.pth`, `*.ckpt`, `__pycache__/`, `*.pyc`, `.venv/`, `.pytest_cache/` and Office lock
  files (`~$*`) are already listed in `.gitignore`; the repository tracks readable artifacts only
  (source, docs, JSON metrics, logs, plots).
- Before any commit, `git status --short` must be clean apart from the files that stage intends to
  ship; checkpoints and metric JSONs are never hand-edited.
- Read-only inspection uses the absolute git path: `git status --short`, `git diff --stat`,
  `git rev-parse --short HEAD`. Do not use `git reset --hard`, `git clean`, or any operation that
  discards uncommitted work.
- The orchestrator performs `git add`, commit, tag, push and any history mutation; zone agents do not
  run git write commands themselves.

## Test commands for this zone

Root-level commands are read-only repository hygiene plus the canonical summary table. They do not
train or write any artifact.

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
$py = "D:\Anything\python\python.exe"
$git = "D:\Desktop\作业\Git\cmd\git.exe"

# working-tree state and uncommitted diff summary (read-only)
& $git status --short
& $git diff --stat
& $git rev-parse --short HEAD

# canonical four-variant table, read-only against the baseline run
& $py code\report_metrics.py --results-dir runs\2026-11-24-four-variant\results
```

- Expected artifacts: `git status --short` shows only the documentation files changed;
  `report_metrics.py` prints the four-variant ALL / WORD table from the canonical run.
- Ledger: record these in `runs/tests/TEST_LOG.md`, Stage 1 section, under the `DIAG` area.
  Test status is `planned` or `see runs/tests/TEST_LOG.md`; no test is claimed to have passed before
  its row exists in the ledger.

## 7. Changelog

| Date | Change |
|---|---|
| 2026-10-25 | Corpus assembled; `nwlm` written; pilot statistics measured |
| 2026-11-24 | Metric audit (punctuation, window length, proper nouns); context 24 → 32; all four variants trained; six candidates downloaded and audited |
| 2026-11-25 | Repository split into five zones (`code` / `data` / `runs` / `report` / `archive`); all path defaults rewired to absolute anchors in `code/nwlm/config.py`; zone `agent.md` files written; root `agent.md` repurposed as the architecture map |
| 2026-11-25 | Metric defects fixed (D1 buckets, D2 proper nouns, D4 generation input, D5 early stopping) and all four checkpoints re-measured without retraining; D3 exposed behind `--copy-readout` |
| 2026-11-25 | M2 workstream documented: role table (§2.6), stage handoff protocol (§3.7), repository map, non-negotiable invariants, Git workflow, root test commands |
| 2026-11-26 | Audit pass: OOV bands pinned to `oov_analysis.json`; naming-discipline section (§2.7); Git workflow rewritten with the absolute git path, GCM helper and origin URL; command blocks expanded (unit tests, non-destructive re-eval, morph train/eval); morph artifact inventory; `attn+morph` / scan / multi-seed placeholders listed (all closed at the document freeze) |
| 2026-11-26 | Second pass: state paragraph, inventory and entry points updated for the completed `attn+morph` run and α scan (`α = 1.0`, flat decode kept); naming table marks `attn+morph` as the final combination; combo train/scan commands added; multi-seed and checkers were open at that pass and were closed later |
| 2026-11-26 | Finalization: history table records `c6b29cc` (defect fix) and `v4-eval` = `7390106`; `v5-final` cut on this document-final commit; seed replication marked partial (basic n=3, combo n=2) with the full study cancelled by scope decision; GPU lock facts and thermal discipline pointer added; checkers EVAL-16/17 closed with exit 0 |
