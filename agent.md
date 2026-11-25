# agent.md — Repository Map and Agent Architecture

**Project:** COMP3057 Individual Capstone, Topic 6 "What is the next word in this book?"
**Student:** Wang Feiran (24262366), HKBU
**Repository root:** `D:\Desktop\作业\COMP3057\3057Project`
**Last updated:** 2026-11-25

This file is the entry point for any agent working in this repository. It defines the work zones,
who owns each zone, what may be changed, and the invariants that hold everywhere. Zone-level detail
lives in each zone's own `agent.md`; this file never duplicates it.

---

## 0. State in one paragraph

A word-level next-word language model on a 10-book Project Gutenberg corpus (983,219 training tokens,
vocabulary 10,624, 32-token context). Two custom modules: **M1 Dual-View Gated Attention Readout** and
**M2 Pointer-Copy Output Head**. Four variants (basic / attn / copy / both) have been trained once,
one seed each, and all metrics are on disk. The submission documents still describe the pre-audit
version (24-token context, old baselines) and must be regenerated. Six extra novels are downloaded
and audited but deliberately not wired into the primary corpus.

---

## 1. Work zones

| Zone | Path | Contents | Owner role | Entry doc |
|---|---|---|---|---|
| **code** | `code/` | `nwlm/` package, 5 CLIs, 4 audit tools | code agent | `code/agent.md` |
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

Required before claiming a change works: the three verification commands in `code/agent.md` §7.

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
`PROPOSAL_FINAL.md`, `PROJECT_OVERVIEW.md` and regenerate the derived files. Must check every
number against `runs/` before it enters a document, and must append to the requirement ledger when
the user confirms or changes a requirement.

### 2.5 archive — `archive/`

Frozen. Read-only for everyone. Never import from it, never benchmark against it, never copy code
out of it. It exists for provenance only.

### 2.6 M2 workstream roles

The morphology work (dual-head lemma + form model) runs as a short staged workstream. Roles below
are role-based, not personal; the `docs` role owns this document set, and the `main` role performs
the commits and tags listed in §3.7.

| Role | Responsibility | File ownership (directory level) | Deliverables | Acceptance command |
|---|---|---|---|---|
| `main` | Orchestration, acceptance gate, commits and annotated tags | repository root; no exclusive zone | stage plan, tag sequence, acceptance sign-off | `git status --short` clean at stage end; `git tag -l` matches the plan in §3.7 |
| `docs` | This document set: root and zone `agent.md`, `README.md` | all `**/agent.md`, `README.md` | incremental English docs, ledger pointers | required headings present in every zone doc (see `## Test commands for this zone`) |
| `diagnostics` | Corpus / vocabulary / punctuation / OOV baseline re-measurement and `re_evaluate.py` regression | `code/tools/build_corpus_diagnostics.py` (existing), reads `data/`, `code/nwlm/data.py`, `code/nwlm/evaluation.py`; writes `runs/2026-11-26-morph/diagnostics/` | `corpus_vocab.json`, `vocab_composition.json`; three-band OOV decomposition; non-destructive re-evaluation outputs in `reeval/` | `code/tools/build_corpus_diagnostics.py` plus `code/re_evaluate.py`; rows recorded in `runs/tests/TEST_LOG.md` Stage 1 |
| `morph-data` | Morphology rules and lemma / form tables | `code/nwlm/morphology.py`, `code/nwlm/morph_data.py`, `code/build_morph_data.py`, `code/tests/test_morphology.py`, `code/tests/test_morph_tables.py` | five table JSONs under `runs/2026-11-26-morph/data/` | `code/build_morph_data.py` plus table tests exit 0 |
| `model` | M2 dual-head training and the M1 word-family contrastive control | `code/nwlm/morph_model.py`, `code/nwlm/morph_decode.py`, `code/train_morph.py`; reuses existing `code/nwlm/provenance.py`; checkpoints under `runs/2026-11-26-morph/checkpoints/` | warm-started dual-head checkpoint, M1 control checkpoint | `code/train_morph.py`; metrics JSON carries the provenance fields in `runs/agent.md` §Provenance |
| `eval` | Decoding, three-way comparison, implementation report | `code/evaluate_morph.py`, `report/M2_IMPLEMENTATION_REPORT.md`; results under `runs/2026-11-26-morph/results/` | decoded top-5, surface lookup, rule-assembled share, report | `code/evaluate_morph.py`; every comparison number traces to a metrics JSON |

Files marked above as future artefacts do not exist yet; they are created by the stage that owns
them (`v1-diagnostics`, `v2-morph-data`, `v3-model`, `v4-eval` respectively).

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

### 3.7 M2 stage handoff protocol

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
4. Every headline number comes from `runs/2026-11-24-four-variant/`. Any other run must be labelled
   with its own path when quoted.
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

---

## 5. Standard commands

All commands assume `Set-Location` into `code/` and the absolute interpreter. Nothing depends on the
working directory any more — `code/nwlm/config.py` derives every default path from the repository
layout — but `code/` is where the scripts live, so it is the natural home.

```powershell
Set-Location "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

& $py inspect_data.py --results-dir ..\runs\current\results      # corpus stats + baselines
& $py train.py --variant both --smoke-test                      # 1-epoch sanity check
& $py run_experiments.py --output-dir ..\runs\<new>\checkpoints --results-dir ..\runs\<new>\results
& $py predict.py --prompt "it is a truth universally acknowledged that" --generate
& $py report_metrics.py                                          # four-variant table (canonical run)
& $py tools\audit_corpus.py                                      # corpus-level audit
& $py tools\verify_corpus_additions.py                           # candidate book integrity
```

`report/` regenerates documents with the same interpreter:

```powershell
Set-Location "D:\Desktop\作业\COMP3057\3057Project\report"
& "D:\Anything\python\python.exe" make_docs.py                   # md -> docx + pdf source
```

---

## 6. Open work, by zone

| # | Task | Zone | Status |
|---|---|---|---|
| 1 | Frequency buckets so `<unk>` targets are counted (D1) | code | **done 2026-11-25** — buckets retiled, coverage verified 122,650/122,650 |
| 2 | Proper-noun flags from the train slice only (D2) | code | **done 2026-11-25** — corpus count 1,121 → 1,016 |
| 3 | Unpadded generation input (D4) | code | **done 2026-11-25** — samples regenerated |
| 4 | Early stopping aligned with the WORD headline (D5) | code | **done**, takes effect in the next training run |
| 5 | M1 readout feeding the copy head (D3) | code | available behind `--copy-readout`, needs a `both` retrain |
| 6 | Three seeds for `basic` and `both` | runs | open — blocks every module claim |
| 7 | Small Transformer as an architecture control row | runs | open, high value |
| 8 | Regenerate proposal / overview to 32 token, new baselines, real results | report | open — blocks submission |
| 9 | Decide whether the six candidate books enter the corpus | data | open — user decision |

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

Existing entry points (canonical baseline work):

| Entry | Role |
|---|---|
| `code/run_experiments.py` | Baselines + all four variants + `comparison.json` / `summary.json` |
| `code/re_evaluate.py` | Re-measure saved checkpoints without retraining; refuses if the rebuilt vocabulary drifts |
| `code/train.py` | Train one variant (`basic` / `attn` / `copy` / `both`) |
| `code/predict.py` | Top-5 prediction and autoregressive generation from a checkpoint |
| `code/report_metrics.py` | Four-variant comparison table; runs without torch |

M2 morphology entry points (`code/build_morph_data.py`, `code/train_morph.py`,
`code/evaluate_morph.py`) do not exist yet; they are created by stages `v2-morph-data`, `v3-model`
and `v4-eval` respectively.

## Non-negotiable invariants

1. `runs/2026-11-24-four-variant/` is read-only. Nothing overwrites its checkpoints, metrics, logs
   or plots; it is the delivered baseline numbers.
2. Every new M2 experiment writes under `runs/2026-11-26-morph/`. No new configuration, seed or
   corpus shares a directory with an existing run.
3. Every new run's metrics JSON carries the provenance fields listed in
   `runs/agent.md` §Provenance fields. A number without provenance does not enter a report.
4. Code, comments and logs are all English. This document set stays English too.
5. New defaults must not change existing behavior. A new feature goes behind a switch or a new CLI
   argument; the canonical checkpoints must still reproduce their published numbers.

## Git workflow

- One `main` branch, linear history. No feature branches for this workstream.
- One commit per verifiable stage, followed by an annotated tag:
  `v1-diagnostics`, `v2-morph-data`, `v3-model`, `v4-eval` (baseline already tagged
  `v0-baseline` at `322dd05`).
- Commit messages are English; the subject line is ≤ 50 characters, imperative mood.
- `*.pt` (and `*.pth`, `*.ckpt`) and Office lock files (`~$*`) are already listed in `.gitignore`;
  the repository tracks readable artifacts only (source, docs, JSON metrics, logs, plots).
- No `git push`: the repository has no configured remote. Do not add one, do not push.
- When something looks wrong, inspect with `git status` and `git diff --stat`; do not use
  `git reset --hard`, `git clean`, or any operation that discards uncommitted work.
- The orchestrator performs `git add`, commit, tag and any history mutation; zone agents do not run
  git write commands themselves.

## Test commands for this zone

Root-level commands are read-only repository hygiene plus the canonical summary table. They do not
train or write any artifact.

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
$py = "D:\Anything\python\python.exe"

# working-tree state and uncommitted diff summary
git status --short
git diff --stat
git rev-parse --short HEAD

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
