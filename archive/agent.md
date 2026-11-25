# agent.md — Archive Zone

**Path:** `archive/`
**Owner:** nobody
**Status:** frozen, read-only

This zone keeps work that has been superseded but must not be destroyed. Read it for provenance
only. **Never import from it, never benchmark against it, never copy code out of it, never quote its
numbers in a document.** If something here looks useful, re-implement it in `../code/` under a new
run instead.

---

## Contents

| Path | What it is | Why it is here |
|---|---|---|
| `legacy-prototype/nextword.py` | the first feasibility script, written before the `nwlm` package: single book (Pride and Prejudice), its own tokenizer and its own train/val loop | shows how the project started; its cleaning and splitting rules differ from the current pipeline, so its numbers are not comparable to anything |
| `legacy-prototype/lstm_next_word.pt` | 12.2 MB checkpoint saved by that script | orphaned weights; cannot be loaded by `nwlm` (different vocabulary and state-dict layout) |
| `scratch/_print_metrics.py` | one-off printer used on 2026-11-24 to inspect ALL vs WORD baselines | superseded by `code/report_metrics.py`, kept because it documents the first word-only measurement |

---

## What the prototype did differently

- One book, no held-out author or held-out book, so no Test-OOD existed.
- Its own tokenizer and its own contiguous split; the vocabulary, the window construction and the
  metric definitions do not match `nwlm`.
- No attention module, no copy head, no baselines beyond a frequency table.

Consequence: the prototype's perplexity and accuracy must never appear next to `runs/` numbers, not
even as "early results", because they measure a different task on a different split.

---

## Frozen baseline status

This zone corresponds to tag `v0-baseline`, commit `322dd05`. Every figure recorded here — the
prototype tokenizer, split, vocabulary and checkpoint — is a **delivered baseline record**. The
morphology workstream (`v1-diagnostics` → `v4-eval`) must not rewrite, re-measure or re-label any
number in this zone, and nothing here may be quoted as a current-system result.

New M2 artifacts live outside this zone: model checkpoints and metrics under
`runs/2026-11-26-morph/` (produced by `v3-model`), decoded comparisons and the implementation report
under `runs/2026-11-26-morph/results/` and `report/M2_IMPLEMENTATION_REPORT.md` (produced by
`v4-eval`). This archive is the provenance trail before that work began.

## Git workflow

- The archive is tracked in the single `main` linear history; no branch, no merge.
- Tag `v0-baseline` (`322dd05`) marks the snapshot this zone documents. Later stage tags
  (`v1-diagnostics` … `v4-eval`) point at commits outside this zone.
- Commit messages English, subject ≤ 50 characters; archive files are not amended by later commits.
- `*.pt` binaries are ignored by `.gitignore`; the orphaned checkpoint here is kept on disk but is
  not tracked. No push (no remote configured).
- The orchestrator performs all git write operations; archive contents are read-only for agents.

## Test commands for this zone

The archive has no runnable tests of its own. The only checks are read-only presence and history
inspection:

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"

# legacy artifacts still present
Test-Path archive\legacy-prototype\nextword.py
Test-Path archive\legacy-prototype\lstm_next_word.pt
Test-Path archive\scratch\_print_metrics.py

# baseline tag resolves to the recorded commit (annotated tag: resolve through ^{commit})
git rev-parse --short "v0-baseline^{commit}"
```

- Expected: the three legacy paths exist; `git rev-parse --short "v0-baseline^{commit}"` prints
  `322dd05`. Note: `v0-baseline` is an annotated tag, so bare `git rev-parse --short v0-baseline`
  returns the tag object hash, not the commit.
- Ledger: archive checks are recorded in `runs/tests/TEST_LOG.md` if a verification row is opened;
  status remains `planned` / `see runs/tests/TEST_LOG.md` until then.

## Changelog

| Date | Change |
|---|---|
| 2026-11-25 | Zone created; prototype and its checkpoint moved here from the repository root; scratch printer added |
| 2026-11-25 | Baseline freeze note tied to `v0-baseline` (`322dd05`); pointer to v3-model / v4-eval artifacts; Git workflow and read-only archive checks |
