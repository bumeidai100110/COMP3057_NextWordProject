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

## Changelog

| Date | Change |
|---|---|
| 2026-11-25 | Zone created; prototype and its checkpoint moved here from the repository root; scratch printer added |
