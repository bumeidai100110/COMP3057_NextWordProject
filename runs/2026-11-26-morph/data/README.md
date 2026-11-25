# Stage 2 — Lemma / Form Tables

This directory holds the two-level data layer for the M2 dual-head model and the
stage-4 decoding path. It is built deterministically from the Stage-1 surface
vocabulary; no model is trained here. The tokeniser, punctuation set and
`Vocabulary` class are reused from `nwlm.data` — no alternative regular
expression re-splits the text.

## Files

| File | Contents |
|---|---|
| `lemma_vocab.json` | One row per lemma: stable `lemma_id`, lemma string, `base_surface`, summed `total_freq`, and `forms` mapping each observed form to its surfaces. |
| `surface_map.json` | Unique `surface_id -> (lemma_id, form)` mapping with train frequency, plus a `coverage` block (`word_types`, `mapped`, `unmapped`, `non_word_excluded`). |
| `form_table.json` | One row per `(lemma_id, form)`: `surface_ids`, `surfaces`, `attested`, `rule_generated`. Contains every observed pair plus the mandatory base entry for each lemma. |
| `morph_stats.json` | Table sizes, nine-class form distribution, the five invariant check records, two-build sha256 determinism hashes, and provenance. |
| `oov_analysis.json` | Three-band OOV decomposition for Test-ID and Test-OOD, with reference/actual/delta and identity checks. |
| `form_mass_diff.json` | Round-1 evidence and round-2 calibration ledger: per-class top-30 surfaces, excluded-type reconciliation, irregular mass split, suffix ceilings, per-change mass deltas, gate status and the band-B conclusion. Diagnostic only; it does not alter any downstream schema. |

## Field semantics

- `lemma_id`: integer row id, contiguous from 0, unique within `lemma_vocab`.
- `lemma`: canonical lemma string; `base_surface` equals the lemma string.
- `total_freq`: summed training frequency of every surface under the lemma.
- `forms`: `{<form>: [<surface>, ...]}`; the `base` key is always present
  (its surface list may be empty when the lemma string was not itself observed
  as a vocabulary surface).
- `surface_map.entries`: per-surface unique assignment; `freq` is the training
  token count of that surface.
- `form_table.attested`: the `(lemma, form)` pair was observed in training.
- `form_table.rule_generated`: the entry exists for decode assembly rather
  than from an observed surface. Base rows of unattested lemmas carry this flag.

## Rebuild

```powershell
Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'
& 'D:\Anything\python\python.exe' build_morph_data.py
```

Optional flags: `--out-dir`, `--min-freq` (default 3), `--data-dir`, `--verbose`.
The builder aborts before writing any partial JSON if an invariant fails.

## Invariant results (this build)

1. **Unique surface mapping** — PASS. Every word surface maps to exactly one
   `(lemma_id, form)`; `unmapped = 0`; no duplicate surface id.
2. **Every lemma has a base** — PASS. Every lemma row contains the `base` key.
3. **Reverse lookup** — PASS. Every `(lemma_id, form, surface)` in
   `form_table` round-trips to a unique consistent `surface_map` entry (full
   scan, not a sample).
4. **Non-word exclusion** — PASS. Punctuation, digit, Roman-numeral and special
   tokens never appear in any lemma form.
5. **Deterministic rebuild** — PASS. Two consecutive builds serialize to
   byte-identical JSON; the sha256 pairs are recorded in `morph_stats.json`.

## Reference comparison

> **Status: inconsistent with the design baseline.** The structural checks,
> invariants, determinism and OOV identities all hold, but the nine-class token
> distribution, lemma count and pair count do not meet the acceptance gates.
> The two-round bounded calibration is exhausted; this build is frozen as the
> best rule-only version. Negative results are recorded below without
> embellishment.

Reference values are the Stage-1 design-study baselines; measured values are
recorded next to them with deltas. They are not tuning targets.

| Quantity | Actual | Reference | Delta | Deviation |
|---|---:|---:|---:|---:|
| Lemmas | 6,844 | 7,971 | -1,127 | -14.14% |
| `(lemma, form)` rows | 17,385 | 13,864 | +3,521 | +25.40% |
| Attested pairs | 10,541 | — | — | — |

Nine-class form distribution (training word tokens, total 820,151):

| Form | Actual | Reference | Delta | Deviation | Within ±5% |
|---|---:|---:|---:|---:|:---:|
| base | 683,679 | 644,034 | +39,645 | +6.16% | no |
| s | 29,779 | 40,859 | -11,080 | -27.12% | no |
| ed | 31,299 | 60,609 | -29,310 | -48.36% | no |
| ing | 22,269 | 22,058 | +211 | +0.96% | yes |
| er | 21,342 | 20,383 | +959 | +4.70% | yes |
| est | 1,324 | 1,769 | -445 | -25.16% | no |
| ly | 11,061 | 10,981 | +80 | +0.73% | yes |
| 's | 4,295 | 4,766 | -471 | -9.88% | no |
| irregular-past | 15,103 | 14,692 | +411 | +2.80% | yes |

Non-base tokens: 136,472 (16.64%); reference 176,117 (21.47%).

### Calibration changes applied (round 2)

- **C1 — Lemma-table admission.** The lemma table is a product, not a
  surface-vocab filter. A rule-derived stem is admitted when it is either
  itself an attested surface or corroborated by at least one other surface
  analysis; a one-off stem that no other surface supports stays a fragment and
  falls back to identity. This replaces the v1 gate that rejected every rule
  candidate whose lemma string was not itself a vocab word type.
- **C2 — Irregular narrowing.** The `irregular-past` table keeps only
  high-confidence simple preterites. The `be`/`have`/`do` auxiliary paradigm
  and the distinct past participles (`seen`, `gone`, `taken`, `given`, ...) are
  removed; they are not preterites and their high frequency inflated the v1
  irregular mass to 45,416.

### Attribution of the remaining differences

- **`ed` and `est` are unreachable by surface stripping.** Every `-ed`/`-ied`
  train token totals 33,044 against the reference `ed` 60,609; every
  `-est`/`-iest` token totals 1,476 against reference `est` 1,769. Even
  perfect suffix stripping cannot close these gaps, so the reference `ed`/`est`
  labels must cover a token set this rule-only surface analysis cannot reach
  (e.g. a lexicon-backed lemmatizer's past-tense or adjectival grouping).
- **`s` and `ly` false friends.** Without a morphological lexicon, the engine
  cannot tell a genuine plural/adverb from a surface that merely ends in the
  same letters (`his`, `this`, `mother`, `only`...). The corroboration guard
  removes the worst one-off fragments but cannot recover the genuine plurals
  whose stem never reached the surface vocabulary; `s` stays low and the
  residual false friends keep `base` slightly high.
- **Lemma count and pair count.** The reference lemma table (7,971) includes
  stems and family heads this rule-only layer does not generate; our 6,844
  lemmas remain -14.14%. The over-large pair row count follows from one lemma
  row per resolved surface plus the mandatory base entry.
- `ing`, `er`, `ly` and `irregular-past` land inside the ±5% gate after the
  two changes. The training word-token total reconciles exactly to 820,151;
  the nine-class counts sum to this total by construction.
- The 69 excluded lexical-looking types are 23 digits and 46 strict Roman
  numerals carrying 498 train tokens (0.06%); they are correctly non-words and
  are not the source of the class deficits. Full evidence and per-class
  top-30 lists are in `form_mass_diff.json`.

## OOV three-band analysis

Band definitions:

- **A `lemma_recoverable`**: some analysed candidate lemma exists in the lemma
  table.
- **B `attested_pair`**: the `(lemma, form)` pair was observed in training
  (subset of A).
- **C `inventable`**: lemma reachable but the pair was not observed; the
  surface can be assembled by rule at decode time (A minus B).
- **D `lexical_gap`**: no reachable lemma, a true new word.

Identity checks hold: `A + D = total`, `B + C = A`. Authoritative OOV target
totals match `basic_metrics.json -> subsets.oov_target.n`: Test-ID 2,029,
Test-OOD 14,706. The design-study reference totals (2,032 / 14,709) are three
tokens larger; those raw OOV tokens sit in the segment prefixes that never
become dataset-window targets, not in the evaluated target stream.

### Band B (`attested_pair`) conclusion

The near-zero band B (Test-ID 0, Test-OOD 11) is an **implementation
consequence of sparse lemma grouping, not a structural necessity**. B fires when
the recovered lemma already has an observed `(lemma, form)` pair in training;
that pair's observed surface is a training surface, distinct from the OOV
target, so surface→pair injectivity does not force B to zero. Most lemmas here
carry a single surface, which is why an OOV candidate rarely matches an observed
same-form pair. The reference's 26.48% Test-ID B implies its recovered lemmas
usually already have an observed same-form surface. The reference may define B
more broadly (e.g. base surface attested, or pair producible from an observed
entry); under such a definition part of our band C would count as B. The
judgment logic was not changed to inflate the B percentage; the full reasoning
is recorded in `oov_analysis.json -> band_b_conclusion` and
`form_mass_diff.json -> band_b_conclusion`.

## Handoff to downstream stages

1. **How to read the tables.** Resolve a surface through
   `surface_map.json` (`surface_id -> lemma_id, form`); read the lemma's other
   surfaces from `lemma_vocab.json`. The form head output order follows the
   frozen `base, s, ed, ing, er, est, ly, 's, irregular-past` list.
2. **Id spaces.** Surface ids reuse the Stage-1 `Vocab.itos` space (0 =
   `<pad>`, 1 = `<unk>`). Lemma ids are a separate contiguous 0-based space;
   do not mix the two. The lemma head follows the M2.5 two-extra-row layout:
   row 0 `<pad>`, row 1 `<unk>`, real lemmas from row 2.
3. **Assembly and masking.** Combinations absent from `form_table` are
   assembled at decode time with `nwlm.morphology.realize(lemma, form)`;
   `irregular-past` has no rule assembly and returns `None`. Form-loss masking
   (M2.6) excludes `<unk>`, punctuation and digit targets; Roman-numeral and
   other non-word surfaces follow the same non-word path recorded in the
   coverage block.
