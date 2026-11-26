# agent.md — Data Zone

**Path:** `data/`
**Owner:** data agent
**Last updated:** 2026-11-25

Read `../agent.md` first. This file holds everything needed to work on the corpus: what the books
are, how they are split, exactly how text becomes tokens, every measured corpus statistic, the
candidate pool and its decision record, and how to obtain more books when the obvious sources fail.

---

## 1. Custody

| Folder | Role | May change? |
|---|---|---|
| `books/` | the 10 primary novels that define every reported number | **no** — changes need a decision record in §6 |
| `candidates/` | 6 audited standby novels, measured but not wired in | yes — adding files here is free |

Filenames are always `pg<gutenberg_id>.txt`. Nothing in `code/` knows a filename beyond this
pattern, so a file is identified by its id everywhere.

---

## 2. The ten primary books

Token counts are from the project pipeline (`nwlm.data.tokenize`), not from the audit tools, which
approximate the cleaner (see `../code/agent.md` D7).

| id | Title | Author | Role | Tokens | Punct % | Source |
|---:|---|---|---|---:|---:|---|
| 1342 | Pride and Prejudice | Jane Austen | train | 151,589 | 16.0 | `gutenberg.org/cache/epub/1342/pg1342.txt` |
| 161 | Sense and Sensibility | Jane Austen | train | 142,119 | 15.5 | `…/161/pg161.txt` |
| 158 | Emma | Jane Austen | train | 194,627 | 17.2 | `…/158/pg158.txt` |
| 141 | Mansfield Park | Jane Austen | train | 188,086 | 14.6 | `…/141/pg141.txt` |
| 121 | Northanger Abbey | Jane Austen | train | 92,144 | 15.5 | `…/121/pg121.txt` |
| 1260 | Jane Eyre | Charlotte Brontë | train | 231,429 | 18.5 | `…/1260/pg1260.txt` |
| 768 | Wuthering Heights | Emily Brontë | train | 143,741 | 18.5 | `…/768/pg768.txt` |
| 550 | Silas Marner | George Eliot | train | 85,293 | 15.4 | `…/550/pg550.txt` |
| 105 | Persuasion | Jane Austen | **test** | 98,138 | 14.7 | `…/105/pg105.txt` |
| 1400 | Great Expectations | Charles Dickens | **test** | 227,048 | 17.8 | `…/1400/pg1400.txt` |
| | | | **total** | **1,554,214** | | downloaded 2026-10-25 |

Eight training books hold 1,229,028 tokens; 80 % of each book is trained on (983,219 tokens). The
two excluded books are excluded **by design**: `105` is a held-out Austen novel (same author, unseen
book) and `1400` is a held-out Dickens novel (unseen author and unseen book). Adding either to
training destroys the Test-OOD design.

> `[unverified]` The per-book token and punctuation columns above have no persisted JSON on disk;
> they trace to an earlier `prepare_data` / `nwlm.data.tokenize` stdout. The train subtotal
> 1,229,028 and corpus total 1,554,214 reconcile internally. Re-run the pipeline and save its output
> before any per-book figure enters a submitted document.

---

## 3. Splits as measured

Contiguous, per book: first 80 % train, next 10 % validation, last 10 % Test-ID. Windows never cross
a book boundary or a split boundary.

| Split | Tokens | Windows (T = 32) | Segment OOV | OOV rate |
|---|---:|---:|---:|---:|
| train | 983,219 | 982,963 | 0 | 0.00 % |
| val | 122,903 | 122,647 | 2,094 | 1.70 % |
| Test-ID | 122,906 | 122,650 | 2,032 | 1.65 % |
| Test-OOD | 325,186 | 325,122 | 14,709 | 4.52 % |

Segment OOV counts come from `data_stats.json -> splits.*.oov` (every OOV token in the segment). The
evaluated window-target OOV totals — the figures the metrics JSON subsets use — are three tokens
smaller, because those raw OOV tokens sit in segment prefixes that never become window targets:
Test-ID **2,029**, Test-OOD **14,706** (`basic_metrics.json -> subsets.oov_target.n`, confirmed by
`oov_analysis.json`).

Vocabulary: **10,624** types (`min_freq = 3`, training 80 % only, `<pad>` = 0, `<unk>` = 1).
Singleton types are 2,551, i.e. 39 % of the raw type inventory is dropped `[unverified: no persisted
JSON records the singleton count; trace to an earlier `prepare_data` stdout]`.

### OOV band decomposition (authoritative: `runs/2026-11-26-morph/data/oov_analysis.json`)

Bands: A `lemma_recoverable` (a candidate lemma exists in the lemma table); B `attested_pair` (the
same `(lemma, form)` pair was observed in training, subset of A); C `inventable` (lemma reachable,
pair not observed, surface rule-assemblable at decode time; A − B); D `lexical_gap` (true new word).
Identity checks hold: `A + D = total`, `B + C = A`.

| Split | OOV targets | A recoverable | B attested pair | C rule-inventable | D lexical gap |
|---|---:|---:|---:|---:|---:|
| Test-ID | 2,029 | 643 (31.69 %) | 0 (0.00 %) | 643 (31.69 %) | 1,386 (68.31 %) |
| Test-OOD | 14,706 | 2,593 (17.63 %) | 11 (0.07 %) | 2,582 (17.56 %) | 12,113 (82.37 %) |

The `reference_*` counts and percentages stored in the same JSON are design-study baselines, not
current measurements; do not quote them as results. The near-zero band B is an implementation
consequence of sparse lemma grouping, not a structural necessity (see
`oov_analysis.json -> band_b_conclusion`).

Note: `data_stats.json` records `download_date: "2026-10-25"` as a hardcoded constant in
`code/nwlm/data.py`, not as a filesystem reading.

---

## 4. Text → tokens, exactly

1. **Strip wrappers.** Remove everything before `*** START OF (THE|THIS) PROJECT GUTENBERG EBOOK … ***`
   and everything after the matching END marker. Both markers must still be present — that is what
   `tools/verify_corpus_additions.py` checks.
2. **Normalise.** Drop `[Illustration: …]`, BOM and CR; replace `“ ” ‘ ’` with `" '`, `–` and `—`
   with ` - `, `…` with `...`.
3. **Whitespace.** Collapse runs of spaces and 3+ newlines.
4. **Tokenise.** `[a-z]+(?:'[a-z]+)? | \d+ | [.,!?;:'"()\-]`, case-insensitive, then lower-case.
   Punctuation is kept **as tokens**. On the training stream, punctuation is 163,068 of 983,219 tokens
   (16.59 %, `corpus_vocab.json -> checks.train_punct_tokens / train_punct_ratio`); the audit tool's
   corpus-wide figure over all ten books is 16.65 %, and the Test-ID punctuation target subset is
   20,476 of 122,650 (16.69 %, `punct_word_split.json`). The `PUNCT_TOKENS` set is `.,!?;:'"()-`.
5. **Split** contiguously per book, then build the vocabulary from the train slices only.

Consequence to keep in mind: "words" in every metric means tokens, and the WORD metric family exists
precisely because roughly a sixth of the targets are commas and full stops.

---

## 5. Baselines on this corpus (measured, context 32)

Source: `../runs/2026-11-24-four-variant/results/data_inspection.json`. This is the corpus
difficulty reference that every neural result is measured against.

| Split | Model | ALL ppl | ALL top-1 | ALL top-5 | WORD ppl | WORD top-1 | WORD top-5 |
|---|---|---:|---:|---:|---:|---:|---:|
| Test-ID | unigram | 439.01 | 6.62 % | 18.96 % | 735.73 | 0.00 % | 10.12 % |
| Test-ID | bigram (JM) | 174.14 | 15.81 % | 35.19 % | 279.68 | 9.93 % | 26.15 % |
| Test-OOD | unigram | 371.98 | 7.40 % | 20.06 % | 616.31 | 0.00 % | 10.85 % |
| Test-OOD | bigram (JM) | 163.76 | 16.49 % | 36.31 % | 262.45 | 10.10 % | 26.79 % |

Two things this table establishes and the report must not lose: a bigram's headline top-1 is **9.93 %**
on words, not the 15.81 % that includes punctuation; and the neural models reach 16.76–17.28 %, i.e.
a 6.8–7.4 point absolute gain over the strongest baseline.

The superseded 24-token measurement is preserved as
`../runs/2026-11-24-four-variant/results/data_inspection_context24_legacy.json`. Never mix the two
files in one table.

---

## 6. Candidate pool and the decision record

Six novels downloaded 2026-11-24 via the GITenberg mirror, integrity-verified, **not trained on**.

| id | Title | Author | Tokens | Train slice | OOV vs current vocab | New types | 4-gram overlap |
|---:|---|---|---:|---:|---:|---:|---:|
| 145 | Middlemarch | George Eliot | 379,147 | 303,317 | 6.16 % | 6,863 | 7.86 % |
| 6688 | The Mill on the Floss | George Eliot | 253,166 | 202,532 | 5.63 % | 4,495 | 8.26 % |
| 4276 | North and South | Elizabeth Gaskell | 225,130 | 180,104 | 3.78 % | 3,083 | 7.95 % |
| 969 | The Tenant of Wildfell Hall | Anne Brontë | 207,804 | 166,243 | 3.34 % | 3,014 | 9.29 % |
| 599 | Vanity Fair | Thackeray | 365,093 | 292,074 | 6.89 % | 7,297 | 6.54 % |
| 583 | The Woman in White | Wilkie Collins | 294,419 | 235,535 | 3.88 % | 2,912 | 9.08 % |

If all six entered training: tokens 983,219 → **2,363,024** (+140.3 %), vocabulary 10,624 →
**18,040** (+7,416), Test-OOD OOV 4.52 % → 2.69 %, val/Test-ID OOV 0.80 %. Style proximity is
moderate: 6.5–9.3 % of each candidate's 4-grams already occur in the current corpus 4-gram
inventory (858,539 types).

> `[unverified]` The per-book rows and the expansion totals above derive from an earlier run of
> `code/tools/expand_corpus.py` stdout; that tool writes no persisted JSON, so these figures cannot
> be traced to a saved artifact. They are decision-support context only, not report evidence. Re-run
> the tool and save its output before any of them enters a submitted document.

**Decision (2026-11-24, took effect):** the primary configuration stays at 10 books. Reasons:
983 K tokens is already past the point where a 2-layer LSTM is data-limited; the open problems are
validity and seed variance, not volume; doubling the corpus doubles training cost and invalidates
every number in `../runs/`; and adding two more Brontë/Eliot volumes would also weaken the
"unseen author" character of Test-OOD. Revisit only after the seed-variance work in
`../runs/agent.md` §7 is finished.

To execute the expansion later: add the six ids to `BOOKS` as `train` in `code/nwlm/config.py`,
move the files into `books/`, re-run `inspect_data.py`, then all variants, into a **new** run
directory. Change the decision record here in the same commit.

---

## 7. Acquisition playbook

Verified 2026-11-24. All three "obvious" routes fail; the mirror works.

| Source | Result |
|---|---|
| `www.gutenberg.org` direct download | **503**, serves a 913-byte maintenance page (repeated on three different URLs) |
| `gutendex.com` search API | times out (> 20 s), no response |
| Hugging Face `deepmind/pg19` | API returns 200 but the repo holds only index files (`data/train_files.txt`); the `pg19.py` loader still pulls text from gutenberg.org, so it is unusable when gutenberg is down |
| **GITenberg mirror (GitHub)** | **works**: `https://raw.githubusercontent.com/GITenberg/<Title_with_underscores>_<id>/<branch>/<id>.txt` |

GitHub search is limited to 10 requests/minute and requires a `User-Agent`; sleep ~7 s between
queries. Always verify a downloaded file with `tools/verify_corpus_additions.py` before it is
allowed into `candidates/`.

---

## 8. Audit tools

All four live in `../code/tools/` and run on **any** Python (no torch, no numpy, no `nwlm` import).
They resolve `data/` from the file location through `_paths.py`.

```powershell
Set-Location "D:\Desktop\作业\COMP3057\3057Project\code"
& "D:\Anything\python\python.exe" tools\verify_corpus_additions.py   # candidate integrity
& "D:\Anything\python\python.exe" tools\audit_corpus.py              # composition, words/window
& "D:\Anything\python\python.exe" tools\audit_proper_nouns.py        # proper-noun precision
& "D:\Anything\python\python.exe" tools\expand_corpus.py             # expansion effect
```

| Tool | Last measured output |
|---|---|
| `audit_corpus.py` | 16.65 % punctuation tokens; at 24 tokens 20.00 words per window and 32.47 % of windows under 20 words; at 32 tokens 26.67 words, p5 = 22, 0.83 % under 20 |
| `audit_proper_nouns.py` | "capitalised at least once" → 3,411 types (polluted by *about*, *absolutely*); "≥ 90 % capitalised" → 1,744; "never lower-case" → 1,708 |
| `expand_corpus.py` | the table in §6 |
| `verify_corpus_additions.py` | six candidates: START/END present, title and author lines correct, non-ASCII ≤ 1.13 % (curly quotes and French accents in *The Tenant of Wildfell Hall*) |

> `[unverified]` These audit rows are stdout-only measurements; no JSON persists them. The 24-token
> composition row is the legacy context window, retained for reference; the current 32-token figures
> are the valid baseline. Persisted punctuation measurements live in
> `runs/2026-11-26-morph/diagnostics/punct_word_split.json` (train stream 163,068 punctuation tokens,
> 16.59 %); the 16.65 % figure above is the audit tool's corpus-wide number over all ten books.

After the rule change, `prepare_data` reports **1,016** proper-noun types, 363 of them in
vocabulary. Since 2026-11-25 the flags are collected from **the first 80 % of each training book
only**, so no capitalisation evidence leaks in from validation or Test-ID windows
(`../code/agent.md` D2, now fixed). The change moved the corpus-level count from 1,121 / 369 to
1,016 / 363 and shifted the Test-ID proper-noun subset from n = 718 to n = 729.

---

## 9. Invariants

1. `105` and `1400` never enter training, the vocabulary, or tuning.
2. The vocabulary is built from the train slices only, `min_freq = 3`.
3. Every file in `books/` carries Gutenberg START and END markers; a file without them is rejected.
4. Corpus size statistics in this document come from `prepare_data`; audit-tool numbers are
   approximate and must not be quoted as corpus sizes.
5. A change to `books/` invalidates `../runs/` entirely — new run directory, no exceptions.

---

## Lemma table and form table specification

This section defines the lemma / form tables built for the M2 morphology stage. The tables are an
upstream interface for `code/` and `runs/`; schemas live in `../code/agent.md` §M2.4.

### Build inputs

- Corpus: the ten books in `data/books/` (eight training books + two held-out test books, as in §2).
- Frequency threshold: `min_freq ≥ 3`, applied the same way as the surface vocabulary.
- Statistics are collected from the training 80 % slices only; validation, Test-ID and Test-OOD
  tokens do not contribute frequencies to the tables (same leakage rule as the surface vocabulary).
- Build command (CLI shipped by the `v2-morph-data` stage):

  ```powershell
  Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
  & "D:\Anything\python\python.exe" build_morph_data.py --out-dir ..\runs\2026-11-26-morph\data
  ```

### Field semantics

- `lemma_id`: stable integer id for a lemma, unique within `lemma_vocab.json`.
- `lemma`: canonical lemma string; `base_surface`: the attested surface carrying the `base` form.
- `total_freq`: summed training frequency of all surfaces under this lemma.
- `forms`: mapping from form category to the surface strings attested for that lemma.
- `surface_map.json` entries: per-surface unique mapping to one `(lemma_id, form)` with its
  frequency; `coverage` records how many surfaces were mapped versus excluded.
- `form_table.json`: per `(lemma_id, form)` row, the surface ids and strings; `attested` means seen
  in training, `rule_generated` means produced by the rule engine for decoding.

### Five invariants

1. **Unique surface mapping.** Every `surface_id` maps to exactly one `(lemma_id, form)`; no
   surface appears under two lemmas or two forms.
2. **Every lemma has a base.** Each lemma's form set contains the `base` category.
3. **Reverse lookup.** `form_table.json` can be reverse-queried from any `(lemma_id, form)` back to
   its surfaces; the tables must round-trip without loss.
4. **Non-word exclusion.** Punctuation, digit tokens and special tokens are not entries in the
   lemma table; they are handled by the non-word path, not lemmatized.
5. **Deterministic rebuild.** Same input corpus and same rule code produce byte-stable tables; the
   build must be reproducible without hidden randomness or ordering by filesystem traversal.

### Irregular table policy

- The irregular-verb / irregular-form table holds roughly one hundred manually maintained entries,
  kept inside `code/nwlm/morphology.py` (created by `v2-morph-data`).
- Every change to the irregular table must come with a unit case in
  `code/tests/test_morphology.py` covering the irregular form and its lemma.
- Entries outside the irregular table follow the inflectional rule only; do not special-case a form
  in the decoder.

### Derivational suffix boundary

Derivational suffixes (`-ment`, `-ness`, `-tion`, `-able`, and similar) are **not** stripped. A
surface such as `agreement` keeps its `-ment`; it is its own lemma candidate rather than being
reduced to `agree`. Only the inflectional list in `../code/agent.md` §M2.2 is stripped.

### Vocabulary size regression targets

Measured already — do not relabel as a target:

| Quantity | Measured value | Source |
|---|---:|---|
| Surface vocabulary, total | 10,624 | canonical run §3; `runs/2026-11-26-morph/diagnostics/vocab_composition.json` (`counts.total`) |
| Word types (excl. punctuation and specials) | 10,611 | `vocab_composition.json` (`counts.word_types`) |
| Lemmas | 6,844 | `runs/2026-11-26-morph/data/morph_stats.json` (`sizes.lemmas`) |
| `(lemma, form)` pairs | 17,385 | `morph_stats.json` (`sizes.lemma_form_pairs`) |
| Mapped word surfaces | 10,542 | `morph_stats.json` (`sizes.mapped`) |
| Attested pairs | 10,541 | `morph_stats.json` (`sizes.attested_pairs`) |
| Rule-generated base entries | 654 | `morph_stats.json` (`sizes.rule_generated_base`) |
| Non-word types excluded from tables | 82 | `morph_stats.json` (`sizes.non_word_excluded`) |
| Training word tokens in tables | 820,151 | `morph_stats.json` (`distribution_total.word_tokens`) |
| Non-base tokens | 136,472 (16.64 %) | `morph_stats.json` (`distribution_total.non_base_tokens`, `non_base_ratio`) |

Design-study **reference targets** (not measured results; kept for the acceptance-gate comparison):

| Quantity | Reference target | Source |
|---|---:|---|
| Surface-type expectation carried by the diagnostics check | 10,622 | `runs/2026-11-26-morph/diagnostics/corpus_vocab.json` (`vocab_total_types`); the JSON records expected 10,622, actual 10,624, verdict FAIL, delta +2 |
| Lemmas | ≈ 7,971 | `morph_stats.json` (`size_reference.lemmas`); measured 6,844, delta −1,127 |
| `(lemma, form)` pairs | ≈ 13,864 | `morph_stats.json` (`size_reference.lemma_form_pairs`); measured 17,385, delta +3,521 |

The 10,622 figure is the hard-coded expectation in the diagnostics script, not a measured size; the
measured total is 10,624. The 7,971 lemma and 13,864 pair figures are design-study baselines; the
measured lemma/pair counts are the 6,844 / 17,385 rows above.

## Git workflow

Full rules and the verified commit/tag table live in `../agent.md` §Git workflow. Zone-local notes:

- Call git by absolute path: `& "D:\Desktop\作业\Git\cmd\git.exe"`. `git` is not on `PATH`; the
  registry-era `D:\作业\Git` path is stale and must not be used.
- The remote `origin` is the private HTTPS repository
  `https://github.com/bumeidai100110/COMP3057_NextWordProject.git`, authenticated through the
  bundled Git Credential Manager.
- Existing commits: `322dd05`, `8a48d15`, `11c3709`, `d3ba56e`, `0dd5efa`, `c6b29cc` (defect
  fix), `7390106` (`v4-eval`). `v5-final` will be cut on the document-final commit; do not invent its
  hash.
- This zone tracks corpus decisions and statistics only; `*.pt` binaries, `__pycache__/` and Office
  lock files are git-ignored. Inspect with `git status --short` / `git diff --stat`; never
  `git reset --hard`. The orchestrator performs all git write operations.

## Test commands for this zone

Existing audit tools run on any Python; the project interpreter is used for the morph-data build
(which depends on the `nwlm` package).

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project\code"
$py = "D:\Anything\python\python.exe"

# existing corpus audits (read-only, stdout only)
& $py tools\verify_corpus_additions.py
& $py tools\audit_corpus.py

# morph-data build (writes the five table JSONs)
& $py build_morph_data.py --out-dir ..\runs\2026-11-26-morph\data

# rule-engine and table consistency tests
& $py tests\test_morphology.py
& $py tests\test_morph_tables.py
```

- Expected artifacts: audit tools print composition summaries; `build_morph_data.py` writes
  `lemma_vocab.json`, `surface_map.json`, `form_table.json`, `morph_stats.json`, `oov_analysis.json`
  (plus `form_mass_diff.json`) under `runs/2026-11-26-morph/data/`.
- Ledger: record under `runs/tests/TEST_LOG.md`, Stage 2 (`DATA` area). Status is
  `planned` / `see runs/tests/TEST_LOG.md` until the row exists.

## 10. Changelog

| Date | Change |
|---|---|
| 2026-10-25 | Ten books downloaded; splits, vocabulary and baselines measured |
| 2026-11-24 | Punctuation share, words-per-window and proper-noun precision measured; six candidates downloaded, verified and measured; decision recorded to keep the 10-book configuration |
| 2026-11-25 | Corpus moved to `data/books` and `data/candidates`; audit tools rewired to `code/tools/_paths.py`; per-book token table re-measured with the pipeline tokenizer |
| 2026-11-25 | Proper-noun collection restricted to the training slice; corpus-level count 1,121 → 1,016 types (363 in vocabulary); `data_inspection.json` regenerated, baselines byte-for-byte unchanged |
| 2026-11-25 | Lemma / form table specification added: build inputs, field semantics, five invariants, irregular-table policy, derivational suffix boundary, reference-target sizes; Git workflow and zone test commands |
| 2026-11-26 | OOV split rebuilt on `oov_analysis.json` (window-target totals 2,029 / 14,706; band decomposition); lemma/pair/mapped sizes filled from `morph_stats.json`, design-study targets kept separate; `build_morph_data.py` flag corrected to `--out-dir`; Git facts aligned with root; unverified audit/candidate figures marked |
