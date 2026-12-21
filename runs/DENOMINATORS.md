# Evaluation denominators — three families, what each counts

Three different `n` figures appear across the arm results. They count
different position sets; do not compare a rate or threshold across them
without naming the family first. All figures below are from the fixed v2
corpus (manifest `521d0fbc6f97…`, vocab `vocab_mf4.json`, context_len 32),
so the counts are identical across arms.

## 0. Corpus provenance: pool, subset, and seed roles

### 0.1 Book accounting (v2 contract)

- The v2 manifest holds **38 train-pool books + 2 OOD test books**
  (`corpus.train_books = 38`, `corpus.test_books = 2` in
  `data_stats.json`).
- The train/val stream is built from a **subset of 21 books** selected from
  those 38 (`corpus.selected_ids`, count 21). This subset is **21 books,
  not 20**. Any "20-book" figure in the report tree belongs to the pre-v2
  b3 archive and carries a `[PRE-V2 HISTORICAL - VOID]` banner; it is not
  the v2 denominator.
- The 21 selected ids are:
  `27, 105, 121, 141, 507, 550, 599, 768, 1342, 1438, 2432, 2860, 2870,
  3044, 3067, 4301, 4412, 4526, 5140, 29890, 41286`.

### 0.1a Documentation residuals found in this check

The v2 on-disk facts above govern. Two pre-v2 prose residuals were left in
place because T-0025's state write-back changes only status fields backed by
disk evidence; they are recorded here for the state owner to reconcile:

- `state/training_queue.json` notes for `A01_tied256_base_s42` and
  `A03_untied128_base_s42` still carry the legacy phrase "same 23-id data"
  from the retired 31-book contract. The v2 clause in the same note and the
  on-disk `data_stats.json` (21 selected ids) are the operative record.
- The A03 queue `result_note` still carries a pre-v2 VOID flag describing the
  retired 31-book contract. Its on-disk v2 `data_stats.json` lists 21 books;
  verify this discrepancy before citing any A03 number in a conclusion table.

All other "20-book" / "31-book" / "40-book" figures in `report/` and the
TEST_LOG are pre-v2 b3 archive rows, marked `[PRE-V2 HISTORICAL - VOID]` or
otherwise historical context, and are not v2 denominator counterexamples.

### 0.2 The two seeds must not be conflated

- Subset file: `data/corpus/subsets/half_4245162_seed42.json`. Its `seed =
  42` is the **subset-selection seed** used to draw the 21-book subset under
  the 4,245,162-token budget; it is **not** an arm training seed.
- Arm seeds live in the arm id / queue entry (`s42`, `s43`). Arms on seed
  43 (A04, A14) still load the same fixed 21-book subset drawn by the
  seed-42 selection; changing the arm seed changes the model init /
  dropout / data order, not the book set.

### 0.3 Provenance hashes measured on disk

| Item | Value |
|---|---|
| Subset file | `data/corpus/subsets/half_4245162_seed42.json` |
| Subset file SHA256 | `E8F8D36EF6E5C4F5C135B0097D5E6BB170113187574195928B5E6B697FAD6190` |
| Subset book count | 21 |
| Subset `manifest_sha256` | `521d0fbc6f9790b00147f2227ba3852b813ff4e55d5e024fbf9d4fdc79a55b31` |
| `data_stats.json` files audited | 11 (a01, a02, a03, a04, a05, a06, a07, a11, a11.attempt01-polluted, a11.attempt02-nullarm, a14) |
| `data_stats.json` byte-identical | yes, all 11 |
| `data_stats.json` SHA256 | `5EFB2E66E0793D9619A6890EAB54EA308F471BC60D2AB66FDFAA86B8A6244D5D` (first 8: `5EFB2E66`) |
| `vocab_size` | 28,181 |
| `splits.train.tokens` / `val` / `test_id` / `test_ood` | 3,396,125 / 424,514 / 826,139 / 554,267 |

### 0.4 Provenance gap and audit

The `corpus` block of `data_stats.json` records `contract`, `manifest`,
`manifest_sha256`, `train_books`, `test_books`, `selected_ids`,
`vocab_file`. It carries **neither the subset file path nor the subset
file SHA256**. Therefore "all arms trained on the same 21 books" can only
be established indirectly: per arm, compare `selected_ids` against the
subset JSON's id set, and compare `manifest_sha256` against the subset
manifest hash. A single `data_stats.json` file cannot self-authenticate its
own subset.

The audit in `runs/tools/reconcile_state.py` (`corpus_audit`) outputs and
compares, per arm:

1. subset file path (fixed in the v2 run layout);
2. subset file SHA256;
3. `selected_ids` count (expected 21) and set equality with the subset JSON
   book id collection;
4. `manifest_sha256` agreement with the subset file;
5. whether `corpus.subset_file` / `corpus.subset_sha256` are present
   (currently `false` on every audited arm).

All four checks passed on the 11 audited files; the missing fields are a
recorded gap, not a state drift.

**Recommendation (decision item, code zone):** add
`corpus.subset_file` and `corpus.subset_sha256` to the training output
contract so each future `data_stats.json` self-authenticates its subset.
This is a training-code change owned by the code unit. Existing
`data_stats.json` files must not be rewritten to backfill the fields; this
task records the gap and the recommendation only.

## 1. The three families and their code rules

### Family A — `both_metrics.json` evaluation targets

File: `results/both_metrics.json`, keys `test_id.n`, `test_ood.n`.

Code: `code/nwlm/evaluation.py`, `evaluate_model()`. The `overall` accumulator
is updated once per batch with `batch_size`, i.e. every target position the
`NextWordDataset` window emits.

Included:

- every window-emitted target, including targets whose raw token is OOV and
  maps to `UNK_ID` (the `oov_target` subset counts these);
- punctuation targets.

Excluded:

- the first `context_len` (32) tokens of each segment, which
  `NextWordDataset` never emits as a target;
- PAD targets (the dataset does not pad segments).

### Family B — `data_stats.json` raw segment tokens

File: `results/data_stats.json`, keys `splits.<split>.tokens`,
`splits.<split>.oov`.

Code: `code/nwlm/data.py`, `_oov_stats()`. `tokens` sums `len(segment.ids)`
over every segment; `oov` counts raw tokens absent from `vocab.stoi`.

Included: every encoded token in each segment, **including the first 32
context tokens** that are never evaluation targets.

### Family C — `rank_stats.json` rank positions

File: `results/rank_stats.json`, records grouped by `split` and
`denominator` (`overall`, `word`), each with its `n` and `mask_rule` string.

Code: `code/tools/rank_stats.py`.

- `overall`: every Family-A target whose raw token is in `vocab.stoi`.
  Excludes PAD targets and OOV targets whose raw token is not in `stoi` (no
  in-vocab row to rank against), plus the first-32 context prefix.
- `word`: `overall` positions minus punctuation targets (the same
  `punctuation_ids(vocab)` set the `word_target` subset uses).

## 2. Reconciliation, Test-ID

Test-ID segments are the 10% tail of **all 38 train-pool books**
(`code/nwlm/data.py`, `test_id_segments`), not just the 21-book subset.

Source figures:

| Family | Key | n |
|---|---|---:|
| B | `data_stats.splits.test_id.tokens` | 826,139 |
| B | `data_stats.splits.test_id.oov` | 3,817 |
| A | `both_metrics.test_id.n` | 824,923 |
| A | `both_metrics.test_id.subsets.oov_target.n` | 3,815 |
| A | `both_metrics.test_id.subsets.word_target.n` | 688,175 |
| C | `rank_stats` id `overall` | 821,108 |
| C | `rank_stats` id `word` | 684,360 |

Decomposition:

```
tokens 826,139
  = Family-A n 824,923
  + context-prefix tokens 1,216          = 38 segments x 32

Family-A n 824,923
  = Family-C overall 821,108
  + OOV targets 3,815                   (oov_target.n; UNK_ID targets)

data_stats oov 3,817
  = OOV targets 3,815
  + OOV tokens in the excluded context prefix 2

Family-C overall 821,108
  = Family-C word 684,360
  + punctuation targets 136,748
```

Cross-check against the evaluation word subset:

```
word_target.n 688,175 = Family-C word 684,360 + OOV targets 3,815
```

The 38 segments are the 38 train-pool book tails; 1,216 / 32 = 38.

## 3. Reconciliation, Test-OOD

Test-OOD segments are the **2 OOD test books** (145, 153).

Source figures:

| Family | Key | n |
|---|---|---:|
| B | `data_stats.splits.test_ood.tokens` | 554,267 |
| B | `data_stats.splits.test_ood.oov` | 12,472 |
| A | `both_metrics.test_ood.n` | 554,203 |
| A | `both_metrics.test_ood.subsets.oov_target.n` | 12,467 |
| A | `both_metrics.test_ood.subsets.word_target.n` | 467,387 |
| C | `rank_stats` ood `overall` | 541,736 |
| C | `rank_stats` ood `word` | 454,920 |

Decomposition:

```
tokens 554,267
  = Family-A n 554,203
  + context-prefix tokens 64            = 2 segments x 32

Family-A n 554,203
  = Family-C overall 541,736
  + OOV targets 12,467

data_stats oov 12,472
  = OOV targets 12,467
  + OOV tokens in the excluded context prefix 5

Family-C overall 541,736
  = Family-C word 454,920
  + punctuation targets 86,816
```

Cross-check:

```
word_target.n 467,387 = Family-C word 454,920 + OOV targets 12,467
```

The 2 segments are test books 145 and 153; 64 / 32 = 2.

## 4. Why the prefix OOV tokens differ from target OOV counts

`data_stats.oov` scans the whole segment, so it counts OOV raw tokens in the
first 32 context positions too. The dataset never emits those positions as
targets, so neither Family A nor Family C sees them. The remainder
(Test-ID 2, Test-OOD 5) is exactly that prefix OOV count.

## 5. Which denominator to quote

- Perplexity, Top-1, Top-5 from `both_metrics.json` use Family A `n`.
- Rank median / p25 / p75 / MRR from `rank_stats.json` use Family C `n`, and
  the record's `denominator` (`overall` or `word`) must be named alongside it.
- `data_stats.tokens` / `oov` describe the raw split only; they are not
  evaluation denominators.
