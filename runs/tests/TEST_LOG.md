# Test Ledger

Single human-readable ledger for every verification performed in this
repository. Raw stdout of each run lives in `runs/tests/logs/` and is committed
next to the row that cites it, so any claim in the report can be traced back to
a command, an input, an expected value, and the exact output it produced.

## 1. Rules for appending

1. One row per test. Never delete or rewrite a row once written; if a test is
   superseded, add a new row and mark the old one `SUPERSEDED` in the verdict
   column, pointing at the replacement id.
2. `Id` uses `<AREA>-<NN>`, where `AREA` is one of `DIAG`, `DATA`, `MODEL`,
   `EVAL`. Ids are never reused.
3. `Command` is the complete, copy-pasteable command, including the absolute
   interpreter path and every argument. No abbreviations, no "see above".
4. `Input` names the file(s) or artifact(s) the test consumed, with a
   repository-relative path.
5. `Expected` states the numeric or structural value the test must produce.
   Where the value is a range or a tolerance, say so explicitly.
6. `Actual` is copied from the raw log, not retyped from memory.
7. `Verdict` is exactly one of `PASS`, `FAIL`, `SUPERSEDED`. A `FAIL` row stays
   in the ledger and is reported as a negative result instead of being fixed
   silently and removed.
8. `Log` is the repository-relative path of the raw stdout file.
9. `Commit` is `git rev-parse --short HEAD` at the moment the test ran, with
   `+dirty` appended when the working tree was dirty. The stage commit that
   finally ships the code under test is recorded in section 2.

## 2. Stage commits

| Stage | Tag | Commit | Date | Scope |
|---|---|---|---|---|
| 0 | `v0-baseline` | `322dd05` | 2026-11-24 | Five-zone snapshot before morphology work |
| 1 | `v1-diagnostics` | `8a48d15` | 2026-11-25 | Docs refresh plus diagnostics baselines |
| 2 | `v2-morph-data` | _pending_ | _pending_ | Lemma and form tables with morphology rules |
| 3 | `v3-model` | _pending_ | _pending_ | Dual-head M2 and the M1 word-family control |
| 4 | `v4-eval` | _pending_ | _pending_ | Decoding, comparison, implementation report |

## 3. Records

<!-- Sections are appended in stage order. Keep the heading format. -->

### Stage 1 - Diagnostics

| Id | Date | Commit | What | Command | Input | Expected | Actual | Verdict | Log |
|---|---|---|---|---|---|---|---|---|---|
| DIAG-01 | 2026-11-25 | 322dd05+dirty | Provenance collector returns the six environment keys without raising. | `& 'D:\Anything\python\python.exe' -c "import sys; sys.path.insert(0, r'D:\Desktop\作业\COMP3057\3057Project\code'); from nwlm.provenance import collect_provenance; import json; p=collect_provenance(seed=42, device='cuda'); print(json.dumps(p, indent=2)); assert set(p) <= {'git_commit','git_dirty','python_version','torch_version','device','seed','git_available'}; print('PROVENANCE_KEYS_OK')"` | `code/nwlm/provenance.py` | Six keys present; commit `322dd05`; dirty true. | `git_commit=322dd05`, `git_dirty=true`, `python_version=3.13.0`, `torch_version=2.7.1+cu118`, `device=cuda`, `seed=42`; `PROVENANCE_KEYS_OK`. | PASS | `runs/tests/logs/DIAG-01.txt` |
| DIAG-02 | 2026-11-25 | 322dd05+dirty | Rebuild the data pipeline and emit corpus/vocab diagnostics JSONs. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'tools\build_corpus_diagnostics.py'` | `data/books/` (10 Gutenberg texts) | Builder exits 0; `corpus_vocab.json` and `vocab_composition.json` written under `runs/2026-11-26-morph/diagnostics/`. | Both JSONs written: `corpus_vocab.json`, `vocab_composition.json`. | PASS | `runs/tests/logs/DIAG-02.txt` |
| DIAG-03 | 2026-11-25 | 322dd05+dirty | Vocabulary size baseline comparison. | `& 'D:\Anything\python\python.exe' -c "import json; p=r'D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-26-morph\diagnostics\corpus_vocab.json'; d=json.load(open(p,encoding='utf-8')); c=[x for x in d['checks'] if x['name']=='vocab_total_types'][0]; print('expected',c['expected'],'actual',c['actual'],'delta',c['delta'],'verdict',c['verdict']); raise SystemExit(0 if c['verdict']=='PASS' else 1)"` | `runs/2026-11-26-morph/diagnostics/corpus_vocab.json` | 10,622 vocabulary types. | Expected 10,622; actual 10,624; delta +2; verdict FAIL. Breakdown: 10,611 word + 11 punctuation + 2 special. | FAIL | `runs/tests/logs/DIAG-03.txt` |
| DIAG-04 | 2026-11-25 | 322dd05+dirty | Boundary-word vocabulary lookup (10 in-vocab, 4 OOV), asserted by the diagnostics suite. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'tests\test_diagnostics.py'` | `runs/2026-11-26-morph/diagnostics/vocab_composition.json` | 10 boundary words in vocabulary with id/frequency; `156`, `lvi`, `luckiest`, `retains` flagged OOV. | 10 in-vocab / 4 OOV; OOV words: `156`, `lvi`, `luckiest`, `retains`. | PASS | `runs/tests/logs/DIAG-04.txt` |
| DIAG-05 | 2026-11-25 | 322dd05+dirty | Build punctuation/word split evidence from canonical artifacts; no retraining. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'tools\build_punct_split.py'` | `runs/2026-11-24-four-variant/results/basic_metrics.json` (and listed inventory) | `punct_word_split.json` written; every direct reading carries source file and JSON path. | `punct_word_split.json` written; word Test-ID n=102,174, Test-OOD n=270,385; punct Test-ID n=20,476. | PASS | `runs/tests/logs/DIAG-05.txt` |
| DIAG-06 | 2026-11-25 | 322dd05+dirty | Re-evaluate the four saved checkpoints into a fresh reeval directory (canonical results not touched). | `& 'D:\Anything\python\python.exe' 'D:\Desktop\作业\COMP3057\3057Project\code\re_evaluate.py' --checkpoint-dir 'D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-24-four-variant\checkpoints' --results-dir 'D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-26-morph\reeval' --variants basic attn copy both` | `runs/2026-11-24-four-variant/checkpoints/{basic,attn,copy,both}.pt` | Four `*_metrics.json` written; stdout contains `vocabulary verified against checkpoint`; Test-ID WORD matches brief baselines. | Four metrics saved. Headline Test-ID WORD: basic ppl 130.22 / top-1 0.1676 / top-5 0.3782; attn 125.04 / 0.1721 / 0.3839; copy 127.67 / 0.1676 / 0.3786; both 122.81 / 0.1728 / 0.3849. | PASS | `runs/tests/logs/DIAG-06.txt` |
| DIAG-07 | 2026-11-25 | 322dd05+dirty | Compare re-evaluated metrics against the canonical run within 1e-9. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'tools\build_reeval_regression.py'` | Canonical `*_metrics.json`; `runs/2026-11-26-morph/reeval/*_metrics.json` | All word-target fields, parameter counts and coverage match; failure list empty. | `failures=[]`; all variant word-target fields PASS; parameters basic 5,011,840 / attn 5,604,608 / copy 5,307,521 / both 5,900,289; coverage 122,650/122,650 each. | PASS | `runs/tests/logs/DIAG-07.txt` |
| DIAG-08 | 2026-11-25 | 322dd05+dirty | Prove the canonical run directory carries no working-tree changes. | `git status --short -- runs/2026-11-24-four-variant` | `runs/2026-11-24-four-variant/` | Empty git status output. | `canonical_status=[]`; `CANONICAL_UNTOUCHED`; exit 0. | PASS | `runs/tests/logs/DIAG-08.txt` |
| DIAG-09 | 2026-11-25 | 322dd05+dirty | Reproducible diagnostics assertion suite exits 0. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'tests\test_diagnostics.py'` | All Stage-1 diagnostics JSONs | Every named assertion PASS; process exit code 0. | `ALL DIAGNOSTIC ASSERTIONS PASSED`; `EXIT=0`. | PASS | `runs/tests/logs/DIAG-09.txt` |

### Stage 2 - Morphology data

| Id | Date | Commit | What | Command | Input | Expected | Actual | Verdict | Log |
|---|---|---|---|---|---|---|---|---|---|
| DATA-01 | 2026-11-25 | 8a48d15+dirty | Build lemma/form tables, form distribution and OOV three-band analysis from the training slices. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'build_morph_data.py'` | `data/books/`; Stage-1 surface vocabulary from `prepare_data` | Five JSONs written under `runs/2026-11-26-morph/data/`; all invariants pass; deterministic rebuild. | Five JSONs written; lemmas=6,757, pairs=17,259, word_tokens=820,151; invariants 1-5 PASS; two-build sha256 byte-identical; OOV totals 2,029 / 14,706. | SUPERSEDED -> DATA-04 | `runs/tests/logs/DATA-01.txt` |
| DATA-02 | 2026-11-25 | 8a48d15+dirty | Rule-engine unit cases: inflection, e-reduction, doubling, y-restore, irregular table, non-word classification, realise round-trip. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'tests\test_morphology.py'` | `code/nwlm/morphology.py` | Targeted cases pass; at least 15 irregular samples covered; `exceedingly` never yields lemma `exceed`; homographs resolve to one recorded choice. | `ALL MORPHOLOGY ASSERTIONS PASSED`; exit 0. | SUPERSEDED -> DATA-05 | `runs/tests/logs/DATA-02.txt` |
| DATA-03 | 2026-11-25 | 8a48d15+dirty | Table schema, five invariants, form-distribution reconciliation, OOV identities and min_freq sensitivity. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'tests\test_morph_tables.py'` | Delivered `runs/2026-11-26-morph/data/*.json` | Invariants hold; distribution sums to 820,151; OOV totals match 2,029 / 14,706; min_freq 2 and 3 tables differ; min_freq=3 rebuild matches delivered lemma count. | `ALL TABLE ASSERTIONS PASSED`; exit 0; min2=8,535 vs min3=6,757; rebuilt 6,757 matches delivered. | SUPERSEDED -> DATA-06 | `runs/tests/logs/DATA-03.txt` |
| DATA-04 | 2026-11-25 | 8a48d15+dirty | Calibration rebuild after round-2 rule changes: C1 lemma-table admission (corroborated rule stems), C2 irregular narrowing to simple preterites. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'build_morph_data.py'` | `data/books/`; Stage-1 surface vocabulary from `prepare_data` | Invariants 1-5 pass; deterministic two-build byte-identity; OOV totals 2,029 / 14,706; identities hold. Distribution gate not met: 4/9 classes within ±5% (ing, er, ly, irregular-past); lemmas -14.14%, pairs +25.40%. | Build exit 0; lemmas=6,844, pairs=17,385, word_tokens=820,151; invariants PASS; sha256 byte-identical; OOV totals hold. `ed`/`est` below stripping ceiling; `s`/`base` limited by missing lexicon. See `form_mass_diff.json` and README attribution. | FAIL | `runs/tests/logs/DATA-04.txt` |
| DATA-05 | 2026-11-25 | 8a48d15+dirty | Rule-engine unit cases after irregular narrowing: inflection, reductions, doubling, y-restore, retained irregular preterites, non-word classification, realise round-trip. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'tests\test_morphology.py'` | `code/nwlm/morphology.py` | Targeted cases pass; retained irregular samples covered; `exceedingly` never yields lemma `exceed`; homographs resolve to one recorded choice. | `ALL MORPHOLOGY ASSERTIONS PASSED`; exit 0; retained irregular entries=96. | PASS | `runs/tests/logs/DATA-05.txt` |
| DATA-06 | 2026-11-25 | 8a48d15+dirty | Table schema, five invariants, distribution reconciliation, OOV identities and min_freq sensitivity after calibration. | `Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'; & 'D:\Anything\python\python.exe' 'tests\test_morph_tables.py'` | Delivered `runs/2026-11-26-morph/data/*.json` | Invariants hold; distribution sums to 820,151; OOV totals match 2,029 / 14,706; min_freq 2 and 3 tables differ; min_freq=3 rebuild matches delivered lemma count. | `ALL TABLE ASSERTIONS PASSED`; exit 0; min2=8,613 vs min3=6,844; rebuilt 6,844 matches delivered. | PASS | `runs/tests/logs/DATA-06.txt` |

### Stage 3 - Model

| Id | Date | Commit | What | Command | Input | Expected | Actual | Verdict | Log |
|---|---|---|---|---|---|---|---|---|---|

### Stage 4 - Evaluation

| Id | Date | Commit | What | Command | Input | Expected | Actual | Verdict | Log |
|---|---|---|---|---|---|---|---|---|---|
