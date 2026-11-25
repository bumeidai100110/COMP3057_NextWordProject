# Stage 1 — Diagnostics Baseline

This directory pins down "what the current baseline actually measures and where
each number comes from" before any morphology work starts. Nothing here trains
a model, builds a lemma table, or modifies the shipped checkpoints. The Stage-1
outputs are the single source of truth for the later morph-data, model and eval
stages.

## Provenance

```json
{
  "git_commit": "322dd05",
  "git_dirty": true,
  "python_version": "3.13.0",
  "torch_version": "2.7.1+cu118",
  "device": "cuda",
  "seed": 42
}
```

The working tree is dirty because this stage adds new files; the canonical run
`runs/2026-11-24-four-variant/` carries zero working-tree changes (verified in
`DIAG-08`).

## Artifacts

| File | Contents |
|---|---|
| `corpus_vocab.json` | Pipeline rebuild measurements: vocabulary size, train/val/Test-ID/Test-OOD token and segment counts, dataset window counts, special tokens, and per-check expected/actual/delta/verdict records. |
| `vocab_composition.json` | Vocabulary breakdown: word / punctuation / special type counts; digit, Roman-numeral and apostrophe-possessive classes with examples; id and train frequency for the 14 boundary words. |
| `punct_word_split.json` | Direct readings from the canonical metrics, the additively derived punctuation subset, source file + JSON path for every headline number, and baseline checks. |
| `reeval_regression.json` | Four-variant re-evaluation compared against the canonical run metrics within `1e-9`, brief headline baselines, vocabulary-verification message, and Test-ID coverage. |

## How to reproduce

All commands use the absolute project interpreter. The `python` on `PATH` is a
sandbox runtime without torch and must not be used.

```powershell
# 1. Rebuild the corpus / vocabulary diagnostics JSONs.
Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'
& 'D:\Anything\python\python.exe' 'tools\build_corpus_diagnostics.py'

# 2. Rebuild the punctuation / word split evidence JSON.
& 'D:\Anything\python\python.exe' 'tools\build_punct_split.py'

# 3. Re-measure the four saved checkpoints into a fresh reeval directory
#    (the canonical results dir is never written to).
& 'D:\Anything\python\python.exe' 're_evaluate.py' `
  --checkpoint-dir 'D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-24-four-variant\checkpoints' `
  --results-dir 'D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-26-morph\reeval' `
  --variants basic attn copy both

# 4. Rebuild the regression comparison JSON (reads JSON only, no retraining).
& 'D:\Anything\python\python.exe' 'tools\build_reeval_regression.py'

# 5. Run the reproducible assertion suite; exit code 0 means all assertions hold.
& 'D:\Anything\python\python.exe' 'tests\test_diagnostics.py'
```

## Acceptance mapping

| Acceptance number | Where it is recorded |
|---|---|
| Train tokens 983,219; word 820,151; punctuation 163,068 (16.59%) | `corpus_vocab.json -> checks[train_tokens / train_word_tokens / train_punct_tokens / train_punct_ratio]` |
| Special tokens `<pad>` id 0, `<unk>` id 1 | `corpus_vocab.json -> specials` |
| Split ratios 0.8 / 0.1 / 0.1; 8 train segments, 2 OOD segments | `corpus_vocab.json -> split_ratios, splits, segments_per_book` |
| Test-ID targets 122,650; Test-OOD OOV 14,709 | `corpus_vocab.json -> checks[test_id_targets / test_ood_oov]` |
| Context length 32; dataset window counts | `corpus_vocab.json -> checks[context_len], dataset_samples` |
| Word-target totals Test-ID 102,174; Test-OOD 270,385 | `punct_word_split.json -> word_target_totals` |
| Word loss 4.8692 nats, ppl 130.22 | `punct_word_split.json -> direct_readings.basic_test_id_word` |
| Punctuation loss / ppl / top-1 / hit-share | `punct_word_split.json -> basic_test_id_punct` and `baseline_checks` |
| Four-variant Test-ID WORD ppl / top-1 / top-5 vs brief baselines | `reeval_regression.json -> brief_baselines` |
| Re-evaluation equality with shipped metrics within 1e-9 | `reeval_regression.json -> variants` |
| Checkpoint parameter counts unchanged | `reeval_regression.json -> variants.*.parameters` |
| Vocabulary rebuilt and verified against checkpoint; coverage 122,650/122,650 | `reeval_regression.json -> vocab_verification, freq_coverage_test_id` |

## Mismatches and open notes

1. **Vocabulary size: brief 10,622, measured 10,624.** The brief split expected
   10,620 content words plus 2 specials. The rebuilt vocabulary decomposes as
   10,611 word types + 11 punctuation types + 2 special types = 10,624. The
   canonical artifacts also record `vocab_size: 10624`. This is a type-count
   discrepancy in the brief, not a pipeline failure; the `vocab_total_types`
   check is recorded as `FAIL` and retained in the ledger.
2. **Punctuation mean loss: brief 2.0083 nats, derived 2.0081 nats.** The
   punctuation subset is not persisted in any canonical artifact. It is
   recovered exactly from the additive accumulator identity (overall = word +
   punct). Derived perplexity 7.45 matches the brief (7.45). The 0.0002 nats
   difference sits in the fourth decimal; `punct_loss_nats` is recorded `FAIL`
   under the strict 1e-4 tolerance rather than rounded away.
3. **Word mean loss: brief 4.8692 nats, stored 4.8692588 nats.** Rounded to
   four decimals the stored value is 4.8693; the brief's 4.8692 is a
   truncation-level transcription. Perplexity 130.22 and top-1 0.1676 match.
4. **Punctuation top-1 and hit-share.** Derived punct top-1 is 0.4967 (49.67%,
   brief 0.4964 / 49.64%); punctuation supplies 0.3726 (37.26%, brief 0.372 /
   37.2%) of all top-1 hits. Both pass the 1e-3 proportion tolerance.
5. The direct forward pass over `basic.pt` was **not** rerun to refill the
   punctuation subset: loss sums, top-1 counts and top-5 counts are additive
   over examples, so the derived subset is exact given the stored overall and
   word accumulators. Any future re-measurement must write under
   `runs/2026-11-26-morph/reeval/`, never over the canonical results.

## Handoff to downstream stages

1. **Token / vocabulary口径.** The surface vocabulary is built from training
   tokens with `min_freq = 3`; ids 0 and 1 are `<pad>` and `<unk>`. Vocabulary
   composition classes (digits, Roman-set letters, apostrophe possessives) live
   in `vocab_composition.json` with their regex definitions. Downstream lemma /
   form tables must reuse these exact type and frequency definitions; do not
   re-tokenise with a different regex.
2. **Punctuation口径.** Punctuation targets are the 11 tokens in
   `nwlm.data.PUNCT_TOKENS` (`. , ! ? ; : " ' ( ) -`). Word-target metrics
   exclude these ids; punctuation-only metrics are derived as overall minus
   word. The headline model number is the **word-only** Test-ID subset, not the
   overall all-target number.
3. **Report references.** Cite canonical shipped numbers from
   `runs/2026-11-24-four-variant/results/<variant>_metrics.json` (JSON paths in
   `punct_word_split.json`). Re-evaluation reproductions live under
   `runs/2026-11-26-morph/reeval/`. Do not quote the `_pre_fix/` snapshots or
   the legacy context-24 inspection file as current numbers.
