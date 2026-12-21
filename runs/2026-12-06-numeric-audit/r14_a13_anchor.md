# T-0025 R14 — A13 registry anchor backfill

## Change

`state/arm_registry.json`, arm `A13_tied256_lemmaform_s42`:

- `params_anchor`: 15,034,043 -> **15,008,684**
- Trace note appended (previous v4 value retained in `note`):
  "anchor updated for lemma table v5 (L=17,172, head rows 17,174); previous
  value 15,034,043 was based on superseded v4 table (L=17,251)"
- `anchor_source` recorded:
  `runs/2026-12-07-a13-micro-smoke/results/micro_smoke_report.json#observed_params=15008684`;
  `lemma_stats.json#lemma_label_size=17172, lemma_vocab_size=17174`

Evidence: micro smoke `observed_params=15008684`, `params_match_anchor=true`;
lemma label size 17,172, head/vocab rows 17,174. Queue `expected_params` was
already 15,008,684; the registry was the only side off.

Write path: atomic tmp+replace; pre-write backup
`state/arm_registry.json.r14-bak-20261207T012516.json`.

## Untouched

- A13 queue args and status (`pending`, queue index 19) unchanged.
- A17 / A18 / A19 registry anchors unchanged (8,623,638 / 8,426,262 / 15,509,525).
- No queue file write this round; no commit; no GPU action.

## Verification

- `pytest code/tests/test_arm_registry.py`: 11 passed; the anchor-consistency
  subset (`-k anchor`) 2 passed. The prior red
  `15008684 != 15034043` is resolved.
- `runs/tools/reconcile_state.py --check`: **1 residual drift**, disk side only:
  `A13_tied256_lemmaform_s42` canonical run directory
  `runs/2026-12-03-corpus-v2/a13-tied256-lemmaform-s42` is absent and there is
  no `.shell-empty` alias with a NOTE.

## Residual drift classification

This missing-dir drift is independent of the anchor edit: the anchor lives in
the registry, the drift compares queue/lifecycle against the on-disk directory.
A13 was enqueued after its micro smoke in the dated scratch
`runs/2026-12-07-a13-micro-smoke/`; its canonical v2 preflight scaffold
(`checkpoints/`, `results/preflight.json`) was never created. No fabricated
preflight probe or quarantine alias was written from this round. Remediation
belongs to the enqueue/preflight flow: scaffold the canonical directory from
the micro-smoke evidence, or record an explicit shell-empty quarantine with a
NOTE.
