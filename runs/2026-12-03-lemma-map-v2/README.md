# lemma-map-v2 — surface → lemma map over the frozen v2 vocabulary

Pre-processing product for the third pillar (tied + lemma × form dual head).
The legacy v3-r2 table only covered the old 10,624-type vocabulary; this run
re-runs the `lexicon_v3` arbitration over every type in
`data/corpus/vocab_mf4.json` (V = 28,181) and writes a directly consumable
surface → lemma product plus machine-readable coverage statistics.

## Inputs (read-only)

| Input | Value |
|---|---|
| Vocabulary | `data/corpus/vocab_mf4.json`, V = 28,181, min_freq = 4 |
| Manifest | `data/corpus/manifest_v2.json`, sha256 cross-checked against the frozen vocab record |
| Pipeline | `nwlm.lexicon_v3.build_lexicon_v3` (same oracle, guards, realizer as v3-r2) |
| Proper-noun evidence | v2 capitalization-ratio collector over the 38 train books, train slice only |
| Frequencies | frozen `token_counts`; the raw token stream is not expanded |

## Outputs

| File | Content |
|---|---|
| `surface_to_lemma.json` | surface_id → lemma_id map, lemma head, per-surface form/source, non-word buckets |
| `coverage.json` | all coverage counts, ratios, lemma cluster distribution, determinism record |
| `spotcheck.json` | fixed-seed sample of 30 high-frequency + 30 low-frequency surfaces with resolved lemma |
| `README.md` | this file |

## `surface_to_lemma.json` schema

```json
{
  "schema_version": 1,
  "vocab_file": "data/corpus/vocab_mf4.json",
  "vocab_sha256": "<sha256 of the frozen vocab file>",
  "manifest_sha256": "<sha256 of manifest_v2.json>",
  "V": 28181,
  "min_freq": 4,
  "corpus_tokens": 8261242,
  "generated_at": "<vocab generation timestamp>",
  "map": { "<surface_id>": <lemma_id> },
  "lemma_itos": [ "<lemma>", "...", "..." ],
  "forms": { "<surface_id>": "<form>" },
  "sources": { "<surface_id>": "<source>" },
  "special": {
    "policy": "Non-word types keep an identity lemma = surface and are excluded from the lemma head.",
    "buckets": {
      "special_tokens": ["<pad>", "<unk>"],
      "punctuation": ["..."],
      "digits": ["..."],
      "roman_numerals": ["..."],
      "other_non_word": []
    }
  }
}
```

* `map` contains **word types only**. `surface_id` aligns with the frozen vocab
  `itos` order; the surface string is `vocab.itos[surface_id]`.
* `lemma_itos[lemma_id]` is the lemma string; lemma ids are dense `0 .. N-1`.
* Non-word types are listed under `special.buckets`, are **not** present in
  `map`, keep an identity lemma = surface, and are excluded from the lemma head.
  The dual-head model should bypass the lemma head for these targets.

## Form classes

`base`, `s`, `ed`, `ing`, `er`, `est`, `ly`, `'s`, `irregular-past`.

## Source labels

| Source | Meaning |
|---|---|
| `oracle` | dictionary reading admitted through the unified realizer |
| `identity` | no admissible candidate; lemma degraded to the surface itself |
| `auxiliary` | explicit auxiliary / linking-verb conjugation table |
| `noun-dominant` | noun-dominant homograph override |
| `verb-head` | curated verb-head frequency link |
| `possessive` | possessive attached to an attested base |
| `possessive-identity` | possessive whose base is unattested; kept whole |
| `plural-only` | plural-only / denominal noun kept base |
| `ed-adjective` | participial adjective kept base |
| `proper-noun` | proper noun forced to base |

## Consumption for the lemma × form dual head

1. Look up `map[surface_id]` → `lemma_id`; lemma string via `lemma_itos`.
2. Form via `forms[surface_id]`; surface string via the frozen vocab `itos`.
3. Lemma head size = `len(lemma_itos)` (18,900 for this run).
4. Non-word targets (`special.buckets`) bypass the lemma head.

## Determinism

The builder runs the arbitration twice; the map payload sha256 is identical
across the two builds (recorded in `coverage.json → determinism`).

## Rebuild

```powershell
& 'D:\Anything\python\python.exe' code\tools\build_lemma_map_v2.py
& 'D:\Anything\python\python.exe' code\tools\build_lemma_map_v2.py --run-dir runs/<dir> --seed 42
```

The corpus-v2 run directory, the frozen vocabulary file, the manifest and the
subset files are never written to by this tool.
