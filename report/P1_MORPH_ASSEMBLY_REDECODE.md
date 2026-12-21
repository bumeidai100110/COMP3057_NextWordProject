# P1 Morph Assembly Redecode — Offline Paired Recomputation

**Run dir:** `runs/2026-12-02-morph-assembly-redecode/`
**Checkpoint (read-only):** `runs/2026-11-26-morph/checkpoints/m2.pt`
**Mode:** Pure forward inference. No training step, no GPU acquired, no checkpoint or results under `runs/2026-11-26-morph/` were modified.
**Date:** 2026-12-02

---

## 1. Verdict in one paragraph

On the matched 1,000 Test-ID windows, replacing the legacy `P(lemma) × P(form | lemma)` post-hoc product with **logit addition + one softmax over a POS-conditioned composable closure** makes the **word-target perplexity worse**: old 304.4356 → new 1347.1296 (+1042.6940 absolute, 4.4250×). The paired 1,000-replicate bootstrap 95% interval for the word-target perplexity delta is **[+268.0798%, +429.3299%]**, which **does not cross zero** (`results/bootstrap.json`). Word-target top-1 moves the other way, 0.0933 → 0.1212. On the tiny OOV sample (n = 9), perplexity improves 101.3425 → 75.1022 (−25.8927%), but OOV top-1 falls 0.2222 → 0.0000; the low-frequency subset is the same nine targets in this sample. The POS condition removes every illegal rule-invented combination from the new closure (0 illegal closed pairs, 0 illegal argmax), but the cost is that all mapped surfaces outside the allowed closure receive zero closure mass and the restricted softmax concentrates probability on a thinner reachable set.

## 2. Setup and reproducibility

| Item | Value | Source |
|---|---|---|
| Inference device | CPU (`torch.device("cpu")`, `torch.set_grad_enabled(False)`) | `code/redecode_morph_assembly.py` |
| Window rule | First N Test-ID windows in `NextWordDataset` order, `shuffle=False`; identical rule to the historical `rule_assembly.json` forensic scan | `results/assembly_share.json -> window_rule` |
| Window count | 1,000 | `results/metrics.json -> window_count` |
| Word targets scored | 825 | `results/metrics.json -> subsets.word_target.*.n` |
| OOV targets scored | 9 | `results/metrics.json -> subsets.oov_target.*.n` |
| Low-frequency targets scored | 9 (train frequency ≤ 2; same nine targets as OOV in this sample) | `results/metrics.json -> subsets.low_freq.*.n` |
| Bootstrap | 1,000 paired percentile replicates, seed `20261127` (repo convention) | `results/bootstrap.json -> interval` |
| Vocabulary guard | Rebuilt `Vocabulary.itos` must equal checkpoint `vocab_itos`; abort on drift | driver startup guard |

**Window comparability note.** The historical 1,000-window assembly scan (`runs/2026-11-26-morph/results/rule_assembly.json`) used the first 1,000 windows in dataset order with no resampling; this redecode reuses that exact deterministic rule, so the old-path shares below are directly comparable to that artifact. No window reselection with a fresh random seed was needed. All aggregate numbers in this report are **sample-local to the 1,000-window redecode sample**, not the full 122,906-token Test-ID split; full-split reference figures are quoted separately in §7 and are not recomputed here.

## 3. POS source investigation (task item 2)

### 3.1 What exists in the repo

- The stage-2 tables (`lemma_vocab.json`, `surface_map.json`, `form_table.json`) carry **lemma ids, lemma strings, forms and surfaces only**. There is no POS field on any lemma or surface row.
- The corpus pipeline (`code/nwlm/data.py`, `morph_data.py`) tokenizes, lowercases and lemmatises; it contains **no tagger and no POS annotation**. Grep for POS/tag machinery across `code/` finds no tagger output.
- The only per-lemma grammatical evidence available in-repo is the **set of forms attested for that lemma** in the training slice.

### 3.2 Chosen scheme

A coarse POS proxy is inferred from the attested form set:

- Verb evidence: `ed`, `ing`, `irregular-past`.
- Adjective evidence: `er`, `est`, `ly`.
- Noun evidence: `'s`.
- A lemma matching several evidence sets is labelled `mixed` and receives the union of their rule forms; a lemma with no inflectional evidence is `other` (base only).

Rule-inventable forms per proxy:

- Verb: `s`, `ed`, `ing`.
- Adjective: `ly`, `er`, `est`.
- Noun: `'s`.

**Attested pairs are always admitted regardless of the proxy** — observed usage is never filtered out; the proxy guards only rule invention.

### 3.3 Limitations

- This is a suffix-distribution proxy, not a syntactic POS label. Homographs that share one frozen lemma sense (the legacy table already freezes one sense per surface) are not split further.
- Plural `-s` on nouns is not admitted by the noun rule set; comparative `er`/`est` remain adjective-only.
- The proxy cannot detect parts of speech that carry no inflectional evidence (many function words fall to `other` and keep their base form only).
- Proxy class tallies over the 6,844 lemmas: `other` 4,413, `verb` 1,501, `adjective` 607, `noun` 186, `mixed` 137 (`results/closure_diagnostics.json -> proxy_counts`).

## 4. Method

### 4.1 Legacy path (retained unchanged)

`compose_distribution` in `code/nwlm/morph_decode.py` is untouched. It scores each `(lemma, form)` pair by `p(lemma) · p(form | lemma)`, scatters the product onto resolved surface ids, passes flat-head mass through on unmapped (punctuation / special / digit / Roman-numeral) rows, and renormalizes the raw vector over the vocabulary.

### 4.2 New path (added behind the inference driver)

`code/nwlm/morph_assembly.py`:

1. **Closure resolution.** For every lemma, admitted pairs are: all attested table surfaces, plus rule-realized surfaces whose form is allowed by the lemma's proxy and whose realized string is in the vocabulary. Static closure: 10,542 reachable surface ids (`results/closure_diagnostics.json -> closure_surface_ids`).
2. **Logit addition.** Pair score = lemma logit + form logit (no probability product). A surface reached by several pairs keeps the strongest logit, matching the legacy best-score upsert.
3. **Single softmax over the closure.** One softmax runs over the closure surface ids; closure mass sums to one by construction. Unmapped rows keep flat-head passthrough mass, then the full-vocab vector is renormalized under the same wrapper convention as the legacy path.
4. **Outside-closure mass.** Mass falling outside the closure is reported explicitly in the legacy product space: lemma pad/unk rows and excluded pairs (`results/closure_diagnostics.json -> outside_closure_mass_product_space`).

### 4.3 Normalization checks

On a 32-window probe (`results/normalization_check.json`), both legacy and new composed rows normalize to a proper simplex (max absolute deviation from 1 recorded there). Closure raw share before the final wrapper renormalization is recorded per sample in the same file; the remainder is flat passthrough mass.

## 5. Assembled share — three calibers, old vs new

Source: `results/assembly_share.json`. "Assembled" = a pair absent from the attested table and reconstructed by `realize()`.

| Caliber | Old (multiply) | New (logit-add closure) |
|---|---:|---:|
| Entry-weighted share | 0.0006 | 0.0000 |
| Token-weighted share (windows with ≥1 assembled) | 0.0010 | 0.0000 |
| Argmax share (top-1 assembled) | 0.0000 | 0.0000 |

Denominators: 5,000 top-5 entries across 1,000 windows for each path; old assembled entries = 3, matching the historical `rule_assembly.json` (3 assembled entries, entry share 0.0006, token share 0.0010, argmax 0.0000).

## 6. Per-subset perplexity and top-1

Source: `results/metrics.json`. PPL = exp(mean NLL), NLL capped at 20 like the evaluator; all scalars rounded to four decimals.

### 6.1 Word-target (n = 825)

| Path | Mean NLL | PPL | Top-1 |
|---|---:|---:|---:|
| Flat head (diagnostic only) | 4.3662 | 78.7469 | 0.1976 |
| Old composed (multiply) | 5.7185 | 304.4356 | 0.0933 |
| New composed (logit-add closure) | 7.2057 | 1347.1296 | 0.1212 |

### 6.2 OOV target (n = 9)

| Path | Mean NLL | PPL | Top-1 |
|---|---:|---:|---:|
| Flat head (diagnostic only) | 4.1766 | 65.1458 | 0.2222 |
| Old composed (multiply) | 4.6185 | 101.3425 | 0.2222 |
| New composed (logit-add closure) | 4.3188 | 75.1022 | 0.0000 |

### 6.3 Low-frequency target, train frequency ≤ 2 (n = 9)

| Path | Mean NLL | PPL | Top-1 |
|---|---:|---:|---:|
| Flat head (diagnostic only) | 4.1766 | 65.1458 | 0.2222 |
| Old composed (multiply) | 4.6185 | 101.3425 | 0.2222 |
| New composed (logit-add closure) | 4.3188 | 75.1022 | 0.0000 |

**Read:** On word targets the new assembly is worse on perplexity and better on top-1. On OOV/low-frequency targets perplexity improves but top-1 collapses; with n = 9 these subset numbers are directional only and must not be treated as a settled OOV effect.

## 7. Bootstrap confidence interval (word-target perplexity)

Source: `results/bootstrap.json` (paired percentile bootstrap, 1,000 replicates, seed 20261127, n = 825 word targets).

| Quantity | Value |
|---|---:|
| Baseline (old) word-target PPL | 304.4355 |
| Candidate (new) word-target PPL | 1347.1299 |
| Point delta | +342.5009% |
| 95% CI low | +268.0798% |
| 95% CI high | +429.3299% |
| Crosses zero | false |
| Replicate mean / SD | +346.6140% / 40.7395% |
| Verdict | resolved: interval excludes zero (new is worse on word-target PPL) |

For context only, full-split Test-ID figures from the existing `m2_eval.json` (not recomputed here): legacy composed word-target PPL 410.8167, top-1 0.0834; flat head 127.2285, top-1 0.1710; legacy composed OOV PPL 73.1439, top-1 0.2799. The redecode-sample old PPL (304.4356) differs from the full-split legacy PPL because the 1,000-window sample is early-document and small; this is a sampling difference, not a model change.

## 8. Illegal-combination residual

Source: `results/illegal_combinations.json`. "Illegal" = a rule-invented (non-attested) pair whose form is not admitted by the lemma's proxy rule set.

### 8.1 Static closure

| Count | Old legacy enumeration | New closure |
|---|---:|---:|
| Rule-invented pairs violating the proxy | 40,562 | 0 |

### 8.2 Decode scan (top-5 per window, 1,000 windows)

| Scan metric | Old | New |
|---|---:|---:|
| Illegal entries | 3 | 0 |
| Windows with an illegal entry | 1 | 0 |
| Illegal argmax | 0 | 0 |

The three old-path illegal entries are `bourgher` (lemma `bourgh`, form `er`), `bourghly` (`ly`), `bourghs` (`s`) — a function/stem lemma with no verbal or adjectival evidence, to which the legacy `realize()` still attached every suffix. The new closure admits none of these.

### 8.3 What the POS condition cost

- All 40,562 proxy-disallowed rule inventions are kept out of the new closure; 3,736 rule assemblies fall outside the vocabulary and 6,750 `irregular-past` pairs remain unassemblable (`results/closure_diagnostics.json -> excluded_pairs`).
- Every mapped surface outside the lemma's allowed closure receives **zero** closure mass; the restricted softmax redistributes over the thinner reachable set, which is consistent with the worse word-target PPL in §6.1.
- Observed (attested) surfaces are retained, so no attested vocabulary row is removed from scoring.

## 9. Structural observations on the legacy implementation

Independent of the new-vs-old score comparison, the legacy multiply assembly has the following structural properties, recorded for follow-up:

1. **The product is not a normalized surface distribution to begin with.** `p(lemma) · p(form | lemma)` is a joint over `(lemma, form)` pairs; mapping it onto surfaces requires a mass split among the surfaces sharing one pair. The legacy code adds the same pair product to every attested surface row of that pair without dividing the pair mass among them, which inflates mass on multi-surface forms; a global renormalization then hides the inflation.
2. **Mass is not conserved over the pair space.** Assemblies that land outside the vocabulary and unassemblable `irregular-past` pairs are excluded from the renormalization denominator; their joint mass is dropped rather than redistributed. The legacy diagnostics report this residual separately rather than balancing the simplex.
3. **Product-of-softmax dilution.** Multiplying two marginal/conditional distributions splits mass across lemma × form pairs first; when the lemma is correct, only a third of composed mass reaches the correct pair (M2 report §5.3), which thins every candidate slice before surface scoring. This redecode confirms the factorization-side weakness persists under both assembly parametrizations.
4. **No POS conditioning in `realize()`.** The legacy realizer attaches every suffix to every lemma, which is how `ands` / `buted` / `forly`-type strings enter the candidate space (the historical success samples in `rule_assembly.json` list `ands`, `anded`, `anding`, `buts`, `buted`, `buting`, `butly`, `fors`, `foring`, `forly`, `for's`).

## 10. Artifact map (every reported number traces to a file)

| Report figure | File |
|---|---|
| Window count, subset n, all PPL / NLL / top-1 by subset and path | `results/metrics.json` |
| Assembled shares, denominators, window rule | `results/assembly_share.json` |
| Bootstrap point estimate, CI, seed, iterations, verdict | `results/bootstrap.json` |
| Proxy counts, closure size, excluded-pair groups, outside-closure mass | `results/closure_diagnostics.json` |
| Normalization simplex deviation, closure raw share range | `results/normalization_check.json` |
| Illegal static counts, scan counts, examples, proxy limitations | `results/illegal_combinations.json` |
| Per-target old/new losses, target ids, word mask (bootstrap input) | `losses/old_test_id.npz`, `losses/new_test_id.npz` |
| Executed source snapshot + sha256 manifest | `code_snapshot/`, `code_snapshot/manifest.json` |
| Legacy reference figures (full split) | `runs/2026-11-26-morph/results/m2_eval.json`, `runs/2026-11-26-morph/results/rule_assembly.json` |

## 11. Reproduction

```powershell
Set-Location -LiteralPath 'D:\Desktop\作业\COMP3057\3057Project\code'
& 'D:\Anything\python\python.exe' redecode_morph_assembly.py --windows 1000
```

The driver forces CPU and disables grad; it does not start training, lock GPU clocks, or touch the 4080. The snapshot manifest records the exact source files and toolchain used.
