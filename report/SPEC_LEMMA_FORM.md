# SPEC — Lemma × Form Dual Head (arm `C1_lemma_form`)

> **PARKED BY USER 2026-12-04: pillar 3 deferred; code may be reverted, design kept for later**

## 0. Status of this round (recorded 2026-12-04)

**Decision:** the third pillar (lemma × form dual head) is parked (`parked_by_user`); it
does **not** enter the training queue.

**Path taken: code reverted to baseline — in fact no code change was ever written.**
Before the deferral order, this agent only read the repository and the lemma-map
artifacts; no `Write`/`Edit` was issued against any source file. The seven files
named in the original brief are therefore at their pre-task state:

- `code/nwlm/config.py`
- `code/nwlm/models.py`
- `code/nwlm/data.py`
- `code/train.py`
- `code/nwlm/evaluation.py`
- `code/nwlm/arm_spec.py`
- `code/tools/preflight_arm.py`

No `code/tests/test_lemma_form.py` was created, no `--lemma-form` /
`--lemma-loss-weight` flag exists in the CLI, and no `lemma_form` field exists in
`Config`. Grep over the seven target files returns zero `lemma_form` /
`lemma_loss_weight` matches; the only `lemma_head` references in the tree belong to
the legacy frozen morph modules (`morph_model.py`, `morph_data.py`, …) and are
unrelated to this arm.

**Baseline verification recorded this round (CPU, fp32, threads ≤ 2, no GPU, no
`runs/` write):**

- `pytest code\tests --ignore=code\tests\test_control_api.py --ignore=code\tests\test_thermal_p0.py -q -p no:cacheprovider`
  — green (exit 0; 330 tests collected; one skip marker visible in the run).
- `ruff check code\nwlm\config.py code\nwlm\models.py code\nwlm\data.py code\nwlm\evaluation.py code\nwlm\arm_spec.py code\train.py code\tools\preflight_arm.py`
  — `All checks passed!`.
  > Note: the full-tree `ruff check code` currently reports 5 errors, all in the
  > untracked concurrent-work file `code/nwlm/lexicon_v4.py` (another agent's v4
  > mapping work; not in this arm's scope, left untouched). The seven target files
  > are clean.
- CPU real build of the tied@256 `both` baseline: **total = 9,479,190**
  (`anchor_ok = True`), breakdown:

  | group | params |
  |---|---:|
  | embedding | 7,214,336 |
  | lstm | 1,052,672 |
  | readout | 855,552 |
  | copy_head | 328,449 |
  | output | 0 |
  | output_bias | 28,181 |
  | doc_gate | 0 |
  | interlayer | 0 |
  | other | 0 |
  | **total** | **9,479,190** |

The remainder of this document is the **kept design** for when the arm is
unparked. No implementation below has landed in the tree.

---

## 1. Mechanism overview

Single shared encoder (the existing LSTM backbone) feeds two independent heads:

- **form head** — the existing surface head over the frozen v2 vocabulary
  (V = 28,181, `data/corpus/vocab_mf4.json`). Structure identical to C1: under
  weight tying the head aliases `embedding.weight` plus a V-dim bias; the
  `--tied-output-init` semantics are unchanged.
- **lemma head** — an independent linear classifier over the lemma vocabulary
  read **dynamically** from the lemma-map artifact. Its parameters are reported
  separately under `param_breakdown["lemma_head"]`.

Training objective:

```text
loss = CE_form + λ · CE_lemma
```

`λ` is a Config field `lemma_loss_weight` (default 0.5, overridable by
`--lemma-loss-weight`). The headline comparison metric stays the **form-head
validation perplexity**, so C0 / C1 / seed43 remain comparable.

### 1.1 Text structure diagram

```text
context ids [B, T]
    │
    ▼
embedding (tied storage, unchanged)
    │
    ▼
LSTM backbone  ── (interlayer_attn: optional split two-layer stack, unchanged)
    │
    ▼
readout (use_attention: optional DualViewAttentionReadout, unchanged)
    │
    ├───────────────────────────────┐
    ▼                                 ▼
form head (existing)                 lemma head (new, independent Linear)
 surface V = 28,181                  lemma L (read from artifact, no constant)
 tied: shared embedding + bias        weight H×L + bias L
    │                                 │
    ▼                                 ▼
log_probs_form [B, V]                log_probs_lemma [B, L]
    │                                 │
    └────────── CE_form ──────────────┴── λ · CE_lemma
                                        │
                                        ▼
                                   total loss
```

The lemma head branches off the same post-readout state the form head consumes;
it does **not** share weight storage with the form head or the embedding.

## 2. Config / CLI / contract registration (deferred landing points)

| Layer | Name | Landing point |
|---|---|---|
| Config | `lemma_form: bool = False` | `config.py`, beside `interlayer_attn`; default off keeps every existing checkpoint loadable and the numeric path unchanged. |
| Config | `lemma_loss_weight: float = 0.5` | `config.py`; validated `>= 0` in `validate_config`. |
| Config | `lemma_map_path: Path | None` | `config.py`; resolves to the current lemma-map run when unset. |
| CLI | `--lemma-form` (`store_true`) | `train.py` parser, next to `--interlayer-attn`; override written into `replace(cfg, **overrides)`. |
| CLI | `--lemma-loss-weight` (`float`) | `train.py` parser; value flag. |
| Contract | `ArmSpec.lemma_form: bool` | `arm_spec.py`: add `"--lemma-form"` to `_BOOL_FLAGS`, `"--lemma-loss-weight"` to `_VALUE_FLAGS`; parse and expose the field; echo it in `describe()`. |
| Preflight | Config pass-through | `tools/preflight_arm.py` `check_model`: forward `spec.lemma_form` (and weight) into the built `Config` so the model-level anchor is checked under the new architecture. |

The flag is orthogonal to `use_attention` / `use_copy`; `VariantSpec` in
`registry.py` is not extended for this arm (same pattern as `interlayer_attn`
and `copy_embed_score`).

## 3. Lemma target construction and fallback (data side)

### 3.1 Artifact schema (verified against `runs/2026-12-04-lemma-map-v3/`)

`surface_to_lemma.json` top-level keys: `V`, `corpus_tokens`, `decomp`, `forms`,
`generated_at`, `lemma_itos` (list, the lemma label space), `manifest_sha256`,
`map` (`{surface_id: lemma_id}`, string keys), `min_freq`, `rules`,
`schema_version`, `sources`, `special`, `vocab_file`, `vocab_sha256`.
`coverage.json` carries `lemma_vocab.size`.

**The lemma label size is read from the artifact (`len(lemma_itos)` /
`lemma_vocab.size`); it must never be hard-coded in product code.** The v3
artifact currently reports L = 17,379, but a v4 map is being produced by another
agent and that number may move.

### 3.2 Per-token lemma target

For each surface token id in a segment:

1. **Mapped** — `surface_id` present in `map`: target = `lemma_id`.
2. **Fallback (identity)** — surface absent from `map` but its surface string is
   itself an attested lemma in `lemma_itos`: target = that lemma id. The position
   is counted in `lemma_target_fallback_tokens`.
3. **Excluded non-word** — punctuation, digits, roman numerals and special tokens
   (the `special.buckets` policy in the artifact: these keep an identity lemma
   and are excluded from the lemma head): the lemma CE for that position is
   masked out, and the position is still counted in
   `lemma_target_fallback_tokens` so the fallback share is never silent.

The fallback share (`fallback_tokens / total_target_tokens`) is written into
metrics; a high share means the auxiliary signal is largely form-copy and must
be reported as such, not hidden.

Targets are built per segment and cached alongside `segment.ids`; the dataset
returns `(context, form_target, lemma_target)` when `lemma_form` is on, and the
existing two-tuple shape when it is off.

## 4. Parameter account

### 4.1 Baseline (measured, tied@256, `both`, `uniform_01`)

See §0 table. Total **9,479,190**, V = 28,181, H = 256.

### 4.2 New lemma head (provisional, L taken from the artifact)

`nn.Linear(H, L, bias=True)`:

| item | formula | count (L = 17,379 provisional) |
|---|---|---:|
| weight | H × L = 256 × 17,379 | 4,449,024 |
| bias | L | 17,379 |
| **lemma_head subtotal** | | **4,466,403** |

Provisional new anchor:

```text
9,479,190 + 4,466,403 = 13,945,593
```

This 13,945,593 is **not** a product-code constant. The unparked arm must build
the model on CPU and let `param_breakdown["lemma_head"]` plus the total emerge
from the real build; the anchor recorded in the queue arm's `expected_params`
comes from that build, not from subtraction against a hard-coded baseline.

> If the head is later built bias-free, the bias row is dropped and the account
> is recomputed; the shipped spec records the bias-bearing Linear.

### 4.3 Breakdown groups

`param_breakdown()` gains a `"lemma_head"` group; `lemma_head.*` parameters are
pulled out of `"other"`. All baseline groups keep their existing keys and
counts when `lemma_form` is off.

## 5. λ choice: value, gradient scale, pre-declaration

- **Default `λ = 0.5`, declared before any run.** It is not picked after seeing
  validation numbers; any later sweep is a separate, recorded experiment.
- **Why 0.5:** the form head remains the primary next-word objective. The lemma
  head is an auxiliary morphological regularizer that biases the shared encoder
  towards lemma-level abstraction. A coefficient of 0.5 halves the auxiliary
  loss's contribution to the total gradient, so the lemma branch cannot dominate
  the encoder against the form task by default.
- **Gradient-scale note:** both heads are softmax-over-classes cross-entropy;
  class counts differ (V = 28,181 vs L ≈ 17.4k), so per-token NLL magnitudes are
  comparable in scale. `λ = 0.5` means the lemma branch contributes roughly half
  the gradient mass of the form branch per token. The lemma-head weight norm and
  the encoder gradient split between the two heads are monitored per epoch (see
  §8).
- `λ = 0` reproduces the form-only objective; negative values are rejected in
  `validate_config`.

## 6. Evaluation and metrics

`both_metrics.json` gains a `lemma_head` section:

| field | meaning |
|---|---|
| `val_lemma_accuracy` | top-1 lemma accuracy over non-masked validation targets |
| `val_lemma_loss` | mean lemma NLL over non-masked validation targets |
| `lemma_target_fallback_tokens` | fallback + excluded non-word target count on the evaluated split |
| `lemma_vocab_size` | L read from the artifact at build time |

**Headline metric remains `val_ppl` from the form head.** Lemma numbers are
diagnostic; arm-to-arm comparison uses form validation perplexity only.

## 7. Coexistence with the other two switches

- `copy_embed_score` (D1): independent of the lemma head. The copy head reads
  context states and the shared embedding; the lemma head reads the post-readout
  state. No shared parameter, no mutual exclusion.
- `interlayer_attn` (S1): independent. The split two-layer backbone feeds both
  heads; the interlayer residual does not touch the lemma branch.
- Required contract test: all three (`copy_embed_score` + `interlayer_attn` +
  `lemma_form`) on together, forward and backward complete with finite loss and
  non-zero gradients on every new branch.

## 8. Acceptance assertions (to land as tests at unpark time)

1. **Off-state parameter identity:** `lemma_form=False` tied model total is
   exactly 9,479,190; every baseline breakdown group matches the §0 table.
2. **Off-state numeric path:** with identical weights and inputs, off vs on
   form-head log-probs agree to fp32 tolerance; the flag adds no parameter and no
   op to the off path.
3. **On-state parameters:** total equals the real CPU-built value;
   `param_breakdown["lemma_head"]` equals `total − off-baseline`, and the sum of
   breakdown groups equals total.
4. **Lemma size from artifact:** L equals `len(lemma_itos)` of the configured map
   payload; no numeric constant for L appears in product code.
5. **Fallback counting:** on a synthetic map with known mapped / unmapped /
   non-word tokens, fallback counts match the explicit policy in §3.2.
6. **Three-step fwd/bwd:** loss finite over three steps; lemma-head gradient is
   non-zero.
7. **Form path untouched:** under identical weights, form-head metrics of the on
   build match the off build.
8. **Triple-switch smoke:** `copy_embed_score` + `interlayer_attn` + `lemma_form`
   forward/backward without conflict.
9. **CLI visibility:** `--lemma-form` and `--lemma-loss-weight` appear in
   `train.py --help`.

## 9. Risks and stop-loss

| Risk | Mechanism | Monitor | Stop-loss |
|---|---|---|---|
| Lemma branch tugs the encoder away from the form task | Auxiliary CE shares the encoder; a strong lemma gradient can degrade next-word fit | Per-epoch form val ppl vs C1 track; encoder gradient split between heads; lemma-head weight norm | Form val ppl degrades beyond seed-noise band while lemma metrics improve: pause the arm, run form-only ablation, reconsider λ. |
| Fallback dominance weakens the lemma signal | v3 map already has a large degraded-identity share (identity fallback on many inflected types); the head partly learns form-copy | `lemma_target_fallback_tokens` share; lemma top1 on mapped vs fallback subsets | Fallback share above the recorded map coverage limit: do not launch until the map gate passes. |
| Map coverage gate not passed | v3 `coverage.json` gate: degraded token share 0.3012 vs threshold 0.1, `passed: false`; v4 pending | `coverage.json::gate.passed`, lemma_vocab.size drift | Arm stays parked until a passing map revision is signed off. |
| Lemma vocab drift across map revisions | v4 may change L; a frozen anchor would go stale | Build-time L vs queue `expected_params` | Recompute the CPU anchor whenever the map artifact changes; never reuse an old total. |
| λ mis-set | Too large dominates; too small the head never learns | Lemma loss trajectory, lemma-head gradient norm | λ sweep, if ever run, is a separate recorded experiment; the 0.5 default stays pre-declared. |
| Non-word leakage into lemma CE | Punctuation/digit/special targets have no attested lemma class | Masked-position count in `lemma_target_fallback_tokens` | Any non-mapped target fed as a fabricated lemma class is a contract failure; fix the masking. |

## 10. Non-scope at unpark time

- Do not change the form head's tied/untied logic or `tied_output_init` scheme.
- Do not tie the lemma head to the embedding; it is an independent Linear.
- Do not alter copy-head nomination, gating or normalization; do not alter the
  interlayer residual path.
- Do not rebuild or edit the lemma-map artifacts, `lexicon_v3.py`,
  `build_lemma_map_*.py`, `state/training_queue.json`, or the v3/v4 coverage
  reports (owned by the map agent).
- All validation at landing time: CPU fp32, threads ≤ 2, no GPU training launch,
  no write under `runs/`; gate checks run before any queued arm starts.
