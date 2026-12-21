# Failure analysis: why the v2 mechanism arms did not resolve

> Scope: T-0027 failure-attribution chapter for the v2 corpus (`runs/2026-12-03-corpus-v2/`).
> All figures are quoted to four decimal places (decimal places, not significant
> figures). Every numeric claim carries a `文件#键` or `文件:行号` anchor. Code
> line numbers may drift; the stable anchor is the function name plus file.
> This chapter does not schedule any new arm and writes no timetable.

## 1. Core caliber gap: v2 `--variant both` opens both modules at once

`code/nwlm/registry.py` registers the four shipped variants as boolean pairs:

| variant | `use_attention` | `use_copy` | registry.py anchor |
|---|---|---|---|
| `basic` | false | false | `registry.py:63–65` |
| `attn` | true | false | `registry.py:71–73` |
| `copy` | false | true | `registry.py:79–81` |
| `both` | true | true | `registry.py:87–90` |

All ten canonical v2 arm manifests record `variant = both`, i.e.
`config.use_attention = true` and `config.use_copy = true`
(`runs/2026-12-03-corpus-v2/<arm>/results/run_manifest.json -> variant`,
`config.use_attention`, `config.use_copy`; the same `variant: both` is
recorded per arm in `runs/2026-12-06-prompt-compare/summary.json#arms[].variant`,
counts `total: 10, ok: 9, failed: 1`). There is no `basic` arm, no
`attn`-only arm, and no `copy`-only arm anywhere in the v2 queue: **zero
isolated arms, all ten `both`.**

Consequence: the copy head and the attention readout were never isolated in v2.

- A05 / A06 / A11 / A14 swap the copy scoring function on top of a model that
  already carries a copy head; they do not test whether a copy head exists.
- A07 / A08 add the third-layer mechanism on top of a model that already runs
  `both` — copy head and attention readout are both on — not on a readout-only
  model. Their A07−A01 / A08−A04 deltas therefore carry the copy head's
  contribution as well; even the interlayer effect alone cannot be read out from
  these pairs.

**把 v2 这批臂当模块级 ablation 读，结论是错的。**

## 2. Old-contract four-variant control: both modules do have a usable effect

Source: `runs/2026-11-24-four-variant/results/comparison.json`. Shared old
contract: seed 42, `embed_dim` 128, `hidden_dim` 256, `context_len` 32,
`vocab_size` 10,624; `test_id.n` 122,650, `test_ood.n` 325,122
(`comparison.json -> config.embed_dim`, `config.hidden_dim`, `data.vocab_size`,
`test_id.n`, `test_ood.n`).

| variant | Test-ID ppl (`test_id.perplexity`) | Δ vs basic | Test-OOD ppl (`test_ood.perplexity`) | Δ vs basic | Test-ID Top-1 (`test_id.top1`) |
|---|---:|---:|---:|---:|---:|
| basic | 80.7691 | — | 89.5710 | — | 0.2225 |
| attn | 77.4846 | −3.2846 | 84.3631 | −5.2079 | 0.2267 |
| copy | 78.4053 | −2.3638 | 82.5733 | −6.9977 | 0.2251 |
| both | 75.8610 | −4.9081 | 80.5277 | −9.0433 | 0.2275 |

> **Last-digit note.** The attn ID Δ −3.2846 is computed from unrounded raw
> values (raw −3.2845640); subtracting the two four-decimal levels gives
> −3.2845, a one-last-digit difference.
>
> **Incomparability notice.** This table runs under a different contract
> (vocab 10,624 vs v2 28,181; embed 128 vs v2 256; 8-book old corpus vs v2
> 21-book subset; denominators 122,650 / 325,122 vs v2 824,923 / 554,203).
> It must not be placed beside v2 numbers, its denominators must not be mixed
> with v2 families, and its deltas must not be compared against v2 arm deltas.

Two distinct "attention" mechanisms must not be conflated:

- **Attention readout** (`attn` variant in the old contract): on that old
  contract it lowered Test-ID ppl by −3.2846 and Test-OOD ppl by −5.2079
  versus basic (`comparison.json -> attn.test_id.perplexity`,
  `attn.test_ood.perplexity`). It was useful there, and it is already folded
  into the v2 baseline — every v2 arm runs with `use_attention = true`.
- **Interlayer attention** (the v2 A07/A08 mechanism, `--interlayer-attn`):
  this is the new, non-reproduced mechanism; it is a third residual path, not
  the readout above.

If "attention" in discussion means the interlayer variant, the readout's
old-contract contribution must not be written off together with it.

## 3. Why copy could not show progress in this setup

### 3(a) The mechanism redistributes in-vocabulary probability, it is not a pointer

`code/nwlm/models.py`:

- `p_copy = torch.zeros_like(p_vocab)` (`models.py:407`), then
  `p_copy.scatter_add_(1, context_ids, copy_attention)` (`models.py:408`):
  attention mass is scattered onto the **already-existing vocab ids** present
  in the context window.
- The final mix is
  `p_next = p_generate·p_vocab + (1−p_generate)·p_copy` (`models.py:412`).

What this can express is only a prior over words already seen in context. The
tied output head already expresses the same information: tied logits are
`F.linear(h, self.embedding.weight)` (`models.py:836`; shared storage
`models.py:629–633`). On top of that shared matrix, the copy channel carries
≈0 marginal information and mostly injects noise.

**Direct observation (qualitative, see §5).** On prompt 3
(`mr. casaubon had never been a man of`), `casaubon` is OOV in the v2 vocab and
encoded as `<unk>`. The copy-head mass placed on that slot
(`<arm>.json#prompts[3].casaubon_mass` under
`runs/2026-12-06-prompt-compare/`; table `report/PROMPT_COMPARISON.md`
"Copy-head diagnostics"): a04 0.8976, a14 0.4328, a03 0.2714, a08 0.2418,
a05 0.1660, a01 0.0044, a07 0.0089, a11 0.0090, a02 0.0001. The copy channel
can concentrate heavily on a context token (a04 0.8976, argmax slot decoded
`<unk>`), but that token's vocab id is `<unk>`; however concentrated `p_copy`
is, it can only land on `<unk>` and cannot emit the string `casaubon` — the
direct observation behind the in-vocabulary redistribution claim above. It also
shows why a11 (copyctx) places only 0.0090 on the slot: changing the scoring
function did not turn the channel into a pointer. This observation does not
show the copy head learned nothing; it shows what the learned mass can and
cannot reach.

### 3(b) Training objective and evaluation caliber are mismatched

- Training supervises targets over the base vocabulary. An OOV target maps to
  `UNK_ID` (`data.py:128`, `stoi.get(token, UNK_ID)`); the copy auxiliary loss
  excludes `UNK_ID` targets from its eligible set (`models.py:293`,
  `eligible = target.ne(PAD_ID) & target.ne(UNK_ID) & matched.any(dim=1)`), so
  the copy head receives no gradient that teaches it to align with
  out-of-vocabulary strings.
- `evaluate_copy_oov` (`code/nwlm/evaluation.py:246`) builds an extended
  per-example vocabulary only at evaluation time: `extended_to_id` is rebuilt
  example by example (`evaluation.py:280–285`), `p_copy_extended` is
  re-scattered onto raw context strings (`evaluation.py:290–292`), then mixed
  (`evaluation.py:296–297`) and ranked (`evaluation.py:301`). The function's
  own docstring states training supervises copying over the base vocabulary and
  this analysis measures transfer to an open-vocabulary setting
  (`evaluation.py:254–256`).

In short: a capability never rewarded during training is requested at test
time.

### 3(c) The achievable upper bound is tiny

Denominator rules first (`runs/DENOMINATORS.md` §2, code-verified):

- Numerator subset: copy-OOV positions, `copy_oov.n` = 552
  (`both_metrics.json -> copy_oov.n`). The subset keeps only targets that
  occur in the context; in-vocab targets, target absent from context, PAD and
  UNK targets are skipped (`evaluation.py:274–278`). These 552 positions fall
  inside the 3,815 OOV targets; the slice is an evaluation-time
  extended-vocab diagnostic slice (`extended_to_id` rebuilt per example,
  `evaluation.py:280–285`), and its targets were not seen as supervised
  targets in training.
- Denominator: Family A `test_id.n` = 824,923
  (`both_metrics.json -> test_id.n`).
- Exclusions: the 1,216 segment-prefix positions (38 segments × 32) and the
  3,815 OOV targets do not enter the rank denominator
  (`DENOMINATORS.md` §2 decomposition).

Subset token share `f = 552 / 824,923 = 0.0006691534 = 0.0669%`. This share
is a token-count fraction, not a PPL movement; the two must not be conflated.

Copy-OOV subset ppl (`both_metrics.json -> copy_oov.perplexity`):

| arm | copy-oov ppl | source |
|---|---:|---|
| A01 | 443.0945 | `a01-tied256-base-s42/results/both_metrics.json#copy_oov.perplexity` |
| A11 | 231.7541 | `a11-tied256-copyctx-s42/results/both_metrics.json#copy_oov.perplexity` |
| A04 | 229.4990 | `a04-tied256-base-s43/results/both_metrics.json#copy_oov.perplexity` |
| A14 | 235.6034 | `a14-tied256-copyctx-s43/results/both_metrics.json#copy_oov.perplexity` |

A11 versus A01 on this subset:
`ln(443.0945 / 231.7541) = 0.6481`; `f · Δln = 0.0004340`; weighted
overall proxy `exp(−f·Δln) − 1 = −0.0434%` (linear approximation
−0.0434%, agreement to four decimals). Counterfactual premise: only these 552
positions move from the A01 loss to the A11 loss; every other Family-A target
keeps its A01 loss. This is an attribution upper bound under that assumption,
not the measured A11 overall delta. In the same pair, the actual whole-Test-ID
move is A11 − A01 = **+0.0748** ppl (worse; `test_id.perplexity` deltas, see
`ARM_SUMMARY.md` copy-context verdict). The subset gain and the whole-set
cost are the same order, with the cost slightly larger; net negative.

A14 versus A04: subset ppl 229.4990 → 235.6034, **+6.1045 PPL**,
`ln(235.6034 / 229.4990) = +0.0263`, proxy `exp(f·Δln) − 1 = +0.0018%` — on
the subset where this arm should win, it lost. The measured whole-set move is
A14 − A04 = **+0.4135** ID, **+1.0937** OOD (`test_id.perplexity`,
`test_ood.perplexity`). The A11 "halving" traces back to A01 being abnormally
bad on this subset (443.0945), not to a mechanism effect.

Conclusion wording: **不是没调好，是这个指标看不见它。**

- 与上游口径差异: the quoted −0.038% does not reproduce; the audit-recomputed
  proxy here is **−0.0434%** (same formula, `f = 552/824,923`,
  `ln(443.0945/231.7541) = 0.6481`, `f·Δln = 0.0004340`). This chapter keeps
  the recomputed value and the formula; direction is unchanged.

- Later isolation arm A17 (copy-only, seed 42) measured ID **−4.5046** / OOD
  **−2.7981** vs parent A15; hence in v2 the copy module is effective. The
  earlier "copy could not produce a string" statement applies only to the
  prompt-3 OOV setting and the `both` mixed setup (see `ARM_TREE.md` A17 notes
  and the readout × copy additivity section).

## 4. Why interlayer did not move

### 4(a) Structural redundancy

`InterlayerAttention` (`code/nwlm/models.py:422–451`):

- query is the upper state itself: `query = h_upper` (`models.py:439`);
- keys and values come from the same window's lower states:
  `keys = self.key_proj(h_lower)`, `values = self.value_proj(h_lower)`
  (`models.py:440–441`);
- causal mask cuts the view at the token's own position (`models.py:445–448`);
- residual gate α is zero-initialized (`models.py:436`), output
  `h_upper + α·attended` (`models.py:451`).

At every time step the layer-1 input is `h0_t`; the recurrence has already
compressed `h0_{<t}` into the hidden state. The interlayer path is a second
route over the same information.

### 4(b) The premise does not hold at this depth

Layer-to-layer attention pays off stably in deep stacks (≥4 layers) where
lower-layer information can be lost and recovered. Here
`num_layers = 2`, `hidden_dim = 256`, `context_len = 32`
(`run_manifest.json -> config.num_layers`, `config.hidden_dim`,
`config.context_len`); there is little lost information to recover. The
code itself restricts the flag to two layers (`models.py:517–521`).

### 4(c) Sign instability across seeds

Same-seed pairs, perplexity higher = worse:

- A07 − A01 (seed 42): Test-ID −0.7662, Test-OOD −0.8132.
- A08 − A04 (seed 43): Test-ID +0.7669, Test-OOD +1.9710.

The Test-ID differences are near-mirror and opposite in sign
(−0.7662 vs +0.7669). The same architecture and mechanism flip sign on a
seed change; the mechanism effect is ≈0 and the delta is strongly seed-coupled.

### 4(d) Val and test point in opposite directions

A08 `best_val_loss` 4.2563 is the **second-lowest** among completed tied
arms — A07's 4.2543 is lower, not A08. Ranked tied arms on
`best_val_loss` (`<arm>/results/both_metrics.json#best_val_loss`):

| arm | best_val_loss | note |
|---|---:|---|
| A07 | 4.2543 | done |
| A08 | 4.2563 | done; Test-ID ppl above its same-seed baseline A04 (+0.7669) |
| A14 | 4.2586 | done |
| A06 | 4.2595 | done; Test metrics usable, `both.pt` missing (see §5) |
| A01 | 4.2602 | done |
| A11 | 4.2612 | done |
| A04 | 4.2619 | done |
| A05 | 4.2799 | done |

Against its same-seed baseline A04, A08's val_loss is lower by about 0.0056
(4.2563 vs 4.2619) while Test-ID ppl is higher by +0.7669; the val and test
directions disagree. The direction here is unchanged from the recorded
verdict (val better, test worse); the correction is only that A08 is not the
lowest val arm.

### 4(e) Seed-noise lower bound

A01 versus A04: same architecture, seed 42 vs 43 only. The Test-ID gap is
0.2555 and the Test-OOD gap is 0.3731 (absolute value of
`test_id.perplexity` / `test_ood.perplexity` deltas; OOD raw −0.3731221).
These are **at least** the seed-noise scale; there is only one such pair, so
the figure is a lower bound, not a variance estimate.

## 5. Assumptions and limitations

- Main conclusions rest on single seeds; only one seed pair exists per
  mechanism line.
- The old-contract four-variant comparison is a different contract and cannot
  be mixed into v2 deltas (see §2 notice).
- `report/PROMPT_COMPARISON.md` (written by the prompt-comparison unit) is
  qualitative evidence only; it is not used for ranking or ordering arms. The
  table declarations — checkpoint path, parameter count, per-arm Test-ID /
  Test-OOD ppl, qualitative-no-rank statement, and the note that greedy
  decoding is deterministic on the same card with the same torch version —
  live in that file; this chapter only points to it.
- The prompt comparison covers 10 records, 9 ok and 1 failed
  (`summary.json#counts`). The failed record is a06, absent from the prompt
  comparison for lack of the bundle. Cause (audited in
  `runs/2026-12-06-numeric-audit/A06_BOTHPT_INVESTIGATION.md`): the epoch loop
  completed normally — early stop epoch 12, best epoch 8, `best_val_loss`
  4.2595, `wrapper.err.log` 0 bytes, no traceback — but the child disconnected
  during the post-training Test-ID / Test-OOD evaluation, before the final
  bundle write. The `exit_code: 0` in `thermal/finished.json` was backfilled
  later by `eval_from_checkpoint` (`backfilled: true`); it is not the original
  child's real exit code, so a queue exit 0 here does not mean the training
  process exited cleanly. A06 is not a failed arm: its Test metrics are usable
  (Test-ID 89.8518 / n 824,923; Test-OOD 99.1439 / n 554,203,
  `both_metrics.json`), `epoch_08.pt` is present, and the arm must not be
  removed from any results table; only the reproducible final bundle is absent.
- Structural ordering risk: the final bundle save
  (`training.py:678-694`) runs only after `evaluate_variant` returns
  (`training.py:660-662`), so any arm that disconnects or is killed during
  eval loses its `both.pt` even though training completed; A06 is the first arm
  to hit this ordering gap. Candidate fix, pending approval and **not
  implemented**: write a best-state bundle right after the best-state restore
  (`training.py:653-654`) and before eval, or write once before and once after
  eval; the reordering does not touch existing bundles and has no retroactive
  effect on finished arms. `epoch_12.pt` is absent by loop design: the
  early-stop `break` (`training.py:616-619`) fires before the epoch snapshot
  is serialized (`training.py:637-638`).
- Code line references may drift as the code evolves; anchor on the function
  name plus file, not the line number alone.

## 6. Implication

To answer whether copy / attention readout help, three isolated arms —
`basic`, `attn`, `copy` — must be added; the existing v2 queue, however it
is re-read, cannot answer that question. Any such proposal is owned by a
later round; this chapter sets no schedule.

补齐隔离表所需的三个臂（basic / attn / copy）的提案见 `PROPOSAL_MODULE_ISOLATION.md`；未经批准不入队。
