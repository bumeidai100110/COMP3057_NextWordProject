# Numeric audit — T-0025 round 5

Read-only recomputation of seven attributed claims against on-disk results.
Only this audit directory was written; no training was launched, no clock lock
was taken, and `code/`, `report/`, `data/` and `state/training_queue.json`
were not edited. Figures are reported to four decimals.

**Denominator convention.** Family A = `both_metrics.test_*.n` (PPL / Top-1 /
Top-5). Family C = `rank_stats` n (rank medians / MRR). `copy_oov` is a
Family-A extended-vocab diagnostic slice over OOV targets present in context.
Sources: `runs/DENOMINATORS.md` sections 2–3.

## Refuted / not reproduced

### B5 — copy benefit bound on overall PPL: quoted −0.038% does not reproduce

- Claim: the copy-OOV improvement moves overall PPL by about **−0.038%**.
- Recomputed: **−0.0434%** (exponential form −0.04336%; linear approximation
  −0.04337%).
- Inputs: subset PPL A01 443.0945 → A11 231.7541;
  `ln(443.0945 / 231.7541) = 0.6481`; subset share
  `f = 552 / 824,923 = 0.0006691534`; `f · Δln = 0.0004340`.
- Decomposition: `PPL1/PPL0 = exp(−f · ln(ppl0/ppl1))`, so
  `rate = exp(−f · Δln) − 1 = −0.00043359`.
- Assumption: ceteris paribus — only these 552 positions move from the A01
  loss to the A11 loss; every other Family-A target keeps its A01 loss.
  Overall NLL is token-weighted, `L = Σ n_s L_s / N`, hence
  `ΔL = −f · (L_s0 − L_s1)`. This is an attribution upper bound under that
  assumption, not the measured A11 overall delta (measured A11−A01: ID
  +0.0748, OOD −1.2439).
- The 0.067% figure is the subset token share `f`, not the PPL movement; the
  two must not be conflated.
- Source: `both_metrics.json#copy_oov.perplexity`, `#test_id.n`;
  `runs/DENOMINATORS.md` section 2.

### C7 — “A08 best_val_loss 4.2563 is the whole-set lowest” does not hold

- Claim: A08 has the lowest `best_val_loss` among v2 tied arms.
- Recomputed: A08 is **rank 2 of 8**, not lowest. **A07 (4.2543) is lowest.**

| Rank | Arm | best_val_loss |
|---:|---|---:|
| 1 | A07 | 4.2543 |
| 2 | **A08** | 4.2563 |
| 3 | A14 | 4.2586 |
| 4 | A06 | 4.2595 |
| 5 | A01 | 4.2602 |
| 6 | A11 | 4.2612 |
| 7 | A04 | 4.2619 |
| 8 | A05 | 4.2799 |

- The qualitative val-good / test-bad pattern for A08 stands, but “whole-set
  lowest” must be corrected to second-lowest. A05 on disk is 4.2799.
- Source: `both_metrics.json#best_val_loss` (a01, a04, a05, a06, a07, a08,
  a11, a14).

## Confirmed

### A1 — old four-variant PPL / Top-1 chain (confirmed; one last-digit slip)

| Variant | ID PPL | ID Δ vs basic | OOD PPL | OOD Δ vs basic | ID Top-1 |
|---|---:|---:|---:|---:|---:|
| basic | 80.7691 | 0.0000 | 89.5710 | 0.0000 | 0.2225 |
| attn | 77.4846 | −3.2846 | 84.3631 | −5.2079 | 0.2267 |
| copy | 78.4053 | −2.3638 | 82.5733 | −6.9977 | 0.2251 |
| both | 75.8610 | −4.9081 | 80.5277 | −9.0433 | 0.2275 |

- Deltas are against the basic baseline, not consecutive-step differences.
- The attn ID delta recomputes to −3.2846 (raw −3.2845640); the quoted
  −3.2845 is one last-digit off. All PPL and Top-1 levels match to four
  decimals.
- Source: `runs/2026-11-24-four-variant/results/comparison.json#<variant>.test_id.perplexity`,
  `.test_ood.perplexity`, `.test_id.top1`.

### A2 — old contract fields (confirmed, all match)

| Field | Expected | Observed | Match |
|---|---:|---:|---|
| seed | 42 | 42 | yes |
| embed_dim | 128 | 128 | yes |
| hidden_dim | 256 | 256 | yes |
| context_len | 32 | 32 | yes |
| vocab | 10,624 | 10,624 | yes |
| n_id | 122,650 | 122,650 | yes |
| n_ood | 325,122 | 325,122 | yes |

- Source: `comparison.json#<variant>.config`, `.test_id.n`, `.test_ood.n`;
  `data_stats.json#vocab_size`.

### A3 — old contract is not comparable to v2 (confirmed)

The old run and v2 differ on vocabulary, embedding width, corpus scale and
evaluation denominators:

| Contract | min_freq | embed_dim | vocab | Data | Test-ID n | Test-OOD n |
|---|---:|---:|---:|---|---:|---:|
| Old four-variant | 3 | 128 | 10,624 | 8 train books | 122,650 | 325,122 |
| v2 | 4 | 256 | 28,181 | 21-book subset | 824,923 | 554,203 |

- No old-vs-v2 PPL gap, Top-1 gap or rank comparison is admissible; the two
  must not be listed side by side or mixed by denominator.

### B4 — copy-OOV subset share (confirmed)

- Numerator: 552 `copy_oov` positions. Denominator: Family-A Test-ID n
  824,923.
- `f = 552 / 824,923 = 0.0006691534`, share **0.06692%** (0.0669% at four
  decimals).
- Excluded from the rank denominator: 1,216 first-32 prefix tokens
  (38 × 32) and 3,815 OOV targets kept in Family-A but dropped from the
  Family-C overall rank set. The 552 are a slice of those 3,815 OOV targets.
- Source: `both_metrics.json#copy_oov.n`, `#test_id.n`; `DENOMINATORS.md` §2.

### B6 — A14 vs A04 on the copy-OOV subset and overall (confirmed)

- Subset: A04 229.4990 → A14 235.6034, **+6.1045 PPL**; A14 is worse on the
  copy-OOV subset.
- Overall: A14−A04 ID **+0.4135** (90.4118 − 89.9983), OOD **+1.0937**
  (99.3417 − 98.2480).
- Direction confirmed: the seed-43 copy-context arm loses to the seed-43 base
  both on the target subset and overall.
- Source: `both_metrics.json#copy_oov.perplexity`, `#test_id.perplexity`,
  `#test_ood.perplexity`.

### C8 — seed pair A01 (s42) vs A04 (s43) (confirmed; one last-digit slip)

- ID: 89.9983 − 89.7428 = **+0.2555** (raw 0.2554875).
- OOD: 98.2480 − 98.6212 = **−0.3731** (raw −0.3731221); quoted −0.3732 is
  one last-digit off.
- The ID expression in the prompt (98.9983) is a typo for 89.9983.
- Only one seed pair exists in v2: it shows the seed shift moves base PPL by
  roughly +0.26 ID / 0.37 OOD, but with one pair no variance or confidence
  interval can be estimated.

### C9 — interlayer mirror deltas (confirmed)

- A07 − A01: ID **−0.7662** (88.9766 − 89.7428), OOD **−0.8132**
  (97.8080 − 98.6212).
- A08 − A04: ID **+0.7669** (90.7652 − 89.9983), OOD **+1.9710**
  (100.2190 − 98.2480).
- Mirror holds numerically: interlayer helps base on seed 42 but hurts base
  on seed 43. Two seed points only; this is a directional mirror, not a
  variance estimate.
- Source: `both_metrics.json#test_id.perplexity`, `#test_ood.perplexity`.
