# ARM_TREE — module-isolation arm tree

> 本表数据由逐臂出闸后回填，未出闸的行不填数；未跑的行一律标 `not run yet`（未跑，等出闸回填），不留空、不填估算值。
> 树序固定：basic0(untied) → basic1(tied) → 1.1.1 attention readout / 1.1.2 interlayer attn / 1.2 copy / 1.3 lemma×form。
> 差值口径：Δ = 本臂 − 父节点（Test-ID / Test-OOD ppl），四位小数位（小数位，非有效数字），负 = 更好。

## 1. Tree nodes

| Tree slot | Arm | Run dir / flags | params | best_val_loss | Test-ID ppl | ID top1 | ID top5 | Test-OOD ppl | OOD top1 | OOD top5 | Δ vs parent (ID / OOD) | Status | Source |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| basic0 256 untied | A19_untied256_basic_s42 | `a19-untied256-basic-s42`；`--variant basic`（无 tie）；best epoch 20 / early stop 24 | 15,509,525 | 4.3732 | 101.7670 | 0.2396 | 0.4714 | 109.2185 | 0.2327 | 0.4599 | — (root) | done | `results/basic_metrics.json#parameters; #best_val_loss; #test_id.perplexity; #test_id.top1; #test_id.top5; #test_id.n; #test_ood.perplexity; #test_ood.top1; #test_ood.top5; #test_ood.n`; `results/basic_history.json#epoch (best=20, early-stop=24)` |
| basic1 = basic0 + tie | A15_tied256_basic_s42 | `a15-tied256-basic-s42`；`--variant basic --tie-weights`；best epoch 14 / early stop 18 | 8,295,189 | 4.3363 | 98.0867 | 0.2351 | 0.4652 | 104.7935 | 0.2282 | 0.4549 | ID −3.6803 / OOD −4.4250 (Δ vs A19, parent; weight-tying effect on pure basic) | done | `results/basic_metrics.json#parameters; #best_val_loss; #test_id.perplexity; #test_id.top1; #test_id.top5; #test_id.n; #test_ood.perplexity; #test_ood.top1; #test_ood.top5; #test_ood.n`; `results/basic_history.json#epoch (best=14, early-stop=18)` |
| 1.1.1 attention readout | A16_tied256_attn_s42 | `a16-tied256-attn-s42`；`--variant attn --tie-weights`；best epoch 7 / early stop 11 | 9,150,741 | 4.2876 | 93.7410 | 0.2380 | 0.4703 | 101.4383 | 0.2307 | 0.4581 | ID −4.3457 / OOD −3.3552 (Δ vs A15, parent) | done | `results/attn_metrics.json#parameters; #best_val_loss; #test_id.perplexity; #test_id.top1; #test_id.top5; #test_id.n; #test_ood.perplexity; #test_ood.top1; #test_ood.top5; #test_ood.n`; `results/attn_history.json#epoch (best=7, early-stop=11)` |
| 1.1.2 interlayer attn | A18_tied256_interlyr_s42 | `a18-tied256-interlyr-s42`；`--variant basic --tie-weights --interlayer-attn`；best epoch 12；resumed from `epoch_04.pt` (pause_count=1)；preflight `interlayer_attn=true` | 8,426,262 | 4.3220 | 96.7401 | 0.2360 | 0.4675 | 105.2118 | 0.2278 | 0.4546 | ID −1.3466 / OOD +0.4183 (Δ vs A15, parent) | done | `results/basic_metrics.json#parameters; #best_val_loss; #test_id.perplexity; #test_id.top1; #test_id.top5; #test_id.n; #test_ood.perplexity; #test_ood.top1; #test_ood.top5; #test_ood.n; #config.interlayer_attn`; `results/basic_history.json#epoch (best=12, 16 epochs)` |
| 1.2 copy | A17_tied256_copy_s42 | `a17-tied256-copy-s42`；`--variant copy --tie-weights`；best epoch 13 / early stop 17；resumed from `epoch_01.pt` (pause_count=1) | 8,623,638 | 4.2991 | 93.5821 | 0.2401 | 0.4726 | 101.9954 | 0.2327 | 0.4602 | ID −4.5046 / OOD −2.7981 (Δ vs A15, parent) | done | `results/copy_metrics.json#parameters; #best_val_loss; #test_id.perplexity; #test_id.top1; #test_id.top5; #test_id.n; #test_ood.perplexity; #test_ood.top1; #test_ood.top5; #test_ood.n; #copy_diagnostics.mean_p_generate; #copy_diagnostics.mean_max_copy_attention; #copy_diagnostics.mean_copy_entropy`; `results/copy_history.json#epoch (best=13, early-stop=17)` |
| 1.3 lemma×form | A13_tied256_lemmaform_s42 | `a13-tied256-lemmaform-s42`（Colab T4 + Drive）；`--variant both --tie-weights --lemma-form`；best epoch 7 / early stop 11 | 15,008,684 | 4.2499 | 89.1939 | 0.2426 | 0.4779 | 98.2368 | 0.2334 | 0.4637 | ID −0.5489 ALL (WORD −3.5722) / OOD −0.3844 ALL (WORD −3.3873) vs A01 | done (Colab/Drive) | Colab T4 `both_metrics.json` & `both_history.json` synced to Drive (`runs/a13-tied256-lemmaform-s42/`) |

> 口径声明：1.1.1 / 1.1.2 / 1.2 三格只与父节点 A15 比；与 A01 的差是 basic1 格的信息，不能当作机制效应。

### A19 notes

- A19 is `variant=basic` untied (`use_attention=false`, `use_copy=false`, `tie_weights=false`); its metrics file is `results/basic_metrics.json`.
- Derived val ppl **79.2987** = exp(4.37322175); best epoch 20 / early stop 24 (`basic_history.json`, 24 epochs).
- Test-ID ALL ppl **101.7670** (WORD ppl **175.7732**), Test-OOD ALL ppl **109.2185** (WORD ppl **184.5138**).

### A15 notes

- A15 is `variant=basic` (attention readout and copy head both off); its metrics file is `results/basic_metrics.json`, not `both_metrics.json`.
- Derived val ppl **76.4228** = exp(4.33628133); vs parent A19 val ppl 79.2987: **−2.8759** (better); vs A01 val ppl 70.8240: **+5.5988** (worse).
- Weight-tying effect on pure `basic` (`A15 - A19`): Test-ID ALL **−3.6803** (WORD **−7.0909**), Test-OOD ALL **−4.4250** (WORD **−9.0465**), with **46.52%** fewer parameters (8,295,189 vs 15,509,525).
- Epoch training **75.3582** min (`basic_history.json#seconds` summed); wall **77.78** min; peak **82.5 ℃**.
- The isolation arm exposed a gate/backfill gap: the script hardcodes the `both` metrics filename; fixed separately in `arm_summary.py` and `status_snapshot.py`.

### A16 notes

- A16 is `variant=attn` with weight tying; its metrics file is `results/attn_metrics.json`, not `both_metrics.json`.
- Derived val ppl **72.7889** = exp(4.28756315); vs parent A15 val ppl 76.4228: **−3.6339** (better). ID **−4.3457** / OOD **−3.3552** vs A15; Δ signs: negative = better.
- Best epoch 7 / early stop 11 (`attn_history.json`, 11 epochs; E08–E11 four consecutive epochs without improvement).
- Epoch training **59.73** min; wall **62.58** min; peak **80.91 ℃** (mean **78.49 ℃**).

### A18 notes

- A18 is `variant=basic` with weight tying and interlayer attention; `use_attention=false`, `use_copy=false`, `interlayer_attn=true`; its metrics file is `results/basic_metrics.json`, not `both_metrics.json`.
- Derived val ppl **75.3363** = exp(4.32196178); val loss Δ vs A15's 4.3363: **−0.0143** (better). ID **−1.3466** / OOD **+0.4183** vs parent A15; Δ signs: negative = better.
- This is the first **direction-inconsistent** arm of this round: interlayer attention wins slightly on Test-ID (−1.3466 ppl) and loses slightly on Test-OOD (+0.4183 ppl), magnitudes on the order of 1.3 ppl / 0.4 ppl respectively. On this evidence it **can neither be written up as "interlayer attention gives a positive benefit" nor as "completely ineffective"**; the correct statement is "a slight benefit on this seed's ID distribution, a slight cost on the OOD distribution, opposite in direction and smaller in magnitude than the 4.3–4.5 ppl scale of A16/A17".
- When judging this kind of opposite-direction arm, do not read a single-point Δ sign in isolation: check whether the two sides share a sign and whether the magnitude exceeds seed noise. The A04/A08 same-seed pair in this repo gives the noise reference ID +0.7669 / OOD +1.9710. A18's −1.3466 / +0.4183 are opposite in sign: the ID side is slightly above noise, the OOD side is within noise; the conclusion can only be "direction-inconsistent, cannot be judged a positive benefit".
- Best epoch 12; history 16 epochs; resumed from `epoch_04.pt` after the earlier clean pause (pause_count=1); final exit 0, clock released.

### A17 notes

- A17 is `variant=copy` with weight tying; its metrics file is `results/copy_metrics.json`, not `both_metrics.json`.
- Derived val ppl **73.6324** = exp(4.29908570); `best_val_loss` Δ vs A15: **−0.0372** (better). ID **−4.5046** / OOD **−2.7981** vs parent A15; Δ signs: negative = better.
- Copy diagnostics: `mean_p_generate` **0.8726**, `mean_max_copy_attention` **0.4923**, `mean_copy_entropy` **1.5737**; reference uniform 1/32 ≈ 0.0313, so the copy channel has not collapsed.
- Best epoch 13 / early stop 17 (`copy_history.json`, 17 epochs); resumed from `epoch_01.pt` (pause_count=1). Epoch training **80.9332** min.

### Readout × copy additivity (Test-ID ppl, vs A15)

- A16 (readout) ID Δ **−4.3457**; A17 (copy) ID Δ **−4.5046**; additive sum of magnitudes **8.8503**.
- Measured A15 → A01 combined margin **8.3439** (A01 is `both`: readout + copy on).
- Overlap **0.5064** = 8.8503 − 8.3439; **5.72%** of the additive sum → mostly additive, mildly sub-additive.
- On v2, copy alone measures ID **−4.5046**, same order as readout's −4.3457 and slightly larger; this is positive evidence against the earlier "copy is useless" call. That earlier call came from the non-separable `variant=both` setup.

### 1.3 lemma×form (A13) — done on Google Colab (synced to Drive)

- v5 lemma map passed the gate: failure tokens 39,940 / inflectable tokens 3,396,987 = **0.0118** ≤ threshold **0.0200** (`gate.passed = true`; `runs/2026-12-06-lemma-map-v5/coverage.json#gate`, recorded in `LEMMA_MAP_V5.md`).
- Attempt-01 exited `1` at epoch 0 on Windows (`WindowsPath` JSON bug, fixed via `jsonable()`).
- Attempt-02 completed cleanly on Google Colab T4: **11 epochs** (best epoch **7**, `best_val_loss` **4.2499**, `val_ppl` **70.1011**, `val_word_ppl` **112.0821**); post-training `evaluate_copy_oov` 8-tuple unpacking bug fixed in `code/nwlm/evaluation.py:265` and evaluated directly on saved `both.pt`.
- Verified results (`Test-ID n=824,923` / `Test-OOD n=554,203`): Test-ID ALL **89.1939** (`Top-1 0.2426` / `Top-5 0.4779`), WORD **148.1686** (**−3.5722** vs A01); Test-OOD ALL **98.2368** (`Top-1 0.2334` / `Top-5 0.4637`), WORD **159.8970** (**−3.3873** vs A01). `copy_oov` (n=552): PPL **429.5040**, Top-1 **0.0562**, Top-5 **0.1902**.

### Phase-2 Cloud Scaling (Google Colab, synced to Drive)

- **`A20_tied256_fullcorpus_s42`** (done): Full 38-book pool (`6,608,982` train tokens), identical tied 256 `both` architecture to A01 (**9,479,190** params); **12 epochs** (best epoch **8**, `best_val_loss` **4.2399**, `val_ppl` **69.3976**). Test-ID ALL **71.0576** (`WORD 116.5182`, `Top-1 0.2527`, `Top-5 0.4907`); Test-OOD ALL **85.1520** (`WORD 139.1804`, `Top-1 0.2427`, `Top-5 0.4746`); `copy_oov` (n=552) PPL **328.6315** (`Top-1 0.1359`, `Top-5 0.2138`). Cross-book Test-OOD WORD PPL drops **−24.1039 (−14.76%)** vs half-corpus A01 with zero extra parameters.
- **`A21_tied512_fullcorpus_openvocab_v2_s42`** (done): Full 38-book pool + 512-dim + `lr=4e-4` cosine LR + dropout 0.35 + `--optimizer-param-groups` + `--open-vocab-copy` (**23,386,646** params); **12 epochs** (best epoch **9**, `best_val_loss` **4.0909**, `val_ppl` **59.7949**). Test-ID ALL **61.3958** (`WORD 99.2023`, `Top-1 0.2670`, `Top-5 0.5132`); Test-OOD ALL **76.6930** (`WORD 124.0513`, `Top-1 0.2541`, `Top-5 0.4923`); `copy_oov` (n=552) PPL **193.6789** (`Top-1 0.1304`, `Top-5 0.2609`). Cuts Test-OOD WORD PPL by **−15.1291 (−10.87%)** vs `A20` and **−39.2330 (−24.03%)** vs `A01`, and cuts `copy_oov` PPL by **−41.07%** vs `A20`. *(Supersedes attempt-01 `a21-tied512-fullcorpus-openvocab-s42` with `lr=1e-3`, which diverged at epoch 2 (`val_ppl 94.4781 → 124.5698`).)*

## 2. Appendix: both + third pathway (not tree nodes)

> A07 / A08 are `both` (copy head + readout both on) with an interlayer pathway added on top. They are **not** the 1.1.2 node of this tree and must **not** be compared directly against basic1. Figures below are copied from the shipped `both_metrics.json`.

| Arm | Run dir / flags | params | best_val_loss | Test-ID ppl | ID top1 | ID top5 | Test-OOD ppl | OOD top1 | OOD top5 | Δ vs same-seed baseline (ID / OOD) | Status | Source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| A07 | `a07-tied256-interlyr-s42`；`--variant both --interlayer-attn`（seed 42） | 9,610,263 | 4.2543 | 88.9766 | 0.2423 | 0.4770 | 97.8080 | 0.2343 | 0.4635 | −0.7662 / −0.8132 (vs A01) | done | `runs/2026-12-03-corpus-v2/a07-tied256-interlyr-s42/results/both_metrics.json#parameters; #best_val_loss; #test_id.perplexity; #test_id.top1; #test_id.top5; #test_ood.perplexity; #test_ood.top1; #test_ood.top5` |
| A08 | `a08-tied256-interlyr-s43`；`--variant both --interlayer-attn`（seed 43） | 9,610,263 | 4.2563 | 90.7652 | 0.2416 | 0.4769 | 100.2190 | 0.2325 | 0.4627 | +0.7669 / +1.9710 (vs A04) | done | `runs/2026-12-03-corpus-v2/a08-tied256-interlyr-s43/results/both_metrics.json#parameters; #best_val_loss; #test_id.perplexity; #test_id.top1; #test_id.top5; #test_ood.perplexity; #test_ood.top1; #test_ood.top5` |

## 3. Denominators

- Test-ID eval denominator `n = 824,923`; exclusions: 1,216 head-window positions (38 segments × 32) + 3,815 OOV targets.
- Test-OOD eval denominator `n = 554,203`.
- Rank-table counts (Family C) and raw token counts (Family B) are separate position sets; the three families are not mixed. See `runs/DENOMINATORS.md`.
