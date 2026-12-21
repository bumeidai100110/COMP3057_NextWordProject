# TRAINING_SCHEDULE.md

> Scope: wall-clock schedule for the architecture + token-ladder arms, with an
> independent recompute of throughput and total hours. This document starts no
> training, locks no clock, and changes no checkpoint, metric or state record.
> Read-only evidence was taken from `state/` and `runs/`; only this report file
> is written. All numeric results below are carried to four decimals unless a
> source value is quoted verbatim.
>
> **口径提示（v2 之后）**：本日程基于旧 token 阶梯（4.5M / 6.2M / 8.1M /
> 11.0M）与 A2/A3/A4 架构臂；现行 v2 队列与每臂半库预算（4,245,162 token）
> 以 `report/TRAINING_PLAN_V2.md` §8 为准。文中 4.5M / 6.2M 等档位与臂归属仅
> 作旧计划历史；锁频现行固定 1900 MHz（见 §5.1 注）。

## 1. Throughput basis and recomputed epoch times

### 1.1 Basis

- Supplied measured benchmark: **11.81 ms per batch**, **128 tokens per batch**.
- Validated against disk: the 6.2M arm completed epoch 06 in 9 min 46 s
  (586.0000 s) over 49,614 logged batches, i.e. **11.8112 ms/batch**
  (`runs/2026-12-02-token-ladder/arm-6200k/training-attempt01.log`). The
  supplied 11.81 ms figure matches the observed rate.
- Real stream token counts (PROTO-11 selection report,
  `runs/2026-12-02-token-ladder/selection_report.md` §4.1):

| Stream | Actual train tokens |
|---|---:|
| 4.5M | 4,626,029 |
| 6.2M | 6,351,770 |
| 8.1M | 8,263,030 |
| 11.0M | 10,784,264 |

- Batch count is computed as `tokens / 128` (raw, unrounded). The disk loader
  drops the final partial batch: for the 6.2M stream the logged count is
  49,614 batches versus 49,623.2031 from the raw division, a 9.2031-batch
  remainder. Recomputed times below use the raw division; the disk-observed
  6.2M epoch time is quoted alongside as a check.

### 1.2 Recompute versus supplied estimate

| Stream | Tokens | Batches (tokens/128) | Min/epoch recompute | Min/epoch supplied | 30-epoch h recompute | 30-epoch h supplied |
|---|---:|---:|---:|---:|---:|---:|
| 4.5M | 4,626,029 | 36,140.8516 | 7.1137 | 6.9000 | 3.5568 | 3.4500 |
| 6.2M | 6,351,770 | 49,623.2031 (disk 49,614.0000) | 9.7675 (disk 9.7657; log 9.7667) | 9.8000 | 4.8838 | 4.8800 |
| 8.1M | 8,263,030 | 64,554.9219 | 12.7066 | 12.7000 | 6.3533 | 6.3500 |
| 11.0M | 10,784,264 | 84,252.0625 | 16.5836 | 16.6000 | 8.2918 | 8.2900 |

Continuation arm (6.2M, epochs 7→30 = 24 epochs): recompute
`9.7675 × 24 / 60 = 3.9070 h`; supplied 3.9000 h.

### 1.3 Where the supplied numbers differ, and why

- **6.2M / 8.1M / 11.0M match within rounding.** Recomputed and supplied
  per-epoch minutes differ by at most 0.0325 min; per-arm hours differ by at
  most 0.0038 h.
- **4.5M is the only material gap.** Supplied 6.9000 min/epoch implies
  ≈35,055.0000 batches, i.e. ≈4,487,040 tokens — the rounded 4.5M budget —
  rather than the actual 4,626,029-token stream (+2.8006% over budget per
  PROTO-11). Recomputed epoch time is 7.1137 min, and the 30-epoch arm is
  3.5568 h instead of 3.4500 h, a per-arm gap of **0.1068 h** (≈6.4110 min).
  Across the seven 4.5M arms in the schedule this accumulates to **0.7479 h**
  of train time not carried by the supplied estimate.
- The schedule table's 3.6000 h per 4.5M arm is a conservative round-up of
  the supplied 3.4500 h; the recomputed 3.5568 h sits between the two.
- Separate prior estimate (PROTO-11 §4.1) used 1.6000 min/epoch/1M tokens
  anchored on TRAIN-27 (1.5316), giving 7.4016 / 10.1628 / 13.2208 /
  17.2548 min/epoch. That estimate is more conservative than the 11.81 ms
  basis; the schedule below follows the 11.81 ms basis per the supplied brief.

## 2. Total hours reconciliation

### 2.1 Train-time sum, three bookkeeping bases

Ten training arms (rows 1–10); row 11 is the evaluation/report buffer.

| Basis | 4.5M arms ×7 | 6.2M continuation (24 ep) | 8.1M arm | 11.0M arm | Train total |
|---|---:|---:|---:|---:|---:|
| Recomputed (this doc) | 7 × 3.5568 = 24.8976 | 3.9070 | 6.3533 | 8.2918 | **43.4500 h** |
| Schedule-table rounded hours | 7 × 3.6000 = 25.2000 | 3.9000 | 6.4000 | 8.3000 | **43.8000 h** |
| Supplied unrounded arm hours | 7 × 3.4500 = 24.1500 | 3.9040 | 6.3500 | 8.2900 | **42.6940 h** |

### 2.2 Evaluation charge

Each training arm carries one post-training evaluation at **0.1700 h**. The
number of charged evals is ambiguous in the supplied brief, so the scenarios
below are listed explicitly; no number has been adjusted to match a target
total.

| Scenario | Train basis | Eval count | Eval hours | Total |
|---|---:|---:|---:|---:|
| Recomputed train, 10 evals (one per training arm) | 43.4500 | 10 | 1.7000 | **45.1500 h** |
| Recomputed train, 11 evals (buffer row also charged) | 43.4500 | 11 | 1.8700 | **45.3200 h** |
| Table-rounded train, 10 evals | 43.8000 | 10 | 1.7000 | **45.5000 h** |
| Table-rounded train, 11 evals | 43.8000 | 11 | 1.8700 | **45.6700 h** |
| Supplied train, 9 evals | 42.6940 | 9 | 1.5300 | **44.2240 h** |
| Supplied train, 10 evals | 42.6940 | 10 | 1.7000 | **44.3940 h** |
| Supplied train, 11 evals | 42.6940 | 11 | 1.8700 | **44.5640 h** |

### 2.3 Reconciliation against the supplied 44.2 h and the ≈45.7 h rough sum

- The rough **45.7 h** reproduces cleanly as **45.6700 h**: table-rounded
  train 43.8000 h plus 11 × 0.1700 h eval. That framing charges an eval to all
  eleven rows including the buffer row.
- The supplied **44.2 h** is closest to **44.2240 h**: supplied unrounded
  train 42.6940 h plus 9 evals (1.5300 h). It cannot be reproduced exactly
  from the supplied numbers without knowing two choices the brief does not
  state: (a) which train-hour basis was used, and (b) how many arms were
  charged the 0.1700 h eval.
- Gap between 45.6700 h and 44.2240 h = **1.4460 h**, decomposed as:
  - Train side: 43.8000 − 42.6940 = **1.1060 h** (rounding arm hours up to
    the schedule table's 3.6 / 6.4 / 8.3 values);
  - Eval side: 1.8700 − 1.5300 = **0.3400 h** (two fewer evals counted,
    2 × 0.1700 h).
- The 44.2 h figure is **not** carried into the schedule as a verified total.
  The defensible range on the recomputed basis is **45.1500–45.3200 h**
  (10 or 11 evals); on the table-rounded basis **45.5000–45.6700 h**.
- Not included in any total above: inter-arm cooldown (§5.2), setup/data-load
  overhead, and any retry after an external kill (D-0026 / D-0031 resume
  semantics).

### 2.4 Daily load

- Window: 12-03 → 12-09, seven days; at most two arms per day.
- Train-only load: 43.4500 / 7 = **6.2071 h/day**; recomputed total with 11
  evals: 45.3200 / 7 = **6.4743 h/day**. The supplied 44.2 h over seven days
  implies 6.3143 h/day.
- Ten training arms fit the ten two-per-day slots; row 11 is the buffer day
  and absorbs overtime.

## 3. Schedule

Order, dates and gates are fixed by the brief and are not reordered here.
Arm labels follow the brief; provenance mapping to the D-0035 architecture
ladder is in §7.

| # | Date | Arm | Corpus | Epochs | Arm time | Gate |
|---|---|---|---|---:|---:|---|
| 1 | 12-03 | C0 `untied@256` | 4.5M | 30 | 3.6000 h | — |
| 2 | 12-03 | C1 `tied@256` (corrected init) | 4.5M | 30 | 3.6000 h | G-A |
| 3 | 12-04 | A2 `awd@128` | 4.5M | 30 | 3.6000 h | — |
| 4 | 12-04 | A3 `tied@256+awd` | 4.5M | 30 | 3.6000 h | G-B |
| 5 | 12-05 | A4 `doc@128` | 4.5M | 30 | 3.6000 h | — |
| 6 | 12-05 | 6.2M arm continuation (epoch 7→30) | 6.2M | 24 | 3.9000 h | G-C |
| 7 | 12-06 | 8.1M arm (same architecture) | 8.1M | 30 | 6.4000 h | Condition: G-C passes |
| 8 | 12-06 | Winning architecture, seed 43 rerun | 4.5M | 30 | 3.6000 h | — |
| 9 | 12-07 | 11.0M arm | 11.0M | 30 | 8.3000 h | Condition: 8.1M still improves |
| 10 | 12-08 | Winning architecture, seed 44 rerun | 4.5M | 30 | 3.6000 h | — |
| 11 | 12-09 | Full evaluation + metric suite + report closure | — | — | Buffer | — |

Recomputed arm times for the same rows: 4.5M arms 3.5568 h each; 6.2M
continuation 3.9070 h; 8.1M 6.3533 h; 11.0M 8.2918 h.

## 4. Gate definitions

### 4.1 G-A (evening 12-03): same-width tying control, C0 vs C1

Comparators: C0 `untied@256` against C1 `tied@256`, identical width and
configuration apart from the shared matrix and its corrected initialization.

- **If C1 is still worse than C0:** tying is harmful under the equal-width
  condition. The experiment abandons tying; no later arm in this schedule
  carries `--tie-weights`.
- **If C1 ≈ C0 and both are worse than the 4.5M untied@128 baseline**
  (TRAIN-25 comparator, 5,900,289 parameters; val 4.153428559802993,
  Test-ID word PPL 100.5940): the lesion is the **widened embedding**, not
  tying.
- **A1 disposition:** A1 is retired and is not retrained as-is. It is
  replaced by C1 (same architecture, correct initialization, retained
  snapshot). The ledger marks A1 `UNRETAINED → SUPERSEDED by C1`.

### 4.2 G-B (evening 12-04): architecture winner for the corpus ladder

- Compare A2 / A3 / A4 on **best validation loss**; the winner is the
  architecture carried into the subsequent corpus-budget arms (rows 7, 9 and
  the seed replicates).
- Sequencing note: row 5 (A4) completes on 12-05, so the provisional A2/A3
  read on 12-04 evening is confirmed only once A4 reports; the three-way
  winner is not finalized before A4's validation number is in.

### 4.3 G-C (evening 12-05): token-ladder continue / stop

- Comparator: 6.2M arm versus the 4.5M arm, same architecture.
- **Δval < 1%:** stop the token ladder; delete rows 7 and 9. Supplied saving:
  14.7000 h; recomputed saving 6.3533 + 8.2918 = **14.6451 h**.
- **Δval ≥ 1%:** continue to the 8.1M arm (row 7). Row 9 (11.0M) proceeds
  only if the 8.1M result still improves over 6.2M.

## 5. Run discipline

### 5.1 Per-arm hardware sequence (D-0017, D-0025)

1. Launch gate: temperature must be **strictly below 70 °C**. A reading of
   exactly 70 °C does **not** pass. Cooldown retry 60 s; cooldown timeout
   60 min; fail closed (exit 125, no child started) on invalid readings or
   timeout.
2. After the gate passes, lock the SM clock: `nvidia-smi -lgc 1900,1900`. The
   1900 MHz value is the standing training setting; no per-run negotiation.
   (The 1950 MHz trial measured cooler — peak 83.0 °C, mean 79.12 °C — but the
   operator decided to fix 1900 MHz; see `TRAINING_PLAN_V2.md` §13.5.)
3. Run the child under the thermal wrapper at 10-second in-run sampling.
   In-run stop line: warn 78 °C, crit 85 °C, 3 consecutive strikes or 3-of-6
   sliding-window hits; evaluation grace 900 s. Recorded as a thermal event,
   not a failed training.
4. Release the lock immediately after the child exits, in the wrapper
   `finally` block: `nvidia-smi -rgc`. A run that ends with the clock still
   fixed is a discipline failure. The release must run on non-zero child
   exit too.
5. Runs execute one at a time; concurrency is not used to save wall-clock
   (D-0017: two concurrent runs stretched an epoch from 1m32s to
   2m08s–2m30s).

### 5.2 Inter-arm and daily rules

- Reserve a **10-minute cooldown** between adjacent arms for the GPU to
  return to the idle band before the next gate. Nine inter-arm gaps across
  the ten training arms amount to **1.5000 h** of overhead, excluded from the
  §2 totals.
- At most **two arms per day**. If an arm overruns, the next arm slips; the
  row 11 buffer day absorbs the slip and must not be preempted.
- Resume after an external kill follows D-0031: per-epoch `epoch_<nn>.pt`
  snapshots, `--resume` continues at epoch+1. Under the default cuDNN
  backend a resumed leg is a continuation, not a bit-identical reproduction;
  the ledger records how many resumes happened and which epoch each
  continued from.

## 6. Row 6 checkpoint correction (verified against disk)

**Disk truth** — `runs/2026-12-02-token-ladder/arm-6200k/checkpoints/`:

- Present snapshots: `epoch_01.pt`, `epoch_02.pt`, `epoch_03.pt`,
  `epoch_04.pt`, `epoch_05.pt`, `epoch_06.pt`.
- No `epoch_07.pt` exists.
- `training-attempt01.log`: epoch 06 completed and logged
  (`Epoch 06/30 | train 4.1890 | val 4.2142 | val ppl 67.64 | word ppl
  106.23 | 9m 46s`), then epoch 07 started and was killed early.
- `training-attempt03.log`: epoch 07 reached batch 25,400/49,614 before the
  kill; no end-of-epoch snapshot was written (snapshots are written at the
  end of each epoch per D-0031).

**Correction (per disk state):** the continuation resumes from
**`epoch_06.pt`** and trains epochs 7→30 (24 epochs). The epoch range in row 6
is correct, but the arm must **not** be recorded as resuming from an
`epoch_07.pt` checkpoint. This is a disk-state correction, not a schedule
change: row 6 keeps its 24-epoch, 3.9000 h estimate (recompute 3.9070 h).

Separate arm, do not confuse: `runs/2026-12-02-arch-a2-awd-only/` holds
`epoch_01.pt` … `epoch_07.pt` and resumes from `epoch_07.pt` per D-0035;
that is the A2 architecture arm, not the 6.2M token-ladder arm.

## 7. Consistency and conflicts with existing decisions

| Topic | Existing decision | Schedule statement | Status |
|---|---|---|---|
| Launch temperature gate | D-0025 (supersedes D-0023): strictly below 70 °C; equality fails; 60 s retry, 60 min timeout | §5.1 gate `<70 °C` | **Consistent.** |
| SM clock lock / release | D-0017 (2026-11-28 record) originally fixed 1950 MHz; the v2 standing setting is `nvidia-smi -lgc 1900,1900`, `-rgc` release in `finally`; crit 85 °C / 3 strikes or 3-of-6 window; 10 s sampling; serial runs | §5.1 steps 2–5 | **Consistent with v2**; D-0017's 1950 MHz line is the historical record, superseded by the 1900 MHz standing lock. |
| Resume after kill | D-0031: per-epoch snapshots, `--resume` at epoch+1; cuDNN resumed leg is a continuation; ledger records resume count and epoch | §5.2 and §6 | **Consistent.** |
| 10-minute inter-arm cooldown | D-0017 / D-0025 specify the 60 s retry interval and 60 min timeout inside one launch; no explicit inter-arm rest duration is fixed by a decision | §5.2 adds a 10-minute rest between arms | **Schedule addition, no contradiction.** The fail-closed gate still governs each next launch; the 10-minute figure is an operational buffer, not a decision override. |
| "Stop at 20 books" verdict | D-0032 (active): TRAIN-27 40-book arm fails two of three conditions against TRAIN-25; the 20-book arm stays arm of record under the old book-count scheme | Rows 6/7/9 probe a new token-budget ladder (PROTO-11 selections), gated by G-C | **Scope overlap, not a direct contradiction.** D-0032's verdict must not be cited as pre-approving the 8.1M / 11.0M arms; those proceed only on the G-C and row-9 conditions. |
| Architecture arm mapping | D-0035 2×2 redesign: A2 = tying off + AWD on, embed 128, 5,900,289 params; A3 = tying on + AWD on; A4 = DOC on the better branch; A1 FAIL vs TRAIN-25 | Rows 3/4/5: A2 `awd@128`, A3 `tied@256+awd`, A4 `doc@128`; C0/C1 are new same-width controls not present in D-0035 | **Consistent**, with C0/C1 added after D-0035. C1 is the A1 replacement per G-A. |
| Seed replicates | STATE.md: TRAIN-14 / TRAIN-15 ran seeds 43 / 44 on the old 20-book `both` arm | Rows 8/10 are fresh replicates of the winning architecture on the 4.5M selection | **Not a resume** of the old seed directories; new run ids, new evidence dirs. |
| Token counts | PROTO-11 §4.1: 4,626,029 / 6,351,770 / 8,263,030 / 10,784,264 | §1.1 table | **Consistent.** |

## 8. Assumptions and open items

1. The 11.81 ms/batch benchmark is assumed to hold across all four streams
   and all architecture variants (AWD weight-drop, DOC mixture, copy head).
   Architecture-side overhead is not priced in; if AWD/DOC arms run slower per
   batch, their arm times rise above the recomputed values.
2. Eval count per arm is recorded as an assumption in §2.2; the final ledger
   should state explicitly how many 0.1700 h evaluations were charged.
3. No retry after an external kill is priced (D-0026 routes R1–R4 remain
   unimplemented per that decision). A killed arm repeats from its last
   per-epoch snapshot; the lost work is bounded to one epoch, but wall-clock
   slips into the row 11 buffer.
4. Recomputed times use raw `tokens / 128` batch counts; the loader's dropped
   final partial batch (observed 9.2031 batches on 6.2M) slightly
   overstates the epoch time.
