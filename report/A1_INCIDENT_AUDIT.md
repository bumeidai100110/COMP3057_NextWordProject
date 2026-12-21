> **[PRE-V2 HISTORICAL - VOID]** This document predates the v2 corpus contract (manifest_v2.json / vocab_mf4.json / half_4245162_seed42.json). Every number below (V=10,624, 31-book pool, 4,626,029 / 8,490,323 tokens, 20/31/40-book arms, A1 tie) is superseded and must not enter any conclusion table. Current contract: 40 books = 38 train + 2 test, train 8,261,242 / test 554,267 / total 8,815,509, V=28,181 (mf=4), half-corpus budget 4,245,162, untied 16,693,526 / tied 9,479,190. Archive: archive/2026-12-03-pre-v2/.

# A1 Incident & Code Provenance Audit — Integrated Report

- Audit date: 2026-12-02 (Asia/Hong_Kong, UTC+08:00)
- Repository root: `D:\Desktop\作业\COMP3057\3057Project`; git HEAD `93998d6`; read-only pass: no training launched, no GPU lock/clock write, no commit, no push, no lease forced.
- Interpreter: `D:\Anything\python\python.exe` (Python 3.13.0, torch 2.7.1+cu118, CUDA 11.8, cuDNN 90100).
- This document integrates five source artifacts (§11). It is a single readable audit, not a bound copy; per-run detail stays in the sources.

---

## 0. Executive summary

1. **The A1 tying arm is not evidence for any tying conclusion.** Its Test-ID word-target PPL is 105.5931 versus the untied 20-book baseline 100.5940 (+4.9696%); all-token PPL 67.1070 versus 63.5699. The code version that produced these numbers is unrecoverable, so the numbers are historical context only.
2. **The +4.9696% cannot be attributed to tying alone.** The A1–baseline comparison bundles four unisolated factors: the tying mechanism, the silent embedding widening 128→256, a 27.7174× initial logit-scale inflation on the tied side, and a data-arm difference of 23 versus 20 extra books.
3. **The initialization defect was measured on real weights, not hand-computed.** The tied shared matrix inherits `nn.Embedding` N(0,1); measured logit-std ratio tied/untied is 27.7174× (weight-element std 27.7147×, max-abs 29.6991×). At step 0 the tied head already puts mean max softmax probability 0.798002 on a near-random word, entropy 0.579017 nats versus untied 9.105783 nats (uniform reference 9.270871) — an approximate one-hot initial distribution.
4. **Code audit: four FAIL / PARTIAL FAIL, one BLOCKED.** FAIL: #1 initialization, #2 config recording. PARTIAL FAIL: #3 optimizer parameter groups / weight decay, #6 NT-ASGD averaging scope. BLOCKED: #8 whether WeightDrop forces a cuDNN→native backend fallback (needs a GPU profiler pass). The remaining seven items pass. The local suite is 48 passed; the equivalence-regression test is written but not yet run.
5. **Retention sweep over 33 runs: 0 VERIFIED, 21 BACKFILLABLE, 12 UNRETAINED.** Among the unretained runs only A1 supports a recorded conclusion; the other 11 are killed, cancelled, partial, or forensic arms with no cited number. A1 is superseded by the planned C1 arm and must **not** be retrained as-is.
6. **No controlled tying result transfers to our regime.** The classic tying positives were reported on same-width, pure-softmax, small-corpus, small-initialization setups; ours deviates on embedding width, init scale, copy-mixed output, and data scale. Merity et al. 2018's own full-sized-embedding ablation shows widening the embedding hurts on small corpora (PTB test 57.3→65.6, WT2 65.8→68.9) while both arms remain tied.
7. **TRAIN-32 died by external whole-tree teardown, not a training crash.** Its `wrapper.err.log` is 0 bytes, there is no WER dump and no Application Error / Kernel-Power / nvlddmkm event in the 21:25–21:40 window, the thermal wrapper never reached its `finally`, and the supervisor reports exit 125. The A1 GPU-sharing exclusion rests on process snapshots, aggregate telemetry and throughput self-consistency only; the 1,304 per-sample utilization/memory sequences were never persisted.
8. **Gate discipline.** Until the audit fixes are in place, the C0/C1/C2 controls run under retained `code_snapshot/` manifests, and the g0 provenance gate passes, no document in this repository may state a tying-positive or tying-negative conclusion.

---

## 1. Incident timeline

Process tree under every detached launcher: supervisor PowerShell → `keep_awake.py` → thermal wrapper `gpu_thermal_log.py` → `code\train.py`. Evidence tags: `[mtime]` filesystem mtime, `[log]` process-written log/JSON field, `[snapshot]` orchestration-trajectory record (repository file later overwritten), `[event]` Windows event log, `[brief]` task-supplied fact.

| Time (2026-12-02) | Event | Initiator | PIDs | Evidence file | Reproducibility |
|---|---|---|---|---|---|
| 14:16:09 | 6.2M ladder arm lands `epoch_05.pt`; `epoch_06.pt` at 14:25:55 is its last snapshot | Session S1 (TRAIN-29, seat `s_000X71CPuTj`) | supervisor 38964; keep-awake 41844; wrapper 41156; train 24840 | `runs/2026-12-02-token-ladder/arm-6200k/checkpoints/epoch_05.pt`; `training-attempt01.log`; `runs/tests/logs/TRAIN-29-attempt01.txt` L25–26 | Reproducible: checkpoint mtime and guardian log epoch rows cross-check both ways |
| 14:26:04 – 14:32:40 | Three `AttachConsole` + `CTRL_C_EVENT` interruptions against the S1 tree; exit 125 after first, chain breaks after third | Session S2 (seat `s_000XvjKCsUf` / T-0024), via `C:\comp3057cc\run.ps1` → `console_control.py` | Targets: wrapper 41156 / train 24840; wrapper 16816 / train 29024; wrapper 40040 / train 41464; supervisor 38964; keep-awake 41844 | `C:\comp3057cc\stop1.json`, `stop2.json`, `stop_wrapper.json`, `stop_super.json`, `stop_ka.json`; `TRAIN-29-attempt01.txt` L27–46 | Partially reproducible: signal outcomes and exit facts check against JSON + guardian log; the console-attach action itself cannot be replayed |
| 14:49:25 → 18:27:56 | A1 tying arm launches; 30 epochs continuous; `epoch_30.pt` 18:26:52, `both.pt` 18:27:56, supervisor exit 18:28:02 | Session S2 (TRAIN-30), `arch_arm.ps1 --variant both --tie-weights` | supervisor 38172; keep-awake 33004; wrapper 14060; train 31868 | `runs/2026-12-02-arch-a1-tie/launch.pid.json`; `thermal/thermal-attempt01.json`; `checkpoints/both.pt`; `both_history.json`; `runs/tests/logs/TRAIN-30.txt` | Process timing reproducible; **code version not reproducible** (§2). `both.pt` sha256 `2885e54414bb9f479656f8424834e6bdf88b4a28ee303d0a3233557d2a3b933b` |
| 18:28 | S2 tree exits without releasing `runs.lock` / `state.lock`; holder `s_000XvjKCsUf / T-0024` | Session S2 process tree | Same A1 tree, supervisor 38172 | Current lock files `state/locks/runs.lock`, `state.lock` (overwritten 20:34:17); `[snapshot]` 18:33:17; `TRAIN-29-attempt01.txt` L50 | Needs a rerun to confirm: the 18:28 lock content is gone; `state.lock` state at that moment has no snapshot |
| 18:33:35 | First A2 tying+AWD arm crashes ~25 s after launch; traceback `RuntimeError: Trying to backward through the graph a second time` | Session S2 (TRAIN-31 first segment) | Supervisor PID unrecoverable (overwritten at 19:37:54) | `runs/2026-12-02-arch-a2-awd/training.log`; 0-byte `wrapper.err.log`; `ABORTED.md`; `runs/tests/logs/TRAIN-31.txt`; traceback survives only as `[snapshot]` | Partially reproducible: crash time and exit fact cross-check; root cause cannot be independently verified in-repo |
| 19:37:54 → 20:13:08 | A2 rerun completes 4 epochs, stops mid epoch 05; "20:32 user pause" has no repository record | Session S2 (TRAIN-31 rerun segment) | supervisor 38316; keep-awake 35492 | `arch-a2-awd/launch.pid.json`; `epoch_01.pt`–`epoch_04.pt`; `training.log`; `supervisor.exit.txt`; `TRAIN-31.txt` | Process lifetime/exit reproducible; the 20:32 pause point is not evidenced |
| 20:35:32 → 21:35:57 | A2-awd-only arm reaches epoch 8 batch 28,400/36,134, then the whole detached subtree disappears; external teardown, not a model crash | Session S2 (TRAIN-32) | supervisor 10788; keep-awake 42444; train 41844 | `arch-a2-awd-only/launch.pid.json`; `epoch_01.pt`–`epoch_07.pt`; `training.log`; `supervisor.exit.txt`; `PARTIAL.md`; `TRAIN-32.txt`, `TRAIN-32-teardown.txt` | Partially reproducible: survival to ~21:35:49 supported by checkpoint/heartbeat/exit chain; the "20:40 pause" conflicts with file evidence and needs session-side records |

Event-log cross-check: 14:20–14:35 and 20:05–20:15 windows carry no Python/application error; the only WER/Application Error entries across 13:00–22:00 are the ROG LightingService (`0xc0000374`) and MoUpdateOrchestrator/.NET profiler noise. No `train.py` / `python.exe` crash record exists.

---

## 2. Code-version verdict: (a) and (b) kept separate

A1 window: directory created 14:47:50 `[brief]` → `both.pt` written 18:27:56 `[mtime]`; process exited 18:28:02 `[mtime]`.

**(a) Was code rewritten inside the run window? — No in-window rewrite observed; the artifacts come from a single version.** Recorded source mtimes: `train.py` 14:39:00, `training.py` 14:45:44, `config.py` 14:45:56, `models.py` 18:35:20. None falls inside 14:47:50–18:27:56. The thermal record shows `exit_code 0` over 1,304 consecutive samples; `both_history.json` holds 30 continuous epochs; keep-awake heartbeat runs 14:49:26→18:27:49 with no gap; the training log has no resume/re-launch record. Evidence boundary: mtimes prove only that the file was written back after that instant; an in-window read without timestamp write-back cannot be filesystem-observed, but no log-side anomaly or version-switch trace supports that hypothesis.

**(b) Can that version be reconstructed afterward? — No; the A1 version is unrecoverable.** No commit binds the run to a checkable revision (working tree was dirty at HEAD `93998d6`); there is no `code_snapshot/`, no source hash manifest; `archive/` holds only prototypes; no `runs/**/*.py` source copy; the `.pyc` files are late-November old builds and cannot reverse-derive source text; no `.bak/.orig/.tmp/.old/~/.copy` backup exists; agent session directories hold no core-file copies; the `colab-trial` copies are 11-27/11-29 snapshots; `both.pt` stores weights, optimizer state and raw config only. The current tree has been overwritten again after A1; the committed HEAD blobs are the 11-28 baseline, neither matching the executed version.

**Merged verdict (the single accurate statement):**

> **The artifacts come from a single code version, but that version cannot be reconstructed (`UNTRACEABLE`).** It must not be described as "tampered with during the run", and it must not be described as traceable.

**Label reconciliation across sources.** The retention audit's `UNRETAINED` tier maps onto this report's `UNTRACEABLE` tier (retention audit §1.2): both mean the executed code lived as an uncommitted working-tree state that was later overwritten, with no snapshot and no recoverable commit. The incident finding "the execution path is in-tree" and the retention finding "UNRETAINED" do not conflict: the launcher resolved `code\train.py` from the repository working tree, and `C:\comp3057cc` contains only the signal-control helper `console_control.py`, its dispatcher `run.ps1`, and stop/diagnostic JSON — no `train.py`, no `nwlm/` package, no model/training/data-pipeline source. Path attribution is in-tree; version fingerprint is not checkable. Under D-0036 rule 8 the run is therefore `UNTRACEABLE` / `UNRETAINED`.

---

## 3. What the −4.9696% can and cannot be attributed to

The A1–baseline comparison mixes four unisolated factors:

1. **The tying mechanism itself** — shared embedding/output matrix, removal of the duplicate untied output matrix.
2. **Silent embedding widening 128→256** — the old path `embed_dim = cfg.hidden_dim if self.tied else cfg.embed_dim` widened the tied embedding to 256, and with it the readout lexical side and the CopyHead gate input (+295,552 parameters on the widened paths). The recorded `config.embed_dim` still says 128 while `both.pt` holds an `(10,624, 256)` embedding.
3. **Unfixed initialization-scale inflation** — the tied N(0,1) shared matrix produces a 27.7174× larger initial logit scale (§6), an approximate one-hot head at step 0.
4. **Data-arm difference** — 23 extra books (4,626,029 train tokens) versus the 20-book baseline (4,512,115 tokens; +113,914 tokens, +2.5246%); the baseline arm's toolchain version is itself unrecorded.

**Controls still missing** (same seed, same corpus slice, same toolchain, retained snapshot):

- **Control A — untied @256:** untied, embedding 256, hidden 256, no shared matrix; isolates the embedding-widening / input-width effect.
- **Control B — tied with corrected initialization:** tied, shared matrix re-initialized to U(±0.1) or a learnable logit temperature; isolates the N(0,1) saturation defect.
- **Control C — untied @128 reproduction anchor:** retrain the 128-wide untied baseline under the current retained tree; the 2 sd-equivalence anchor for the not-yet-run equivalence-regression test.

**Hard gate.** Before the audit fixes land and Controls A/B/C produce `VERIFIED` snapshots, no document in this repository may contain a sentence stating that tying improves or worsens perplexity, or that tying is harmful/beneficial. Existing A1 numbers may appear only labelled "historical context, retention unrecoverable".

---

## 4. Literature applicability

Project condition snapshot: 2-layer LSTM, hidden 256; embed 128 untied / 256 tied; vocab 10,624; train stream 4,626,029 tokens; context 32; batch 64; 30 epochs; DualViewAttentionReadout + CopyHead mixed output; AdamW lr 5e-4, dropout 0.3; no custom initialization.

| Question | Source condition | Our condition | Comparable? | Missing control |
|---|---|---|---|---|
| Does Press & Wolf compare tied vs untied at the same width? | Press & Wolf 2016, arXiv:1608.05859: "U and V are of exactly the same size"; tied/untied share one H tier, embedding dimension unchanged between arms; only U=V=S changes. | Tied arm embed 256, untied arm embed 128; both sharing and width differ between arms. | Partially comparable; not directly comparable. | A same-width control: both arms fixed embed=128 or both embed=256, switching only the sharing relation. |
| Is there a parameter-matched widened untied control in the literature? | Press & Wolf: parameter drop comes from sharing (large PTB 66M→51M, small 4.65M→2.65M); no arm widens the untied output matrix to match parameters; the PR arm adds a projection P ∈ R^{H×H}, not a widened vocab matrix. | Untied V ∈ R^{V×128}, tied E ∈ R^{V×256}; parameter count and width move together. | Not comparable. | A budget-matched untied-widened arm (or tied-narrowed arm) to separate regularization from capacity effects. |
| Does Inan require embed=hidden, same-tier four-arm? | Inan et al. 2016, arXiv:1611.01462: theory sets d ≜ d_x = d_h; Zaremba 2-layer configs in 200/650/1500 tiers; four arms baseline/+AL/+RE/+REAL per tier, same tier same width; RE is tying. | Tied side embed 256=hidden 256; untied side embed 128≠hidden 256. | Partially comparable: Inan's embed=hidden requirement holds for our tied arm only. | A control recording the embed/hidden relation in both arms so dimension mismatch is not charged to tying. |
| Is RE's benefit decoupled from the auxiliary loss? | Inan: arm differences are AL and RE; RE benefit attributed to "fewer variables + spatial alignment"; no widened-embedding untied control; RE reported decoupled from AL. | No AL auxiliary loss; only tied/untied arms. | Not directly comparable. | An isolated RE-only arm; our untied ≈ Inan baseline with no AL reference arm. |
| Corpus scale match? | Inan: PTB 923k train words / vocab 10,000; WT2 2,088k train tokens / vocab 33,278. Press & Wolf: PTB, text8, IMDB, BBC; LM main result on PTB. | 4,626,029 tokens, vocab 10,624: 5.0119× PTB train words, 2.2155× WT2 tokens; vocab 1.0624× PTB, 0.3192× WT2. | Partially comparable; our stream sits above the literature data upper bound. | A small-corpus rerun at PTB/WT2 scale to test whether the classic tying upside appears in an overfitting regime. |
| Merity tie_weights dimension premise | Merity et al. 2018, arXiv:1708.02182; code https://github.com/salesforce/awd-lstm-lm: `encoder = Embedding(ntoken, ninp)`, `decoder = Linear(nhid, ntoken)`; on tying `decoder.weight = encoder.weight`; the nhid==ninp `ValueError` assertion is commented out; §4.5 decouples embedding 400 from hidden 1,150 while keeping tying. | Tied forces embed=hidden 256; untied embed 128≠hidden 256. | Partially comparable: implementation premise does not conflict; dimension convention differs. | An "embed/hidden decoupled + tying" arm to remove the forced widening-to-hidden confound. |
| Merity initialization interval | Merity 2018 §: "All embedding weights were uniformly initialized in the interval [−0.1, 0.1] and all other weights were initialized between [−1/√H, 1/√H], where H is the hidden size." Code `init_weights`: `initrange = 0.1`, encoder/decoder U(±0.1), bias 0. | `nn.Embedding` default N(0,1) entry std 1.0000; `nn.Linear` kaiming_uniform(a=√5), fan_in 256 → U(±0.0625), std 0.0361; tied side inherits the N(0,1) matrix. | Not comparable. | An initialization-matched arm: tied shared matrix re-initialized to U(±0.1) or Xavier scale, with initial loss / softmax entropy recorded. |
| **Merity `– full sized embedding` ablation (key external evidence)** | Table 4 label "– full sized embedding"; §8: "Next, we experiment with reverting to matching the sizes of the embedding vectors and the hidden states. This significantly increases the number of parameters in the network (to 43M in the case of PTB and 70M for WT2) and leads to degradation by almost 8 perplexity points, which we attribute to overfitting in the word embeddings." | Our tied arm widens embed 128→256, directionally the same embedding/vocab-matrix widening. | Directionally comparable; object must not be mixed. | A 2×2 factorial {tied, untied} × {embed 128, embed 256} to split sharing from widening. |
| Copy/pointer family and tying studied jointly? | Pointer Sentinel (Merity 2016, arXiv:1609.07843): mixture p(y)=g·p_vocab+(1−g)·p_ptr; U ∈ R^{V×H} separate from input embedding; no embedding/softmax sharing. CopyNet (Gu 2016, arXiv:1603.06393): generation and copy scores fused; embeddings and generation matrix learned separately; no tying. See et al. 2017 pointer-generator (arXiv:1704.04368): two-layer vocab projection, hidden 256 / embed 128 / vocab 50k, embedding learned untied. | Output is DualViewAttentionReadout + CopyHead mixture; on tying the generation head h·Eᵀ shares E with the input lookup. | Not comparable: the copy/pointer family was all untied; no reviewed work studies tying on copy-mixed output. | Two copy modes (generation-only vs generation+copy) each with tied/untied, to detect a copy×tying interaction. |
| Output-head scaling / temperature / weight norm in the literature? | Inan τ=10/20 acts only on the auxiliary KL target distribution, not the main LM head. Vaswani 2017 √d_k scaling (arXiv:1706.03762) applies to attention. Salimans & Kingma 2016 weight normalization (arXiv:1602.07868) is a generic reparameterization. Hewitt 2021 (https://cs.columbia.edu/~johnhew/vocab-expansion.html) and arXiv:2407.12514 show large embedding norms/sharpened softmax; neither is a tied-LM study. | Main cross-entropy head has no temperature; no auxiliary loss; E and V carry no weight norm. | Adjacent principle only; no direct tied-head evidence. | A learnable logit multiplier or fixed 1/√d / weight-norm arm on the shared matrix. |
| Does tying upside require an overfitting regime? | Press & Wolf: tying reduces PPL on val/test but not train — "less overfitting, as expected due to the reduction in the number of parameters." Inan: RE dominates on large nets; AL competes on small nets/data. Merity: narrow embedding + tying wins on PTB/WT2; full-sized embedding degrades via embedding overfitting. Arnett et al. 2026, arXiv:2603.26663: tied matrix is shaped mainly by unembedding gradients, biasing early-layer input representations (Transformer mechanism, not LSTM/copy). | Tied vocab parameters 2,719,744 / 4,967,041 = 54.7558%; token/param 0.9313 tied, 0.7847 untied; train/val gap not measured for an overfitting verdict. | Conditionally comparable; mechanism-adjacent but architecture-different for Arnett. | Two-arm train/val gap measurement; a subsampled-data rerun to create an overfitting regime; a subspace-distance/tuned-lens read of input/output bias on the shared matrix. |
| Retrieval gaps | No reviewed work studies weight tying on copy/pointer mixed outputs; no dedicated tied-LM head logit-scaling/temperature/weight-norm work; no controlled "tying significantly harms under insufficient data" arm in classic LM literature. Press & Wolf Table 7 IMDB test is a neutral-slightly-negative single point (untied 94.30 vs tied 94.80), not attributed to low data. | A1 negative result must not be read as reproducing a literature "small-data tying failure". | — | Explicitly absent evidence; do not substitute adjacent findings. |

**Reading of the Merity ablation row (prevent the inversion).** This row removes the *narrow-embedding* design (embedding 400 decoupled from hidden 1,150), restoring the embedding to hidden size; it does **not** remove tying, and it does not keep a full-size embedding while dropping tying. Both arms in the ablation stay tied; the comparison is narrow-embedding + tying versus full-size-embedding + tying. The literature direction is that widening the embedding is a negative move in this small-corpus regime (PTB test 57.3→65.6, WT2 test 65.8→68.9), attributed to word-embedding overfitting. It must not be read as "tying hurts when removed". For our project: the tied arm's move from 128 to 256 sits on this negative-direction side and may offset any sharing regularization gain. Implementation premises also differ (Merity: 3-layer, hidden 1,150, embed 400, SGD lr 30, batch 40/80, BPTT 70/35, 750 epochs; ours: 2-layer, hidden 256, AdamW 5e-4, batch 64, context 32, 30 epochs), so the ablation numbers do not transfer.

**Audit-level literature conclusion.** The verifiable literature supports tying positives only under same-width, pure-softmax, small-corpus-overfitting, small-scale-initialization tied setups. Our project deviates simultaneously on embedding width, init scale, copy-mixed output and data scale. The A1 negative result cannot be read as "tying itself does not work"; leading suspects are H1 widening confound and H2 initialization scale, followed by the H3 copy×tying interaction.

**References (links verifiable):**

1. Press & Wolf 2016, arXiv:1608.05859 — https://arxiv.org/abs/1608.05859
2. Inan, Khosravi & Socher 2016, arXiv:1611.01462 — https://arxiv.org/abs/1611.01462
3. Merity, Keskar & Socher 2018, arXiv:1708.02182 — https://arxiv.org/abs/1708.02182 ; code https://github.com/salesforce/awd-lstm-lm
4. Merity et al. 2016, Pointer Sentinel — arXiv:1609.07843 — https://arxiv.org/abs/1609.07843
5. Gu et al. 2016, CopyNet, ACL — arXiv:1603.06393 — https://arxiv.org/abs/1603.06393
6. See, Liu & Manning 2017, pointer-generator, ACL — arXiv:1704.04368 — https://arxiv.org/abs/1704.04368
7. Vaswani et al. 2017 — arXiv:1706.03762 — https://arxiv.org/abs/1706.03762
8. Salimans & Kingma 2016 — arXiv:1602.07868 — https://arxiv.org/abs/1602.07868
9. Hewitt 2021 — https://cs.columbia.edu/~johnhew/vocab-expansion.html
10. arXiv:2407.12514 — https://arxiv.org/abs/2407.12514
11. Arnett et al. 2026, Findings of ACL — arXiv:2603.26663 — https://arxiv.org/abs/2603.26663

---

## 5. Code audit: 12 verdicts

| # | Verdict | Evidence file:line | One-line finding |
|---|---|---|---|
| 1 | **FAIL** | `models.py:321`; measured on V=10,624 / H=256 / seed 42 | No custom initialization exists; the tied N(0,1) shared matrix inflates initial logit scale ~27.7×, producing a near-one-hot head at step 0. |
| 2 | **FAIL** | `models.py:318-319` (old path); `config.py`; `training.py` resume compare | Recorded `embed_dim=128` while the tied embedding is actually 256; no assertion checks stored width against resolved width; resume config comparison cannot expose the mismatch. Internal derived dimensions are passed correctly. |
| 3 | **PARTIAL FAIL** | `training.py:322-324` | Single flat AdamW: weight decay 1e-4 acts on bias, LayerNorm and the PAD row; tied matrix is registered once and not double-counted (correct). |
| 4 | PASS (minor gap, patched) | `models.py:405`; `training.py` train step / resume section | `freeze_pad_row` runs after each `step()`; PAD row stays zero; tied/untied PAD-column mask is shared by train and eval. Gap: resume did not re-pin the row until this audit; patched. |
| 5 | PASS (minor leak, gated switch) | `models.py:297-299`, `261-263`; `evaluation.py:284-286, 413-414` | Training-graph embedding leaf is never detached; copy scatter may leave residual mass on the PAD column; copy mixture uses the masked main logits. |
| 6 | **PARTIAL FAIL** | `training.py:507-523` | Non-monotonic n=5 trigger on all-token `val_loss`; switch to ASGD irreversible; by default averaging covers all parameters including bias/LayerNorm; no LR scheduler exists to cancel. |
| 7 | PASS | `training.py:388-392` | BPTT length resampled per batch in [16,32]; context tail and target stay aligned; AR/TAR act on LSTM output states; weights 2.0/1.0 on the A2 arm, 0.0 default. |
| 8 | **BLOCKED** | `models.py:100`, `355`, `398-404` | Static: mask redrawn per forward, applied to `weight_hh_l*` only, `[B,1,D]` sequence-locked. Whether replacing flat weights forces a cuDNN→native fallback cannot be proven without a GPU profiler pass; no GPU forward was run this audit. |
| 9 | PASS | `models.py:458-463` | Variational mask `[B,1,D]` broadcasts over time, shared per sequence, applied to the embedding input, not the hidden state; normalized by 1/(1−p). |
| 10 | PASS | `evaluation.py:111`, `147` | All-token PPL counts punctuation and UNK targets; `word_target` excludes punctuation but keeps UNK; same-arm comparison must use the same subset. |
| 11 | PARTIAL / UNTRACEABLE (env) | `config.py:92`; `training.py:203-212`; `utils.py:20-21` | Seed 42, `num_workers=0`, seeded shuffle, cuDNN deterministic=True / benchmark=False are checkable; the 11-28 baseline training arm records no torch/CUDA/cuDNN version, so toolchain drift cannot be excluded. |
| 12 | PASS (caveat) | `training.py::_load_resume_payload` | Real A1 `both.pt` loads into a same-shape tied model with `missing=[]`, `unexpected=[]`, embedding 256, PAD row zero; cross-architecture mismatch is blocked first by config comparison; `strict=False` itself does not raise. |

**FAIL / PARTIAL FAIL detail.**

- **#1 Initialization.** The LM package has no `init.uniform_/normal_/kaiming/xavier/reset_parameters`; `nn.Embedding` defaults to N(0,1) and `nn.Linear` to Kaiming-uniform. On the fixed shared-hidden probe `h ~ N(0,1)`: untied logit std 0.575524 versus tied 15.952004; the tied head assigns mean max softmax probability 0.798002 (max 0.999969) versus untied 0.000727 (max 0.001045). Section 6 carries the full table.
- **#2 Config recording.** The recorded raw config omits the resolved tied width; downstream width/parameter/init assumptions computed from `cfg.embed_dim=128` are wrong for a 256-wide embedding. The fix records the resolved config in metrics/history/checkpoint and asserts stored width equals resolved width; resume comparison ignores the derived field.
- **#3 Optimizer groups.** Tied matrix registration is correct: `output_weight` is a property alias, not a second registered parameter. The defect is decay policy: bias 17,665 / LN 512 elements (untied) sit inside the decay group; the PAD row is also decayed. The gated switch moves bias and LayerNorm to a zero-decay group.
- **#6 NT-ASGD.** Trigger compares current `val_loss` against the minimum of the previous n−1 epochs on all-token loss; after trigger the ASGD optimizer is locked in. Default `asgd_params = list(model.parameters())`, so running averages touch bias and LayerNorm; `t0=0.0` averages from step 0. The gated switch restricts averaging to non-bias/non-LN parameters.
- **#8 Blocked supplement.** At the next training window, run a GPU profiler and read kernel names / backend flags to decide whether the WeightDrop-replaced flat weights force native RNN execution; until that evidence exists, throughput and comparability against old arms must be re-estimated rather than assumed.

---

## 6. Initialization quantification

Setup: synthetic V=10,624, H=256, 2 layers, no attention/copy, seed 42; fixed probe `h ~ N(0,1)` (B=32) isolating the output-head matrix distribution; untied = embed 128 + `Linear 256→10624`, tied = embed 256 shared.

| Metric | Untied | Tied | Tied / Untied |
|---|---:|---:|---:|
| Weight element std | 0.036072 | 0.999735 | 27.7147 |
| Weight element mean-abs | 0.031239 | 0.797526 | 25.5298 |
| Logit std (fixed probe) | 0.575524 | 15.952004 | **27.7174** |
| Logit max-abs | 2.703779 | 80.299667 | 29.6991 |
| Softmax max probability (mean) | 0.000727 | 0.798002 | — |
| Softmax max probability (max) | 0.001045 | 0.999969 | — |
| Entropy (nats; uniform 9.270871) | 9.105783 | 0.579017 | — |

Meaning: the untied initial distribution is near uniform (entropy 9.105783 ≈ 9.270871; max probability at the 1/10,624 scale); the tied head starts near unimodal (mean max probability 0.798002, entropy 0.579017), concentrating most probability on a near-random token from step 0. The measured ratio agrees with the theoretical split: N(0,1) element std 1.0000 versus Linear-bound std ≈ 1/√256/√3 ≈ 0.0361 (the literature line's theoretical entry-std ratio 27.7128; the 27.7174 figure above is the measured logit-std ratio, a different quantity). In a real random-id forward the PAD column −1e9 mask pollutes the logit scale, so scale conclusions rest on the fixed probe.

---

## 7. Fix list

All fixes ship as switches that default to the old behavior; no default hyperparameter was changed to improve a metric. The baseline arm's 5,900,289-parameter configuration remains bit-for-bit unchanged by default.

| Switch | Problem fixed | Default | Comparability broken when enabled |
|---|---|---|---|
| `tied_output_init` (`default` / `uniform_01`) | #1: tied shared matrix starts at N(0,1) and saturates the softmax; on `uniform_01` the shared matrix is re-initialized to U(±0.1) and the PAD row re-pinned. | `default` (retains N(0,1)) | Tied-arm initial loss/entropy changes; must be recorded in the manifest; untied baseline unaffected. |
| `learnable_logit_scale` | #1: optional learnable scalar logit multiplier (temperature) on the tied head, init 1.0. | `False` | Adds one scalar parameter and a learned scale; untied baseline unaffected. |
| `optimizer_param_groups` | #3: bias / LayerNorm currently receive weight decay; enabled, they move to a zero-decay group. | `False` (flat AdamW, all parameters decay 1e-4) | Optimizer trajectory diverges from old flat-group arms; do not mix across the switch boundary. |
| `asgd_exclude_norm_bias` | #6: ASGD running average currently covers bias/LayerNorm; enabled, averaging excludes them. | `False` (full-parameter average) | Late-training weight dynamics differ; compare only within the same switch setting. |
| `zero_copy_pad` | #5: residual copy-scatter mass on the PAD column; enabled, PAD column is zeroed before renormalization. | `False` | Copy-head marginal distribution changes slightly; untied/untied-head baseline unaffected. |

Supporting hardening already landed: per-run manifest (`results/run_manifest.json`: git hash, four core-file sha256, toolchain, command line, seed, resolved config, per-module params, GPU); pre-launch startup mutex lease/process scan with the `NWLM_RUN_FORCE=1` explicit bypass; `validate_config` range/mutex checks; `code_snapshot/` collection before data load, refusal to launch on out-of-tree path or snapshot-write failure; launcher `CREATE_BREAKAWAY_FROM_JOB` (`0x01000000`) and `--detach-job` with an InteractiveToken scheduled-task fallback; `started.json` / `heartbeat.json` / `finished.json` sentinels and `FINISHED / ORPHANED / NOT_STARTED` classification; exit-code table (`0` clean; child nonzero verbatim; `125` wrapper abort / uncaptured termination path).

**Test status.** Local suite: **48 passed** (25 pre-existing tying/resume/morph/model contracts plus 23 new snapshot, path-containment, retention, gate, sentinel, job-detachment and contract tests). `test_equivalence_regression.py` is written but skipped: it retrains untied 1 epoch at the same seed/order and checks validation within 2 sd; it must run at the next training window before any historical arm number is treated as a reproducible anchor.

---

## 8. Code retention

**Summary over 33 run directories:** **0 VERIFIED, 21 BACKFILLABLE, 12 UNRETAINED** (retention audit §3.1). No run carries a `code_snapshot/`; the only `manifest.json` under `runs/` fingerprints `.npz` dumps and toolchain, not source. The 21 BACKFILLABLE runs are recoverable from basis commits but are not yet hash-verified until a backfill snapshot is placed; their numbers remain provisional under D-0036 rule 8. The 12 UNRETAINED runs are killed/cancelled/partial/forensic arms plus A1; 11 carry no cited number.

**A1 classification and basis.** `2026-12-02-arch-a1-tie` is **UNRETAINED** (≡ `UNTRACEABLE` here): no snapshot, no manifest, no in-run provenance git record; the executed code was the uncommitted working tree (tying support in `models.py`/`config.py`/`train.py`, untracked launcher `arch_arm.ps1`, untracked test file); HEAD `93998d6` core blobs differ from the executed version and the current working tree differs again. `C:\comp3057cc` holds only signal-control helpers, no training source (§2). Existing A1 numbers are historical context only and may not back the tying conclusion.

**Retrain list — one item.**

- **R1 — A1 weight-tying arm.** The D-0035 / EVAL-44 negative verdict (tied significantly worse than the untied 20-book baseline) must be re-established on retained code before it appears in any report or figure. **Disposition:** A1 is retired and superseded by **C1** (same architecture, corrected initialization, retained snapshot, per schedule G-A); it is **not** retrained as-is. Minimum reproduction configuration, comparator and D-0036 snapshot constraints are listed in `CODE_RETENTION_AUDIT.md` §4; the unmatched corpus slice (23 vs 20 books) must be held matched or recorded in the rerun.

The full 33-row per-run table, basis-commit hashes and Appendix A sha256 matrix remain in `report/CODE_RETENTION_AUDIT.md`; this report does not duplicate them.

---

## 9. Unresolved risks

1. **#8 cuDNN / native backend attribution (BLOCKED).** Whether WeightDrop's replaced flat weights push the LSTM onto the slow native path is unresolved; a GPU profiler must read kernel names/backend flags at the next training window. Throughput comparability against old arms cannot be asserted before that evidence.
2. **Equivalence regression not yet run.** The untied same-seed/same-order 1-epoch reproduction check is written but skipped; baseline numerical reproducibility is not yet demonstrated.
3. **g0 fails on pre-rule runs by design.** No historical run has a snapshot, so the current gate's snapshot check and citation check fail; this is the expected pre-rule state, not a code defect. Pre-rule numbers cannot support conclusions until backfill snapshots are verified.
4. **A1 per-sample GPU sequences not persisted.** The 1,304-sample thermal JSON stores peak/mean/min only; per-sample memory and utilization curves cannot be rebuilt. Excluding a short, in-interval second-process borrow would require per-process GPU occupancy recording on a rerun. A1 epoch-time CV 5.9926% exceeds TRAIN-27's 1.7630%; the source (thermal environment / background load) is not attributable from current evidence.
5. **Working tree uncommitted.** 52 porcelain entries at audit time (modified + untracked); no commit has been made after HEAD. Counts differ between forensic passes as concurrent seats edited the tree; the current core files differ from every committed blob listed in the retention Appendix A.
6. **A2-awd-only partial state.** `2026-12-02-arch-a2-awd-only` is PARTIAL / UNRETAINED: epochs 1–7 retained, no `both.pt`, no metrics, no dumps, no thermal record; superseded by the fresh 2026-12-04 A2 arm. The first `arch-a2-awd` segment crashed on the unrecovered WeightDrop-leaf path and is a confounded aborted arm, not an A2 result.
7. **Environment drift on the baseline arm.** The 11-28 training arm records no torch/CUDA/cuDNN/Python version; toolchain differences versus the 12-02 tree cannot be excluded. Data-list and vocabulary hashes for A1 were never locked; strict bit-level reproduction is impossible, same-distribution retrain only.

---

## 10. Schedule note

The wall-clock plan, gate definitions and row-by-row arm schedule are maintained in `report/TRAINING_SCHEDULE.md`; this section cites it and records the two verified corrections and the total-hours reconciliation.

- **4.5M arm timing.** Actual stream 4,626,029 tokens recomputes to **7.1137 min/epoch** and **3.5568 h per 30-epoch arm**, not the supplied 6.9000 min / 3.4500 h. The supplied figure used the rounded 4.5M budget rather than the measured stream; the per-arm gap is 0.1068 h.
- **6.2M continuation checkpoint.** On disk only `epoch_01.pt`…`epoch_06.pt` exist; there is no `epoch_07.pt`. The continuation resumes from **`epoch_06.pt`** and trains epochs 7→30 (24 epochs, recomputed 3.9070 h). The row must not be recorded as resuming from an `epoch_07.pt`.
- **Total hours.** The defensible table-rounded total is **45.6700 h** (train 43.8000 h + 11 × 0.1700 h eval, buffer row charged). The supplied **44.2000 h** cannot be reproduced exactly from the supplied numbers without knowing two unstated choices (train-hour basis; number of charged evals); its closest reconstruction is 44.2240 h (supplied train 42.6940 h + 9 evals 1.5300 h). The 1.4460 h gap decomposes into train-side rounding **1.1060 h** (arm hours rounded up to 3.6 / 6.4 / 8.3) and eval-side **0.3400 h** (two fewer evals, 2 × 0.1700 h). The 44.2 h figure is not carried into the schedule as a verified total; the recomputed-basis range is 45.1500–45.3200 h, table-rounded 45.5000–45.6700 h.
- Not included in any total: inter-arm cooldown (10 min, 1.5000 h across nine gaps), setup/data-load overhead, and retry after an external kill.

---

## 11. Source documents

| Source path | Responsibility in this integration |
|---|---|
| `report/audit/01_incident.md` | Forensic timeline, A1 traceability gap list, `C:\comp3057cc` enumeration and hash comparison, GPU-sharing/throughput check, per-item reproducibility ratings. |
| `report/audit/02_literature.md` | Five-question literature cross-check: Press & Wolf, Inan, Merity 2018, Pointer Sentinel / CopyNet / See, scaling/weight-norm evidence, small-data regime; all arXiv IDs and links. |
| `report/audit/03_code_audit.md` | 12-item code verdicts with file:line evidence, initialization measurement, gated fix list, contract/provenance/sentinel test inventory, unresolved code risks. |
| `report/CODE_RETENTION_AUDIT.md` | 33-run retention sweep (0/21/12), per-run verdict and disposition, basis-commit sha256 matrix, Appendix B outside-tree inventory, R1 retrain configuration. |
| `report/TRAINING_SCHEDULE.md` | Throughput basis, per-stream recomputed epoch times, total-hours reconciliation, gates G-A/G-B/G-C, run discipline, row-6 checkpoint correction. |
