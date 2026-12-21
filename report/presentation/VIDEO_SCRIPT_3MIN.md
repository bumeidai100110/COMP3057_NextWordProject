# COMP3057 Topic 6 — 3-Minute Presentation & Live Demo Script

- **Student**: Wang Feiran (`24262366`)
- **Project**: *Next-Word Language Modeling with Dual-View Gated Attention & Open-Vocabulary Pointer-Copy*
- **Target Duration**: `3:00` (~435 English spoken words at ~145 WPM + clean terminal live demo)
- **Slides**: 7 slides (Midnight Executive Deck) + live terminal switch (`D:\Anything\python\python.exe code/tools/video_live_demo.py`)

---

## Pre-Recording Checklist (OBS / Screen Recording)

1. Open two windows side-by-side or easily Alt-Tabbable:
   - **Browser**: Google Slides presentation in **Presenter / Slideshow** mode.
   - **Terminal**: PowerShell at `D:\Desktop\作业\COMP3057\3057Project` (large font, ~16pt Consolas, clean prompt).
2. Pre-stage the live demo command in Terminal (do not run yet):
   ```powershell
   D:\Anything\python\python.exe code/tools/video_live_demo.py
   ```
3. Speak clearly at ~145 words per minute (~45–65 words per slide).

---

## Timed Cue-by-Cue Script (0:00 – 3:00)

### `[0:00 – 0:18]` Slide 1 — Title & Headline Metrics (~42 words)
- **Visual**: Slide 1 (`Title + 4 KPI Cards`).
- **中文口播提示**: 简洁开场，点出题目与三大最终指标（Test-ID 词困惑度 99.20、未见小说 Test-OOD 124.05、Beam Search 零 4-gram 重复）。
- **English Spoken Script**:
  > Hello, I'm Wang Feiran, presenting my COMP3057 capstone on word-level next-word prediction in English novels. Our final dual-view attention and open-vocabulary pointer-copy system lowers unseen-novel word perplexity to **124.05**, drives in-domain word perplexity below **100** at **99.20**, and eliminates greedy decoding loops completely.

---

### `[0:18 – 0:42]` Slide 2 — Problem & 40-Novel Leakage-Free Contract (~60 words)
- **Visual**: Slide 2 (`Left: 3 Failure Modes` | `Right: 40-Book Gutenberg v2 Split`).
- **中文口播提示**: 说明为什么英文小说难预测（32词隐藏态瓶颈、固定词表把未见人名变 `<unk>`、贪心短视循环），并强调严格防泄漏切分。
- **English Spoken Script**:
  > Literary prose blends tight syntax with long-distance character references, exposing three flaws in standard LSTM language models: compressed final hidden states, blind out-of-vocabulary substitutions on unseen names, and repetitive greedy decoding. To test generalization honestly, we locked a strict **40-novel Gutenberg benchmark**: 38 training-pool novels versus **two completely held-out novels**—*Middlemarch* and *Jude the Obscure*—evaluated on non-punctuation word perplexity.

---

### `[0:42 – 1:10]` Slide 3 — Architecture, Phase-2 & Beam Search (~68 words)
- **Visual**: Slide 3 (`4-Stage Pipeline + Open-Vocab Copy Loss`).
- **中文口播提示**: 从左到右带过四个核心模块：权重绑定砍半参数、M1 双视角门控注意力、M2 指针拷贝与 Phase-2 直连拷贝损失、Beam Search 解决局部最优陷阱。
- **English Spoken Script**:
  > Our pipeline upgrades a weight-tied two-layer LSTM—which alone cuts parameters by **46.5%**—with two custom modules. **Module 1**, Dual-View Gated Attention, fuses separate lexical and contextual attention views via a learned gate. **Module 2**, an Open-Vocab Pointer-Copy Head trained with direct copy loss on in-context `<unk>` targets, blends vocabulary logits with context-token attention. At inference, length-normalized **Beam Search** with 3-gram blocking prevents myopic greedy loops.

---

### `[1:10 – 1:30]` Slide 4 — Controlled Ablations & Bootstrap Proof (~48 words)
- **Visual**: Slide 4 (`Left: Module Contrasts` | `Right: Figure 2 Paired Bootstrap CIs`).
- **中文口播提示**: 强调全部实验均做过 1,000 次配对 Bootstrap 置信区间检验，所有正向增益置信区间严格不含零。
- **English Spoken Script**:
  > Across **1,000 paired bootstrap replicates** over identical target tokens, every core hypothesis is statistically decisive. Weight tying improves unseen-novel word perplexity by **4.90%**, Module 1 adds **5.42%**, Module 2 adds **3.25%**, and combining both yields **6.94%**—with both marginal confidence intervals strictly excluding zero.

---

### `[1:30 – 1:50]` Slide 5 — Phase-2 Scaling Across All Milestones (~50 words)
- **Visual**: Slide 5 (`Top 3 KPI Pills + Figure 1 Progression Bar & Efficiency Scatter`).
- **中文口播提示**: 指出 38 本全量数据（`A20`）零新增参数带来 **-14.76%** OOD 下降（性价比远超加参数加词干头 `A13`），再到 512 维开放词表（`A21-v2`）。
- **English Spoken Script**:
  > Scaling the exact **9.48-million-parameter** architecture from 21 to all 38 training books (**A20**) slashes unseen-novel word perplexity by **14.76%** with zero extra parameters—far more parameter-efficient than adding a lemma head. Widening to 512 dimensions with cosine decay and open-vocab copy (**A21-v2**) reaches **99.20** Test-ID and **124.05** Test-OOD perplexity.

---

### `[1:50 – 2:30]` Slide 6 + Live Terminal Demo (~95 words)
- **Visual**:
  - `1:50 – 2:05`: Slide 6 (`Figure 4: Middlemarch 'lydgate' Attention & Beam vs Greedy Bar Chart`).
  - `2:05 – 2:30`: Switch to **Terminal** and press Enter on `D:\Anything\python\python.exe code/tools/video_live_demo.py` (runs in ~3–5 seconds on GPU).
- **中文口播提示**: 先指图 4（`lydgate` 注意力权重 **0.9992** 冲到第 1 名），再切换终端现场运行 `video_live_demo.py`，展示闭词表猜错人名而开放词表直接拷贝 `lydgate` 与 `bulstrode`，以及 Beam Search 把 4-gram 重复降为 0.000。
- **English Spoken Script**:
  > Let's see why these modules matter on unseen *Middlemarch*. As Figure 4 shows, when predicting `"oh, mr . ___"`, closed models substitute Trollope or Austen names, whereas open-vocab **A21-v2** locks onto slot 22 with **0.9992** attention and ranks `lydgate` first at **43.6%**.
  > *(Switch to Terminal & run script)* Running our live GPU demo confirms this in real time: closed baseline **A15** guesses `slope` and `harding`, while **A21-v2** dynamically copies unseen `lydgate` (**30.5%**) and `bulstrode` (**2.8%**) straight from context. Comparing decoding, **Beam Search** lifts bigram diversity and keeps repeated 4-grams at **0.000**, cutting average 4-prompt repetition from **30.4%** down to **0%**.

---

### `[2:30 – 3:00]` Slide 7 — Honest Controls, Limitations & Future Work (~68 words)
- **Visual**: Switch back to Slide 7 (`Figure 3: Learning Curves, OOV Probe, Negative Controls + Future Work Cards`).
- **中文口播提示**: 展示科研诚实度：汇报负向对照（`A05-A18`、`lr=1e-3` 发散并用 `4e-4` 修复）、当前局限与未来多词预测（MTP）+ Transformer 方向。
- **English Spoken Script**:
  > Finally, we report negative controls honestly: residual copy variants (**A05–A18**) failed cross-seed checks and were rejected, and an initial **1e-3** 512-dim run diverged before stabilizing at **4e-4**. While our open-vocab copy cuts OOV perplexity by **41.1%** (**328.63** to **193.68**), our 32-token LSTM leaves two clear next steps: horizontal **Multi-Token Prediction (MTP)** during training and Transformer self-attention over book-length contexts. Thank you!

---

## Word Count Summary
- Total English spoken words: **~431 words** (~2 min 58 sec at 145 WPM including the ~5-second live GPU demo pause).
- All numbers cited match verified `runs/2026-12-08-v2-bootstrap/results/`, `runs/2026-12-11-final-demos/demo_results.json`, `both_metrics.json`, and `code/tools/video_live_demo.py` stdout.
