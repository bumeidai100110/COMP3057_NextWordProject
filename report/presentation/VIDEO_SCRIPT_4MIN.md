# COMP3057 Topic 6 — Concise Voice-Over Script (12-Slide Story-First Edition)

- **Student**: Wang Feiran (`24262366`)
- **Project**: *Next-Word Language Modeling with Dual-View Gated Attention & Open-Vocabulary Pointer-Copy*
- **Target Duration**: **3:15 – 3:40** (comfortably inside the **3–5 minute** official window; **~388 spoken words** at ~110–120 WPM)
- **Design Principle**: **Let the slides carry exact numbers; your voice tells the story.** Zero dense decimal readouts, zero terminal switching (`Alt+Tab` zero times!).

---

## Pre-Recording Checklist

1. Open Google Slides ([`1ItbZAVgN_AiYDZ_Xr30XRZ_AgGcxKHKAC1a9hs1DJDI`](https://docs.google.com/presentation/d/1ItbZAVgN_AiYDZ_Xr30XRZ_AgGcxKHKAC1a9hs1DJDI/edit)) in **Presenter View / Slideshow** mode — Speaker Notes on Slides 1–12 are already synced to this exact script.
2. Full-screen Slides + narration alone satisfies *"You may use slides or screen recordings with narration."*
3. Pause ~0.5s at `[pause]` markers.
4. **Quick pronunciation helper**: *Middlemarch* (`/ˈmɪdəlmɑːrtʃ/`), *Lydgate* (`/ˈlɪdɡeɪt/`), *Jude the Obscure* (`/dʒuːd ði əbˈskjʊər/`).

---

## Slide-by-Slide Timed Voice-Over Script (0:00 – 3:38)

### `[0:00 – 0:15]` Slide 1 — Hero Title (~26 words)
- **中文大意**: 开场点题——用紧凑 LSTM 学会拷贝未见小说人名、告别重复循环。
- **Read Aloud**:
  > Hi, I'm Wang Feiran. Today I'm presenting my capstone on literary next-word prediction—teaching a compact LSTM to copy unseen character names and write without loops.

---

### `[0:15 – 0:35]` Slide 2 — Problem & Zero-Leakage Firewall (~37 words)
- **中文大意**: 三个痛点（长语境模糊、未见人名变 `<unk>`、贪心解码循环）+ 两本完全未见小说的零泄漏防火墙。
- **Read Aloud**:
  > Predicting the next word in novels exposes three LSTM flaws: long context blurs, unseen names become `<unk>`, and greedy decoding loops. `[pause]` To evaluate honestly, we locked two unseen novels—*Middlemarch* and *Jude the Obscure*—behind a strict zero-leakage firewall.

---

### `[0:35 – 0:57]` Slide 3 — System Architecture (~39 words)
- **中文大意**: 顺着架构图带出权重绑定、M1 双视角注意力、M2 开放词表指针拷贝和 Beam Search。
- **Read Aloud**:
  > Our pipeline tackles all three. Weight tying cuts parameters nearly in half. Module 1 adds Dual-View Attention over words and context, Module 2 adds an open-vocab Pointer-Copy head, and Beam Search replaces myopic greedy decoding.

---

### `[0:57 – 1:14]` Slide 4 — Controlled 21-Book Ablations (~30 words)
- **中文大意**: 数字留给表格看，口播强调 M1、M2 各自有效、叠加更强、多种子稳定。
- **Read Aloud**:
  > On the same training pool, every piece pulls its weight. As shown in the table, Module 1 and Module 2 each beat the baseline, and combining them works even better—reliably across seeds.

---

### `[1:14 – 1:27]` Slide 5 — Paired Bootstrap Verification (~23 words)
- **中文大意**: 配对 Bootstrap 全部严格小于零，远超随机种子波动，不是巧合。
- **Read Aloud**:
  > To verify this isn't noise, we ran paired bootstrap tests. Every single comparison lands strictly below zero, well above random seed variation.

---

### `[1:27 – 1:45]` Slide 6 — Scaling to 38 Books & Open-Vocab (~32 words)
- **中文大意**: 零新增参数扩语料带来最大效率提升；最终开放词表版将 ID PPL 压破 100。
- **Read Aloud**:
  > Next, we scaled up. Expanding to all thirty-eight books gave our biggest efficiency win with zero extra parameters. Widening to our final open-vocab model then pushed in-domain perplexity under one hundred.

---

### `[1:45 – 1:59]` Slide 7 — Training Curves & OOV Probe (~24 words)
- **中文大意**: 训练与验证曲线同步平滑下降（第 9 轮最优、无过拟合），直接拷贝监督明显改善未见人名恢复。
- **Read Aloud**:
  > Training and validation curves drop smoothly together, peaking at epoch nine with no overfitting. Direct copy supervision also sharply improves unseen-name recovery.

---

### `[1:59 – 2:27]` Slide 8 — Live Demo Part 1: Unseen `lydgate` (~50 words)
- **中文大意**: 全片高光！用 `lydgate` 一句话带出 5 级变化：乱猜 → 聚焦 → 锁住人名但被闭词表挡住 → 开放词表一跃第 1。
- **Read Aloud**:
  > Here's what each module actually does on an unseen *Middlemarch* line where the true next word is `lydgate`. `[pause]` The basic model guesses random names. Module 1 sharpens focus. Module 2 locks straight onto `lydgate`, blocked only by the closed vocabulary. Turning on open-vocab copy vaults `lydgate` straight to rank one.

---

### `[2:27 – 2:47]` Slide 9 — Live Demo Part 2: Fair 3-Model Beam (~42 words)
- **中文大意**: 公平对照：先指着顶部红色条点出贪心解码连着复读三遍 *"she was not a little surprised"* 的真实循环翻车，再说明三模型同开 Beam Search 全部清零循环，最终模型流畅度明显胜出。
- **Read Aloud**:
  > Next, we compare three models under the exact same Beam Search. Under greedy decoding, models get stuck in loops—like repeating *"she was not a little surprised"* three times in a row. Beam Search wipes out loops across all three, letting our final model's fluency shine.

---

### `[2:47 – 3:01]` Slide 10 — Heatmap & Decoding Diversity (~25 words)
- **中文大意**: 热力图锁定 `lydgate`，Beam Search 在多样性上同时击败 Greedy 和 Top-k。
- **Read Aloud**:
  > The attention heatmap confirms how it works: pointer weight spikes sharply right on `lydgate`, while Beam Search beats both greedy and top-k sampling on diversity.

---

### `[3:01 – 3:19]` Slide 11 — Honest Negative Controls (~32 words)
- **中文大意**: 如实讲哪些尝试没用（共享 embedding 拷贝、跨层注意力随种子翻转被淘汰）以及学习率发散修复。
- **Read Aloud**:
  > We also report what didn't work. Several tempting tweaks—like shared copy embeddings and inter-layer attention—flipped across seeds and were pruned, and we fixed an early learning-rate divergence when scaling up.

---

### `[3:19 – 3:38]` Slide 12 — Takeaways & Roadmap (~34 words)
- **中文大意**: 三句话收尾（双模块有效、多数据胜过小修小补、开放词表+Beam 更干净），展望 MTP 和长上下文 Transformer。
- **Read Aloud**:
  > In short: both modules add verified gains, more books beat minor tweaks, and open-vocab copy plus Beam Search gives clean literary prose. Future work includes Multi-Token Prediction and longer Transformer contexts. Thanks for listening!
