# TRAINING_PLAN_V2 —— 语料契约重做（38 本 first-class + 半库预算）

生成时间：2026-12-03
状态：契约已落地、闸门已实测、队列已按 v2 重写并起跑（A02（原 C0）跑满 26 个 epoch 后 early stopping、exit 0；A01（原 C1）已完成；S3 gated）
约束：本文件只描述契约与预算，不含任何结论性指标（本轮尚无有效训练结果）

---

## 1. 一句话

旧口径（8 本 base + 23 个 extra id，共 31 本）整体作废。新口径把 40 本书装进一份 manifest：
**145 Middlemarch 与 153 Jude the Obscure 作为 Test-OOD 永久移出训练**，余下 **38 本 first-class** 建词表、
每本 80/10/10 切分、**Test-ID 覆盖全部 38 本**；每臂只从 38 本里抽**整本**凑到预算 **4,245,162** token，
同一比较块共用同一份 `subset.json`。

---

## 2. 两个决定性事实（作废的直接原因）

| # | 事实 | 后果 |
|---|---|---|
| F1 | 现役 23 个 extra id 里有 10 本落在 `data/candidates/curated_excluded_26.json`（剔除清单）上，合计 **1,467,362** token，占 C0 训练流 4,626,029 的 **31.7197%** | 近三分之一训练流来自本该被剔除的书；C0 的指标不可引用 |
| F2 | 同一份 23 个 id 的列表里**包含 153**（`82,153,219,…`） | 旧臂把 153 喂进了训练，而 153 恰是 v2 的 Test-OOD 之一。旧臂不存在"未见过的书"这一性质的测量 |

F1 里的作者级泄漏：917（Dickens）、946、63569（Austen）分别对应旧测试书 1400 / 105 / 105 的作者，
即旧的"OOD"其实测的是**同作者的新书**。这一点在 F2 面前已不重要——C0 连 OOD 集本身都被污染。

F2 是这一轮最刺眼的发现：**旧测试口径不仅测错了对象，训练集还直接吃掉了新测试书。**

---

## 3. 记账更正（口径必须写清）

`curated_38.json` 里 `summary.train_tokens_total = 8,490,323` 是**原 38 本 train 的和**，不是 40 本的合计。

| 量 | 值 | 说明 |
|---|---:|---|
| 原 38 本（含 145/153，不含 105/1400） | 8,490,323 | `curated_38.json` 的 summary |
| 105 Persuasion | 98,138 | 旧测试书，v2 转为可训练 |
| 1400 Great Expectations | 227,048 | 旧测试书，v2 转为可训练 |
| 145 Middlemarch | 376,844 | v2 Test-OOD |
| 153 Jude the Obscure | 177,423 | v2 Test-OOD |
| **40 本合计** | **8,815,509** | = 8,490,323 − 376,844 − 177,423 + 98,138 + 227,048 + 376,844 + 177,423 |
| **新可训练池（38 本）** | **8,261,242** | = 8,490,323 − 376,844 − 177,423 + 98,138 + 227,048 |
| Test-OOD 合计 | 554,267 | 376,844 + 177,423，占 40 本的 6.2874% |

预算 **4,245,162** 的三种分母：

| 分母 | 占比 |
|---|---:|
| 8,490,323（原 38 本） | 50.0000% |
| 8,261,242（新可训练池） | 51.3865% |

预算按给定值 4,245,162 使用，未改动。

---

## 4. 新契约（权威定义）

**事实来源**：`data/corpus/manifest_v2.json`（40 条，`schema_version=2.0`，含每本 `path`/`bytes`/`sha256`/`role`/`tier`/`tokens`）。

| 项 | 定义 |
|---|---|
| 语料池 | 40 本 = 38 train + 2 test，合计 8,815,509 token |
| Test-OOD | **145**（George Eliot，376,844）+ **153**（Thomas Hardy，177,423），全文，固定 |
| 训练池 | 其余 38 本（含 105、1400），每本 first-class |
| 词表 | 由 38 本**全文**构建一次并**冻结**到 `data/corpus/vocab_mf4.json`；Test-OOD 的 token 不进词表 |
| 切分 | 每本按位置 80 / 10 / 10 → train / val / test_id，连续不重叠、不打乱 |
| 训练流 | 被选中整本的 80% 段拼接；未选中的书不贡献任何 train/val token |
| val 流 | 被选中整本的 10% 段拼接 |
| **Test-ID** | **全部 38 本的 10% 段拼接（826,139 token）**，与 subset 无关，跨臂完全同一集合 |
| 预算 | 每臂从 38 本抽整本，使总 token 最接近 **4,245,162** |
| 子集共享 | 同一比较块（A02/A01/A03 …）共用同一 `subset.json`，由声明的 `subset_seed` 生成并落盘 |

Test-ID 从"8 本的 10%"改成"38 本的 10%"是这次定义变更的核心：旧口径下 Test-ID 只覆盖 8 本，
新口径下它覆盖整个训练池，因此 Test-ID 衡量的是"池内未见文本"，而 Test-OOD 衡量的是
"**没见过的书**"——两者不再是同一件事的两种说法。

---

## 5. 作废范围

以下产物**不进任何结论表**，仅作历史记录保留，目录**不删除**：

| 作废项 | 目录 | 作废理由 |
|---|---|---|
| 8 本四臂 | `runs/2026-11-24-four-variant` | 8 本 base 口径，词表与切分均为旧定义 |
| 20 本基线 | `runs/2026-11-28-b3-20books-retry6` | 20 本 extra 口径，含剔除清单书目 |
| 40 本 | `runs/2026-11-28-b3-40books`、`runs/2026-11-29-b3-40books` | 40 本但 Test-OOD 为 105/1400、且 153 在训练集内 |
| 40 本 ext | `runs/2026-11-29-b3-40books-ext20` | 同上，另含 ext 20 本叠加 |
| A1 | `runs/2026-12-02-arch-a1-tie` | 建于作废口径之上 |
| **C0** | `runs/2026-12-02-arch-c0-untied256` | 31 本口径 + 31.7197% 剔除清单 + 153 在训练集；checkpoint 与 metrics 仅留作"31 本口径"历史记录 |
| C1（旧） | `runs/2026-12-02-arch-c1-tied256` | 同 C0；且在 epoch 01 batch 13200 被杀，无 `finished.json` |
| A2 两臂 | `runs/2026-12-02-arch-a2-awd`、`-awd-only` | 同 A1 |

C0 的历史原件一个字节都没改：`supervisor.exit.txt` 仍写 `wrapper exit 125`（pre-fix 值），
`thermal/finished.json` 记 `exit_code=0`。两者不一致是已知的历史状态，**不得**用前者当 C0 的退出码。

---

## 6. 半库子集

| 项 | 值 |
|---|---|
| 文件 | `data/corpus/subsets/half_4245162_seed42.json` |
| subset_seed | 42 |
| 预算 | 4,245,162 |
| 选中本数 | 21 |
| 实际 token | **4,245,164** |
| 偏差 | **+2**（+0.0000%） |
| 生成器 | `code/tools/sample_half_corpus.py`（seeded 贪心 + 多轮重启 + 局部交换；同 seed 逐位可复现） |

选中 id（升序）：
`27, 105, 121, 141, 507, 550, 599, 768, 1342, 1438, 2432, 2860, 2870, 3044, 3067, 4301, 4412, 4526, 5140, 29890, 41286`

其中 `tier=base` 的 6 本（105、121、141、550、768、1342）来自 `data/books/`，其余 15 本来自
`data/candidates/_cache/`。v2 管线按 manifest 的 `path` 解析，不再假设"base 只在 books、extra 只在 _cache"。

**声明的一项设计选择**：`A04_tied256_base_s43`（原 seed43）臂共用**同一份** seed42 子集。这样该臂只变动训练 seed（43），
把语料固定住，它才是干净的 seed 敏感性对照；若把子集也跟着换成 seed43 生成，语料与 seed 会同时变，
两个因素纠缠。如需语料级 seed 敏感性，另生成一份子集文件即可，不影响本臂。

---

## 7. 词表五档与定档规则

38 本 train 全文建表（8,261,242 token），145/153 只用于算 OOV，不进表。

**词表来源（口径锁定）**：`data/corpus/vocab_mf4.json` 自述 `corpus_books=38`、`corpus_tokens=8,261,242`、
`manifest_path=data/corpus/manifest_v2.json`、`min_freq=4`、`V=28,181`、`generated_at=2026-12-03T10:57:37+08:00`、
`manifest_sha256=521d0fbc6f9790b00147f2227ba3852b813ff4e55d5e024fbf9d4fdc79a55b31`。即
**词表 = 38 本训练书的训练流、surface 词形、mf=4、V=28,181**。8 本四臂版（V=10,624 / 31 本口径）已作废并归档到
`archive/2026-12-03-pre-v2`，此后只作为参数公式的历史锚点出现，不是现行词表。

**两个 OOV 不要混用**：

- **训练流自身 OOV = 0.4962%**：词表内 28,181 个类型合计覆盖 **8,220,251** token，与其建表的 8,261,242 token
  （38 本全文本流，含 train/val/Test-ID 切分）相差 **40,991**，即 mf=4 截断后落到 `<unk>` 的 token
  （8,220,251 / 8,261,242 = 99.5038% 覆盖率）。这部分是真实的梯度信息损失，与 OOD 无关。
- **test_ood OOV = 12,472 / 2.2502%**：145 / 153 两本只测不训、**不进词表**，所以它们的 OOV 才这么高。
  这个数衡量 OOD 泛化难度，不是训练损失；两者分母不同（8,261,242 vs 554,267），不能相加也不能互相替代。

| min_freq | V | coverage_token | coverage_type | OOV(145) | OOV(153) | OOV 合计 | Δ vs mf=3 | 总参数(untied@256) | 总参数(tied@256) | 输出层占比 | 单 epoch 估算(s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 31,974 | 0.9964 | 0.5779 | 0.0220 | 0.0185 | 0.0209 | 0.0000 | 18,639,335 | 10,453,991 | 0.4409 | 1,144.7371 |
| **4** | **28,181** | **0.9950** | **0.5093** | **0.0237** | **0.0201** | **0.0225** | **+0.0016** | **16,693,526** | **9,479,190** | **0.4339** | **1,008.9397** |
| 5 | 25,635 | 0.9938 | 0.4633 | 0.0274 | 0.0217 | 0.0255 | +0.0046 | 15,387,428 | 8,824,868 | 0.4282 | 917.7874 |
| 6 | 23,579 | 0.9926 | 0.4262 | 0.0288 | 0.0233 | 0.0270 | +0.0061 | 14,332,700 | 8,296,476 | 0.4228 | 844.1783 |
| 8 | 20,643 | 0.9903 | 0.3731 | 0.0312 | 0.0257 | 0.0294 | +0.0085 | 12,826,532 | 7,541,924 | 0.4136 | 739.0632 |

**定档规则**：以 mf=3 的 OOV 合计 0.0209 为基线，取满足 `Δ ≤ 0.0020` 的**最大** min_freq。

- 合格档：`{3, 4}`（mf=5 的 Δ=0.0046 已超阈值）
- **选定：mf=4，V=28,181**
- 参数公式自检（V=10,624，旧 31 本口径锚点，作废历史，非现行词表）：untied = 10624×513 + 2,236,673 = **7,686,785**（命中旧 C0 锚点）；
  tied = 10624×257 + 2,236,673 = **4,967,041**（命中旧 C1 锚点）。现行 V=28,181 的参数见表内 mf=4 行。
- 冻结文件 `data/corpus/vocab_mf4.json` 的 `V` 实测 **28,181**，与上表一致；
  `data/corpus/vocab_mf3.json`（V=31,974）保留作建表器与报告同源性的交叉校验。

单 epoch 估算是**上界**：按 C0 实测 per-step 0.014335 s × 新步数 26,533 × (V/10,624，旧锚点折算比) 折算，
把 softmax 增长摊到全部步上，偏保守。C0 重跑后的实测约 **510 s/epoch**（见第 10 节）。

---

## 8. 队列重写与每臂预算

23 个 extra id 从全部臂中删除，改为引用 subset 文件；超参一律不动（A01 的算法开关原样保留）。

| 臂 | 状态 | 语料 | embed/hidden | tying | 控制变量 | 输出目录 |
|---|---|---|---|---|---|---|
| A02_untied256_base_s42（原 C0） | done（epoch 26 early stopping，exit 0） | seed42 子集 | 256/256 | untied | 去 weight tying，输出层独立参数化 | `runs/2026-12-03-corpus-v2/a02-untied256-base-s42` |
| A01_tied256_base_s42（原 C1） | done | seed42 子集 | 256→256/256 | tied | 基线：weight tying @256，seed 42 | `runs/2026-12-03-corpus-v2/a01-tied256-base-s42` |
| A03_untied128_base_s42（原 T128） | done | seed42 子集 | 128/256 | untied | 去 tying 且嵌入宽度降到 128 | `runs/2026-12-03-corpus-v2/a03-untied128-base-s42` |
| S1a | superseded | seed42 子集 | 默认 | untied | 层间 attn 串行（已被 A07 取代，留档） | `runs/2026-12-03-corpus-v2/s1a-inter-serial` |
| S1b | superseded | seed42 子集 | 默认 | untied | 层间 attn 残差门控（已被 A07 取代，留档） | `runs/2026-12-03-corpus-v2/s1b-inter-resgate` |
| S2 | blocked | seed42 子集 | 默认 | untied | copy 提名 lemma（机制未实现，留档） | `runs/2026-12-03-corpus-v2/s2-copy-lemma` |
| S3 | **gated** | seed42 子集 | 默认 | untied | 加法输出层（P1 已测为负结果，未放行） | `runs/2026-12-03-corpus-v2/s3-additive` |
| S4 | blocked | seed42 子集 | 默认 | untied | 三支柱叠加（机制未实现，留档） | `runs/2026-12-03-corpus-v2/s4-stack` |
| A04_tied256_base_s43（原 seed43） | done | seed42 子集（同块共用） | 256/256 | tied | 同 A01，仅换 seed 43 | `runs/2026-12-03-corpus-v2/a04-tied256-base-s43` |
| A05_tied256_copyembed_s42（原 C1_copy_embed） | done | seed42 子集 | 256/256 | tied | copy 打分替换为共享嵌入点积 | `runs/2026-12-03-corpus-v2/a05-tied256-copyembed-s42` |
| A07_tied256_interlyr_s42（原 C1_inter_甲） | done | seed42 子集 | 256/256 | tied | 层间注意力，α 零初始化 | `runs/2026-12-03-corpus-v2/a07-tied256-interlyr-s42` |
| A08_tied256_interlyr_s43 | done（13 轮早停，e9 最优，exit 0） | seed42 子集（同块共用） | 256/256 | tied | 同 A07，仅换 seed 43；层间注意力 | `runs/2026-12-03-corpus-v2/a08-tied256-interlyr-s43` |
| A06_tied256_copyresid_s42（原 C1_copy_resid） | done（Test 指标可用；`both.pt` 缺失，见 §13.17 与 FAILURE_ANALYSIS.md §5） | seed42 子集 | 256/256 | tied | copy 打分零初始化残差 | `runs/2026-12-03-corpus-v2/a06-tied256-copyresid-s42` |

九条臂 `lock_mhz` 全部为 **1900**（磁盘见 `state/training_queue.json`、
`state/thermal_ladder.json`），臂内、臂间都不再换频。

每臂语料（实测，8 臂完全一致，这正是同块可比的前提）：

| 流 | token |
|---|---:|
| train（21 本的 80%） | 3,396,125 |
| val（21 本的 10%） | 424,514 |
| Test-ID（38 本的 10%） | 826,139 |
| Test-OOD（145+153 全文） | 554,267 |

新目录命名 `runs/2026-12-03-corpus-v2/<arm>/` 是刻意的：旧目录保持"31 本口径"历史原样，重跑不覆盖。

---

## 9. 与旧口径的差异对照

| 维度 | 旧口径（作废） | 新口径 |
|---|---|---|
| 训练书 | 8 本 base + 23 个 extra id（31 本） | 38 本 first-class（含 105、1400） |
| 训练流 token | 4,626,029 | 3,396,125（子集 80%） |
| 词表来源 | 8 本 base 的**训练段** | 38 本的**全文**，一次冻结 |
| 词表大小 | V=10,624 | V=28,181（mf=4） |
| extra 书待遇 | 只带文本、不带标签；只有前 80% 进训练流，**不产生 val/test_id** | 与 base 完全同权，每本都有 80/10/10 |
| **Test-ID** | 8 本的 10% | **38 本的 10%（826,139 token）** |
| **Test-OOD** | 105 Persuasion、1400 Great Expectations | **145 Middlemarch、153 Jude the Obscure** |
| OOD 与训练集的作者关系 | 917/946/63569 构成作者级泄漏（"同作者新书"） | 必然同作者（见第 11 节），测的是"没见过的书" |
| 模型规模（A02 结构，原 C0） | 7,686,785 | 16,693,526 |
| 模型规模（A01 结构，原 C1） | 4,967,041 | 9,479,190 |
| 队列语料表达 | 每臂写死 23 个 id | 每臂引用 `subset.json` |

---

## 10. 语料闸门（fail-closed）与起跑取证

**闸门位置**：`train.py` 护栏链中 `config_paths_outside_tree()` 之后、`collect_snapshot()` 之前。
拒启时不写 `code_snapshot/`、不进数据准备。

**检查顺序**：① id 必须 ∈ 40 本 manifest → ② 每条 id 的 manifest `path` 文件必须存在且非空 →
③ subset 文件与 manifest 的 sha256 一致性 → ④ corpus contract 必须为 `v2`。

**实测拒启**（子进程真实退出码 2）：

```
[Error] refusing to start: corpus gate rejected the training set:
  - training id 999999 is not listed in the corpus manifest
```

```
[Error] refusing to start: corpus contract rejected the subset:
  - corpus contract mismatch: current='v1-8base-vocab', required='v2'. ...
```

（第二条是在 v2 管线落地前抓的，用于证明互锁不是恒真桩；管线落地后 `CORPUS_CONTRACT` 已翻为 `v2`。）

**起跑取证（C0）**

| 项 | 值 |
|---|---|
| arm / runner | C0 / `train_queue.py run`（pid 43404，常驻） |
| supervisor | `arch_arm.ps1`，child_pid 41128 |
| run_dir | `runs/2026-12-03-corpus-v2/c0-untied256` |
| code_snapshot | `manifest.json` 8,826 B，11:36:05 生成 |
| 首条 epoch 行 | `epoch 01 | batch 400/26527 | loss 6.7895` |
| 首条热采样 | 79.0 °C / 83.69 W / **clock 1950 MHz** / util 69%（attempt01 历史采样，旧锁频；20:4x 起现行固定 1900） |
| `thermal/finished.json` | 不存在（未提前收尾） |
| 下一臂 | C1 已排队（`pending`） |
| 实测参数 | 16,693,526（= V×513 + 2,236,673，与表一致） |

墙钟估算（实测：100 s 跑完 5,200 batch，255 s 跑到 14,000 batch，约 55 batch/s）：单 epoch 约 **480–510 s**；
若按 C0 旧口径在第 26 轮早停，单臂约 3.5–3.7 h，8 臂 + 8×600 s 冷却约 **30–31 h**。这是估算，早停轮次与温控降频都会影响。

---

## 11. 作者重叠：测的是没见过的书，不是没见过的作者

新 Test-OOD 必然与训练集同作者，这是这套设计的固有属性：

| 测试书 | 作者 | 同作者训练书 | 训练 token |
|---|---|---|---|
| 145 Middlemarch | George Eliot | 507、550 | 342,223 |
| 153 Jude the Obscure | Thomas Hardy | 27、3044 | 342,039 |

闸门**只记录不阻断**，写进每个 run 的 `results/data_stats.json` 的 `author_overlap` 键，
并带固定注释：`test books share authors with the training set by design; this measures unseen books, not unseen authors`。

因此本项目的 OOD 结论只能表述为"对未见过的**书**的泛化"，**不得**表述为"跨作者迁移"。
旧口径恰恰相反（917/946/63569 让"OOD"退化成同作者新书），两者的语义不可混谈。

---

## 12. 遗留与未决

1. **v1 路径仍在**：不带 `--subset-file` 的旧调用仍按 8 本 / 2 本跑，供既有测试与历史复现；v2 为显式 opt-in。
2. **队列遇错即停**：`run` 的语义是任一臂非零退出即标 `FAILED` 并halt（既有设计，未改）。这是安全侧选择，但意味着无人值守时一臂数值失败会中断后续臂。
3. **gated 不放行**：S3 仍因 P1 的负结果保持 `gated`，不在本计划放行范围内。
4. **口径更正未回写**：`curated_38.json` 的 `summary.train_tokens_total` 未改（它是原 38 本的和，本身没错），40 本合计 8,815,509 以 `manifest_v2.json` 的 `counts` 为准。
5. **新增工具**（均已在仓库内）：`build_corpus_manifest.py`、`sample_half_corpus.py`、`build_vocab_report.py`、`freeze_vocab.py`、`rewrite_queue_v2.py`、`preflight_queue.py`。

---

## 13. 起跑实测与温控阻塞（2026-12-03 11:36–11:46）

C0 在 v2 契约下真实跑到 epoch 01 收尾，随后被温控按设计停住。这一节是实测，不是计划。

**epoch 01 实测**

| 项 | 值 |
|---|---|
| train loss | 5.0781 |
| val loss | 4.6317 |
| val ppl | 102.69 |
| word ppl | 171.97 |
| 单 epoch 墙钟 | 490.6356 s |
| 步数 | 26,527 / epoch（与 dry-run 预估 26,533 一致） |
| 吞吐 | ≈ 54 batch/s |

**温控事件（attempt01，旧策略：crit 83 / 锁频 1950）**

| 项 | 值 |
|---|---|
| crit 阈值 / 连续采样数 | 83.0 °C / 3（旧默认值，现已改为 85.0 / 见 13.3） |
| warn 阈值 | 78.0 °C |
| 实测 peak / mean | 83.0 °C / 79.0 °C |
| peak power | 85.44 W（功耗墙实测 175.00 W，未动） |
| SM 锁频 | 1950 MHz（`-lgc` 生效，`finished.json` 记 `clock_released: true`） |
| 采样数 | 33 |
| 触发时间 | 11:41:29，哨兵内容 `{"source":"thermal-watchdog","temp_c":83.0}` |

### 13.2 归因：不是训练发散

**上一轮 C0 是被 crit=83 在收尾评估阶段杀掉的，不是训练发散。** 证据链逐条可查，不是推测：

1. 11:41:29 crit 命中 3 连续采样，看门狗写 `state/control/stop_after_epoch.flag`
   （`{"source":"thermal-watchdog","temp_c":83.0}`）；
2. 训练按设计在 epoch 01 边界停下并落盘 `epoch_01.pt`（epoch 01 指标见上表，正常收敛区间）；
3. **随后**才开始收尾评估：Test-ID 826,139 + Test-OOD 554,267 + early/late mention 子集。
   v2 把 Test-ID 从"8 本的 10%"扩到"38 本的 10%"，评估量涨了约 8 倍；
4. 评估耗时超过 `--thermal-grace-s 300`，看门狗在评估中途 TerminateProcess，
   wrapper 报 `exit 1`（约定的暂停码是 `10`），队列据此判 `FAILED`；
5. `results/` 只剩 `both_history.json`（epoch 01）、`data_stats.json`、`run_manifest.json`、
   `both_training.png`，**`both_metrics.json` 从未产出**；`wrapper.err.log` 无 traceback。

即：训练侧是正常收敛后被策略叫停，评估侧被 grace 计时裁掉，两件事叠起来才丢了 metrics。

### 13.3 定稿热策略

| 项 | 定稿值 | 说明 |
|---|---|---|
| warn 阈值 | 78.0 °C | 不变 |
| crit 阈值 | **85.0 °C** | `gpu_thermal_log.py` 默认值 + `arch_arm.ps1` **显式传** `--thermal-crit-c 85`，`thermal_policy.crit_c` 可事后追 |
| 连续命中数（快通道） | 3 | `--thermal-crit-strikes 3` |
| 滑窗通道 | **window 6 / hits 3** | 最近 6 次采样中 ≥3 次 ≥ crit 即触发；参数化，写进 `thermal_policy` |
| 收尾评估 grace | **900 s** | `--thermal-grace-s 900` 显式传；且优雅暂停路径不再被 grace 裁掉（见 13.4） |
| 锁频 | **1900 MHz**（固定，见 13.5） | `-lgc` 在 Popen 前、`-rgc` 在 finally |
| 功耗墙 | 175.0 W，**只观测不设置** | 起跑采一次（`nvidia-smi -q -d POWER`，`--query-gpu=power.limit` 在本机返回 `[N/A]`），写 `power_limit.{requested_w, current_w, delta_pct, within_tolerance, status}`；偏离 >1%（175 ± 1.75 W）打 `[Thermal][WARN]`；读不到记 `status="unknown"`，**不 fail closed** |
| 待机冷却判据 | **连续 3 次采样 `temperature_c < 70`**，仅此一项 | util / 显存 / 功耗只作遥测写进 `idle_before_launch`，不参与 gate |
| 退出码语义 | 0 正常 / **10 优雅暂停** / 1 wrapper 异常 / 2 前置校验拒启 | 队列据此区分 `PAUSED` 与 `FAILED` |

`util` 为什么退出判据：本机 WDDM 下 `--query-compute-apps` 把图形进程（dwm/explorer/Chrome/Doubao/Taskmgr）也算计算进程，
"非空即占用"恒真；`utilization.gpu` 在空载 375 MHz 下 0–42% 乱跳（桌面合成）。显存基线 756–791 MiB 也贴得太近。
三者都测不出"有没有人在算"，所以**一律降级为遥测**，判据只留温度这一项。

### 13.4 结构修复：优雅暂停仍然产出 metrics

旧行为：crit → 写哨兵 → epoch 边界暂停 → 收尾评估 → 超 grace 被杀 → exit 1 → `both_metrics.json` 缺失。
新行为：

- 优雅暂停路径**用 best checkpoint 跑完收尾评估并写出 `both_metrics.json`**，再以 **exit 10** 退出；
- 收尾评估不计入 grace（选实现代价最小的一条：grace 提到 900 s 且显式传参，并让评估阶段处于 grace 覆盖之外）；
- 回归用例断言"注入 crit → 退出码 10 且 metrics 文件存在"，另有 finally 释放锁频的断言。

### 13.5 锁频：阶梯退役，九臂固定 1900 MHz

原设计是"锁频阶梯"：C0 固定 1900，C0 干净跑完才让 C1 试 1950，1950 出一次 graceful-stop 就永久回 1900。
**该阶梯设计于 2026-12-03 退役**；现行口径是**九臂固定 1900 MHz**，不走阶梯、不解锁。

需要写明的实测与决定：三档实测（13.9）里 **1950 反而更凉**（peak 83.0 °C / mean 79.12 °C），
而 **1900 档实测 peak 85.0 °C / mean 82.31 °C**；即 1950 实测温度更低，但**操作者决定固定 1900 MHz**。
这不是"1900 更凉"的表述——温度对比以 13.9 三档实测表为准，1900 是人为选定的固定档。

现状（磁盘已生效）：

- `state/thermal_ladder.json`：`retired: true`、`fixed_mhz = 1900`、`current_mhz = 1900`、
  `retired_reason: "user decided fixed 1900 on 2026-12-03 20:4x (1950 measured cooler but 1900 chosen)"`、
  `test_1950.status = "retired"`；
- `code/tools/arch_arm.ps1`：`$LockMhz = 1900`（第 23 行），`--lock-mhz "$LockMhz"`（第 128 行）显式传给
  `gpu_thermal_log.py`，`-lgc 1900,1900` 由 `clock_lock` 分支下发，`-rgc` 仍在 wrapper 的 `finally` 里，
  **训练一结束必定解锁**；
- 队列九条臂全部 `lock_mhz: 1900`，**臂内、臂间都不再换频**；
- `thermal_policy.clock_lock` 仍记 `requested_mhz` / `actual_mhz` / `acquired` / `released`，用于事后核对锁频是否真的生效
  （训练中 `nvidia-smi --query-gpu=clocks.sm` 应稳定在 1900，实测 1895–1900 属正常粒度）。

历史遗留（跨频记录，仅作历史，不代表现行锁频）：C0 是一条跨频臂——`epoch 01` @1950、`epoch 02`–`epoch 15` @1900、
`epoch 16`–`epoch 26` @1950（19:43 续跑那一轮）；**自 2026-12-03 20:4x 起，全部臂固定 1900 MHz**。
锁频只改速度，理论上不改结果，但 cuBLAS/cuDNN 可能因频率选到不同 kernel，差异应在浮点噪声级——**不当零**。

### 13.6 第二次起跑（14:57）：被续跑校验误判拦下

`--resume epoch_01.pt` 在冷却放行后立即失败，exit 2，**任何训练步都没跑**：

```
[Error] Resume failed closed: Resume checkpoint configuration does not match the current run: ['raw_embed_dim']
```

成因：checkpoint 的 `config` 由 `to_resolved_dict()` 写出，多一个 `raw_embed_dim` 且把 `embed_dim` 覆盖成 resolved 值；
校验侧拿 Config 的 asdict 去比，只忽略了 `resolved_embed_dim`，漏了 `raw_embed_dim`。修法是**两边都归一化到 `to_resolved_dict()` 再比**
（只把 `raw_embed_dim` 加进忽略集会漏掉 tied 臂：embed 128/hidden 256 的 ckpt 里 `embed_dim` 已被写成 256，会第二次炸）。

顺带一条实测：这次冷却判据（温度 + util≤5% + mem<800）在**第 6 个采样、300.2 s** 才放行
（util 36/42/38 → 2/4/0%，mem 782/782/791 → 756/756/756）。所以旧判据不是死锁，但是**脆的**——
换个窗口活跃的时段就会卡住，这也是 13.3 改判据的直接原因。

### 13.7 现状：C0 已从 epoch_02 续跑

- 代码侧（crit 85 / 1900 / grace 900 / 功耗墙只读观测 / all 变体哨兵 / 冷却只看温度 / WARN 状态机 / CRIT 滑窗 / 锁频阶梯 / 事件台账）全部落地；
- `pytest` 主体组 **197 passed, 1 skipped**，`test_control_api.py` **5 passed**，`test_thermal_p0.py` **8 passed**，`ruff check code` 全绿；
- 续跑校验归一化后，`--resume epoch_01.pt` 成功：日志 `[Resume] restored epoch 1 | continue at epoch 02 | best_val_loss 4.6317`；
- **epoch 02 实测**：`train 4.7159 | val 4.5087 | val ppl 90.81 | word ppl 153.05 | 7m 57s`（1900 MHz，对比 epoch 01 的 490.6356 s，约慢 3%）。

一条口径更正：**收尾评估只在 run 结束（训练完或优雅暂停）时跑一次，不在每个 epoch 边界跑**。所以 epoch 02 的收尾行证明的是"epoch 边界干净、无中断"；
"评估不再被杀"的正面证据要等 C0 终止时才产出（届时 `both_metrics.json` + exit 10 或 0）。

### 13.8 看板曾显示 idle：四处观测缺陷（已修，非浏览器缓存）

C0 在跑（`train.py` pid 15784）时 `/api/status` 却返回 `active: null, state: "idle"`，根因是四处时间戳/指针问题，均已修：

1. **上一轮的 `finished.json` 把在跑的臂判死**——14:57 那次 exit 2 的记录一直没轮转。现在臂启动/续跑前把它轮转为 `finished.prev-<时间戳>.json`，且 `_refresh_active()` 只承认 `finished_at > active.started_at` 的退出证据。
2. **`active_run.json` 缺失、C0 状态位停在 `PAUSED`**——续跑路径现在也写 active 记录（带 `resumed`）并把该臂置 `running`；pid 判活失败时增加**日志新鲜度兜底**（`training.log` 或 `heartbeat.json` 120 s 内有写入即仍判 running）。active 文件丢失时按队列臂 + 新鲜证据重建（`reconstructed: true`）。
3. **控制面跑的是旧代码**——旧 `control_api`（pid 42592，10:17 启）的 payload 没有 `thermal` 段；已重启（新 pid 33156）。
4. **epoch 落后一整轮**——`_current_epoch()` 原来只看 `checkpoints/epoch_*.pt`。现在优先从 `training.log` 尾部解析 `epoch NN | batch M/total`，checkpoint 仅作兜底，payload 输出 `epoch / step / total_steps`。

重启后实测（同一时刻）：`state: "running"`、`arm_id: "C0"`、`epoch 15`、`step 6000 / 26527`、`gpu` 与 `thermal` 段齐备，队列 C0 为 `running`。

### 13.9 四次真实高温暂停与三档实测对照（定论：固定 1900）

真实暂停共**四次**（台账 `state/thermal_incidents.json`，`count = 4`、`escalation.derated_to = null`、`alert_sent = true`）：

| # | 时间 | crit | 锁频 | epoch | 结果 |
|---|---|---|---|---|---|
| 1 | 11:41:29 | 83.0 °C | 1950 | 01 | 优雅暂停（评估被 300 s grace 裁掉，无 metrics） |
| 2 | 17:53:03 | 85.0 °C | 1900 | 15 | 优雅暂停，`both_metrics.json` 正常产出（17:52:55，`paused: true`） |
| 3 | 18:59 | 83.0 °C | 1950 | 16 | 优雅暂停，exit 10，`epoch_16.pt` 完整落盘 |
| 4 | 21:24:14 | 82.0 °C（窗口内命中过 crit） | 1900 | 03（C1） | 优雅暂停，exit 10，`epoch_03.pt` 与 `both.pt` 落盘；**队列自动续跑本臂**（`pause_count = 1`），21:36:21 从 `epoch_03.pt` 继续 |

台账曾被重复记账三次（17:53:06 与 17:55:53 是同一次；18:59:18 与 19:09:19 是同一次；21:24:18 与 21:34:19 是同一次——最后一次是臂重启时又记了一遍），
均已去重。`derated_to` 曾被写成 1800，但**队列锁频从未执行过 1800**——那是记了一个不存在的决定，已清空；同理第 3 次暂停的台账行
`lock_mhz` 记为 0，原因是当时 `arch_arm.ps1` 的 `--lock-mhz` 参数被误删，而 GPU 实际仍采到 1950 MHz、peak power 86.96 W
（锁定功率带内），该参数已补回。注意：上表第 1、3 行的 1950 与 83.0 °C 是**历史事件记录**，不是现行锁频或现行 crit 阈值；
20:4x 起的现行 attempt，`clock_lock` 记 `requested_mhz = actual_mhz = 1900`。

**第 4 次暂停同时是 B 条"暂停后自动续跑"的真实环境首验**：exit 10 → 队列判 `PAUSED`、`pause_count = 1`，自动指向 `epoch_03.pt` 续跑，
全程无需人工介入（此前该路径只有单测覆盖，从未在真机跑过）。

**三档实测对照**（同一台机器、同一条臂 C0、同 batch 128 / 半库；以下三行均为历史实测归档）：

| 锁频 | peak | mean | peak power | 备注 |
|---|---|---|---|---|
| 解锁 | **87.0 °C** | — | **117.7 W** | clock 冲到 2475 MHz，**6 分钟内两次 crit 命中** |
| 1900 MHz | **85.0 °C** | **82.31 °C** | 88.12 W | 17:53 那次 crit 就发生在这一档 |
| 1950 MHz | 83.0 °C | 79.12 °C（epoch 16 全程 68 采样；epoch 01 为 79.0） | 86.96 W（epoch 01 为 85.44） | 零 crit 到 epoch 16 边界 |

实测事实：**1950 档比 1900 档更凉**（peak −2.0 °C、mean −3.19 °C），同功耗带内更快；机理是 1950 不在最高 boost 档上，
GPU 不会反复冲到 2475 MHz / 117 W 那一档，功耗稳定在 86–88 W。但**操作者决定固定 1900 MHz**（见 13.5）；
本节不把 1950 的更凉实测读成"应改回 1950"。解锁通道因此被永久关闭——它不是"多给一点性能"，而是把 GPU 推进了 crit 区间。

结论（已定稿并写入 13.5）：**九臂固定 1900 MHz，不走阶梯、不解锁**；压暂停频率靠 crit 85 与只看温度的冷却判据，
不靠降频。速度侧（历史 epoch 记录）：epoch 01 @1950 = 490.6356 s、epoch 02 @1900 = 477.0 s，epoch 16 @1950 全程 7–8 min/epoch、
约 60 batch/s（26527 batch/epoch）；epoch 01 的差值是预热与首次编译，不能当减速证据。

### 13.10 数值伪影：分频 ppl 被 e^20 截断（不得当模型缺陷）

`both_metrics.json` 的分频桶里：

| 桶 | 切分 | loss | perplexity |
|---|---|---|---|
| `freq_3_5` | test_id | 20.3481 | 485165195.4097903（= e^20） |
| `freq_3_5` | test_ood | 21.1020 | 485165195.4097903（= e^20） |
| `freq_6_20` | test_id | 16.7167 | 1.82e7 |
| `freq_6_20` | test_ood | 16.4188 | 1.35e7 |

`freq_3_5` 两侧 ppl **精确相等**且等于 e^20，是 loss 被上限截断后的产物，不是真实困惑度；`freq_6_20` 虽未截断，
但 16 nats 量级同样只说明这两个桶基本没学到（top1 分别为 0.16% / 0.13%）。引用口径：
**要么标 "clamped at e^20"，要么只给 loss 不给 ppl**，不得写成模型缺陷或异常。

### 13.11 单实例守卫：同 run_dir 不许有两个训练进程

同一 run_dir 上出现过多实例并存，吞吐从 ≈58 掉到 ≈19 batch/s，且两个进程会在 epoch 边界同时写 `epoch_NN.pt`。
已落地硬约束（`code/tools/train_queue.py`）：

- 以 **run_dir 为键**，在拉起 wrapper **之前**用 `O_CREAT|O_EXCL` 独占创建 `state/control/run_claims/<sha12>.lock`，写入 `holder_pid / claimed_at / arm_id / source`；创建失败即拒绝启动，报 `run_dir already claimed by pid <pid> since <ts>`，并把理由落 `state/control/last_refusal.json`、经 `/api/status` 的 `last_refusal` 暴露；
- 占用**覆盖整个冷却窗口**：冷却等待期间不释放，所以"冷却中第二次 start"也会被拒；
- 释放点只有三处：臂到终态 reconcile、`stop_now`、foreground 结束；
- 陈旧占用只在 `holder pid 已死` **且** `training.log/thermal/heartbeat` 超 120 s 未动时才允许接管，并写 `claim-takeover` 审计行。

回归：新增 3 条用例（重复进入守卫被拒且不产生第二个子进程、`run()` 循环拒绝、陈旧占用接管），主体组 205 passed / 1 skipped。
真实场景复验：C0 由 runner pid 2764 持有 `run_claims/b90484d32e0e.lock`，`python` 进程里真正的 `train.py` 只有 1 个。

**一条会误导排查的观测陷阱**：`gpu_thermal_log.py` 的命令行把被监管的 `train.py` 整条命令作为尾参（`-- ... code\train.py ...`）带着，
所以按命令行**子串**匹配 `train.py` 会把温控进程也数成一个"训练进程"，看起来像两个实例在抢卡。判实例必须排除
`gpu_thermal_log.py` 自身，或者直接比对 `nvidia-smi --query-compute-apps=pid`。

### 13.12 运维纪律：训练在跑时不改代码、不重启训练（2026-12-03 19:4x 起生效）

判实例只是必要条件，真正把 epoch 弄丢的是"边跑边改"。以下条款为硬约束，从 2026-12-03 19:4x 起生效：

1. **训练在跑时不许 kill runner，也不许为了"顺手改代码"重启训练**。被监管的 `train.py` 与 `gpu_thermal_log.py` 属于同一条 attempt，同起同落。
2. **要改的代码先改好、测试跑完**（主体组 + `test_control_api.py` + `test_thermal_p0.py` 三组，`ruff check code` 全绿），
   然后**等当前臂自己走到 epoch 边界自然暂停或整臂结束**再切；不允许人为打断一个正在算的 epoch。
3. **唯一允许自动动进程的路径是温控暂停后的自动续跑**（crit → 哨兵 → epoch 边界 exit 10 → 队列自动续跑本臂，每臂最多 3 次）。
   除此之外，任何进程级动作都要等人明确指示。
4. 一次 `arch_arm.ps1` 改动 + 重启的代价是：当前 epoch 的 7–8 分钟计算全部作废、`epoch_NN.pt` 不落盘、`both_metrics` 不更新。
   三次人为中断（11:41 之前的重复启动、19:15 的改 ps1 重启、19:39 的宿主清进程）合计损失已超两个 epoch。

### 13.13 19:39 全线中断：宿主级清进程，不是温控

现场（19:42 核实）：

| 观测 | 值 | 含义 |
|---|---|---|
| `train.py` / `gpu_thermal_log.py` / `train_queue.py` | 全部为 0 | 三层一起消失，不是子进程先死 |
| `training.log` 末行 | 19:39:11 `epoch 19 \| batch 26400/26527` | 差 127 batch 到边界，checkpoint 未写 |
| `heartbeat.json` | 19:39:23 | 温控侧也是被动终止 |
| `supervisor.exit.txt` | 仍是 18:59 的 `wrapper exit 10` | 本轮**没有**正常收尾记录 |
| `wrapper.err.log` | 空 | 不是异常/崩溃 |
| 控制面 `127.0.0.1:8765` | 连接被拒，`api.pid` 仍是 33156 | 连控制面一起被杀 |

结论：**不是温控触发、不是 wrapper 异常、不是队列逻辑**，而是宿主层面同时清掉了全部相关进程（三个训练侧进程 + 控制面一次死）。
`epoch_19.pt` 未落盘，该 epoch 的约 7 分钟作废；最后完整 checkpoint 为 `epoch_18.pt`（19:32:29，267,172,333 B）。

恢复流程（幂等，可复用）：

1. 确认零残留进程（按 13.11 的判实例方式，排除 `gpu_thermal_log.py` 子串误判）；
2. 重启控制面（`pwsh -NoProfile -File code\tools\control_plane.ps1`），`GET /api/status` 必须 200；
3. **归档旧标记**，否则旧 exit 10 / `finished.json` 会把新 attempt 立刻判死：`supervisor.exit.txt` → `*.stale-<stamp>`、`thermal\finished.json` → `*.stale-<stamp>`、`thermal\thermal-attempt01.json` → `*.stale-<stamp>`；
4. 队列 C0 改 `PAUSED`、`--resume` 指向最新完整 checkpoint（本次 `epoch_18.pt`）；本次续跑腿沿用当时的 `lock_mhz = 1950`（历史记录；20:4x 起现行固定档为 1900，见 13.5）；
5. `train_queue.py run` 单实例拉起，`run_claims` 由 runner 原子占用（本次接管了死掉的 21340 的陈旧占用，`holder_pid` 变为 2764）。

恢复后实测（19:47，历史续跑腿）：`[Resume] restored epoch 18 | continue at epoch 19 | best_val_loss 4.3354 | patience 0`，
`epoch 19 | batch 200/26527 | loss 4.2810` 为首行，`--lock-mhz 1950`、GPU 81 ℃ / 85.95 W / 1950 MHz、约 62 batch/s、队列 C0 = `running`。
该 1950 读数属 epoch 16–26 跨频段的历史记录；现行固定锁频为 1900 MHz。

### 13.14 前台拉起路径不写 active 记录：C1 在看板上显示 idle（已修）

C0 结束、队列自动接上 C1 之后，`/api/status` 返回 `state: "idle"`、`arm_id: null`，而 C1 实际已经在跑 epoch 02（`training.log` 前进到 batch 9600）。这不是 13.8 那四处缺陷的复发，而是一处**独立的前台拉起缺陷**：

- `run()` 顺序取臂后调用 `_run_one_foreground()`，该函数只做三件事：占 `run_claims`、写 launch contract、`subprocess.run` 阻塞等 wrapper 退出；
- 它**既不把臂置 `running`，也不写 `state/control/active_run.json`**（置 `running` + 写 active 的两处分别在 `start()` 与 `_reconstruct_active()` 里，前台路径两样都没有）；
- 于是看板读了队列（该臂仍 `pending`）+ 不存在的 active 记录，只能报 idle。

修复（`code/tools/train_queue.py::_run_one_foreground`）：改为 `Popen` 拿到 wrapper pid，**在等待之前**完成三件事——队列臂置 `running` 并落盘、`save_active()` 写入 `{arm_id, supervisor_pid, run_dir, started_at, resumed}`、写 `foreground-start` 审计行；然后再 `wait()`、释放 claim。这样"进程已存在"与"状态已发布"之间只剩毫秒级窗口。

现场处置：为避免打断 C1，**没有重启 runner**，而是手工补齐了 C1 的 `active_run.json`（`supervisor_pid = 39520` 即 `arch_arm.ps1` 的 pwsh）并把队列 C1 置 `running`；补完之后 `/api/status` 立刻返回 `state: running / arm: C1 / epoch 2 / step 6600`。代码修复对下一条臂（T128）起生效。

验证：`code/tests/test_training_queue.py` **19 passed**，`ruff check code` 全绿。

### 13.15 C1（tied-256）早期曲线信号（早期观测，非结论；编号 13.14 预留，本节未占用）

> 状态：C1 仍在跑。下列数字只记录早期 epoch 的观测，**不进任何 tied vs untied 对比结论表**；两臂跑完后须用 Test-ID / Test-OOD 的 WORD 口径复核。

同 v2 契约、同半库子集（`half_4245162_seed42.json`，实测 4,245,164 token）、同超参（ctx 32、d=h=256、layers 2、dropout 0.3、heads 4、batch 128、lr 5e-4、wd 1e-4、patience 4、epochs 30、seed 42）下的单 seed 观测：

| 臂 | 结构 | 参数量 | epoch 01 val ppl | epoch 02 val ppl | 后续对照 |
|---|---|---:|---:|---:|---|
| A01（原 C1）tied@256 | weight tying on（embed 256 ↔ hidden 256 共享输出矩阵） | 9,479,190 | 91.58 | **79.78**（val loss 4.3793，word ppl 132.47） | 仍在跑 |
| A02（原 C0）untied@256 | weight tying off（独立输出矩阵） | 16,693,526 | 102.69 | **90.81**（val loss 4.5087） | 直到 epoch 07 才到 **78.36** |

谨慎解读：

- 在 v2 口径（V=28,181、mf=4、半库 4,245,164 token）下，tie 臂早期收敛看起来更快：epoch 02 即到 79.78，untied 臂要到 epoch 07（78.36）才回到这个量级。
- **不得写成"tied 一定更好"**：这是单 seed、早期 epoch 的观测；C0 是跨频臂（epoch 01@1950、02–15@1900、16–26@1950，见 13.5 / 13.9），C1 尚未跑完，早期曲线受洗牌与训练扰动影响。
- 参数量差 7,214,336（≈7.21M；untied 16,693,526 vs tied 9,479,190）：tie 臂去掉了独立输出矩阵（breakdown 中 `output=0`，仅留 28,181 的 output bias）。早期优势有一部分可能来自**更小的输出矩阵更好优化**，不能直接归因于 tying 机制本身。
- 复核路径：等两臂各自 early stopping / 跑完落定后，统一用 Test-ID 与 Test-OOD 的 WORD ppl（同样本量、同样截断口径）复核；在此之前本节只作早期信号存档。

---

## 13.16 第一条正式结论：tied@256 以 −43.2% 参数全面优于 untied@256

两臂都已跑完（A02（原 C0）early stop @epoch 26，exit 0；A01（原 C1）@epoch 11，exit 0），口径一致：v2 契约、半库 `half_4245162_seed42`、ctx 32、d=h=256、layers 2、batch 128、lr 5e-4、wd 1e-4、patience 4、fixed 1900 MHz。

| 指标 | A02（原 C0）untied@256 | A01（原 C1）tied@256 | 差值（A01 − A02） |
|---|---:|---:|---:|
| 参数量 | 16,693,526 | **9,479,190** | **−7,214,336（−43.2%）** |
| best val loss | 4.3337 | **4.2602** | −0.0735 |
| best val ppl | 76.2272 | **70.8240** | −5.4032 |
| Test-ID ppl（全表） | 95.9543 | **89.7428** | **−6.2115** |
| Test-OOD ppl（全表） | 106.2472 | **98.6212** | **−7.6260** |
| Test-ID 词级 ppl | 163.5557 | **151.7408** | **−11.8149** |
| Test-OOD 词级 ppl | 176.9373 | **163.2843** | **−13.6530** |

结论：**在 v2 契约下，weight tying 用 43.2% 更少的参数把五个指标同时压优**，且 OOD 与词级的改善幅度大于全表（OOD −7.63 > ID −6.21；词级 −13.65/−11.81 > 全表）。词级桶的改善更大，说明收益主要落在稀有词/词形上——输出矩阵共享后，罕见词的输出向量不再独立随机初始化，而是复用其输入的嵌入。

必须随结论一起引用的三条限制：

1. **单 seed**：两臂各一个 seed（42），无方差；A04（原 seed43）只做 tied 架构上的种子稳定性，不覆盖 untied。
2. **A02（原 C0）是跨频臂**：epoch 01@1950、02–15@1900、16–26@1950；A01（原 C1）全程 1900（20:4x 起固定）。频率差异在浮点噪声级，但不算零。
3. **early stop 轮数不同**（A02 26 轮 / A01 11 轮）：这是 tying 收敛更快的表现，不是不公平——两臂同 patience 4、同 best-val 选点规则。

**A03（原 T128，untied@128，12,659,734 参数，best epoch 20）：待 A04 复核。** best val ppl 75.7689、Test-ID 95.6737、Test-OOD 105.2286、词级 ID 164.4579 / OOD 176.4232。对 A02（原 C0）是 val −0.4583、ID −0.2806、OOD −1.0186 的小胜；对 A01（原 C1）是 val +4.9449、ID +5.9309、OOD +6.6074 的全面落后——即在参数多 33.5% 的情况下没有追回 tying 的收益。这条支持"tie 是结构性收益、不只是参数少或嵌入窄"，但**先不进结论表**，等 A04 给出 tied 架构的种子方差再定稿。

## 13.17 臂清单 → 结论映射（口径按实际 `args`，不按 note 设想）

| 臂 | 状态 | 实际区分性 flag | 控制变量 | 能回答的问题 | 结论 |
|---|---|---|---|---|---|
| **A02_untied256_base_s42**（原 C0） | done | 裸 `--variant both`（untied，embed=hidden=256） | 去 weight tying | 基线 | val ppl 76.2272 / ID 95.9543 / OOD 106.2472；跨频臂 |
| **A01_tied256_base_s42**（原 C1） | done | `--tie-weights --tied-output-init uniform_01` | weight tying @256 | tying 净效应 | **−43.2% 参数、五指标全优**（见 13.16），首条正式结论 |
| **A03_untied128_base_s42**（原 T128） | done | `--embed-dim 128`（untied） | 嵌入宽度 128 | 嵌入宽度效应 | 已跑完；与 A02 比是 embed 128 vs 256，其余同 |
| **A04_tied256_base_s43**（原 seed43） | done | A01 的完整副本 + `--seed 43`（含 `--tie-weights`） | 仅换 seed 43 | tied 架构的种子稳定性 | 已跑完；**不再**是"A02 换种子"，已按 A01 重定义 |
| **A05_tied256_copyembed_s42**（原 C1_copy_embed） | done | `--copy-embed-score` | copy 打分替换为共享嵌入点积 | copy 通路打分形式 | 已跑完，见 ARM_RESULTS.md |
| **A07_tied256_interlyr_s42**（原 C1_inter_甲） | done | `--interlayer-attn` | 层间注意力 α 零初始化 | 支柱 a：层间结合方式 | 同 seed 对照 A07−A01：ID −0.7662、OOD −0.8132；结合 A08，层间结论未复现，见 ARM_RESULTS.md。 |
| **A08_tied256_interlyr_s43** | done | `--interlayer-attn` | 同 A07，仅换 seed 43 | 层间注意力（seed 复现） | Test-ID ppl 90.7652 / Top-1 0.2416；Test-OOD ppl 100.2190 / Top-1 0.2325（`both_metrics.json`：`test_id.perplexity`、`test_id.top1`、`test_ood.perplexity`、`test_ood.top1`；分母 `test_id.n` 824,923、`test_ood.n` 554,203）。rank：overall 分母 n=821,108（ID）/541,736（OOD），ID 中位 6.0000、MRR 0.3529，OOD 中位 7.0000、MRR 0.3445；word 分母 n=684,360（ID）/454,920（OOD），ID 中位 10.0000、MRR 0.2899，OOD 中位 11.0000、MRR 0.2830（`rank_stats.json` `records[]`，checkpoint `epoch_09.pt`，各 record 自带 `mask_rule`）。同 seed 对照 A08−A04：ID +0.7669（更差）、OOD +1.9710（更差）。与 A07−A01（ID −0.7662、OOD −0.8132）ID 近镜像、方向相反，层间结论**未复现**。反常：val_loss 4.2563 为完成 tied 臂第二低（仅 A07 4.2543 更低），Test-ID 高于同 seed 基线 A04 +0.7669；并非全臂最差（A05 为 92.3758），"更差"只在 A08–A04 这一对内成立；val 低约 0.0056 对应 test 高 0.7669，方向相反——不能用 val 选臂：早停按 val，结论按 test。 |
| **A06_tied256_copyresid_s42**（原 C1_copy_resid） | done | `--copy-embed-residual` | copy 打分零初始化残差 | copy 通路残差形式 | Test-ID ppl 89.8518 / Top-1 0.2425；Test-OOD ppl 99.1439 / Top-1 0.2331（`both_metrics.json` 同键；分母 `test_id.n` 824,923、`test_ood.n` 554,203）。指标可用；`both.pt` 缺失（eval 阶段断连，见 ARM_RESULTS.md A06 卡片 / FAILURE_ANALYSIS.md §5）。 |
| **A11_tied256_copyctx_s42** | done | `--copy-ctx-key` | copy 键补低秩上下文 U/V（r=32，零初始化），打分仍为 A06 残差式；参数锚点 9,561,112 | copy 通路键的上下文信息 | Test-ID ppl 89.8176 / Top-1 0.2427；Test-OOD ppl 97.3773 / Top-1 0.2350（`both_metrics.json`：`test_id.perplexity`、`test_id.top1`、`test_ood.perplexity`、`test_ood.top1`；分母 `test_id.n` 824,923、`test_ood.n` 554,203）。rank：overall 分母 n=821,108（ID）/541,736（OOD），ID 中位 6.0000、MRR 0.3533，OOD 中位 7.0000、MRR 0.3463；word 分母 n=684,360（ID）/454,920（OOD），ID 中位 10.0000、MRR 0.2896，OOD 中位 11.0000、MRR 0.2842（`rank_stats.json` `records[]`，各 record 自带 `mask_rule`）。同 seed 对照 A11−A01：ID +0.0748（更差）、OOD −1.2438（仅 seed 42 更低）。结合 A14，结论未复现。 |
| **A14_tied256_copyctx_s43** | done | `--copy-ctx-key` | 同 A11，仅换 seed 43 | copy 通路键的上下文信息（seed 复现） | Test-ID ppl 90.4118 / Top-1 0.2419；Test-OOD ppl 99.3417 / Top-1 0.2323（`both_metrics.json` 同键；分母同上）。rank：overall 分母 n=821,108（ID）/541,736（OOD），ID 中位 6.0000、MRR 0.3529，OOD 中位 7.0000、MRR 0.3445；word 分母 n=684,360（ID）/454,920（OOD），ID 中位 10.0000、MRR 0.2894，OOD 中位 11.0000、MRR 0.2830（`rank_stats.json` `records[]`，checkpoint `epoch_09.pt`，各 record 自带 `mask_rule`）。同 seed 对照 A14−A04：ID +0.4135（更差）、OOD +1.0937（更差）。OOD 移动在 seed 43 反号，copy-context 结论**未复现**；不判定该机制有效。 |
| **S1a** | **superseded** | 无（args 与裸 `--variant both` 等同） | 层间注意力串行（留档） | 层间注意力 | **机制未实现**：`train.py` 无层间注意力开关，跑了就是 A02 克隆；已被 A07 取代 |
| **S1b** | **superseded** | 无 | 层间注意力残差门控（留档） | 层间注意力（重门控） | 同上；已被 A07 取代 |
| **S2** | **blocked** | 无 | lemma 复制提名（留档） | lemma 复制提名 | **机制未实现**：`train.py` 只有 `--copy-readout` / `--zero-copy-pad`，无 lemma 提名 |
| **S3** | gated | `--tie-weights`（additive 变体） | 加法输出层 | 加法输出层 | **已判负**：P1 实测 304.4356 → 1347.1296，4.4250× 恶化，不跑 |
| **S4** | **blocked** | 无 | 堆叠输出层（留档） | 堆叠输出层 | **机制未实现**，同 S1a/S1b |

> **分母口径（三套，不混用）**：① ppl / Top-1 的分母是各臂 `both_metrics.json` 的 `test_id.n`（824,923）/ `test_ood.n`（554,203）；② `data_stats.json` 的 token 计数是另一套位置集合（ID 826,139，OOV 3,817；OOD 554,267，OOV 12,472）；③ 排名中位数 / MRR 的分母是 `rank_stats.json` `records[]` 的 `overall` / `word` 计数，每条 record 自带 `mask_rule`。ID/OOD 差值都是同 seed 后臂减前臂，ppl 越高越差；四类指标（val loss、test ppl、word-target ppl、rank）不互相替代。token 计数与 eval `n` 的差额已由 `runs/DENOMINATORS.md` 用代码核实：Test-ID tokens 826,139 = eval n 824,923 + 段首上下文前缀 1,216（38 段 × 32）；eval n 824,923 = rank overall 821,108 + OOV 目标 3,815；rank overall 821,108 = rank word 684,360 + 标点目标 136,748。Test-OOD tokens 554,267 = eval n 554,203 + 前缀 64（2 段 × 32）；eval n 554,203 = rank overall 541,736 + OOV 目标 12,467；rank overall 541,736 = rank word 454,920 + 标点目标 86,816。Family A 含 OOV/UNK 与标点目标；Family C `overall` 只留词表内目标，`word` 再去标点；Family B 统计原始段 token，含被排除的段首 32 个前缀。

`train.py` 实际暴露的开关只有：`--variant`、`--tie-weights`、`--tied-output-init`、`--copy-readout`、`--zero-copy-pad`、`--attn-gate-l2`、`--embed-dim`、`--hidden-dim`。上表"实际区分性 flag"一列即按此核对；note 里写的设想一律不作数。

**A06（copyresid）指标已由 `eval_from_checkpoint` 回填**：Test-ID 89.8518 / Test-OOD 99.1439（`both_metrics.json`，分母 824,923 / 554,203），仅缺可复现 final bundle `both.pt`（eval 阶段断连，见 ARM_RESULTS.md A06 卡片 / FAILURE_ANALYSIS.md §5），不影响结果表收录。A08 已跑完 13 轮早停（exit 0），层间对照未复现，见上表；其 `rank_stats.json` 已落盘，排名行见上表与 `ARM_RANK_TABLE.md`。S1a/S1b/S2/S4 的记录保留不删，等三个机制真正实现后再重启；四条臂如果照原样跑，合计会白烧约 14 小时并产出 4 份 A02 的副本。

**结论收敛（T-0027）**：v2 各臂中只有 weight tying 是稳健的结构改动（A02/A03 对 A01：val-ppl +4.9449 ~ +5.4032、Test-ID +5.9309 ~ +6.2115、Test-OOD +6.6074 ~ +7.6260，远超种子波动）；copy-context（A11/A14）与 inter-layer（A07/A08）两条机制臂都落在种子噪声内，记为未复现；负向行全部保留，不抹平方向。

代码侧已加硬约束（`code/tools/train_queue.py`）：`BLOCKED_STATUS = "blocked"`，`_run_one_foreground()` 在占 claim **之前**就拒绝 blocked 臂，理由写 `last_refusal` 并经 `/api/status` 暴露；`run()` 的选择器本就不把 `blocked` 视为可恢复状态，因此会自动跳过。新增 2 条用例（blocked 臂被拒且不 spawn、run 循环跳过 blocked 继续下一条）。

---

## 13.18 三柱前置：三份规格文档的结论（2026-12-03 夜）

三条柱全部以 tied（`--tie-weights`）为底座，但截至本节**一条都没进队列**——flag 不存在就不建臂。三份文档如下：

| 文档 | 覆盖 | 结论 |
|---|---|---|
| `report/SPEC_INTERLAYER_ATTENTION.md` | tied + 层间注意力 | 参数算术确认（`W_K'`/`W_V'` 各 65,536，每层 131,072，两层 262,144）；**两处必须先定**（见下）；α=0 恒等启动在构造上精确（残差项 `α_l·attended` 乘零），但 <1e-6 的逐步 loss 判据只在 CPU 单线程 / 无 dropout / fp32 下可达，CUDA 上改用 logits max abs diff <1e-5 |
| `report/SPEC_COPY_PILLAR_DIFF.md` | tied + copy | 差异清单**条件性非空**：只有 D1（copy 打分改用 tied 共享嵌入，替换 `key_projection`+`score` 共 65,792 参数）可在现有结构落地；D2（lemma 级提名）、D3（copy 门控 × 层间）均为阻塞依赖。现役 copy 是 surface 级、`p_generate` 均值 0.8587，所以再挂一条 `--variant both` 只会是 A01 克隆 |
| `report/LEMMA_MAP_V2_COVERAGE.md` | lemma × form 地基 | 在 V=28,181 上实跑重建：28,010 词类型中 **23,487 有映射（0.8385）**、**4,523 退化为 lemma=surface（0.1615，占词 token 0.3705 / 2,539,168）**；lemma 词表 **18,900**，5,418 个多对一簇，最大簇 `be` 7 型；双跑字节一致。旧 v3-r2 表在 v2 词表上只命中 10,489 / 28,010 = 0.3745。**superseded metric**：0.3705（及 v3 的 0.3630）把"lemma 本就等于 surface"的封闭功能词也算成退化，现行口径见 §13.18 决策记录 |

层间柱的两处**结构性前置**（不是加 flag 能绕过）：

1. 仓库没有 Transformer 式层内 self-attention；唯一 attention 是 `DualViewAttentionReadout`（`models.py` L121–255，读出层单查询）。层间模块的真实落点是 **LSTM 层间 / readout 之前**。
2. 骨干是单个 `nn.LSTM(num_layers=2)`（L333–339），`encode()`（L500–517）只返回顶层 `lstm_states` 与 `h_n`，**逐层时间步中间态 `h_{l−1}[B,T,H]` 当前未暴露**，必须先把双层 LSTM 拆成逐层模块。

**队列 gate**（已写入 `state/training_queue.json` 的 `pillar_roadmap`，不进 `queue[]` 以免又造空壳）：`A04_tied256_base_s43` → `tied+copy` → `tied+层间` → `tied+lemma×form`；每条臂 note 写 `base=tied (--tie-weights)`，args 里必须出现真实 flag，禁止 "flag 待定"。

**三件事已拍板（2026-12-04，操作员）**：

1. 层间走**口径甲**：只挂 layer 1，`+131,073 → 9,610,263`（占基线 1.3827%）；乙的 l=0 自环不是层间信息。
2. copy 的 **D1 批准为独立机制**：打分从隐状态 MLP 换成 tied 共享嵌入点积，`−65,792 → 9,413,398`；对照只能是 A01（原 C1），差异只许打分函数一项；须记录 `p_generate` 与 A01 的 0.8587 对比。
3. lemma×form **先修映射再跑**：不允许带洞开跑，也不允许降级成 exploratory。

**度量口径修正（同日晚间，操作员拍板，写进方法节，长期有效）**：

> lemma 覆盖率必须**同时报两个分母**（全语料 token / 可屈折词 token），只报一个都会误导。

- 旧的 `退化 token / 全语料 token`（0.3705、0.3630）标记为 **superseded metric**，保留不删。
- 原因：退化 token 2,488,071 里 **2,088,081（83.92%）是封闭功能词**（`the / and / of / a / he / that / it / you / she`，前 50 个占 2,022,065），它们的 lemma 正确即等于 surface；把这部分算进分子等于把"正确答案"记成"机制没用上"。该部分占语料 25.28%，旧尺子下 ≤10% 数学上不可达。
- 现行尺子 `degraded / inflectable_tokens`：分母排除无屈折范式的词类型对应 token（排除清单须显式落盘、可审计），`be / have / do` 全族必须留在分母内。
- 真漏洞 = 7 个可修桶共 **399,990 token**（`-ed` 231,050、`-er` 109,668、`-s` 42,584、`-ing` 12,712、残余缩约 2,407、`-ly` 1,134、`-est` 435），按旧分母折 0.0484；必须真修完，目标新尺子下 **≤ 0.02**，不许靠换尺子把洞洗掉。

**代码面**：训练侧 `train.py` / `training.py` / `models.py` 本轮未动。lemma 重建所需的新增仅限 `code/tools/build_lemma_map_v2.py` 与 `code/tests/test_lemma_map_v2.py`，`lexicon_v3.py` 只加可选参数 `surface_freq`（默认 None，旧路径与 20 例旧测试不变）；`test_lemma_map_v2.py` 7 例 + `test_lexicon_v3.py` 20 例 = 27 例全绿。

---

## 14. 已知局限（本轮明确不修 / 不可消除）

1. 半库子集只有一份抽样（seed 42、21 本、4,245,164 token）。八臂数字条件于这一次抽样；换 seed 绝对值会变，臂间排序预期稳定但未验证。
2. 每臂单 seed（除 A04 对照），无方差估计，单次数字不作显著性依据。
3. 词表为 surface 形式并截断到 mf=4（V=28,181，由 38 本训练书全文构建）。两个 OOV 不可混用：训练流自身 **0.4962%**（40,991 / 8,261,242）、Test-OOD **12,472 / 2.2502%**（145/153 不进词表）。形态归并（v3-r2 lemma 表）不进主线，lemma 级指标不作主结论。
4. 单卡实测总显存 **12,281.5 MiB**（约 12,282 MiB；`run_manifest.json` → `toolchain.gpu_total_memory_mib`，torch 取值），不是 16 GB 卡；功耗墙 175 W、固定锁频 1900 MHz：配置 batch 128，单臂约 3.5 小时（实测 ≈60 batch/s、7–8 min/epoch），八臂合计约 28–30 小时。各 JSON 未记录显存峰值占用，因此不给出由 16 GB 显存推出的 batch / 余量论述。
5. 温控只有"整臂暂停"一档，没有降 batch / 降频的中间档；极端热时反复暂停-恢复，只损时间不损进度。
6. 上下文窗口 32 个词，跨 32 词的依赖不可见。
7. Test-ID 只在训练结束时评一次，不跟 epoch 轨迹。

另：C0 是一条跨频臂（历史记录）：epoch 01 @1950、epoch 02–15 @1900、epoch 16–26 @1950；
自 2026-12-03 20:4x 起全部臂固定 1900 MHz。锁频只改速度，理论上不改结果，
实际底层算子可能因频率选到不同 kernel，差异在浮点噪声级。
