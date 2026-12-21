> **[PRE-V2 HISTORICAL - VOID]** This document predates the v2 corpus contract (manifest_v2.json / vocab_mf4.json / half_4245162_seed42.json). Every number below (V=10,624, 31-book pool, 4,626,029 / 8,490,323 tokens, 20/31/40-book arms, A1 tie) is superseded and must not enter any conclusion table. Current contract: 40 books = 38 train + 2 test, train 8,261,242 / test 554,267 / total 8,815,509, V=28,181 (mf=4), half-corpus budget 4,245,162, untied 16,693,526 / tied 9,479,190. Archive: archive/2026-12-03-pre-v2/.

# 38 本书并集词表规模扫描：min_freq / weight tying / 升维判读

扫描日期：2026-12-03。解释器 `D:\Anything\python\python.exe`（3.13.0），平台 Windows-11（`runs/2026-12-03-vocab-curation/manifest.json`）。
本报告只做词表侧与参数侧的静态核算，不含任何训练臂；所有 OOV 数字均为词表覆盖率证据，不外推为 perplexity 结论。

固定分母：训练流 6,792,247 tokens；Test-ID 122,906 tokens；Test-OOD 325,186 tokens（`runs/2026-12-03-vocab-curation/results/vocab_scan.json`）。

---

## 0. 结论摘要

**六档一句话判读**：词型从 30,404（min_freq=3）降到 16,000（mf=5 硬截断），Test-ID OOV 从 0.0035 升到 0.0112，Test-OOD OOV 从 0.0169 升到 0.0285，训练流词次覆盖率从 0.9957 降到 0.9840（`runs/2026-12-03-vocab-curation/results/vocab_scan.json`）。

**问题三（min_freq 是否增大）**：3→5 段以 Test-OOD OOV +0.4000pp 换词型 −20.7637%、覆盖率 −0.3100pp、4M 子集未见行 −48.4013%；5→6 段边际交换效率最高，6 之后每型换 OOV 的效率下降；本扫描不含模型，OOV 率不换算 ppl。

**问题四（tying 与升维）**：仓库实现中 tying 是嵌入矩阵与输出权重的别名共享，并强制嵌入维等于隐藏维；V=10,624 时 tying 净省 2,719,744 参数，V=30,404 时净省 7,783,424（2.8618 倍），但 tied 共享矩阵占总参数比同步上升；嵌入加宽与共享在现有实现上耦合，历史 A1 数字不能把两者拆开。

**问题五（文献中 tying 方向占优的机制）**：四条证据链均为机制推测/假设，每条都需要独立对照臂才能判定；参数集中在输出层这一点两边同量级，不是判据，判据是被砍掉的参数是否正处在过拟合中。

**最优权衡点 + 4M 子集代价**：见文末单独一行。

---

## 1. 书单与排除审计

### 1.1 入选书单

- 口径：本次保留的 40 本 = 38 本训练 + 2 本测试（105、1400）；「约 40 本」的去重口径即此，测试书不计入 38。
- 入选训练书 38 本：基础 8 本（config 注册顺序：1342, 161, 158, 141, 121, 1260, 768, 550）+ 额外 30 本（`data/candidates/curated_38.json`）。
- 全文 token 合计 8,490,323：基础 1,229,028 + 额外 7,261,295（`data/candidates/curated_38.json` summary；`runs/2026-12-03-vocab-curation/work/token_summary.json`）。
- 额外 30 本的 manifest token 与 nwlm 管线复算值逐行比对，mismatch_count = 0（`data/candidates/curated_38.json` token_crosscheck）。

### 1.2 排除书单

- 排除 26 本，合计 4,990,034 tokens（`runs/2026-12-03-vocab-curation/work/token_summary.json`）。
- 分类计数（`data/candidates/manifest.csv`；`runs/2026-12-03-vocab-curation/work/excluded_frontmatter.txt`）：

| 类别 | 本数 | ebook_id |
| --- | ---: | --- |
| 诗歌戏剧 | 0 | （无入选排除记录，照实记为 0 本） |
| 中世纪历史传奇 | 7 | 82, 917, 1366, 1424, 1606, 2590, 6941 |
| 航海与少年冒险 | 8 | 120, 219, 421, 589, 720, 864, 2021, 5658 |
| 20 世纪或文体偏离 | 11 | 432, 766, 821, 946, 1023, 2664, 4434, 4470, 7118, 57685, 63569 |

- 作者泄漏 6 本（跨类别标签，与上表类别存在重叠）：
  - Austen：946（Lady Susan）、63569（The Watsons），对测试书 105（Persuasion, Austen）。
  - Dickens：917（Barnaby Rudge）、1023（Bleak House）、766（David Copperfield）、821（Dombey and Son），对测试书 1400（Great Expectations, Dickens）。
- fetch-failed：1473，HTTP 404，无正文，不计入任何 token 合计（`data/candidates/manifest.csv`）。

### 1.3 Held-out 基线与 fail-closed 护栏

两本测试书不进入词表构建、训练流、验证或 ID 切分评测；其 sha256 / bytes / mtime_utc 基线记录在 `data/candidates/curated_38.json` held_out：

| ebook_id | 标题 | sha256 | bytes | mtime_utc |
| ---: | --- | --- | ---: | --- |
| 105 | Persuasion | 64ffb821b9e9eb1040c103a44c28893c94ebe33ffbb911288b5022efaecbfefc | 497,555 | 2026-10-25T15:16:59.557630Z |
| 1400 | Great Expectations | 9a637118af8e953e9764ec603d9b0a032883384d465acac2e27966a80cf1c6f8 | 1,058,204 | 2026-10-25T15:17:02.815768Z |

代码级护栏：扫描运行前后各采一次完整性快照，字段逐位比对；任一基线字段不一致即抛出 `HeldOutIntegrityError`，fail-closed（`code/nwlm/vocab_scan.py` `held_out_integrity`；`runs/2026-12-03-vocab-curation/manifest.json` held_out_integrity，`matches_baseline = true`）。负向测试：把 105 注入训练列表必须报错，且报错信息包含 `105`（`code/tests/test_vocab_scan_held_out.py`）。

### 1.4 契约边界：仓库内没有可复用的 38 本词表规模证据

`code/nwlm/data.py` 第 382–383 行：词表 Counter 只从 `base_train_tokens`（基础 8 本训练切分）构建；`extra_segments` 只把文本贡献进 `train_segments`，不贡献词表。仓库现有所有历史 run（含 40 本、8,096,150 token 的臂）词表都固定为 10,624（`runs/2026-11-28-b3-40books/results/data_stats.json`：`vocab_size = 10,624`，train tokens 8,096,150）。因此「按 38 本并集建词表」是一次契约变更，仓库内不存在既有词表规模证据可复用，本扫描是该契约下的第一份静态核算。

---

## 2. 六档表格

零号线（管线正确性证据，单独列示）：仅基础 8 本、min_freq=3 → vocab_size = 10,624，与 README 记录值一致；Test-ID 122,906 / Test-OOD 325,186 与历史 run `runs/2026-12-02-arch-c0-untied256` 完全一致，切分总数匹配 `split_totals_match = true`（`runs/2026-12-03-vocab-curation/results/vocab_scan.json` reference_zero_line；`README.md` 第 73 行）。

主表六档（来源：`runs/2026-12-03-vocab-curation/results/vocab_scan.json`，交叉核对 `results/vocab_scan.csv`）：

| 档位 | vocab_size | Test-ID OOV | Test-OOD OOV | 词次覆盖率 | 4M 子集未见行 D | D/V | mass 期望 = D/V | mass 极端 1σ | mass 极端 3σ | tied 词表块 V×257 | untied@128 词表块 V×385 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| min_freq=3 | 30,404 | 0.0035（436/122,906） | 0.0169（5,492/325,186） | 0.9957 | 1,814 | 0.0597 | 0.0597 | 0.1676 | 0.6696 | 7,813,828 | 11,705,540 |
| min_freq=4 | 26,672 | 0.0047（573/122,906） | 0.0193（6,287/325,186） | 0.9941 | 1,225 | 0.0459 | 0.0459 | 0.1325 | 0.6060 | 6,854,704 | 10,268,720 |
| min_freq=5 | 24,091 | 0.0057（695/122,906） | 0.0209（6,793/325,186） | 0.9926 | 936 | 0.0389 | 0.0389 | 0.1137 | 0.5636 | 6,191,387 | 9,275,035 |
| min_freq=6 | 22,135 | 0.0065（805/122,906） | 0.0220（7,141/325,186） | 0.9911 | 791 | 0.0357 | 0.0357 | 0.1052 | 0.5421 | 5,688,695 | 8,521,975 |
| min_freq=8 | 19,298 | 0.0081（1,001/122,906） | 0.0244（7,929/325,186） | 0.9884 | 603 | 0.0312 | 0.0312 | 0.0928 | 0.5075 | 4,959,586 | 7,429,730 |
| mf=5 + 硬截断 16,000 | 16,000 | 0.0112（1,374/122,906） | 0.0285（9,262/325,186） | 0.9840 | 455 | 0.0284 | 0.0284 | 0.0850 | 0.4832 | 4,112,000 | 6,160,000 |

词表块参数口径：tied 词表块 = V×(H+1) = V×257；untied@128 词表块 = V×(d_e+H+1) = V×385；H=256，2 层 LSTM（`code/nwlm/models.py`；`code/nwlm/config.py`）。

### 2.1 4M 子集（确定性规则）

38 本按 ebook_id 升序整本累加 train 片段，累计达到预算即停；含跨线本 pg3166，不抽样、不截断单本（`runs/2026-12-03-vocab-curation/results/subset_4m.json`）：

- 子集 4,154,638 tokens，超出预算 154,638，占训练流 0.6117；入选 24 本：27, 110, 121, 141, 145, 153, 158, 161, 507, 550, 599, 768, 969, 1260, 1342, 1438, 1709, 1895, 2432, 2860, 2870, 3044, 3067, 3166。
- 子集覆盖词型（六档顺序）：28,588 / 25,445 / 23,153 / 21,342 / 18,693 / 15,543（`results/subset_4m.json` per_tier）。

### 2.2 mass 口径与性质

- 初始化尺度：kaiming_uniform(a=√5)，fan_in=256 → 界 0.0625，元素 std 0.0361；σ = 0.0360844 × √256 = 0.5773503。实测 untied logit std 0.575524，理论/实测比值 1.0032（`report/A1_INCIDENT_AUDIT.md` 第 6 节；`manifest.json` methodology.softmax_mass）。
- 期望口径：初始化时 V 行可交换，E[Σ_{i∈S} p_i] = D/V；无采样，精确值，表中「mass 期望」列即 D/V 列。
- 极端情形上界：mass_S ≤ D·e^b / (D·e^b + (V−D)·e^{−b})，b 取 1σ 与 3σ。该上界对应「全部未见行同取 +b、全部已见行同取 −b」的极端配置，不是概率保证；3σ 档已接近平凡上界（>0.48），只能作为区间说明，不能当作真实占比。

---

## 3. 问题三：min_freq 是否需要增大

### 3.1 边际权衡表

来源：`runs/2026-12-03-vocab-curation/results/vocab_scan.json`；Δ 为后档减前档，pp = 百分点。

| 区间 | ΔV | ΔTest-ID OOV(pp) | ΔTest-OOD OOV(pp) | Δ覆盖率(pp) | 每 1pp Test-OOD OOV 换来的词型削减 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3→4 | 3,732 | +0.1200 | +0.2400 | −0.1600 | 15,550 型/pp |
| 4→5 | 2,581 | +0.1000 | +0.1600 | −0.1500 | 16,131 型/pp |
| 5→6 | 1,956 | +0.0800 | +0.1100 | −0.1500 | 17,782 型/pp |
| 6→8 | 2,837 | +0.1600 | +0.2400 | −0.2700 | 11,821 型/pp |
| 8→16,000 | 3,298 | +0.3100 | +0.4100 | −0.4400 | 8,044 型/pp |

### 3.2 证据判读

- 3→5 累计：词型 −20.7637%（30,404 → 24,091），Test-OOD OOV +0.4000pp（0.0169 → 0.0209），覆盖率 −0.3100pp（0.9957 → 0.9926），4M 子集未见行 1,814 → 936（−48.4013%）。
- 5→6 段边际效率最高（17,782 型/pp），但绝对量小（795 型）。
- 6 之后：6→8 与 8→16,000 两段每型换 OOV 的效率降到 11,821 与 8,044 型/pp。
- 口径限制：OOV 率不能直接换算成 ppl；UNK 目标的损失取决于词频分布。本扫描不含模型，以上是词表侧权衡，不是 ppl 结论。六档全部上报，不在本报告内选定训练档位。

---

## 4. 问题四：tying 与升维

### 4.1 仓库内 tying 的实现事实

- 别名共享：tied 时 `output_weight` 属性直接返回 `embedding.weight`，输出侧只额外学习一个词表 bias（`output_bias`），不插入适配 Linear（`code/nwlm/models.py` 第 363–367、397–402 行）。
- 强制等宽：`resolved_embed_dim` 在 `tie_weights` 为真时返回 `hidden_dim`，即 tied 强制 d_e = H = 256；untied 保持 d_e = 128（`code/nwlm/config.py` 第 183–189 行；`code/nwlm/models.py` 第 316–321 行）。
- PAD 行冻结：嵌入 PAD 行初始化置零，并在每个优化器步后由 `freeze_pad_row` 再次置零（`code/nwlm/models.py` 第 410–413 行）。
- 词表来源：词表只从基础 8 本训练切分构建，额外书只贡献文本（`code/nwlm/data.py` 第 382–383 行）。

### 4.2 参数算式

模型形状固定 hidden H=256、2 层 LSTM；untied 嵌入维 d_e=128，tied 强制 d_e=H=256。

- 词表块参数：untied = V·(d_e + H + 1)；tied = V·(H + 1)；tying 净节省 = V·H。
- V=10,624（历史基线档）：
  - untied 词表块 4,090,240 / 总参数 5,900,289 = 69.3227%。
  - tied 词表块 2,730,368 / 总参数 4,967,041 = 54.9697%。
  - 若只算 V·H 共享矩阵：2,719,744 / 4,967,041 = 54.7558%（与 `report/A1_INCIDENT_AUDIT.md` 第 6 节一致；两种口径并列）。
- A1 参数差分解：端点 −933,248（4,967,041 vs 5,900,289，−15.8170%）来自 `report/CODE_RETENTION_AUDIT.md` 第 107 行；分解项为 −V·H（−2,719,744）+ 嵌入表加宽 V·128（+1,359,872，按形状复算）+ LSTM 输入宽度 4×128×256（+131,072，按形状复算）+ readout/copy 加宽（+295,552，`report/A1_INCIDENT_AUDIT.md` 第 3 节）= −933,248。
- 升维轴一（d_e 128→256，untied）：5,900,289 → 7,686,785（`runs/2026-12-02-arch-c0-untied256/results/run_manifest.json` parameters.total），+1,786,496 = +30.2781%。tied 强制这一轴，正是 A1 无法把 tying 与加宽分开的原因。
- 升维轴二（V 10,624 → 30,404）：每 +1,000 型，tied +257,000 参数，untied@128 +385,000 参数。
  - V=30,404：tied 总计 10,050,501，词表块 7,813,828，占 77.7457%；untied@128 总计 13,515,589，词表块 11,705,540，占 86.6077%。
  - tying 绝对节省从 2,719,744 涨到 7,783,424（2.8618 倍）。

### 4.3 两条升维轴的耦合

- tying 把嵌入加宽从可选项变成强制项；同时把每型成本从 385 降到 257（−33.2468%）。
- V 越大，tying 的绝对节省按 V·H 线性增长；但 tied 矩阵占总参数比也越高，共享矩阵同时承担输入查找、生成头、copy 打分三路梯度。

### 4.4 两个词表规模点对照

| 口径 | V=10,624 | V=30,404 |
| --- | ---: | ---: |
| tied 总参数 | 4,967,041 | 10,050,501 |
| tied 词表块 | 2,730,368 | 7,813,828 |
| tied 词表块占比 | 54.9697% | 77.7457% |
| untied@128 总参数 | 5,900,289 | 13,515,589 |
| untied@128 词表块 | 4,090,240 | 11,705,540 |
| untied@128 词表块占比 | 69.3227% | 86.6077% |
| tying 净节省 V·H | 2,719,744 | 7,783,424 |

### 4.5 token/parameter 对照

| 数据臂 | tied tok/param | untied tok/param |
| --- | ---: | ---: |
| 4,626,029 tokens（历史 20/23 本臂） | 0.9313 | 0.7840 |
| 6,792,247 tokens + V=30,404 | 0.6758 | 0.5025 |
| PTB 小档参照（923k words / 4.65M 参数） | — | ≈ 0.1985 |

脚注：`report/audit/02_literature.md` 第 0 节把 untied 的 token/param 写作 0.7847；用 4,626,029 / 5,900,289 复算为 0.7840，0.0007 的差异来自分子口径，本报告采用复算值 0.7840。

---

## 5. 问题五：文献中 tying 方向占优的机制推测

> 本节全部内容为**机制推测/假设**，不是已证结论。在控制臂跑完、快照 VERIFIED 之前，仓库内任何文档不得出现「tying 更好」或「tying 更差」的结论句（`report/A1_INCIDENT_AUDIT.md` 第 0 节第 8 条、第 3 节硬门）。A1 的 +4.9696%（Test-ID word-target 105.5931 vs 100.5940）与 +6.6493%（Test-OOD word-target 90.5852 vs 84.9374）是未留存代码跑出的历史数字，且捆绑了四个未分离因素（共享机制、嵌入 128→256 加宽、27.7174× 初始 logit 尺度膨胀、23 本对 20 本的数据臂差异），不能作为 tying 效果的证据（`report/CODE_RETENTION_AUDIT.md` 第 107 行；`report/A1_INCIDENT_AUDIT.md` 第 3 节）。

### 5.1 四条证据链（假设）

**(a) 同维对照下，唯一变量是共享；原研究把收益归因为减参数带来的过拟合缓解。**
Press & Wolf 同维对照中，tying 后 val/test 下降而 train 不降，作者归因于参数减少对过拟合的缓解（`report/audit/02_literature.md` 第 1、2 节）。
判定所需对照臂：tied/untied 同 d_e、同 V、同数据臂、固定初始化，只改变共享。

**(b) 原研究收益依赖过拟合 regime，本项目不在该 regime（假设）。**
该假设的内容是：原研究的 tying 收益需要过拟合作为前提，而本项目 tok/param 高一个档、且未出现过拟合，前提不成立。证据：PTB 小档 tok/param ≈ 0.1985；本项目 0.7840–0.9313；A1 历史臂 train/val gap 0.0439（epoch 30：train 4.1693 / val 4.2132），val 在 4.21 平台（best_val_loss 4.210710）（`report/audit/02_literature.md` 第 5 节；`runs/2026-12-02-arch-a1-tie/results/both_history.json`、`both_metrics.json`）。
判定所需对照臂：两条臂同条件训练，报告 train/val/test 曲线与 gap，确认本项目是否处于过拟合 regime 及过拟合压力的方向与量级。

**(c) 初始化尺度差异的假设。**
文献小尺度初始化 U(±0.1)（元素 std 0.0577）；本项目历史路径为 N(0,1)，tied 侧初始 logit 尺度 27.7174×，tied 初始熵 0.579017 nats，均匀参照 9.270871 nats，untied 初始熵 9.105783 nats（`report/A1_INCIDENT_AUDIT.md` 第 6 节；`report/audit/02_literature.md` 第 2 节）。
判定所需对照臂：两条臂都切到 `uniform_01` 初始化方案，在同尺度下比较共享效应。

**(d) Merity「−full sized embedding」消融的旁证假设。**
两臂都保持 tying，仅加宽词表矩阵：小语料上方向为负——PTB test 57.3→65.6，WT2 65.8→68.9（`report/audit/02_literature.md` 第 2.4 节）。
判定所需对照臂：把宽度轴与共享轴交叉，2×2 内分别估计加宽效应与共享效应。

### 5.2 对「参数集中在输出层」猜测的正面回答

参数集中在输出层这一点两边同量级：Press & Wolf 小档 tying 砍掉 2.0M / 4.65M = 43.0108%；本项目 V=10,624 时 tied 词表块占 54.9697%（第 4.4 节）。因此参数集中度本身不是判据；判据是**砍掉的参数是否正处在过拟合中**。

### 5.3 可检验推论（预测，未做实验）

- V 提到 30,404 会让 untied tok/param 从 0.7840 掉到 0.5025，过拟合压力上升，tying 相对收益按假设应上升；但仍远离 PTB 的 0.1985，不会自动复现文献收益。
- 判定需要 2×2 设计：{tied, untied} × {embed 128, 256}，同 V、同数据臂、修好初始化；必要时再加 V 一维（`report/audit/02_literature.md` 第 5 节；`report/A1_INCIDENT_AUDIT.md` 第 3 节）。

---

## 6. 复现与产物

- 脚本：CLI `code/tools/vocab_scan.py`；逻辑 `code/nwlm/vocab_scan.py`；测试 `code/tests/test_vocab_scan_held_out.py`（6 passed）。
- run 根目录 `runs/2026-12-03-vocab-curation/`：`manifest.json`；`results/vocab_scan.json`、`results/vocab_scan.csv`、`results/subset_4m.json`、`results/per_book_tokens.csv`；`code_snapshot/`；`logs/run.log`。
- 扫描命令行（`manifest.json` command_line）：

```
D:\Anything\python\python.exe code\tools\vocab_scan.py --run-dir runs\2026-12-03-vocab-curation
```

- 测试命令行：

```
D:\Anything\python\python.exe -m pytest code\tests\test_vocab_scan_held_out.py -q
```

- Git HEAD：93998d69d499afaac2e4478fcc446e32b464d1b8（manifest 记录 `dirty = true`）。
- Held-out 完整性检查两条：扫描前后各采一次快照，sha256 / bytes / mtime 与 `data/candidates/curated_38.json` 基线逐字段比对，前后快照之间再做 drift 比对；任一不一致 fail-closed（第 1.3 节）。
- 负向测试：把 105 注入训练列表必须报错，报错信息包含 `105`（`code/tests/test_vocab_scan_held_out.py`）。

---

## 7. 边界与未决

- 本扫描不含模型；OOV → ppl 需要训练臂才能换算，词次覆盖率与未见行占比不替代 perplexity。
- A1 历史数字不可作为 tying 证据；第 5 节各条机制在对照臂跑完前均为假设。
- 四类排除分类中「诗歌戏剧」实际为 0 本，未凑数。
- 1473 无正文（HTTP 404），不计入任何 token 合计。
- 词表块占比的分母为该 V 下的总参数：非词表残差按既有保留 run 的实测分项外推（A1 tied 臂残差 2,236,673；untied256 臂 lstm+readout+copy_head 残差 2,236,673；untied@128 基线残差 1,810,049），外推时残差不随 V 变化；若非词表残差实际随 V 变化，占比以对应训练臂 `run_manifest.json` 的分项参数为准。

---

最优权衡点：min_freq=5；4M 子集代价：未见行 936 行，占词表 3.89%，初始化对称期望 mass 占 3.89%；极端情形 1σ 11.37%、3σ 56.36%。
