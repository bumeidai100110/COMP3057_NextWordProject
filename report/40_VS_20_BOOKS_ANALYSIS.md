> **[PRE-V2 HISTORICAL - VOID]** This document predates the v2 corpus contract (manifest_v2.json / vocab_mf4.json / half_4245162_seed42.json). Every number below (V=10,624, 31-book pool, 4,626,029 / 8,490,323 tokens, 20/31/40-book arms, A1 tie) is superseded and must not enter any conclusion table. Current contract: 40 books = 38 train + 2 test, train 8,261,242 / test 554,267 / total 8,815,509, V=28,181 (mf=4), half-corpus budget 4,245,162, untied 16,693,526 / tied 9,479,190. Archive: archive/2026-12-03-pre-v2/.

# 40 本语料臂 vs 20 本语料臂：效果差距与归因分析

> 口径说明：本文所有数值**保留四位小数**，这里指小数点后四位，**不是四位有效数字**；百分比均以 20 本臂为基准做相对换算。除台账行号外，每个数字在第 9 章列出对应的文件绝对路径与 JSON key。本报告只读取既有产物，未启动训练或评测；40 本臂一切结论以已完成的 30 epoch 结果为准。

## 1. 结论摘要

1. **差距集中在分布外一维**：40 本臂 Test-OOD 词级困惑度 79.2477，相对 20 本臂 84.9374 下降 6.6987%，配对 bootstrap 95% 区间 [−6.9887, −6.3985]，不跨零；Test-ID 100.4825 对 100.5940 仅下降 0.1109%，区间 [−0.6433, +0.4170]，跨零，ID 持平。
2. **验证集改善未过门**：40 本臂 best val loss 4.1456，对 20 本臂 4.1534 的相对改善仅 0.1895%，低于门禁预设的 1.0000% 幅度线。
3. **两臂数据量差距有限**：训练 token 为 1.7943 倍、总步数为 1.8562 倍，不存在数量级翻倍；模型同为 5,900,289 参数，超参与随机种子完全一致。
4. **墙钟更快是 loader 混淆，不是数据更便宜**：40 本臂热记录续跑段 6.0533 h（非整轮墙钟）已短于 20 本臂整轮 9.6381 h，但同数据夜间臂单 epoch 时长相差 2.6677 倍，时长由 CPU 受限的数据加载与系统负载决定，不能读成"40 本更省预算"。
5. **似然改善未被质量旁证印证**：KN 裁判不可作独立质量坐标，Beam=5 对真实续写无保真度增益；OOD 困惑度下降不能直接折算为生成可用性提升。门禁三条挂两条，本轮结论为 stop at 20 books。

## 2. 两臂口径与可比性

两臂共享同一模型结构（embed 128、hidden 256、2 层、4 头注意力、dropout 0.3000、batch 128、lr 0.0005、seed 42、context_len 32），唯一变量是额外训练书目数量；配置键见两臂 `both_metrics.json` → `config`。

| 口径项 | 20 本臂 | 40 本臂 | 出处（key / 台账行） |
| --- | --- | --- | --- |
| 训练语料本数 | 28（8 基础 + 20 extra） | 48（8 基础 + 40 extra） | `both_metrics.json` → `data.splits.train.books`、`data.extra_train.books` |
| 训练 token 数 | 4,512,115 | 8,096,150 | 同上 → `data.splits.train.tokens` |
| batches / epoch | 35,244 | 63,240 | 20 本 `epoch_timing.json` → `config.train_batches_per_epoch`；40 本 → `extrapolation_40books.train_batches_per_epoch`，并与 40 本训练日志 batch 分母一致 |
| 完成 epoch 数 | 29（早停触发） | 30（跑满，早停未触发） | `both_history.json` 数组长度；台账 TRAIN-25（行 241）、TRAIN-27（行 251） |
| 总 step 数（派生） | 1,022,076 | 1,897,200 | batches/epoch × 完成 epoch 数 |
| 是否早停 | 是（patience 4，epoch 29 触发） | 否 | `both_metrics.json` → `config.patience`；TRAIN-27 行 251 |
| best epoch | 25 | 30 | `both_metrics.json` → `best_val_loss` 对照 `both_history.json` |
| 墙钟时长 | 34,697.2000 s（9.6381 h，整轮进程） | 续跑段 21,792.0000 s（6.0533 h）；整轮跨段无单一计时器（05:27:47 首轮 → 05:43:03 中止 → 05:50:13 续跑） | 20 本 `thermal.json` → `duration_s`；40 本 `thermal-full-run.txt`（Total duration）；TRAIN-27 行 251 |
| 训练峰值 / 均值温度 | 73.0000 °C / 70.4500 °C | 79.0000 °C / 78.2000 °C | 20 本 `thermal.json` → `in_run.peak_temp_c/mean_temp_c`；40 本 `thermal-full-run.txt` |

**倍数澄清**：token 比 8,096,150 / 4,512,115 = 1.7943，batch 比 63,240 / 35,244 = 1.7943，总步数比 1,897,200 / 1,022,076 = 1.8562。无论按 token、按 batch 还是按步数，倍数都在 1.80 倍上下，不存在数量级翻倍；热记录续跑段墙钟反而更短，第 6 章专门解释这一混淆与口径问题。两臂验证集、Test-ID、Test-OOD 切分与词表完全相同（词表 10,624），评测口径一致，差距不来自评测侧。

![两臂 train/val 曲线对比，星标为各自 best epoch](figures/fig1_train_val_curves.png)

## 3. 效果差：val / Test-ID / Test-OOD

相对变化以 20 本臂为基准；困惑度与验证损失均为越低越好。bootstrap 为配对百分位法，1,000 次重采样，seed 20261127。

| 指标 | 20 本臂 | 40 本臂 | 相对变化（基准 20 本） | 95% bootstrap CI | 区间是否跨零 | 出处 |
| --- | --- | --- | --- | --- | --- | --- |
| best val loss | 4.1534 | 4.1456 | −0.1895%（40 本更好） | 未做配对 bootstrap；门禁按相对幅度 1.0000% 判定，未过 | 不适用 | `gate_40books_vs_20.json` → `validation` |
| Test-ID 词级 ppl | 100.5940 | 100.4825 | −0.1109% | [−0.6433, +0.4170] | 是 | `bootstrap_b3_40_vs_20_test_id.json` |
| Test-OOD 词级 ppl | 84.9374 | 79.2477 | −6.6987% | [−6.9887, −6.3985] | 否 | `bootstrap_b3_40_vs_20_test_ood.json` |

补充参照：相对 canonical 8 本臂（seed 42，Test-ID 122.8137、Test-OOD 132.1327），20 本臂 ID −18.0922%（CI [−18.7165, −17.4835]）、OOD −35.7181%（CI [−36.0451, −35.3894]），见 `gate_20books.json`；40 本臂 ID −18.1830%、OOD −40.0242%，见 `bootstrap_b3_40_vs_canonical_test_id/test_ood.json`。即两轮扩书对 canonical 的大跨越主要在 20 本臂那一轮完成，20→40 的边际差只有 OOD 一维显著。

![Test-ID / Test-OOD 词级困惑度条形对比，含 canonical 参照与 bootstrap 误差棒](figures/fig2_test_ppl_bars.png)

## 4. 归因分析：六条机制逐条评估

### (a) 数据量本身

- **证据支持**：OOD 困惑度下降 6.6987% 且区间不跨零；token 与步数分别为 1.7943 倍、1.8562 倍，模型、配方、种子不变，扩数据是 OOD 改善最直接的自变量。
- **证据反对**：ID 仅 −0.1109% 且跨零，val 改善 0.1895% 未过门；40 本臂末轮 train loss 4.0814 反而高于 20 本臂 4.0491（`both_history.json` 末条 `train_loss`），数据更多、单 epoch 重复遍数更少，并未出现"数据越多各维一致变好"的单调形态。
- **判定**：部分成立。数据量是 OOD 增益的必要条件，但不能解释增益的不均匀形状。

### (b) 分布外覆盖度

- **证据支持**：两轮额外书目均取自同一候选 Gutenberg 缓存；Test-OOD 的 OOV 率 0.0452 明显高于 Test-ID 的 0.0165（`data_stats.json` → `splits.test_ood.oov_rate`、`splits.test_id.oov_rate`），未见书目上的词汇与搭配暴露不足，扩覆盖对 OOD 的边际帮助最大，与增益落在 OOD 一致。
- **证据反对**：bootstrap 按窗口重采样、未按书聚类，同书相关带来的方差可能被低估；额外书目与 OOD 测试集在作者、题材上的重叠度没有单独度量，覆盖度解释缺少直接分组证据。
- **判定**：与观测相容，是 OOD 增益的主要载体，但证据等级为筛选级。

### (c) 同分布饱和

- **证据支持**：ID 测试两本为 book_id 105《Persuasion》（Austen）与 1400《Great Expectations》（Dickens），基础 8 本为 Austen×5、Bronte×2、Eliot×1，同属古典英语小说邻域（`both_metrics.json` → `data.books`）；20 本臂相对 canonical 的 ID 改善已达 −18.0922%，第二轮再加 20 本 ID 不动，符合同分布语料被覆盖饱满后的饱和形态。
- **证据反对**：当前仅 seed 42 单种子；canonical 三 seed 的 Test-ID 波动参照为 0.1476%（`METRICS_QUALITY_ROUND.md` §2 种子波动段），ID 差值 0.1109% 落在种子波动量级附近，不能排除薄边界效应。
- **判定**：主因之一，解释"ID 为什么几乎不动"；需多种子复核。

### (d) 容量与优化未收敛

- **证据支持**：40 本臂 best 落在 epoch 30（最后一轮），早停全程未触发；最后 10 个 epoch 的 val 斜率约 −0.0016/epoch，仍在缓降，train loss 持续下行（`both_history.json`）。模型参数固定为 5,900,289，存在"还没训透"的线索。
- **证据反对**：val 末段波动在 ±0.003 量级，OOD 增益已经显著；未收敛通常先反映在训练侧与 ID 侧，难以解释 ID 持平而 OOD 独进的形状。延长训练是否兑现剩余收益，要等延长跑评测落地后才能定论。
- **判定**：待检验的次因，现有证据不足以定罪为主因。

### (e) 墙钟时长由 loader 决定，而非数据量

- **证据支持**：同一 20 本数据的夜间臂 TRAIN-16 单 epoch 均值 445.6667 s，主臂 1,188.9124 s，相差 2.6677 倍（`epoch_timing.json` → `comparison_arms.night_TRAIN-16`；DIAG-14 行 249）；配置 `num_workers=0`、`pin_memory=False`，loader 跑在主线程，GPU 利用率仅 20–27%。40 本臂台账注明运行于 CPU 空闲状态（TRAIN-27 行 251）。
- **证据反对**：两次运行的系统负载无法完全复现；batch 日志不带墙钟时间戳，无法逐 batch 分解等待与计算。
- **判定**：成立，且是解读第 6 章时长对比的前提；它是测量混淆项，不是模型效果机制。

### (f) 困惑度改善不等价于生成质量改善

- **证据支持**：KN 5-gram 裁判 500 对上，真实续写胜出准确率仅 0.0680–0.2120，全部 95% 区间位于 0.5 以下；k=3、k=5 时真实 vs 模型的准确率低于真实 vs 打乱的地板（k=3：0.1460 对 0.8200；k=5：0.1220 对 0.9460），裁判系统性偏向模型输出的高频流畅片段（`judge_eval.json`；`METRICS_QUALITY_ROUND.md` §3.9）。Beam=5 的 teacher-forced 命中 0.5300 对 greedy 0.5460，差值 −0.0160，CI [−0.0700, +0.0360] 跨零；联合对数似然 +1.3123 只是 beam 自身优化目标（`beam_eval.json`；§5）。
- **证据反对**：KN 裁判与被判 LSTM 共用训练文本，去偏不完全；样本 n=500，属内测级旁证，不能单独定质量结论。
- **判定**：成立，构成对"OOD 似然改善 = 可用性改善"这一推断的约束。

### 机制排序

1. **主因**：同分布饱和 (c) 与分布外覆盖 (b) 共同决定增益形状——ID 已被前序语料覆盖饱满，扩书的边际收益只能沿未饱和的 OOD 方向兑现，且幅度有限。
2. **次因**：数据量本身 (a) 是 OOD 增益的必要条件，但不是各维等比例改善的充分条件；容量/优化未收敛 (d) 是待延长跑检验的备选解释。
3. **澄清与排除**：墙钟 (e) 是 loader 与系统负载造成的混淆，不参与模型效果归因；"40 本更慢、更贵"被步数与 token 口径排除；"40 本整体表现落后"的判断同样被排除——OOD 显著更好、ID 持平，val 方向也是 40 本略优。
4. **约束条件**：质量侧 (f) 要求把似然改善与生成可用性分开表述，OOD 困惑度下降不构成质量提升的证据。

## 5. 为什么增益只落在 OOD、ID 几乎不动

ID 测试集与训练语料的来源关系很近：基础 8 本全部是 Austen、Bronte、Eliot 的古典小说，ID 测试的《Persuasion》同属 Austen 谱系，《Great Expectations》同为 19 世纪英语小说，题材、词汇 register 与句长分布都在训练邻域内；ID 的 OOV 率仅 0.0165。在这种来源结构下，前 20 本额外书已经把 ID 邻域内的常见搭配覆盖得较满：20 本臂相对 canonical 的 ID 困惑度下降 18.0922%，而第二轮 20→40 只再动 0.1109%，区间跨零，边际收益趋近于零。

OOD 一侧则相反：测试书目不在训练缓存内，OOV 率 0.0452，高频搭配之外的人名、专名、低频实词更多；扩书带来的新词表暴露与搭配样本首先改善这一侧，因此 20→40 的 −6.6987% 落在 OOD 且区间不跨零。从收益幅度看，第一轮扩书（8→20）ID/OOD 双降，第二轮（20→40）只剩 OOD 单进，这正是饱和沿未覆盖方向推进的典型序列。需要保留的不确定性是：ID 差值 0.1109% 与 canonical 三 seed 的 ID 波动 0.1476% 同量级，单种子下不能把"ID 持平"写成"ID 无任何潜力"。

## 6. 为什么 40 本臂墙钟反而更短

表象是 40 本臂热记录续跑段 21,792.0000 s（6.0533 h）对 20 本臂整轮 34,697.2000 s（9.6381 h），比值 0.6281；但两者口径并不对齐——前者只是 05:50 起的续跑段，不含首轮尝试段与空档。即便如此也不能读成"40 本更便宜"：40 本 token 是 1.7943 倍、batch 是 1.7943 倍、总步数是 1.8562 倍，计算量明确更大。

按 epoch 与 batch 推算吞吐（20 本为实测 epoch 窗口均值；40 本按续跑段 epoch 02–30 的 `seconds` 派生）：

| 吞吐口径 | 20 本臂 | 40 本臂 | 派生方式 |
| --- | --- | --- | --- |
| 单 epoch 均值时长 | 1,188.9124 s | 748.4985 s（epoch 02–30 续跑段） | 20 本 `epoch_timing.json` 实测；40 本 `both_history.json` 续跑段均值 |
| batches / epoch | 35,244 | 63,240 | 见第 2 章 |
| 单 batch 时长 | 0.0337 s | 0.0118 s | epoch 时长 / batches |
| 吞吐 | 29.6439 batch/s；3,795.1619 token/s | 84.4891 batch/s；10,816.5210 token/s | 20 本 epoch_timing 实测；40 本按续跑段派生估算 |

关键对照是同数据的夜间臂 TRAIN-16：同样 35,244 batch/epoch，单 epoch 445.6667 s，与主臂 1,188.9124 s 相差 2.6677 倍（DIAG-14 行 249）。数据完全相同，时长却差近三倍，说明瓶颈在 CPU 主线程 loader 与当时系统负载，而不在数据量或 GPU 计算。40 本臂运行时 CPU 空闲、loader 等待更少，单 batch 0.0118 s 快于 20 本臂的 0.0337 s，属于运行环境差异；DIAG-14 在 CPU 受限假设下外推 40 本 35.5554 min/epoch，与续跑段实测 12.4750 min/epoch 的差距，本身就说明墙钟无法由数据量预测。预算判断应按 token 数与步数估算，而不是按本轮墙钟。

口径附注：40 本臂 `both_history.json` 30 个 epoch 的 `seconds` 合计 22,431.3542 s，其中 epoch 01（724.8970 s）属于 05:27 的首轮尝试段；热记录 `thermal-full-run.txt` 从 05:50 续跑段起算，只覆盖 epoch 02–30，合计 21,706.4572 s，对 Total duration 21,792.0000 s 的残差 85.5428 s 为收尾与存档开销。两者起算点不同，不可直接相加；这本身又是一条"墙钟口径不可靠、预算应按 token 与步数估"的证据，与本章论点一致。

## 7. 困惑度与质量的反向结论

OOD 困惑度下降是似然侧的改善，两条质量旁证都没有把它接续成可用性改善。

第一条是 KN 裁判失效：在 500 对真实/模型续写中，KN 5-gram 把真实续写判得更可能的比例只有 0.0680–0.2120，区间全在 0.5 以下；k=3、k=5 时甚至低于"真实 vs 打乱"的地板，说明裁判更偏好模型输出的高频功能词片段，而不是含低频具体实词的真实文本。该裁判与被判者同源训练文本，去偏不完全，按既定结论不得作为生成质量坐标引用。

第二条是 Beam=5 无保真度增益：beam 路径联合对数似然比 greedy 高 1.3123（CI [1.1734, 1.4539]），但这只是 beam 所优化目标的结果；以真实后续 5 个 token 对齐计数，beam 平均命中 0.5300、greedy 0.5460，差值 −0.0160，CI [−0.0700, +0.0360] 跨零。似然排序提高没有转化为对真实续写的贴合度。

把两条接到一起：40 本臂在 OOD 上的似然改善，目前只证明模型对未见文本的条件概率估计更准；在 KN 裁判不可用、解码侧保真度无增益的前提下，不能据此声称生成文本更连贯、更忠实或更好用。

## 8. 决策含义

本轮门禁 D-0021 三条预设条件中，Test-ID 带区间改善未解决（区间跨零）、val 相对改善未过 1.0000% 幅度线（仅 0.1895%），只有 Test-OOD 带区间改善通过；三条挂两条，`gate_40books_verdict.json` 记录的操作性结论为 stop at the 20-book arm。需要强调这不是否定 40 本臂：它相对 canonical 的 ID/OOD 改善依然显著，只是相对 20 本臂的边际价值不足以支撑继续扩数据。

若要让 40 本路线成立，需要补齐四类条件：

- **容量**：当前 5,900,289 参数固定，ID 饱和可能包含表示瓶颈；应先调整 embed/hidden 层数或宽度，再复测数据边际，区分"数据饱和"与"容量封顶"。
- **预算与种子**：按 token 与步数而非墙钟表预算；补多种子（不少于 3 个）实验，把 ID 薄边界与种子波动分开，当前 20 本臂仅有 seed 42。
- **评测坐标**：补人工对评或下游任务指标；KN 裁判不可用、Beam 保真度无增益，需要独立于似然的质量判据。
- **数据审计**：度量额外书目与 OOD 测试的题材重叠，bootstrap 改为按书聚类，修正同书相关带来的方差低估。

前瞻说明：已从 `epoch_30.pt` 启动最多 20 个 epoch 的延长跑（TRAIN-28，输出至 `runs\2026-11-29-b3-40books-ext20\`），意在检验"best 落在最后一轮、早停未触发"是否意味着仍有未兑现的收益；结论待 EVAL-42，本报告不引用该延长跑的任何未完成数字。

## 9. 证据清单

| 编号 | 文件绝对路径 | 引用 key / 位置 |
| --- | --- | --- |
| E1 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-b3-40books\results\both_metrics.json` | `best_val_loss`；`test_id.subsets.word_target.perplexity`；`test_ood.subsets.word_target.perplexity`；`data.splits.train.{tokens,books}`；`data.extra_train.{books,tokens}`；`config.*`；`data.books` |
| E2 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-b3-40books\results\both_history.json` | 各 epoch `train_loss`、`val_loss`、`seconds`（`seconds` 含首轮段 epoch 01）；best epoch 30；末轮 train_loss 4.0814 |
| E3 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-b3-40books\results\data_stats.json` | `splits.train.{tokens,books}`；`splits.test_id.oov_rate`；`splits.test_ood.oov_rate`；`extra_train.{books,tokens}` |
| E4 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-b3-40books\results\bootstrap_b3_40_vs_20_test_id.json` | `point.delta_pct`；`interval.low_pct/high_pct/crosses_zero` |
| E5 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-b3-40books\results\bootstrap_b3_40_vs_20_test_ood.json` | 同上结构 |
| E6 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-b3-40books\results\gate_40books_vs_20.json` | `conditions`；`validation.relative_improvement_pct/required_below`；`test_id/test_ood.delta_pct,low_pct,high_pct` |
| E7 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-b3-40books\gate_40books_verdict.json` | `conditions`；`proceed`；`verdict`；`numbers.vs_20` |
| E8 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-b3-40books\thermal-full-run.txt` | Total duration 21,792.0 s（05:50 起续跑段，不含首轮尝试段）；peak 79.0 °C；mean 78.2 °C |
| E9 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-b3-40books\results\bootstrap_b3_40_vs_canonical_test_id.json` | `point.baseline_ppl/candidate_ppl/delta_pct`；`interval.*` |
| E10 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-b3-40books\results\bootstrap_b3_40_vs_canonical_test_ood.json` | 同上结构 |
| E11 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-28-b3-20books-retry6\results\both_metrics.json` | `best_val_loss`；`test_id/test_ood.subsets.word_target.perplexity`；`data.splits.train.{tokens,books}`；`config.*` |
| E12 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-28-b3-20books-retry6\results\both_history.json` | 29 个 epoch 的 `train_loss/val_loss/seconds`；best epoch 25；末轮 train_loss 4.0491 |
| E13 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-28-b3-20books-retry6\gate_20books.json` | `test_id/test_ood.delta_pct,low_pct,high_pct`；`validation.*` |
| E14 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-28-b3-20books-retry6\thermal.json` | `duration_s` 34,697.2；`in_run.peak_temp_c/mean_temp_c` |
| E15 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-cost-colab\epoch_timing.json` | `epoch_duration_stats.mean_s`；`throughput.*`；`comparison_arms.night_TRAIN-16.epoch_stats/afternoon_to_night_ratio`；`extrapolation_40books.*`；`config.train_batches_per_epoch` |
| E16 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-kn-judge\judge_eval.json` | `conditions[judge=model_28].accuracy/ci95/ceiling/floor`；各解码器与 k 值行 |
| E17 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-beam\beam_eval.json` | `log_likelihood.*`；`teacher_forced.{greedy_mean_matches,beam_mean_matches,delta_bootstrap_ci95}` |
| E18 | `D:\Desktop\作业\COMP3057\3057Project\report\METRICS_QUALITY_ROUND.md` | §3.1 种子波动参照；§3.9 KN 裁判 verdict；§5 Beam=5 审计结论 |
| E19 | `D:\Desktop\作业\COMP3057\3057Project\runs\tests\TEST_LOG.md` | 行 241 TRAIN-25；行 242 EVAL-35；行 249 DIAG-14；行 251 TRAIN-27；行 252 EVAL-41 |
| E20 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-metrics-suite\metrics\canonical_both_seed42_test_id.json` / `..._test_ood.json` | `splits.<split>.perplexity.word_target.{point,ci_low,ci_high}` |
| E21 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-11-29-metrics-suite\metrics\b3_20books_retry6_seed42_test_id.json` / `..._test_ood.json` | 同上结构 |

---

**一句话回答**：在当前容量、单种子与现有评测坐标下，40 本臂只在 OOD 上拿到不跨零的有限增益、ID 持平且未过门禁，不值得据此替换 20 本臂，留待延长跑与多种子、独立质量评测再判。
