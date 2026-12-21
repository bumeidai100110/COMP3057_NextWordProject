> **[PRE-V2 HISTORICAL - VOID]** This document predates the v2 corpus contract (manifest_v2.json / vocab_mf4.json / half_4245162_seed42.json). Every number below (V=10,624, 31-book pool, 4,626,029 / 8,490,323 tokens, 20/31/40-book arms, A1 tie) is superseded and must not enter any conclusion table. Current contract: 40 books = 38 train + 2 test, train 8,261,242 / test 554,267 / total 8,815,509, V=28,181 (mf=4), half-corpus budget 4,245,162, untied 16,693,526 / tied 9,479,190. Archive: archive/2026-12-03-pre-v2/.

# 02 · 文献适用性核对：Weight Tying 收益能否迁移到本项目实验

> 用途：事故审计报告附件。逐条核对「原文条件 → 本项目条件 → 是否可比 → 缺哪个控制」，不做泛泛综述。
> 核对范围：Press & Wolf 2016、Inan et al. 2016、Merity et al. 2018 (AWD-LSTM)、Pointer Sentinel (Merity 2016)、CopyNet (Gu 2016)、See et al. 2017 pointer-generator，以及相邻的初始化 / 缩放证据。
> 本轮未访问或修改仓库代码与数据，未跑训练；所有数值按四位小数给出。

## 0. 本项目条件快照（比对基准）

| 项 | 取值 |
| --- | --- |
| 模型 | 2 层 LSTM，hidden 256；embed 128（untied）/ 256（tied，由 hidden 隐式决定） |
| 词表 / 训练流 | vocab 10,624；训练 token 4,626,029；context 32；batch 64；30 epoch |
| 输出层 | DualViewAttentionReadout + CopyHead，softmax 与 copy 混合输出 |
| 优化 / 正则 | AdamW，lr 5e-4，dropout 0.3，early-stop all；无任何自定义初始化 |
| 初始化（PyTorch 默认） | `nn.Embedding`：`normal_(0,1)`，entry std 1.0000；`nn.Linear`：`kaiming_uniform_(a=√5)`，fan_in=256 → U(±0.0625)，std 0.0361；tied 侧 entry-std 比值 27.7128 |
| 参数 / 数据比 | token/param：untied 0.7847，tied 0.9313；tied 词表参数 2,719,744 / 4,967,041 = 54.7558% |
| 结果口径 A（全 token perplexity） | tied 67.1070 vs 基线 63.5699 |
| 结果口径 B（subsets.word_target.perplexity） | tied 105.5931 vs 基线 100.5940 |

---

## 1. Press & Wolf 2016 与 Inan et al. 2016

**论文**
- Press, O. & Wolf, L. (2016). *Using the Output Embedding to Improve Language Models*. arXiv:1608.05859. https://arxiv.org/abs/1608.05859
- Inan, H., Khosravi, K. & Socher, R. (2016). *Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling*. arXiv:1611.01462. https://arxiv.org/abs/1611.01462

| # | 原文条件 | 本项目条件 | 是否可比 | 缺哪个控制 |
| --- | --- | --- | --- | --- |
| 1.1 | **Press & Wolf**：Zaremba 式 NNLM，small 2×200、large 2×1500 LSTM；原文明确「U and V are of exactly the same size」（U ∈ R^{C×H}，V ∈ R^{H×C}）。tied 臂与 untied 臂在同一尺寸档位内共享同一 H，**嵌入维度在两臂之间保持不变**，唯一改动是 U=V=S。 | tied 臂 embed 256、untied 臂 embed 128；两臂不仅共享关系不同，嵌入宽度也不同。 | **部分可比（不可直接比）**：原文的 tied/untied 是同维对照；本项目是「共享 + 加宽」联合改动。 | 缺一个**同维对照**：tied 与 untied 两臂都固定 embed=128 或都固定 embed=256，只切换共享关系。 |
| 1.2 | **Press & Wolf**：各表只对比 baseline vs tied；参数量下降来自共享（large PTB 66M→51M，small PTB 4.65M→2.65M）。**未报告**「把 untied 输出矩阵加宽到参数量相当」的对照；PR 臂只是在 V 前加投影 P ∈ R^{H×H}（4.69M），不是加宽词表矩阵。 | untied 侧词表矩阵 V ∈ R^{V×128}，tied 侧共享 E ∈ R^{V×256}；参数量与宽度同时变化。 | **不可比**：原文没有参数匹配的 untied 加宽臂，本项目也没有。 | 缺一个**参数预算匹配的 untied 臂**（untied + 加宽矩阵 / 或 tied + 收窄矩阵），以区分「共享的正则化收益」与「容量增减的影响」。 |
| 1.3 | **Press & Wolf 语料**：PTB（Mikolov 划分，vocab 10k）、text8、IMDB、BBC；NMT 为 WMT14 EN-FR / WMT15 EN-DE（BPE）。LM 主结果在 PTB 上。 | 训练流 4,626,029 token，vocab 10,624。 | **词表量级可比，数据量偏大**：PTB 训练词数见 1.6；本项目 token 流为 PTB 的 5.0119 倍（详见 1.6）。 | 缺同量级小语料复跑，以判断收益是否只在小数据过拟合侧出现（见第 5 节）。 |
| 1.4 | **Inan**：理论设定明确「d ≜ d_x = d_h」（输入嵌入维等于隐藏维）；实验沿用 Zaremba 配置，2 层 LSTM，200 / 650 / 1500 三档；每档四臂 baseline / +AL / +RE / +REAL，**同档同维**，RE 即 tying。 | tied 侧 embed 256=hidden 256；untied 侧 embed 128≠hidden 256。 | **部分可比**：Inan 理论上要求 embed=hidden，本项目 tied 臂满足、untied 臂不满足；两臂维度关系不一致。 | 缺维度口径统一的对照：两臂都明确记录 embed dim 与 hidden dim 的关系，避免把「维度失配」记到 tying 头上。 |
| 1.5 | **Inan**：四臂差异为是否加 augmented loss（AL）、是否复用嵌入（RE）；**未报告**嵌入/输出矩阵加宽的 untied 对照；RE 的收益被归因于「减少模型变量 + 空间对齐」。 | 无 AL 类辅助损失；只有 tied/untied 两臂。 | **不可直接比**：Inan 的 tying 收益是与 AL 解耦报告的，本项目缺少 AL 类旁路，但也没有对应的 RE 单臂隔离。 | 缺 RE 单独作用的隔离臂（本项目 untied ≈ Inan baseline；没有 +AL 臂作参照，无法判断 tying 在本框架内的纯贡献）。 |
| 1.6 | **Inan 语料**：PTB 923k train / 73k val / 82k test words，vocab 10,000；WT2 2,088k train / 217k val / 245k test tokens，vocab 33,278。 | 4,626,029 token，vocab 10,624。 | **部分可比**：token 量为 PTB 的 5.0119 倍、WT2 的 2.2155 倍；词表为 PTB 的 1.0624 倍、WT2 的 0.3192 倍。 | 缺跨数据量档位的复跑；现有文献结论均出自 ≤2.0880M token 的 LM 基准，本项目处于其数据量上界之外。 |

**解读**

1. 两篇奠基工作的 tying 收益都建立在「tied / untied 同维、同配置，仅切换权重共享」的对照上；本项目 tied 与 untied 臂在嵌入宽度上并不一致，因此不能把两臂之差直接记为 tying 的收益或损害。
2. 两篇均**未提供参数匹配的加宽 untied 对照**：文献里 tying 与「词表矩阵容量下降」是捆绑出现的，正则化收益与容量效应在原始实验中就没有被完全拆开。
3. 语料上，本项目词表规模与 PTB 同档，但训练 token 流大于两篇所用基准；第 5 节将说明，tying 的经典收益被表述为过拟合侧的正则化，数据量档位不同会改变预期方向。

---

## 2. Merity et al. 2018 (AWD-LSTM)：tie_weights 前提、初始化、`- full sized embedding` 消融

**论文 / 代码**
- Merity, S., Keskar, N. S. & Socher, R. (2018). *Regularizing and Optimizing LSTM Language Models*. arXiv:1708.02182 (ICLR 2018). https://arxiv.org/abs/1708.02182
- 官方代码（模型实现）：https://github.com/salesforce/awd-lstm-lm （`model.py`）

| # | 原文条件 | 本项目条件 | 是否可比 | 缺哪个控制 |
| --- | --- | --- | --- | --- |
| 2.1 | **tie_weights 维度前提**：官方 `model.py` 中 `self.encoder = nn.Embedding(ntoken, ninp)`，`self.decoder = nn.Linear(nhid, ntoken)`；tied 时 `self.decoder.weight = self.encoder.weight`；最后一层 LSTM 输出维在 tied 时取 `ninp`、否则取 `nhid`。源码中「nhid 必须等于 ninp」的 `ValueError` 断言已被注释掉。论文 §4.5 明确把 embedding size（400）与 hidden size（1150）解耦，同时保留 tying。 | tied 时 embed 256=hidden 256；untied 时 embed 128≠hidden 256。 | **部分可比**：Merity 实现允许 embed≠hidden 且 tying；本项目 tied 臂强制 embed=hidden。实现前提本身不冲突，但维度约定不同。 | 缺一个「embed 与 hidden 解耦 + tying」的臂，以排除「tied 被迫加宽到 hidden 宽度」这一混杂因素。 |
| 2.2 | **初始化区间（论文原文）**：“All embedding weights were uniformly initialized in the interval **[−0.1, 0.1]** and all other weights were initialized between **[−1/√H, 1/√H]**, where H is the hidden size.” 代码 `init_weights`：`initrange = 0.1`，`encoder.weight` 与 `decoder.weight` 均 U(±0.1)，bias 填 0。 | `nn.Embedding` 默认 N(0,1)（entry std 1.0000）；`nn.Linear` 默认 kaiming_uniform(a=√5)，fan_in=256 → U(±0.0625)，std 0.0361；tied 共享矩阵走 N(0,1) 一侧。 | **不可比**：Merity 对共享/输出矩阵使用小区间均匀初始化；本项目 tied 侧继承 embedding 的大尺度默认初始化，两侧初始 logit 尺度差 27.7128（entry-std 比）。 | 缺初始化匹配臂：tied 共享矩阵按 U(±0.1) 或 Xavier 尺度重初始化，再与默认初始化对比初始 loss / softmax 熵。 |
| 2.3 | **消融行 `- full sized embedding`（Table 4 标签原文）**：“– full sized embedding”。对应论文 §8 原文：“Next, we experiment with reverting to matching the sizes of the embedding vectors and the hidden states. This significantly increases the number of parameters in the network (to **43M** in the case of PTB and **70M** for WT2) and leads to degradation by almost 8 perplexity points, which we attribute to **overfitting in the word embeddings**.” | 本项目 tied 臂 embed 从 128 加宽到 256，方向上与该消融同属「加宽嵌入/词表矩阵」。 | **方向可比，对象不可混**：见下方解读。 | 缺 factorial 对照（见 2.4）。 |
| 2.4 | **消融数值（Table 4）**：AWD-LSTM (tied) PTB val/test 60.0/57.3，WT2 68.6/65.8；`– full sized embedding` PTB 68.0/65.6，WT2 71.1/68.9。 | 本项目两口径 tied 均劣于基线（67.1070 vs 63.5699；105.5931 vs 100.5940）。 | **仅可作方向性旁证**：Merity 加宽嵌入后 perplexity 上升；本项目 tied 臂同时加宽，方向上与之一致，但本项目还有 copy 头与初始化差异（第 3、4 节）。 | 缺 2×2 factorial：{tied, untied} × {embed 128, embed 256}，把「共享」与「加宽」两个效应分开。 |

**关于 2.3 消融行的解读（核对重点，防止结论讲反）**

- 这一行**去掉的是「缩小嵌入（embedding size 与 hidden size 解耦，400 vs 1150）」这一设计**，把嵌入宽度恢复到与 hidden state 同尺寸（full sized）；它**不是**「去掉 tying」，也**不是**「去掉满尺寸嵌入保留 tying」。论文 §8 措辞是 “reverting to matching the sizes of the embedding vectors and the hidden states”，参数量变为 43M (PTB) / 70M (WT2)。
- 两臂在该消融中**都保持 tying**；对照的是「窄嵌入 + tying」 vs 「满尺寸嵌入 + tying」。
- 文献方向：**加宽嵌入在该小语料 regime 内是负收益**（PTB test 57.3→65.6，WT2 test 65.8→68.9），归因于词表嵌入过拟合。因此，不能把这一行读成「tying 去掉后变差」；它对本项目的含义是：tied 臂把 embed 从 128 抬到 256，按 Merity 的证据属于负方向改动，可能抵消共享带来的正则化收益。
- 实现前提补充：Merity 基线为 3 层 LSTM、hidden 1150、embed 400、SGD lr 30、batch 40/80、BPTT 70/35、750 epoch；本项目为 2 层、hidden 256、AdamW lr 5e-4、batch 64、context 32、30 epoch。优化器与训练预算差异大，消融数值本身不可平移。

---

## 3. Pointer Sentinel / CopyNet 一族：copy/pointer 机制与 weight tying 是否被联合研究过

**论文**
- Merity, S., Xiong, C., Bradbury, J. & Socher, R. (2016). *Pointer Sentinel Mixture Models*. arXiv:1609.07843. https://arxiv.org/abs/1609.07843
- Gu, J., Lu, Z., Li, H. & Li, V. O. K. (2016). *Incorporating Copying Mechanism in Sequence-to-Sequence Learning* (CopyNet). ACL 2016, arXiv:1603.06393. https://arxiv.org/abs/1603.06393
- See, A., Liu, P. J. & Manning, C. D. (2017). *Get To The Point: Summarization with Pointer-Generator Networks*. ACL 2017, arXiv:1704.04368. https://arxiv.org/abs/1704.04368

| # | 原文条件 | 本项目条件 | 是否可比 | 缺哪个控制 |
| --- | --- | --- | --- | --- |
| 3.1 | **Pointer Sentinel**：混合分布 p(y) = g·p_vocab(y) + (1−g)·p_ptr(y)；p_vocab = softmax(U h)，U ∈ R^{V×H}，与输入嵌入**分别设置**；pointer 为对历史隐藏状态的 sum attention。论文未报告 embedding/softmax 权重共享。Merity 2018 §7 仅提示 pointer 与 weight tying “may act in mutually exclusive ways”，属开放问题，未做联合实验。 | 输出层为 DualViewAttentionReadout + CopyHead 混合；tied 时生成头 h·Eᵀ 与输入查找共享 E。 | **不可比**：原 copy/pointer 一族均为 untied 设定；未检索到在 copy/pointer 混合输出上做 tying 消融的工作。 | 缺「copy 头开 / 关」两档下的 tied/untied 对照，以识别交互项（见 3.4）。 |
| 3.2 | **CopyNet**：generation score 与 copy score 两路融合；encoder/decoder 嵌入与生成矩阵分别学习，论文未涉及 tying。 | 生成路与 copy 路共用同一词表矩阵 E（tied 时）。 | **不可比**：CopyNet 无共享矩阵设定，其结论不能外推到 tied 混合输出。 | 缺在 CopyNet/pointer-generator 同类架构上复现 tying 的先例对照；本轮文献检索未覆盖到。 |
| 3.3 | **See et al. 2017 pointer-generator**：P_vocab = softmax(V′(V[s_t, h_t*]+b)+b′)，两层词表投影；hidden 256、embed 128、vocab 50k；p_gen 由 context、decoder state、decoder input 经 sigmoid 得到；嵌入从头学习，未 tying。 | hidden 256、embed 128/256；混合输出结构上与 pointer-generator 同族（生成 + 复制加权）。 | **结构部分可比，权重设定不可比**：架构同族，但该 canonical copy 模型刻意保持 untied，不能作为 tying 收益的证据。 | 缺 pointer-generator 类架构下 tied vs untied 的公开对照数据。 |
| 3.4 | **联合检索结论**：未检索到任何在带 copy / pointer 机制的模型上系统研究 weight tying 的同行评审工作；纯 softmax 模型上的 tying 结论不得直接套用到本项目的混合输出。 | E 在 tied 后同时承担：(i) 输入查找、(ii) 生成头 h·Eᵀ、(iii) copy 路对上下文 token 打分时复用的 token 向量表示（按本项目 DualView/CopyHead 结构）。 | **交互项未知**。 | 缺交互项判定实验：同一架构分别跑「仅生成路输出」与「生成 + copy 混合输出」两档，各做 tied/untied；若 tied 劣势只在 copy 档出现，即可定位为 copy×tying 交互。 |

**为什么这里可能存在交互（机制说明）**

1. Press & Wolf 2016 的更新规则分析只考虑两个角色（输入嵌入、输出嵌入）；tied 矩阵每行收到的是两路更新之和。本项目 copy 头加入后，同一词表矩阵行还会收到复制路径的监督梯度（被上下文复制的 token 行被反复强化），角色从两个变成三个，原有的「共享迫使输入/输出空间对齐」论证不再自动成立。
2. 混合输出由门控加权两路分布；生成路与 copy 路对同一 token 行的优化方向可能不一致（生成路要求区分上下文相似词，copy 路要求复现上下文词）。共享矩阵会把这两路梯度耦合到同一组参数上，其净效应在已检索文献中没有被测量过。
3. 审计口径：本项目 A1 的负结果**不能**引用 Press/Inan/Merity 的纯 softmax  tying 收益作为反证；也不能引用 Pointer Sentinel/CopyNet 的 copy 收益去解释 tying 侧表现。

---

## 4. 输出层尺度问题：tied 输出是否需要 logit 缩放 / 温度 / 权重归一化

**检索结论先行**：**未检索到**专门针对 tied 语言模型输出头提出 logit 缩放、温度再标定或权重归一化的直接工作。下面给出已核实的相邻证据与本项目的尺度核算。

| # | 原文 / 证据条件 | 本项目条件 | 是否可比 | 缺哪个控制 |
| --- | --- | --- | --- | --- |
| 4.1 | **Inan et al. 2016 的温度 τ**：辅助 KL 目标分布为 ŷ = softmax(Wh/τ)；图 1 用 τ=10，附录 AL 训练用 τ=20。τ 只作用于辅助损失的目标分布，用于拉近子空间；**不是**主 LM 头的 logit 缩放，也不是 tied 输出的尺度校正。 | 主交叉熵头无温度项；无辅助损失。 | **不可比**：该温度服务于 AL 子空间对齐，不能当作 tied 头需要/不需要缩放的证据。 | 若要测尺度效应，缺主头可学习 logit 乘子或固定 1/√d 缩放臂。 |
| 4.2 | **Vaswani et al. 2017 注意力缩放**：注意力分数除以 √d_k 以防点积 softmax 饱和（arXiv:1706.03762，https://arxiv.org/abs/1706.03762 ）。属同一「点积 + softmax 需控尺度」原理的相邻实践，但作用于注意力，不是 LM 输出头。 | tied 头 logits = h·Eᵀ，同为点积 softmax；未做 1/√d 类缩放。 | **原理相邻，对象不同**。 | 缺 tied 头 1/√d 或可学习乘子的消融臂。 |
| 4.3 | **Salimans & Kingma 2016 权重归一化**：Weight Normalization 把权重重参数化为方向 + 幅度（arXiv:1602.07868，https://arxiv.org/abs/1602.07868 ）。通用技术，文献未将其作为 tied 输出头的配套措施报告。 | 共享 E 与 untied V 均无 weight norm。 | **通用相邻证据**，不能直接迁移为 tied 头结论。 | 缺在共享矩阵上加 weight-norm / 权重范数约束的对照臂。 |
| 4.4 | **嵌入范数 → softmax 锐度的相邻证据**：Hewitt (2021) 指出新嵌入范数过大时，预训练 LM 会对大 β token 给出概率 ≈1（https://cs.columbia.edu/~johnhew/vocab-expansion.html ）；arXiv:2407.12514（*On Initializing Transformers with Pre-trained Embeddings*，https://arxiv.org/abs/2407.12514 ）报告嵌入方差显著高于 Xavier 区间时 LM 表现变差。二者支持「嵌入尺度直接影响输出分布锐度」，但都不是 tied-LM 直接研究。 | 共享矩阵 entry std 1.0000，远大于 Merity 的 U(±0.1)（entry std 0.0577）；untied 线性层 std 0.0361。 | **风险指示可比**：大尺度嵌入初始化可能让初始 softmax 偏锐、早期梯度近零；本项目未测初始分布熵，此为假设而非已观测事实。 | 缺初始 loss / softmax 熵 / 最大初始概率的测量记录，以及小尺度重初始化对照臂。 |
| 4.5 | **本项目尺度核算（四位小数）**：`nn.Linear` kaiming_uniform(a=√5)，fan_in=256，bound = √(6/((1+5)·256)) = 0.0625，std = 0.0361；`nn.Embedding` N(0,1) std 1.0000；entry-std 比 = 27.7128。tied 侧 logits = h·Eᵀ 直接继承 N(0,1) 矩阵。 | 同左。 | 核算成立；注意真实 logit 方差还取决于隐藏激活尺度，27.7128 是权值 entry-std 比，不是已测得的 logit 放大倍数。 | 缺隐藏激活尺度归一化（如输出层 LayerNorm/RMSNorm）与共享矩阵小初始化的组合对照。 |

**解读**

1. 已检索文献中没有「tied 输出头必须 / 应当做 logit 缩放、温度标定或 weight norm」的直接结论；4.1–4.3 均为相邻原理，不能当作既定做法引用。
2. 可核实的风险链条是：默认 embedding 初始化尺度远大于 LM 输出矩阵的常规小区间初始化 → 点积 logit 方差偏大 → softmax 早期偏锐、梯度稀疏。本项目尚未记录初始分布锐度，该链条目前是待验证假设。
3. Inan 的 τ 容易被误读为「tied 头温度」，审计时应明确：它只出现在辅助 KL 损失里。

---

## 5. 小数据 + 大词表：tying 收益的成立条件

**论文 / 证据**
- Press & Wolf 2016，arXiv:1608.05859（见第 1 节链接）
- Inan et al. 2016，arXiv:1611.01462（见第 1 节链接）
- Merity et al. 2018，arXiv:1708.02182（见第 2 节链接）
- Arnett 等 (2026). *Weight Tying Biases Token Embeddings Towards the Output Space*. Findings of ACL 2026, arXiv:2603.26663. https://arxiv.org/abs/2603.26663

| # | 原文条件 | 本项目条件 | 是否可比 | 缺哪个控制 |
| --- | --- | --- | --- | --- |
| 5.1 | **Press & Wolf**：tying 收益被明确表述为参数下降带来的过拟合缓解；原文：“weight tying significantly reduces perplexity on both the validation set and the test set, but not on the training set. This indicates less overfitting, as expected due to the reduction in the number of parameters.” 收益出现在有过拟合压力的设定下。 | tied 词表参数占比 54.7558%；token/param tied 0.9313、untied 0.7847。是否过拟合需看 train/val gap，原文未给。 | **条件部分可比**：tying 作为正则化手段，其 upside 主要在 untied 侧过拟合时兑现；本项目 untied 侧是否过拟合未在文献核对范围内测定。 | 缺 train vs val perplexity gap 的两臂对照，以及数据子采样（制造过拟合 regime）后 tying 收益是否出现的复跑。 |
| 5.2 | **Inan**：RE（tying）在大网络上贡献主导；AL（辅助损失）在小网络 / 小数据上更有竞争力。PTB 及 WT2 半量划分（各约 1.0440M vs PTB 0.9230M）上，小数据档 AL 与 RE 互有胜负；**未报告** tying 在数据不足时显著为负的对照臂。 | 无 AL 旁路；数据流 4,626,029 token，大于 Inan 全部基准。 | **部分可比**：文献未给出「小数据 tying 反伤」的直接报道；小数据档的结论是旁路损失比共享更关键。 | 缺小数据档（子采样到 PTB/WT2 量级）tied/untied 对照。 |
| 5.3 | **Merity 2018**：窄嵌入 + tying 在 PTB/WT2 最优；满尺寸嵌入（加宽词表矩阵）因嵌入过拟合而变差（见 2.3/2.4）。 | tied 臂 embed 256 宽于 untied 臂 128。 | **方向可比**：在小语料过拟合侧，加宽词表矩阵为负；本项目 tied 臂承担了这一负方向改动。 | 见 2.4 的 2×2 factorial。 |
| 5.4 | **Arnett 等 2026**：tied 矩阵主要被输出（unembedding）梯度塑形，早期训练输出梯度占主导，损害早期层输入表示；机制上可解释 tying 在规模变大时可能有害，并提示嵌入矩阵占参数大头的小 LLM 受影响。注意：该证据基于 Transformer 机制分析，非 LSTM、非 copy 模型。 | 2 层 LSTM；词表参数占比 54.7558%，属嵌入/词表矩阵占比很高的小模型。 | **机制相邻，架构不同**：可作为「tying 可能牺牲输入表示」的旁证，不能当作本项目负结果的直接归因。 | 缺在本架构内测量共享矩阵输入/输出偏向（如子空间距离、tuned-lens 类分析）的对照。 |
| 5.5 | **检索空白**：未检索到经典 LM 文献中「数据量不足时 tying 显著伤性能」的受控报道；Press & Wolf Table 7 中 IMDB test 为 untied 94.30 vs tied 94.80，是边缘中性偏负的单点，但论文未将其归因为低数据。 | A1 两口径 tied 均劣于基线。 | **不可据文献下「小数据 tying 反伤」结论**。 | 缺数据量梯度实验：同等架构下子采样多档 token 量，绘制 tied/untied 差曲线。 |

**解读**

1. 经典文献把 tying 定位成「减参数的正则化」，收益前提是 untied 侧存在可被缓解的过拟合；本项目 untied 侧的 train/val gap 未核对，正则化 upside 是否存在尚不能假定。
2. 词表参数占比 54.7558% 意味着 tying 砍掉的正是最大参数块；若模型本身容量不足或未过拟合，共享带来的表征约束可能从正则化变为束缚。Arnett 2026 的机制证据与这一方向相容，但架构不同，仅作旁证。
3. 「小数据 tying 反而伤」在已检索文献中没有直接对照支撑；审计报告不得把本项目负结果表述为「复现了文献中的小数据 tying 失败」。

---

## 6. 总判断：A1 负结果在文献层面最可能对应的未满足条件（按可能性排序）

> 以下均为**假设**，每条标注用于判定的对照实验。文献核对只能排出先验可能性，不能替代实验判定。

| 排序 | 假设（最可能对应的条件不满足） | 文献依据 | 判定所需对照实验 |
| --- | --- | --- | --- |
| H1（最高） | **混杂：tied 臂同时把 embed 128 加宽到 256，不是纯 tying 对照。** 两臂之差混合了「共享正则化」与「嵌入加宽」两个效应；按 Merity 2018，加宽嵌入在小语料侧是负收益（嵌入过拟合），可能抵消 tying 收益。 | §1.1–1.2；§2.3–2.4 | 2×2 factorial：{tied, untied} × {embed 128, embed 256}，其余配置固定；若 256 档 untied 也变差，则加宽是主因。 |
| H2 | **初始化尺度失配：** tied 共享矩阵继承 N(0,1)（std 1.0000），与 untied 线性层 std 0.0361 相差 27.7128；文献 tied 模型对共享矩阵用小区间初始化 U(±0.1)。大尺度初始 logits 可能使早期 softmax 偏锐、梯度稀疏。 | §2.2；§4.4–4.5 | tied 臂共享矩阵按 U(±0.1) 或 Xavier 尺度重初始化；记录初始 loss、softmax 熵、最大初始概率；必要时加可学习 logit 乘子。 |
| H3 | **copy×tying 交互项未被文献覆盖：** 混合输出下 E 承担输入查找、生成头、copy 打分三路梯度；纯 softmax 文献的 tying 收益不能迁移，交互方向未知。 | §3.1–3.4 | 同一架构跑「仅生成路」与「生成+copy」两档，各做 tied/untied；若 tied 劣势仅出现在 copy 档，交互项成立。 |
| H4 | **正则化前提不成立：** tying 经典 upside 依赖 untied 侧过拟合；本项目 token 流大于 PTB/WT2 基准，若 untied 侧未过拟合，共享的约束作用可能偏负；Arnett 2026 提示 tying 会把矩阵偏向输出角色、牺牲输入表示。 | §5.1–5.4 | 先测两臂 train/val gap；再子采样数据制造过拟合 regime 复跑，观察 tied 优势是否随过拟合程度出现。 |
| H5（较低） | **维度 / 架构约定失配：** 本项目 tied 强制 embed=hidden 256；Merity 实现允许 embed 与 hidden 解耦（400 vs 1150）。此外优化器（AdamW 5e-4 vs SGD lr 30）、epoch 预算（30 vs 750）、层数（2 vs 3）均与基准不同，数值不可平移。 | §2.1；§2 解读 | 增加「embed 与 hidden 解耦 + tying」臂；固定优化器/预算后再比较，排除训练动态差异。 |

**审计结论一句话**：现有可核文献只支持「在同维、纯 softmax、小语料过拟合侧、小尺度初始化」的 tied 设定下报告过 tying 正收益；本项目在嵌入宽度、初始化尺度、输出层结构（copy 混合）、数据档位四个条件上同时偏离，A1 负结果目前**不能**被解读为「tying 本身无效」，首要嫌疑是 H1（加宽混杂）与 H2（初始化尺度），其次是 H3 的 copy 交互。

---

## 参考文献（链接可核）

1. Press, O. & Wolf, L. (2016). *Using the Output Embedding to Improve Language Models*. arXiv:1608.05859. https://arxiv.org/abs/1608.05859
2. Inan, H., Khosravi, K. & Socher, R. (2016). *Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling*. arXiv:1611.01462. https://arxiv.org/abs/1611.01462
3. Merity, S., Keskar, N. S. & Socher, R. (2018). *Regularizing and Optimizing LSTM Language Models*. arXiv:1708.02182. https://arxiv.org/abs/1708.02182 ；代码：https://github.com/salesforce/awd-lstm-lm
4. Merity, S., Xiong, C., Bradbury, J. & Socher, R. (2016). *Pointer Sentinel Mixture Models*. arXiv:1609.07843. https://arxiv.org/abs/1609.07843
5. Gu, J., Lu, Z., Li, H. & Li, V. O. K. (2016). *Incorporating Copying Mechanism in Sequence-to-Sequence Learning*. ACL 2016, arXiv:1603.06393. https://arxiv.org/abs/1603.06393
6. See, A., Liu, P. J. & Manning, C. D. (2017). *Get To The Point: Summarization with Pointer-Generator Networks*. ACL 2017, arXiv:1704.04368. https://arxiv.org/abs/1704.04368
7. Vaswani, A. et al. (2017). *Attention Is All You Need*. arXiv:1706.03762. https://arxiv.org/abs/1706.03762
8. Salimans, T. & Kingma, D. (2016). *Weight Normalization: A Simple Reparameterization to Accelerate Training of Deep Neural Networks*. arXiv:1602.07868. https://arxiv.org/abs/1602.07868
9. Hewitt, J. (2021). *Initializing New Word Embeddings for Pretrained Language Models*. https://cs.columbia.edu/~johnhew/vocab-expansion.html
10. *On Initializing Transformers with Pre-trained Embeddings* (2024). arXiv:2407.12514. https://arxiv.org/abs/2407.12514
11. Arnett 等 (2026). *Weight Tying Biases Token Embeddings Towards the Output Space*. Findings of ACL 2026, arXiv:2603.26663. https://arxiv.org/abs/2603.26663

**检索空白记录**：在 copy/pointer 混合输出上研究 weight tying 的同行评审工作；专门针对 tied LM 输出头的 logit 缩放 / 温度标定 / 权重归一化工作；经典 LM 文献中「数据量不足时 tying 显著为负」的受控对照臂。以上三项本轮均**未检索到**，未用邻近工作替代。
