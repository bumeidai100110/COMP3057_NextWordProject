> **[PRE-V2 HISTORICAL - VOID]** This document predates the v2 corpus contract (manifest_v2.json / vocab_mf4.json / half_4245162_seed42.json). Every number below (V=10,624, 31-book pool, 4,626,029 / 8,490,323 tokens, 20/31/40-book arms, A1 tie) is superseded and must not enter any conclusion table. Current contract: 40 books = 38 train + 2 test, train 8,261,242 / test 554,267 / total 8,815,509, V=28,181 (mf=4), half-corpus budget 4,245,162, untied 16,693,526 / tied 9,479,190. Archive: archive/2026-12-03-pre-v2/.

# 03 代码审计 — 全量代码审计 + 规范化落地（COMP3057 Next-Word LM）

- 审计时间基准：2026-12-02（Asia/Hong_Kong, UTC+08:00）
- 仓库根：`D:\Desktop\作业\COMP3057\3057Project`；git HEAD `93998d6`；工作树未 commit、未 push。
- 复核解释器：`D:\Anything\python\python.exe`（Python 3.13.0, torch 2.7.1+cu118, CUDA 11.8, cuDNN 90100）。
- **边界**：本次审计未启动任何训练、未操作 GPU 锁频/写操作；所有实测均为合成小词表、CPU、秒级单元测试。真实语料的 epoch 一律未跑。
- 交叉印证：取证线 `report/audit/01_incident.md`（事故与可追溯性取证）；逐 run 留存审计由另一条线写入 `report/CODE_RETENTION_AUDIT.md`（本报告不重复逐 run 全量表格，仅引用其口径）。

---

## 0. 结论速览

- 12 项 verdict 中，**FAIL / PARTIAL FAIL 共 4 项：#1 初始化（FAIL）、#2 配置记录（FAIL）、#3 优化器参数组/weight decay（PARTIAL FAIL）、#6 NT-ASGD 平均范围（PARTIAL FAIL）**；#4/#5 为「通过但带小缺陷、已加开关修」；#8 为 **BLOCKED**（静态证据已取，cuDNN/native 后端归属需 GPU profiler 才能判定，本轮边界内不能下结论）；#11 部分不可追溯；#7/#9/#10/#12 通过。
- 初始化实测：tied 共享矩阵初始 logit 尺度相对 untied 头放大 **27.7174×**（logit std；权重元素 std 比 27.7147×，max-abs 比 29.6991×）。
- **A1 在 D-0036 规则下判 `UNTRACEABLE`**：执行路径落在仓库内（树外 `C:\comp3057cc` 只有信号助手、无训练代码，见 `01_incident.md` §2.3），但当日工作树无 `code_snapshot/`、无源码哈希、未 commit，产生 A1 的那一版代码事后被覆盖、不可复原。其 67.1070 / 105.5931 只能作为「某个不可复原实现跑出来的历史数字」，**不能作为 tying 的证据**。
- 归因边界：在审计通过、且补齐对照臂之前，**任何关于 tying 正负效果的结论都不能写进报告**（理由见 §7）。

---

## 1. 12 项 verdict 明细表

判定口径：**PASS**（代码行为符合要求）/ **FAIL**（存在实质缺陷，需修）/ **PARTIAL**（部分符合，带缺陷）/ **BLOCKED**（证据不足，本轮不能判定）。「是否修」一列区分：本轮已落地开关修复 / 记录为未解风险 / 仅文档化。

### 1. #1 初始化（FAIL，已加开关修复）

- **检查了什么**：全模型是否存在自定义初始化；用真实权重实际采样（非手算）量化 tying 前后初始 logit 的 std / max / softmax 最大概率 / 熵。
- **看到什么**：
  - 全 `nwlm/` 包 grep 无 `init.uniform_` / `init.normal_` / `kaiming` / `xavier` / `reset_parameters`（仅 `morph_model.py` 等形态侧有，不在本 LM 路径）；LM 模型完全走 PyTorch 默认初始化：`nn.Embedding` ~ N(0,1)，`nn.Linear` 默认 Kaiming-uniform。
  - 实测形状 V=10,624、H=256、seed 42，固定共享隐层探针 `h ~ N(0,1)`（隔离输出头矩阵分布）：
    - 权重元素 std：untied `0.036072`，tied `0.999735`，比 **27.7147**；
    - logit std：untied `0.575524`，tied `15.952004`，比 **27.7174**；
    - logit max-abs：untied `2.703779`，tied `80.299667`，比 **29.6991**；
    - softmax 最大概率（均值 / 最大）：untied `0.000727 / 0.001045`，tied `0.798002 / 0.999969`；
    - 熵（nats，均匀参考 9.2709）：untied `9.105783`（近均匀），tied `0.579017`（初始就近乎单峰高置信）。
  - 真实前向（随机 id）熵：untied `9.269908`，tied `9.074697`；logit 量级被 PAD 列 `-1e9` 污染，故尺度结论以固定探针为准。
- **判定**：**FAIL**。tied 后共享矩阵沿用 N(0,1)，初始 logit 尺度放大约 27.7×，模型在第 0 步就对随机词表给出高置信错误预测，梯度被饱和 softmax 放大；这是一个真实的初始化缺陷，且只在 tying 臂出现。
- **是否修**：已落地开关，默认关闭保持旧行为。见 §3.1。
- **对 cuDNN 路径 / 基线行为的影响**：初始化只改权重初值，不改变 RNN 算子路径，**不影响 cuDNN 路径**；开关默认 `default`（保留 N(0,1)），**不改变 untied 基线任何行为**。

### 2. #2 配置记录 / 解析后维度（FAIL，已修）

- **检查了什么**：`embed_dim` 记录的是解析后实际值还是原始字段；readout `lexical_projection`/`lexical_query`、copy head `combination`/`generation_gate`、LSTM 输入是否都用解析后宽度；是否有「解析值 == `embedding.embedding_dim`」断言。
- **看到什么**：
  - 旧代码 `models.py:318-319`（现 `models.py:321`）：`embed_dim = cfg.hidden_dim if self.tied else cfg.embed_dim`，tied 时嵌入静默取 256，但 `cfg.embed_dim` 字段仍为 128。
  - A1 `results/both_metrics.json` 的 `config.embed_dim = 128`，而 `both.pt` 内 `embedding.weight` 形状 `(10624, 256)`（`01_incident.md` §3.4 已核实）；记录 config 与实际结构不符。
  - 内部派生维度：readout 构造（`models.py:329` 一带）、`CopyHead(cfg.hidden_dim, embed_dim, ...)`（`models.py:358`）、LSTM 输入（`models.py:321`）均消费局部解析后的 `embed_dim`，**内部传参一致，未发现派生维度误用 `cfg.embed_dim`**。
  - 旧代码无任何「解析宽度 == 存储宽度」断言；`_config_mismatches` 逐字段比对，tied/untied 的 `cfg.embed_dim` 都记 128，**校验不会暴露 256 的实际宽度**。
- **判定**：**FAIL**（配置记录失真；内部传参本身正确）。
- **是否修**：已修。`config.py` 增加 `resolved_embed_dim` 属性与 `to_resolved_dict()`；模型构造后断言 `embedding.embedding_dim == resolved_embed_dim`；metrics/checkpoint/history 落盘改用解析后 dict；resume 比对忽略派生字段 `resolved_embed_dim`。见 §3.2。

### 3. #3 优化器参数组与 weight decay（PARTIAL FAIL，已加开关修复）

- **检查了什么**：tied 矩阵是否被两个参数组重复计入；weight decay 是否作用到 bias / LayerNorm / PAD 行；实际参数组清点（参数名数量与元素总数）。
- **看到什么**：
  - 旧 `training.py:322-324`：单个扁平 `AdamW(model.parameters(), ...)`，**没有分组**；weight decay `1e-4` 对全部参数生效，包含所有 bias、LayerNorm、嵌入表（含 PAD 行）。
  - 参数量实测（both 变体，V=10,624，seed 42，CPU 实测）：
    - untied 总 **5,900,289**：embedding 1,359,872 / lstm 921,600 / readout 592,768 / copy_head 295,681 / output 2,730,368 / output_bias 0。
    - tied 总 **4,967,041**：embedding 2,719,744 / lstm 1,052,672 / readout 855,552 / copy_head 328,449 / output 0 / output_bias 10,624。
  - tied 矩阵在 `named_parameters()` 中只注册一次（`embedding.weight`），`output_weight` 是 property 别名、不是第二个注册参数；**不存在嵌入/输出两组重复计入同一矩阵**。
  - 默认扁平组下：untied  decay 侧 5,887,616 / 无 decay 12,673；bias 元素 17,665、LayerNorm 512、嵌入 1,359,872。tied decay 侧 4,964,736 / 无 decay 2,305；bias 18,305、LN 512、嵌入 2,719,744。bias 与 LN 当前**都在 decay 范围内**。
- **判定**：**PARTIAL FAIL**。tied 矩阵未重复计数（正确）；但没有 decay/no-decay 分组，bias/LN/PAD 行被 weight decay 作用。
- **是否修**：已加开关 `optimizer_param_groups`（默认关，保持旧扁平组）；开启后 bias 与 LayerNorm 进零 decay 组。见 §3.3。

### 4. #4 `freeze_pad_row`（PASS，带一处小缺口，已补）

- **检查了什么**：调用时机是否在 `optimizer.step()` 之后；首个 forward 之前是否钉零；`padding_idx=PAD_ID` 与显式置零是否冲突；PAD 列 `-1e9` 掩码在训练与评测两条路径是否都生效。
- **看到什么**：
  - 训练循环每步 `optimizer.step()` 后调用 `model.freeze_pad_row()`（`training.py` 训练步一带）；`freeze_pad_row` 实现 `models.py:405`，显式把 `embedding.weight[PAD_ID]` 置零。
  - 实测构造后 PAD 行范数 = 0.0（`nn.Embedding` 构造器对 `padding_idx` 行初始即置零）；`padding_idx` 使该行梯度恒零，显式置零与之不冲突，是双保险；tied 输出侧读到该行时，PAD 列再被 `_mask_pad_column`（`models.py:480`）掩码。
  - 掩码路径：tied `models.py:521`、untied `models.py:526`；评测 `evaluate_model` 走同一个 `forward → forward_with_aux`，**训练与评测共用同一掩码路径**，未发现评测侧漏掩码。
  - 缺口：旧代码 resume 加载 checkpoint 后、首个 forward/评测之前**没有重新钉零**；依赖 checkpoint 内该行恰为零。
- **判定**：**PASS（带小缺口）**。
- **是否修**：已补。resume `load_state_dict` 之后立即 `model.freeze_pad_row()`（`training.py` resume 段）。

### 5. #5 CopyHead 与 tying 耦合（PASS，带一处小泄漏，已加开关）

- **检查了什么**：`token_embeddings` 同时作为 copy 注意力 K/V 与输出矩阵时梯度是否互相干扰；同一叶子是否被某条路径 `.detach()` 切断；`p_copy` 是否向 PAD 位置 scatter 概率；copy 混合用的是已掩码还是原始 logits。
- **看到什么**：
  - `nwlm/` 内 `.detach()` 只出现在 `evaluation.py` 的诊断张量拷贝（`p_generate`/`copy_attention`/`p_vocab` 出图前 detach），**训练图上嵌入叶子没有被 detach**；嵌入梯度由输出路径与 copy 门嵌入查询路径累加，属共享权重的正常梯度汇总，不是断链。
  - `p_copy.scatter_add_(1, context_ids, copy_attention)`（`models.py:297`）：context 中 PAD 位置注意力已被 `-1e9` 掩码压到近零，但 scatter 仍可能向 PAD 列残留极小质量；重归一化（`models.py:299` 一带）不清除该列。
  - copy 混合传入的是已掩码的 `main_logits`（forward 内先掩码再交 copy head），未发现用原始未掩码 logits 混合。
- **判定**：**PASS（带小泄漏）**。
- **是否修**：已加开关 `zero_copy_pad`（默认关）；开启后 scatter 后把 `p_copy[:, PAD_ID]` 清零再归一化。见 §3.4。

### 6. #6 NT-ASGD（PARTIAL FAIL，已加开关修复）

- **检查了什么**：触发条件是否「连续 n=5 次未改善」；是否不可逆；触发后是否停 LR 衰减并开始权重平均；平均是否误作用到 LayerNorm/bias。
- **看到什么**：
  - 触发块 `training.py:507-523`：`nt_asgd_n=5`，`previous = history[-n:-1]` 的 `val_loss`，`val_loss >= min(previous)` 即触发；判定基于 **all-token `val_loss`**，不是 word 子集。
  - 触发后 `asgd_active = True` 锁存，optimizer 换成 `torch.optim.ASGD(..., lambd=0.0, t0=0.0)`，**不可逆**。
  - 代码内**不存在 LR scheduler**，因此「触发后停 LR 衰减」实际是「放弃 AdamW 衰减路径」，没有可取消的调度器（与 D-0035 待审点 3 一致）。
  - 默认 `asgd_params = list(model.parameters())`：ASGD 滑动平均**作用到全部参数，含 bias 与 LayerNorm**。`t0=0.0` 表示从第 0 步开始累计平均。
- **判定**：**PARTIAL FAIL**。触发语义为非单调窗口判定（AWD-LSTM 常用变体，可接受）；缺陷是平均范围未排除 bias/LN。
- **是否修**：已加开关 `asgd_exclude_norm_bias`（默认关，保持旧全参数平均）；开启后 ASGD 只平均非 bias/非 LN 参数。见 §3.5。

### 7. #7 Randomized BPTT（PASS）

- **检查了什么**：每 batch 是否重采样截断长度 [16,32]；`context` 与 `target` 切片是否同步（最易错位处）；AR/TAR 是否作用在正确张量（LSTM 输出侧），权重 2.0/1.0。
- **看到什么**：
  - 每 batch 调 `sample_bptt_len()` 重采样（`training.py:389` 一带，`randint` 区间 [16,32]）；context 取尾部 `context[:, size(1)-bptt_len:]`，`target` 为一维下一 token、**未切片**。
  - 对齐关系：保留尾部最后一个上下文 token 的下一 token 仍是原 target；本模型 batch 间不携带 LSTM 状态，截断只缩短输入视界，无跨 batch 状态错位。
  - AR/TAR 作用在 `lstm_states`（LSTM 输出侧），权重取 `cfg.ar_weight` / `cfg.tar_weight`（A2 臂 2.0 / 1.0，默认 0.0）。
  - 已补数值断言测试：截断后 `context` 长度 == `bptt_len`，尾 token 与 target 邻接关系不变（`test_audit_contract.py::test_07`）。
- **判定**：**PASS**。

### 8. #8 Weight-drop 与 cuDNN 路径（BLOCKED）

- **检查了什么**：mask 是否每 batch 一次、是否只作用 `weight_hh_*`；是否把 cuDNN 路径换成慢路径（`_flat_weights` 被替换导致回退 native）。
- **看到什么（静态证据）**：
  - WeightDrop 包装器：mask 每次 forward 用 `F.dropout(..., training=True)` 重绘；只包住 `weight_hh_l*`（`models.py` WeightDrop 段 + 包装处 `weight_hh` 名单）。
  - torch 2.7.1 `RNNBase._update_flat_weights()` 每次 forward 比对 `_flat_weights` 与当前 `_parameters`，发现变化即重建扁平权重列表；因此被替换的 dropped 非叶子张量会进入 `_VF.lstm`。A2 首版曾把 dropout 后非叶子张量写进权重槽位、forward 后未恢复原始叶子，导致二进图二次反向报错（`RuntimeError: Trying to backward through the graph a second time`）；现以 `try/finally` 在 forward 返回后恢复原始 leaf `Parameter`（`01_incident.md` §1.5、D-0035 待审点 2）。
  - **未能判定的部分**：cuDNN RNN 是否要求扁平权重为叶子参数、非叶子 dropout 张量是否强制回退 native 实现，需要在 GPU 上用 profiler 看 kernel 名 / 前后比对 `torch.backends.cudnn.enabled` 才能证实。本轮边界禁止 GPU forward，**此项不能下结论**；吞吐假设与和旧臂的可比性在拿到 profiler 证据前必须重估。
- **判定**：**BLOCKED**（静态行为符合设计；后端归属证据缺失）。
- **是否修**：本轮不修；列入未解风险，下次训练窗口用 profiler 补证（见 §6）。

### 9. #9 Variational dropout（PASS）

- **检查了什么**：mask 是否按序列锁定（`[B,1,D]` 广播、同序列所有时间步共用）；是否误作用到 hidden 而非输入。
- **看到什么**：`models.py:458-463`：mask 形状 `[B,1,D]`，沿时间维广播，同一条序列所有时间步共用同一 mask；作用在 token embedding 输出（输入侧），归一化 `1/(1-p)`；未作用到 LSTM hidden。
- **判定**：**PASS**。

### 10. #10 评测口径（PASS，口径已记录）

- **检查了什么**：`perplexity`（全 token）与 `subsets.word_target.perplexity` 两条的定义、分母、是否含 UNK/OOV；同口径比较应当用哪一条。
- **看到什么**：
  - 全 token `test_id.perplexity`：每个 target 窗口计入分母，含标点目标与 UNK/OOV 目标；`ppl = exp(mean NLL)`，分母 = target token 数（`evaluation.py` Accumulator 汇总）。
  - `word_target` 子集：排除标点目标（`punctuation_ids`），**仍保留 UNK/OOV 目标**；分母只含词目标。
  - 两条口径分母不同，数字量级不同：词目标是更稀有的内容词，NLL 更高 → word-target PPL 高于全 token PPL；全 token 混入易预测标点，PPL 被拉低。
  - **同口径比较**：两条臂必须在**同一子集**上比；本报告与 D-0035 的头条对比用 word-target 子集（105.5931 vs 100.5940），全 token（67.1070 vs 63.5699）为辅助口径。不能拿一条臂的 word PPL 比另一条臂的全 token PPL。
- **判定**：**PASS**（口径无缺陷；容易误用，已在本报告固定）。

### 11. #11 环境漂移（PARTIAL / 部分不可追溯）

- **检查了什么**：基线臂（11-28）与 A1（12-02）的 torch / CUDA / cuDNN 版本、`cudnn.deterministic`、dataloader shuffle/worker；能从历史日志取的取，取不到标「无法确认」，不猜。
- **看到什么**：
  - 当前 / 12-02 preflight（`runs/2026-12-02-token-ladder/preflight.md`）：Python 3.13.0、torch 2.7.1+cu118、CUDA 11.8、cuDNN 90100、NumPy 2.1.3，cuDNN 默认开启。
  - `utils.set_seed`：`torch.backends.cudnn.deterministic = True`、`benchmark = False`；train loader `shuffle=True`、generator 以 `seed=42` 播种，`num_workers=0`（`config.py:92`、`training.py:203-212`）。
  - 基线 `both_metrics.json`：**无 provenance 块、无 torch/CUDA/cuDNN 字段**；`seed=42`、`num_workers=0`、`tie_weights=None`、`embed_dim=128`、`hidden_dim=256`。
  - 间接旁证：11-28 `runs/2026-11-28-both-intervals/manifest.json` 记录 torch 2.7.1+cu118、Python 3.13.0（那是评估臂，不是训练臂）；**基线训练臂当日工具链版本在仓库内无记录，无法确认与当前完全一致**。
  - 另一处未控变量：基线 20 本 extra（train 4,512,115 token），A1 23 本 extra（train 4,626,029 token，+113,914 / +2.5246%）。除 tying 与嵌入加宽外，数据臂也不同（D-0035 §Data confound 已按 +3 本估算约 0.0029 绝对 val，低于 2·sd 噪声 floor，但仍属未控项）。
- **判定**：**PARTIAL / UNTRACEABLE（环境侧）**。seed/worker/shuffle 可核；基线训练臂工具链版本不可追溯。
- **是否修**：本轮起新 run 由 manifest 落盘完整工具链（§3.6）；历史臂无法回填。

### 12. #12 Resume / checkpoint 兼容（PASS，带记录性 caveat）

- **检查了什么**：tied/untied `state_dict` 键差异（`output.weight` 有/无、`output_weight` 别名）是否被正确处理；旧 checkpoint 能否加载；加载后 `freeze_pad_row` 是否执行。
- **看到什么**：
  - 真实 checkpoint 键核查：A1 tied `both.pt` 仅有 `output_bias`，无 `output.weight`；基线 untied 有 `output.weight` / `output.bias`。
  - 加载路径 `training.py:_load_resume_payload`：variant / backend / config 不匹配即 `ResumeCheckpointError` 拒绝；`load_state_dict(strict=False)` 容忍 legacy 键缺失/多余。
  - 真实加载测试（CPU）：A1 `both.pt` 载入同构 tied 模型，`missing=[]`、`unexpected=[]`，`embedding_dim=256`，PAD 行范数 0.0。
  - caveat：跨架构（tied ↔ untied）`strict=False` 会静默忽略形状错配键；config 比对在 `tie_weights` 不一致时会先一步报错挡住，但若旧 checkpoint 缺该字段（基线 `tie_weights=None`），比对口径需以新 manifest 为准。
- **判定**：**PASS**（同构 round-trip 已验证；跨架构靠 config 比对 fail-closed，`strict=False` 本身不报错）。
- **是否修**：resume 后补 `freeze_pad_row()`（见 #4）。

---

## 2. 初始化实测明细（#1 展开）

测试脚本：合成 V=10,624、H=256、2 层、无 attn/copy，seed 42；固定共享探针 `h ~ N(0,1)`（B=32），分别构造 untied（embed 128 + `Linear 256→10624`）与 tied（embed 256 共享）。

| 指标 | untied | tied | tied / untied |
|---|---:|---:|---:|
| 权重元素 std | 0.036072 | 0.999735 | 27.7147 |
| 权重元素 mean-abs | 0.031239 | 0.797526 | 25.5298 |
| logit std（固定探针） | 0.575524 | 15.952004 | **27.7174** |
| logit max-abs | 2.703779 | 80.299667 | 29.6991 |
| softmax 最大概率（均值） | 0.000727 | 0.798002 | — |
| softmax 最大概率（最大） | 0.001045 | 0.999969 | — |
| 熵（nats；均匀 9.2709） | 9.105783 | 0.579017 | — |

解读：untied 初始分布近均匀（熵 9.1058 ≈ 均匀 9.2709，最大概率 ~1/10624 量级）；tied 初始已近单峰（均值最大概率 0.7980，熵 0.5790），即第 0 步就把大部分概率压在近随机的词上。放大倍数与「N(0,1) 元素 std 1.0 vs Linear 默认绑定 std ≈ 1/√(256)/√3 ≈ 0.0361」一致，实测比 27.7× 与手算吻合。

**修复方案（均为开关，默认旧行为）**：

1. `tied_output_init="uniform_01"`：构造后把共享矩阵重初值化为 U(-0.1, 0.1)（AWD-LSTM 风格），再钉零 PAD 行。
2. `learnable_logit_scale=True`：tied 头加一个可学习标量 logit 乘子（温度），初值 1.0。
3. 两项都只作用 tied 分支；untied 头初始化路径不动。

**可比性说明**：默认 `tied_output_init="default"`、`learnable_logit_scale=False`，旧臂数值路径逐位不变；开关开启只用于后续对照臂，不得回改基线臂。

---

## 3. 修复清单（落地状态、默认值、可比性影响）

> 原则：所有修复做成**默认保持现有行为的开关**，不打断与 11-28 基线臂（5,900,289 参数）那套配置的可比性；不为让指标好看改任何默认超参。

### 3.1 初始化（#1）
- 改动：`config.py` 新增 `tied_output_init`（`default`/`uniform_01`）、`learnable_logit_scale`；`models.py` tied 分支按开关重初值 / 加标量乘子（`models.py:374-376, 519-520`）。
- 默认值：`default` / `False`。**不改变 untied 基线行为**；不改变 cuDNN 算子路径。
- 可比性：旧臂复现不受影响；对照臂必须显式开开关并写进 manifest。

### 3.2 解析后 config 记录（#2）
- 改动：`config.py` `resolved_embed_dim` 属性、`to_resolved_dict()`；`models.py:321-325` 构造后断言存储宽度 == 解析宽度；metrics/history/checkpoint 落盘用解析 dict；resume 比对忽略 `resolved_embed_dim`。
- 默认值：无行为开关；这是记录口径修正。旧 checkpoint 仍可 resume（派生字段被忽略）。

### 3.3 优化器参数组（#3）
- 改动：`training.py::_build_optimizer`；`optimizer_param_groups=True` 时 bias / LayerNorm 进零 decay 组。
- 默认值：`False`（旧扁平 AdamW，全参数 `weight_decay=1e-4`）。**不改变旧臂优化轨迹**。

### 3.4 CopyHead PAD 泄漏（#5）
- 改动：`CopyHead(..., zero_pad=...)`，`zero_copy_pad=True` 时 scatter 后清零 PAD 列（`models.py:261-263, 298`）。
- 默认值：`False`。

### 3.5 ASGD 平均范围（#6）
- 改动：`asgd_exclude_norm_bias=True` 时 ASGD 只平均非 bias/非 LN 参数（`training.py:510-517`）。
- 默认值：`False`（旧全参数平均）。

### 3.6 运行 manifest（D 块 #1）
- 改动：新增 `nwlm/manifest.py`；`train_variant` 启动后落 `results/run_manifest.json`：git hash、四个代码文件（`models.py`/`training.py`/`config.py`/`train.py`）sha256、torch/CUDA/cuDNN/Python 版本、完整命令行、seed、**解析后完整 config**、分模块参数量、GPU 型号与显存。
- 缺 manifest 的 run 在报告里一律标 `UNTRACEABLE`。

### 3.7 启动前互斥（D 块 #2）
- 改动：新增 `nwlm/runtime_lock.py`；`train.py` 启动前检查 `state/locks/*.lock` 未过期租约与存活 `train.py` 进程；任一命中拒绝启动并打印持有者；`NWLM_RUN_FORCE=1` 为显式绕过口子（写 stderr 警告）。

### 3.8 配置单一来源（D 块 #3）
- 改动：`config.py::validate_config` 做范围/互斥校验（dropout/权重在合法区间、`tied_output_init` 枚举、层数/批长 ≥1）；所有臂走同一 `train_variant` runner；tying 与 `embed_dim != hidden_dim` 不报错，但强制记录解析后维度。

### 3.9 代码快照与 g0 门禁（D-0036）
- 改动：`nwlm/provenance.py` + `code/tools/snapshot_run_code.py`：
  - 树内路径 containment 校验；配置路径越界即拒启；快照写不出即拒启。
  - `collect_snapshot` 把执行的 `code/` 文件拷入 `runs/<run>/code_snapshot/`，写 `manifest.json`（sha256、字节数、git HEAD、torch/CUDA 版本、命令行）。
  - g0 门禁两项：① 最近两个 run 快照 manifest 完整且哈希与树内一致；② 报告引用的 run 留存状态为 `VERIFIED`。
- 留存分级：`VERIFIED`（哈希校验通过的快照，或可由记录 commit `git show <commit>:code/...` 复现同哈希）/ `UNRETAINED`（无快照但有记录 commit）/ `UNTRACEABLE`（无快照且无 commit，或哈希对不上树内版本）。

### 3.10 启动脱离 job 对象 + 崩溃可诊断性（事故加固）
- 改动：
  - `code/tools/b3_launch_detached.py`：新增 `CREATE_BREAKAWAY_FROM_JOB`（0x01000000）与 `--detach-job`；记录脱离通道 `breakaway-flag-or-scheduled-task`；默认 flags 保持历史 `CREATE_NEW_CONSOLE | CREATE_NEW_PROCESS_GROUP`。父 job 不允许 breakaway 时，支持的独立 session 通道为 InteractiveToken 计划任务。
  - `code/tools/gpu_thermal_log.py`：新增 `--sentinel-dir`；cooldown 通过后立即写 `started.json`，采样循环每轮刷新 `heartbeat.json`，`finally` 写 `finished.json`；`classify_run()` 判 `FINISHED / ORPHANED / NOT_STARTED`。整树被外部回收时 `finally` 不执行，`started` 无 `finished` 即 `ORPHANED` 指纹。
  - 退出码表见 `code/REFERENCE.md` §7（wrapper 中止码 `125` 的完整记录随归档件 `archive/governance-2026-12-06/code/agent.md` M2.13 保留）：`0` 干净退出；子进程非零码原样透传；`125` 为 PowerShell/wrapper 中止路径（cooldown 失败/超时、时钟控制失败、未捕获终止/外部回收），需结合哨兵指纹与 `warning` 判定，不得直接读作模型崩溃。
- 默认值：`--detach-job` 默认关；哨兵文件默认写在 `--out` 同级目录。

### 3.11 未纳入本轮改动项
- 未改任何默认超参；未为指标好看调学习率 / dropout / 权重衰减。
- A2 不续跑（已定）：无快照、代码即将变更，续跑会把两个代码版本混进同一条曲线；按排期 12-04 全新重跑。

---

## 4. 测试清单与运行结果

解释器 `D:\Anything\python\python.exe`，CPU，合成小词表；未跑真实语料 epoch。

### 4.1 本轮新增/更新测试

| 测试文件 | 用例 | 覆盖契约 |
|---|---|---|
| `code/tests/test_audit_contract.py` | `test_01` | tied 后 `output_weight.data_ptr() == embedding.weight.data_ptr()`；无 `output.weight` 键、有 `output_bias` |
| 同上 | `test_02` | PAD 行范数恒 0：构造后、5 步优化 + 钉零后均为 0（tied/untied） |
| 同上 | `test_03` | tied/untied 参数量 == 解析公式，逐模块对账，容差 0 |
| 同上 | `test_04` | 初始 logit std 区间：旧默认在旧宽区间，`uniform_01` 在合理窄区间，比值 > 5 |
| 同上 | `test_05` | tied `forward` 的 `log_probs` 与显式 `F.linear(h, E.T) + bias + mask` 逐位 allclose（含 PAD 掩码） |
| 同上 | `test_06` | 单 batch 过拟合：合成语料 120 步后 loss < 0.1，嵌入叶子梯度非零（抓断链） |
| 同上 | `test_07` | 随机 BPTT 切片对齐：截断长度 == 采样长度，尾 token 与 target 邻接不变 |
| `code/tests/test_provenance_and_launch.py` | 快照往返 / 篡改检测 / 缺 manifest | g0 快照完整性与哈希一致性 |
| 同上 | 树外路径拒启（负向） | `resolve_in_tree` 对 `C:\comp3057cc\...` 返回 `None`；`config_paths_outside_tree` 报 `data_dir` |
| 同上 | 留存分级 | 快照通过 → `VERIFIED`；无快照无 commit → `UNTRACEABLE`；有 commit 无快照 → `UNRETAINED` |
| 同上 | g0 通过 / 缺快照失败 | 最近两 run 快照门禁 |
| 同上 | 留存审计交叉核对 | g0 读取 `report/CODE_RETENTION_AUDIT.md`（存在时），解析其状态表并标出与树内计算结果的分歧；不重复逐 run 审计 |
| 同上 | 哨兵三态 | `NOT_STARTED` / `ORPHANED` / `FINISHED` 可判定 |
| 同上 | job 脱离静态契约 | launcher 声明 breakaway 常量、`--detach-job` 与通道；默认 flags 保持历史组合 |

### 4.2 运行结果

```
code/tests/  全量（排除待执行回归）: 48 passed in 6.18s
```

- 既有 25 项（tying 契约、resume、形态契约、模型契约等）全部保持通过；新增 23 项通过。
- `code/tests/test_equivalence_regression.py`：**已写未跑**（本轮边界不跑训练）。用途：同 seed、同 batch 顺序，untied 不动超参重跑 1 个 epoch，val 与该臂历史同 epoch 差应在 2 sd 内。**待下一次训练窗口执行**；跑之前不把任何历史臂数值当作可复现基线。

### 4.3 负向测试说明

- 树外路径负向用例：故意把 `data_dir` 指到 `C:\comp3057cc\fake-data`，启动校验必须判定越界并拒启（测试断言 `resolve_in_tree is None` + 违规清单非空）。
- 快照篡改负向用例：拷入快照后改写一个副本文件，`verify_snapshot` 必须报哈希不一致。

---

## 5. 代码存档与可追溯性（现状表）

> 逐 run 全量留存评级由 `report/CODE_RETENTION_AUDIT.md`（另一线，待写）维护；本表只列本次审计直接核查的关键 run 与判定依据。

| Run 目录 | `code_snapshot/` | 源码哈希 / commit | 留存判定 | 依据 |
|---|---|---|---|---|
| `2026-12-02-arch-a1-tie`（A1） | 无 | 无 manifest；工作树未 commit；`models.py` 等事后被覆盖 | **UNTRACEABLE** | `01_incident.md` §2.2 G1/G2、§3.2；路径在树内但版本不可复原；67.1070 / 105.5931 只能作历史参考 |
| `2026-11-28-b3-20books-retry6`（基线 TRAIN-25） | 无 | metrics 无 provenance 块；无源码哈希 | **UNTRACEABLE（历史参考）** | 工具链版本不可追溯；参数量 5,900,289 与曲线可引用为历史背景，不作为可复现对照 |
| `2026-12-02-arch-a2-awd-only`（A2 partial） | 无 | 无快照；代码在本次审计中变更 | **UNRETAINED / UNTRACEABLE** | D-0035 待审点 1；不续跑，12-04 全新重跑 |
| `2026-12-02-arch-a2-awd`（首版混淆臂） | 无 | ABORTED，traceback 仅存快照 | **UNTRACEABLE（取消证据）** | D-0035；不作为 A2 结果 |
| `2026-11-28-both-intervals` | 无代码快照 | 评估 dump manifest（npz 哈希 + torch 2.7.1+cu118） | 评估产物可追溯；训练代码不可追溯 | 其 manifest 是数据 dump 指纹，不是代码快照 |
| 其余 11-24 ~ 11-29 历史 run | 无 | 无代码快照 | 按规则待留存审计逐一定级 | 本轮不重复全量扫描 |

**越界代码扫描结论**（`C:\comp3057cc`、桌面、agent 工作区、`C:\temp`、`D:\Desktop\PythonProject`）：

- `C:\comp3057cc`：仅 `console_control.py` / `run.ps1`（控制台信号助手，`AttachConsole` + `GenerateConsoleCtrlEvent`）与结果 JSON；**无 `train.py`、无 `nwlm/` 包、无模型/训练/数据管线代码**（`01_incident.md` §2.3.1 已枚举哈希）。
- 桌面 / `PythonProject`：无训练相关 `.py`（仅 venv）。
- agent 工作区：各会话 scratch / 诊断脚本，属会话私有临时物，未被仓库导入；按规则登记为 out-of-tree scratch，不进树、不被 run 引用。
- 处置：可确认来源且属本项目工具的，后续迁入 `code/` 并注明 provenance；不能确认或外部会话私有的，登记 out-of-tree，相关 run 据此打 `UNTRACEABLE`。

---

## 6. 未解风险与 BLOCKED 项

1. **#8 cuDNN / native 后端归属（BLOCKED）**：WeightDrop 替换扁平权重后是否使 LSTM 回退 native 慢路径，需 GPU profiler 看 kernel 名 / 前后端比对。本轮禁止 GPU forward，未取证。下次训练窗口必须先补这一项，再谈吞吐可比性。
2. **基线臂环境不可追溯**：11-28 训练臂无 torch/CUDA/cuDNN 记录；不能排除工具链漂移。新臂 manifest 落盘后，旧臂仍无法回填。
3. **数据臂未控变量**：A1 23 本 extra vs 基线 20 本（+113,914 token）；即使 tying 结论成立，该数据差也需在对照臂中隔离。
4. **跨架构 resume 的静默风险**：`strict=False` 本身不报错；当前靠 config 比对 fail-closed。旧 checkpoint `tie_weights=None` 字段缺失，比对口径以新 manifest 为准。
5. **A1 版本不可复原**：无 commit、无快照、pyc 为旧版、无副本；无法在不改历史的前提下复原 A1 当日代码。
6. **报告引用纪律**：在 g0 门禁通过、引用 run 全部 `VERIFIED` 之前，报告不得引用历史臂数值支撑任何模块结论。

---

## 7. 归因结论（最重要交付）

### 7.1 A1 的 −4.9696% 现在能归因到什么

**不能归因到 tying 本身。** 当前 A1 与基线的对比同时混入了至少四个未隔离因素：

1. **tying 机制本身**（共享嵌入/输出矩阵，去掉重复输出矩阵）；
2. **嵌入宽度静默加宽 128 → 256**（`models.py:318-319` 旧路径），连带 readout 词法侧与 CopyHead 门输入加宽（+295,552 参数）；
3. **未修复的初始化缺陷**：tied 共享矩阵 N(0,1) 使初始 logit 尺度放大 27.7174×，初始就近乎单峰高置信；
4. **数据臂差异**：23 本 vs 20 本 extra（+113,914 token）；叠加基线臂工具链不可追溯。

此外，A1 在 D-0036 规则下为 **`UNTRACEABLE`**：执行路径虽在树内，但当日代码无快照、无 commit、事后被覆盖，**数字来自不可复原的实现**。因此 67.1070（全 token）/ 105.5931（word-target）与 +4.9696% 只能记录为「某个不可复原实现跑出的历史结果」，**不构成 tying 正负效果的证据**。

### 7.2 还缺哪些对照

要把 tying 单独分离出来，至少需要以下对照臂（同 seed、同数据切片、同工具链、带 `code_snapshot/`）：

- **对照 A：untied + embed 256**：固定隐藏 256、嵌入 256、不共享权重，隔离「嵌入加宽 / 输入侧变宽」这一因素；
- **对照 B：tied + 修好的初始化**（`uniform_01` 或可学习温度），隔离「N(0,1) 高饱和初值」这一因素；
- **对照 C：untied + embed 128 基线复现**：在当前代码与工具链下复现基线量级，作为 2 sd 内的可复现锚点（对应待执行的等价性回归测试）；
- 之后才是 tied × AWD 正则的 2×2 分离（D-0035 原设计）。

### 7.3 「审计通过前任何 tying 结论都不能写进报告」是否成立

**成立。** 理由：

1. A1 留存状态 `UNTRACEABLE`，按根 `agent.md` §10.4 / §10.8 与 `report/agent.md` §3.1，其数值不能支撑结论或图；
2. 对比未隔离宽度、初始化、数据三个混杂因素，观测到的变差无法落到 tying 这一个因子上；
3. 初始化缺陷在 tied 臂单侧放大初始 logit 尺度，可能单独造成早期训练受损，尚未被对照排除；
4. 等价性回归测试（untied 同 seed 同序重跑 1 epoch，2 sd 内）尚未执行，基线数值的可复现性未被证实。

因此：在审计修复落地、g0 门禁通过、对照 A/B/C 跑出 `VERIFIED` 快照之前，报告中**不得出现「tying 降低/提升 perplexity」「tying 有害/有益」之类的结论句**；现有 A1 数字只能以「历史参考、留存不可追溯」的口径出现。
