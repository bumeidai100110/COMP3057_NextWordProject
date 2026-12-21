# SPEC — A11：给 copy 共享嵌入键补低秩上下文（`copyctx`）

> **Scope.** 本轮只落地代码 / 单测 / 规格文档：不启动训练、不改
> `state/training_queue.json`、不动 `runs/` 下既有臂产物、不改 `archive/`、
> 不做 git commit/push、不动功耗墙与锁频。
>
> **臂标识**：mechanism `copyctx`；arm `A11_tied256_copyctx_s42`；目录
> `a11-tied256-copyctx-s42`。锚点 **9,561,112**（tied@256）。
> **日期**：2026-12-05。**模式**：离线规格 + CPU 构建自检，无 GPU 训练。

### 0. 训练后结果状态（T-0027 补记）

本规格描述的是 `copyctx` 的设计与诊断口径，不构成正向效果结论。训练跑完两对同 seed 对照后，结果为 **未复现（not reproduced）**：

| 对照 | seed | Test-ID ppl 差（后臂 − 前臂） | Test-OOD ppl 差（后臂 − 前臂） | 方向 |
| --- | --- | --- | --- | --- |
| A11 − A01 | 42 | +0.0748 | −1.2438 | ID 更差；OOD 仅在此 seed 上更低 |
| A14 − A04 | 43 | +0.4135 | +1.0937 | ID、OOD 均更差 |

OOD 的移动在 seed 43 上反号，因此不得把 seed 42 的单点 OOD 偏低写成结论；任何子集口径的 OOD 偏低同样不作为结论。A11、A14 两行保留在结果表中（非复现 / 负向行）。层间柱（A07/A08）同判未复现，见 `SPEC_INTERLAYER_ATTENTION.md` §0。

分母口径：ID / OOD ppl 的分母是各臂 `both_metrics.json` 的 `test_id.n`（824,923）/ `test_ood.n`（554,203）；`data_stats.json` 的 token 计数（ID 826,139，OOV 3,817；OOD 554,267，OOV 12,472）与 `rank_stats.json` 的排名分母（overall / word，各带 `mask_rule`）是另外两套位置集合，三套分母不混用。

出处（仓库相对路径，括号内为键名）：

- A01：`runs/2026-12-03-corpus-v2/a01-tied256-base-s42/results/both_metrics.json`（`test_id.perplexity`、`test_ood.perplexity`）。
- A11：`runs/2026-12-03-corpus-v2/a11-tied256-copyctx-s42/results/both_metrics.json`（同键；`parameters.total`）。
- A04：`runs/2026-12-03-corpus-v2/a04-tied256-base-s43/results/both_metrics.json`（同键）。
- A14：`runs/2026-12-03-corpus-v2/a14-tied256-copyctx-s43/results/both_metrics.json`（同键；`parameters.total`）。Rank：`.../a14-tied256-copyctx-s43/results/rank_stats.json`（`records[]`，checkpoint `epoch_09.pt`；id overall n 821,108 / median 6.0000 / MRR 0.3529，ood overall n 541,736 / median 7.0000 / MRR 0.3445）。

数值保留四位小数（小数位，非有效数字）。

---

## 1. 文献定调：copy / 检索路线的增益落在哪里，依赖什么

### 1.1 Pointer-Generator Networks（See et al., 2017）

- 生成与指针混合：生成侧词表分布与上下文复制分布由一个门控加权融合；
  复制通道的价值主要体现在 **OOV 与稀有目标**——这些词在词表内没有生成
  概率，只能从源端上下文拷贝。
- 指针打分依赖 **源端编码器的上下文表示**（encoder hidden states）与一个
  学习门控；后续工作还引入覆盖机制抑制重复拷贝。也就是说，copy 通道要
  起效，键（被拷贝位置的表示）必须携带该位置在当前句子里的上下文信息，
  而不是一个与语境无关的静态向量。

> See, A., Liu, P. J., Manning, C. D. (2017). *Get To The Point: Summarization
> with Pointer-Generator Networks.* ACL 2017.
> https://aclanthology.org/P17-1092/

### 1.2 CopyNet（Gu et al., 2016）

- 把“复制源端词”建模成一条独立通道：源端词既可按生成路径输出，也可按
  复制路径直接拷贝；复制匹配建立在源端词的（上下文化）表示上。
- 增益同样集中在 **稀有 / 未登录目标**；其前提是源端表示已经融合了上下文，
  词型本身的静态嵌入不足以区分同词型在不同语境下的用法。

> Gu, J., Lu, Z., Li, H., Li, V. O. K. (2016). *Incorporating Copying Mechanism
> in Sequence-to-Sequence Learning.* ACL 2016.
> https://aclanthology.org/P16-1154/

### 1.3 kNN-LM（Khandelwal et al., 2020）

- 隐空间近邻检索：推理时从一个由训练文本隐状态建成的 datastore 里检索
  近邻，插值进 LM 分布，整体上能降 PPL。这说明“按上下文表示取回相关
  历史片段”是一条可行的改善路径。

> Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., Lewis, M. (2020).
> *Generalization through Memorization: Nearest Neighbor Language Models.*
> ICLR 2020. arXiv:1911.00172.

### 1.4 Long-Tail Crisis in Nearest Neighbor LMs（Nishida et al., 2025）

- 对 kNN-LM 的细分诊断表明：检索带来的 PPL 收益 **主要落在高频词**；
  对低频 / 长尾目标 token，kNN 概率往往不升反降，即便 datastore 里能检索
  到长尾上下文也无济于事。问题出在目标端的概率估计，而不只是检索召回。
- 对本项目的提示：copy / 检索路线不能默认“接上记忆就帮到稀有词”；要在
  OOV / 低频段起效，键侧表示与打分口径必须被单独审视，静态词向量点积
  大概率不够。

> Nishida, Y., Morishita, M., Deguchi, H., Kamigaito, H., Watanabe, T. (2025).
> *Long-Tail Crisis in Nearest Neighbor Language Models.* Findings of NAACL
> 2025, 5980–5993. https://aclanthology.org/2025.findings-naacl.331/

### 1.5 对本项目的推论

综合四条工作：copy 通道的可用性取决于 **键是否携带源端上下文 / 位置
信息**；增益目标是 OOV / 稀有词；而检索类方法在长尾上的收益并不牢靠，
需要按频段单独度量。A11 的设计与评估口径都围绕这三点展开。

---

## 2. 诊断事实：现有 copy 键为什么失效

事实来自 `runs/2026-12-04-copy-head-diag/diagnose.json`（Test-ID，纯推理），
对照 A01（tied@256，MLP 打分）与 A05（`copy_embed_score`，共享嵌入点积）：

| 事实 | A05（静态嵌入点积） | A01（MLP 打分） | 口径 |
|---|---:|---:|---|
| 同词型跨上下文键向量相同组数 | **100 / 100** | 0 / 100 | 容差 1e-06；同目标词型、不同上下文配对 |
| 归一化注意力熵 p50 | **0.9740** | 0.4576 | `H / log K`，1.0000 = 完全均匀 |
| 主口径指针 Top-1 命中 | **0.0944** | 0.1509 | 目标出现在上下文里的位置；随机基线 0.0313 |
| 目标 `p_copy` 均值（全集） | 0.0291 | 0.1300 | copy 分布分给真实目标的质量 |

### 2.1 结构性归因

- A05 的 copy 键直接取 `embedding(context_ids)` 原行：**同一词型在任何
  位置、任何上下文都是同一行向量**，结构上不含位置 / 上下文信息。100/100
  键相同是这一取法的必然结果，而非训练不充分。
- 键侧无区分度 → 打分近似静态词向量点积 → 指针分布近均匀（归一化熵
  p50 0.9740）→ 命中仅略高于随机基线，copy 质量被门控压低。
- 缺陷定位在 **键（key）侧**：query 侧 `tanh(W_q · final_state)` 已经
  依赖当前上下文（跨上下文打分仍有变化），不需要本轮改动；要补的是键侧
  的上下文表示。

### 2.2 结论边界

- 可以写：A05 的 copy 键与上下文 / 位置无关，注意力近均匀，命中与目标
  质量低于 A01。
- 不写：“共享嵌入无用”“嵌入绑定导致 copy 失效”“键侧无区分度直接导致门控
  弃用 copy”。因果定论需要干预 / 重训对照实验支撑。

---

## 3. A11 设计：只改键侧，低秩补上下文，α=0 启动

### 3.1 结构

在 A06 的零初始化残差分支上，给 copy 键加一条低秩上下文项：

```
key   = E[ctx] + U(tanh(V(h_ctx)))
score = s_mlp + alpha * cos(tanh(W_q h), key) / tau
```

- `h_ctx`：上下文位置的 LSTM 顶层隐状态，与 query 侧消费的是同一套 LSTM
  逐位置输出，键因此带上位置 / 上下文信息。
- `V: 256 → 32`、`U: 32 → 256`，均无偏置，秩 r = 32；低秩 bottleneck 把
  新增参数压到 16,384，避免键侧分支把参数量推高。
- 初始化口径（2026-12-05 修正）：`V` 取小方差 `N(0, 0.01)` 样本（复用
  独立固定 seed generator，可复现，不扰动全局 RNG 流），`U` 保持零初始化；
  配合 `alpha = 0`、`log_tau = 0`（τ = 1），α=0 时整条残差项不参与输出，
  前向数值仍与 A01 逐位一致。双零初始化会互相冻结，推导见 §3.6。
- 残差项 `alpha · cos / tau` 的 α 乘在最外层：即使 `U/V` 被填成非零随机值，
  `alpha = 0` 时整条残差项仍精确为零（单测恒等 b 守护这条保险）。

### 3.2 参数锚点（tied@256，V = 28,181）

| 组成 | 参数数 |
|---|---:|
| A06 残差臂锚点（D2） | 9,544,728 |
| 无 bias `256×32` 下投影 `V` | 8,192 |
| 无 bias `32×256` 上投影 `U` | 8,192 |
| **A11 合计锚点** | **9,561,112** |

常量：`code/nwlm/arm_spec.py :: CTX_KEY_ANCHOR = 9_561_112`；机制标识
`MECHANISM_CTX_KEY = "copyctx"`。

### 3.3 为什么只改键侧、低秩、α=0 启动

- **只改键侧**：诊断定位的缺陷是键为静态向量；query 侧已含上下文，不动
  它可以把本轮变量收束到“键侧上下文表示”这一条，便于归因。
- **低秩**：键上下文项只需要轻量调制共享嵌入行，32 维 bottleneck 足够；
  16,384 的增量相对 9.54M 底座可控，也避免键侧分支自身过拟合。
- **外层 α=0 启动**：启动时与底座逐位一致，训练若不把分支打开就等价
  退回 A01；恒等性由构造保证，而不是靠调参。低秩对 `U/V` 不再双零
  初始化（见 §3.6）：`V` 小方差非零、`U` 零初始化，避免双向梯度冻结。

### 3.4 互斥与绑定约束

- `--copy-embed-score`、`--copy-embed-residual`、`--copy-ctx-key` **三向
  互斥**：分别在 CLI 解析、`Config.validate_config`、模型构造、`ArmSpec`
  契约四层拒绝；任一冲突退出码 2。
- `--copy-ctx-key` 要求 `--tie-weights`：键从共享嵌入矩阵出发；untied 臂
  在模型构造与契约两层拒绝。
- A05 / A06 既有 flag 行为不变。

### 3.5 评估口径（先写分子 / 分母）

`code/tools/copy_subset_eval.py` 对任意已训臂 post-hoc 出三档指标：

| 档位 | 进入分母的位置 | 排除规则 |
|---|---|---|
| `all` | 拆分全集每个目标位 | 无 |
| `oov_target` | 目标 id = `UNK_ID` | **不进**低频分母；仅出现在 OOV 档与 `all` |
| `low_frequency` | 非 UNK 且 train 频次 ≤ cutoff（默认 5） | OOV 位不进入本档 |

- 一致性：`n_all = n_oov + n_in_vocab`；`n_low ≤ n_in_vocab`；OOV 与低频
  掩码互不相交。
- 每档报告：生成侧 PPL、生成 Top-1；copy 指针 Top-1 命中、注意力归一化
  熵（与 `copy_head_diagnose.py` 同口径，复用其
  `evaluate_position_metrics`，不另写一套公式）。
- 输出：`<run>/results/copy_subsets.json`。

### 3.6 为什么不能双零初始化（2026-12-05 事故复盘）

**梯度推导**：记 `h = tanh(V·x)`，键修正项 `c = U·h`，`key = E[ctx] + c`。

- `∂L/∂U ∝ h = tanh(V·x)`；`V = 0 ⇒ h = 0 ⇒ ∂L/∂U = 0`。
- `∂L/∂V ∝ Uᵀ`；`U = 0 ⇒ ∂L/∂V = 0`。

`U`、`V` 同时为零时双向梯度都为零，低秩对在第一次反向传播就被冻结，
后续步永远留在零点。

**实测证据**（attempt02，epoch 01 后）：

- `copy_head.ctx_v.weight`、`ctx_u.weight` 范数均为 **0.000000**。
- A11 与 A06 的 epoch_01 逐位相同：`alpha=1.469670`、
  `log_tau=-1.988431`、`val_loss=4.511642`；分支对输出没有任何贡献。

**修复口径**：

- `ctx_v`（256→32）：`N(0, 0.01)`，复用 `CopyHead` 已有的独立固定 seed
  `branch_gen`，不扰动全局 RNG 流；
- `ctx_u`（32→256）：保持零初始化；
- 参数总量不变，锚点仍为 **9,561,112**，不增删参数。

**链式解冻顺序**（真实构造、无手工覆盖权重）：step 1 只有外层门控标量
`alpha` 收到梯度；step 2 `W_q`、`ctx_u`、`log_tau` 随 α 打开而解冻；
step 3 `ctx_v` 才随非零的 U 解冻。`ctx_v` 的梯度携带 `Uᵀ`，必须等 U 非零
后才能流动，这是低秩链式结构决定的，单步测试覆盖不到。

**守护测试**：

- `code/tests/test_copy_ctx_key.py`
  - `test_ctx_v_init_nonzero_and_ctx_u_zero`
  - `test_one_optimizer_step_moves_ctx_v`
  - `test_init_does_not_change_param_total`
- `code/tests/test_copy_aux_loss.py`
  - `test_real_initialized_branch_params_move_under_optimization`
- 通用机制活性门禁：`code/tools/preflight_arm.py` 的
  `mechanism_liveness`（`_mechanism_named_params` / `_dead_mechanism_params`）。

---

## 4. 本轮自检记录（CPU，fp32，无训练）

### 4.1 测试

命令（仓库根目录，解释器 `D:\Anything\python\python.exe`）：

```powershell
python -m pytest code\tests -p no:cacheprovider -q `
  --ignore=code\tests\test_control_api.py --ignore=code\tests\test_thermal_p0.py
```

结果：**449 passed, 1 skipped**（共收集 450 条；本轮在既有 A11 用例之外
新增初始化契约、机制活性与冒烟路径守卫用例，见 §3.6 与
`code/tests/test_copy_ctx_key.py`、`code/tests/test_copy_aux_loss.py`、
`code/tests/test_smoke_dir_guard.py`、`code/tests/test_preflight_arm.py`）。

### 4.2 Ruff

`ruff check code`：**All checks passed!**

### 4.3 CPU 构建自检（A11 配置，V = 28,181）

- 总参数：**9,561,112**，与锚点一致。
- breakdown：

| group | params |
|---|---:|
| embedding | 7,214,336 |
| lstm | 1,052,672 |
| readout | 855,552 |
| copy_head | 410,371 |
| output | 0 |
| output_bias | 28,181 |
| doc_gate | 0 |
| interlayer | 0 |
| other | 0 |
| **total** | **9,561,112** |

- 相对 A06（9,544,728）copy_head 增量 **16,384**，其余分组不变。

### 4.4 两条恒等测试实测 max abs diff

| 用例 | 条件 | 实测 max abs diff |
|---|---|---:|
| 恒等 a | 同 seed，`alpha = 0`，构造默认初始化（`V` 非零、`U` 零） | **0.0000000000** |
| 恒等 b | `alpha = 0`，`U/V`（与 `W_q`）填非零随机 | **0.0000000000** |

既有参数逐位相同；新增参数仅为
`copy_head.W_q.weight`、`copy_head.alpha`、`copy_head.log_tau`、
`copy_head.ctx_v.weight`、`copy_head.ctx_u.weight`。

---

## 5. 后续预留（本轮不实现）

### 5.1 A12：copy 辅助损失 λ（只加损失，不动结构）

- 在现有 copy 头外挂一条辅助监督损失（如对目标出现位置的 copy 指针监督），
  权重 λ 可调；**不改动网络结构**，不新增参数。
- 锚点与 A11 相同：**9,561,112**。立项时补损失口径、λ 扫描范围与门禁。

### 5.2 A13：lemma × form 双表头

- 双表头：lemma 头预测词元 lemma，form 头以 **预测出的 lemma 表示** 为
  条件预测表层形态（form）；对应 `A10_tied256_lemmaform_s42` 的解冻版本。
- 本轮只预留方向，结构、参数锚点与评估口径待该臂立项时按 SPEC 协议补。

---

## 6. A12 预留实现：copy 辅助损失 λ（只加损失，不动结构）

> **Scope.** 本轮只落地代码 / 单测 / 规格：不启动训练、不改
> `state/training_queue.json`、不动 `runs/` 既有臂产物、不改 `archive/`、
> 不做 git commit/push。测试全部进程内 CPU 构建，不拉起 `train.py` 子进程，
> 输出 / 结果路径只指向临时目录。

### 6.1 定义与 λ 语义

- A12 = A11 + copy 辅助损失；**不改动网络结构、不新增参数**。训练目标：

  ```
  loss = ce + λ · aux
  ```

- `aux` 对 copy head 已经算出的 `copy_attention` 分布做指针监督：在目标词
  确实出现在上下文里的位置，鼓励 copy 注意力把质量放到真实目标位置。
- `--copy-aux-loss`（Config `copy_aux_loss`，float，**默认 0.0**）。
  **λ = 0 时辅助项整条分支不参与计算**，前向 logits / 损失与不开 flag
  逐位一致，不改变任何前向数值。
- 绑定约束：`λ > 0` 必须显式带 `--copy-ctx-key`（A12 定义为"A11 + 损失"）；
  未带 `--copy-ctx-key` 时在 CLI、`validate_config`、`ArmSpec` 三层拒绝。
- 机制标识 `copyaux`；臂命名 `A12_tied256_copyaux_s42`；目录
  `a12-tied256-copyaux-s42`。

### 6.2 辅助损失 mask 口径（先写分子 / 分母）

实现位置：`code/nwlm/models.py :: compute_copy_aux_loss`；训练循环接线在
`code/nwlm/training.py`。

**进入分母的行（eligible）**，需同时满足：

1. 目标词不是 `PAD_ID`（0）；
2. 目标词不是 `UNK_ID`（1，OOV / 词表外目标）；
3. 目标词 id 在上下文窗口里至少出现在一个非 PAD 位置。

**排除的行**：目标不在上下文、目标为 PAD、目标为 UNK（词表外）。上下文里
的 PAD 位置永远不计为正例匹配。数据集只提供句内窗口，不存在句首 / 段边界
目标行进入该损失。

**分子（逐行）**：该行所有匹配位置（`context[b, j] == target[b]`）上的
copy 注意力质量之和；行损失为 `-log(matched mass + 1e-12)`。`aux` 为
eligible 行损失的均值。

**分母为 0**：整个 batch 没有任何 eligible 行时，`aux` 记一个精确零标量；
不做空行除法、不对未匹配行取 log，因此不会产生 NaN，总损失保持有限。

### 6.3 锚点

- 辅助损失只作用在已有的 copy 注意力上，**不新增参数**；锚点沿用 A11
  `CTX_KEY_ANCHOR = 9_561_112`（tied@256，V = 28,181）。
- 代码接线：`Config.copy_aux_loss`、`ArmSpec.copy_aux_loss`、
  `train.py --copy-aux-loss`、`preflight_arm.py` 透传。
