# SPEC — Inter-Layer Attention Pillar (`tied+interlayer`)

> **Scope.** Read-only specification confirmation for the queue arm `tied+interlayer`
> (roadmap slot after `seed43`; see `state/training_queue.json :: pillar_roadmap.order`).
> This document records where every proposed mechanism lands in the existing code,
> the parameter accounting against the frozen C1 tied baseline, the identity-start
> acceptance protocol, and the risk/stop-loss list. **No implementation code is
> written in this round**; no process, GPU, corpus artifact or existing run is touched.
>
> **Baseline arm referenced throughout:** C1 `runs/2026-12-03-corpus-v2/c1-tied256`
> (`--variant both --tie-weights --hidden-dim 256 --tied-output-init uniform_01`,
> seed 42, v2 half-corpus subset, `vocab_mf4.json`, `min_freq=4`).
> **Frozen figures from artifact:** total parameters **9,479,190**,
> V = **28,181** (`data/corpus/vocab_mf4.json :: V`), H = **256**, layers = **2**,
> T = **32**, heads = **4**, dropout = **0.3**, batch = **128**, lr = **5e-4**,
> weight decay = **1e-4**, grad clip = **5.0**
> (`runs/2026-12-03-corpus-v2/c1-tied256/results/run_manifest.json`).
> **Date:** 2026-12-03. **Mode:** offline spec only.

### 0. 训练后结果状态（T-0027 补记）

本规格描述的是层间注意力的设计与落点，不构成正向效果结论。训练跑完两对同 seed 对照后，结果为 **未复现（not reproduced）**：

| 对照 | seed | Test-ID ppl 差（后臂 − 前臂） | Test-OOD ppl 差（后臂 − 前臂） | 方向 |
| --- | --- | --- | --- | --- |
| A07 − A01 | 42 | −0.7662 | −0.8132 | 仅在此 seed 上更低 |
| A08 − A04 | 43 | +0.7669 | +1.9710 | ID、OOD 均更差 |

Test-ID 差值近镜像（−0.7662 vs +0.7669）、方向相反；seed 42 的单点偏低落在种子噪声内，层间机制结论不成立。A07、A08 两行保留为非复现 / 负向行。

Val/test 反常：A08 `best_val_loss` 4.2563 是完成 tied 臂第二低（仅 A07 4.2543 更低），Test-ID ppl 90.7652 高于同 seed 基线 A04（+0.7669）；并非全臂最差——A05 为 92.3758，"更差"只在 A08–A04 这一对内成立。对同 seed 基线 A04，val 低约 0.0056 而 Test-ID 高 0.7669，方向相反。不能用 val 选臂：早停按 val，结论按 test。

分母口径同 `SPEC_COPY_CTX.md` §0：ID/OOD ppl 分母为 `test_id.n` 824,923 / `test_ood.n` 554,203；token 计数与 rank 分母是另外两套位置集合，不混用。

出处（仓库相对路径，括号内为键名）：

- A01：`runs/2026-12-03-corpus-v2/a01-tied256-base-s42/results/both_metrics.json`（`best_val_loss`、`test_id.perplexity`、`test_ood.perplexity`）。
- A04：`runs/2026-12-03-corpus-v2/a04-tied256-base-s43/results/both_metrics.json`（同键）。
- A07：`runs/2026-12-03-corpus-v2/a07-tied256-interlyr-s42/results/both_metrics.json`（同键；`parameters`）。
- A08：`runs/2026-12-03-corpus-v2/a08-tied256-interlyr-s43/results/both_metrics.json`（同键；`parameters`）。Rank：`results/rank_stats.json#records[]`（checkpoint `epoch_09.pt`），ID overall 中位 6.0000 / MRR 0.3529，OOD overall 中位 7.0000 / MRR 0.3445；overall/word 全量行见 `ARM_RANK_TABLE.md`。
- A08 暂停期 2-epoch 局部 eval（Test-ID 97.1407 / Test-OOD 103.4887，`results/partial_eval.json`、`results/PARTIAL_EVAL_NOTE.md`）已被 13 轮终态指标取代，仅作暂停记录，不得引用为 A08 结果。

数值保留四位小数（小数位，非有效数字）。

---

## 1. 规格确认表

逐条对用户定义核对仓库实际结构。判定分三档：**确认**（与代码现状一致，可直接落地）、
**需澄清**（方向成立，但有一个未决选择必须先定）、**需修正**（用户心智模型与仓库
结构不一致，落地前必须改口径）。

| # | 用户定义条目 | 判定 | 仓库实际结构（文件 / 行号 / 类名） | 核对结论与口径 |
|---:|---|:---:|---|---|
| 1 | 柱在 tie 上跑（`--tie-weights`） | **确认** | `config.py` L138 `tie_weights: bool = False`；`models.py` L313 `self.tied`；tied 分支 L363–364 只建 `output_bias`，共享存储由 L400–402 `output_weight` 别名 `embedding.weight`；CLI `train.py` L151–155 `--tie-weights`；C1/seed43 队列 args 均带 `--tie-weights`（`state/training_queue.json` L107、L587） | 新柱继承 C1 的 tied 口径：embed 宽度被 `resolved_embed_dim` 对齐到 H=256（`config.py` L196–202），输出侧只学 V 维 bias，不建第二份 V×H 矩阵 |
| 2 | 第 l 层在标准 self-attention 之外，额外用第 l−1 层输出 `h_{l−1}` 作 K/V，Q 复用本层，输出乘标量门控 `α_l` 加回本层输出 | **需修正 + 需澄清** | 仓库**不存在层内 self-attention**。现役唯一 attention 是 `DualViewAttentionReadout`（`models.py` L121–255）：单查询（`final_state`）对时间维 T 做 lexical/contextual 双视图 attend，位置在 LSTM **之后**的读出层（`forward_with_aux` L554–559），不是 Transformer 式逐层 self-attention。骨干是单个 `nn.LSTM(num_layers=2)`（L333–339）；`encode()`（L500–517）只返回顶层 `lstm_states [B,T,H]` 与 `h_n [num_layers,B,H]`，**第 0 层/第 1 层的逐时间步中间状态 `h_{l−1} [B,T,H]` 当前并未暴露** | 两处必须先定：(a) 口径修正——"标准 self-attention" 在本仓库只能对应现役 readout，层间模块插入位置是 LSTM 层与 readout 之间，不是挂在 readout 旁边；(b) 结构前置——要拿到 `h_{l−1}[B,T,H]`，必须把单层 `nn.LSTM` 拆成两层逐层模块（或捕获中间输出），否则 K/V 无源；(c) 见第 3 条 l=0 边界 |
| 3 | 每层新增 `W_K', W_V' = 2·d·d`；d=256 时每层 131,072、两层 262,144 | **确认（算术）＋需澄清（l=0 前驱）** | d = `hidden_dim = 256`（`config.py` L84）；tied 下 `resolved_embed_dim = 256`（L196–202）。按用户定义：`W_K', W_V' ∈ R^{256×256}`，无 bias；Q 复用本层，不建 `W_Q'` | 算术见 §3。未决点：第 0 层没有第 −1 层，`h_{−1}` 无定义。两个可选口径——**口径甲（推荐）**：层间模块只挂第 1 层（layer 1），第 0 层不动；**口径乙**：两层都挂，l=0 的 K/V 退化为 `h_0` 自身。本规格 §3 同时给出两套参数账，实现前必须二选一写进队列 args |
| 4 | `α_l` 初始化为 0，保证 epoch 1 与 baseline 数值等价 | **确认** | 现役可学习标量先例：`learnable_logit_scale` 的 `output_scale = nn.Parameter(torch.ones(()))`（`models.py` L376–379）；逐头温度 `head_log_tau = nn.Parameter(torch.zeros(num_heads))`（L152）。α 用 `nn.Parameter(torch.zeros(()))` 即可 | α=0 时残差项 `α_l · attended = 0` 是乘法意义上的精确零，`h_l` 在进入 readout 前不变；恒等性由构造保证，不依赖浮点近似。`requires_grad=True`，α  leaf 参数随 AdamW 一起更新（优化器构建 `training.py` L296–315、L412） |
| 5 | 验收：α=0 时与 C1 同 seed 前 50 步 loss 差 <1e-6；α 可学习且训练后偏离 0；补参数核算断言 | **确认（协议）＋需限定（阈值）** | seed 固定路径：`set_seed`（`utils.py` L14–21，含 `cudnn.deterministic=True`、`benchmark=False`），训练入口 `training.py` L402；参数计数 `count_parameters`（`utils.py` L50–51）；拆解台账 `param_breakdown`（`models.py` L460–492） | <1e-6 的逐步 loss 阈值只在 CPU 单线程 / 无 dropout / 固定 batch 的受控探测下可达；CUDA 上 LSTM/softmax/scatter 的非确定性使 loss 差通常在 1e-4 量级，协议与替代判据见 §4 |
| 6 | 与现役 `use_attention` / `use_copy` 三者共存 | **确认** | 构建点：readout L341–354、copy_head L355–359；前向顺序 `forward_with_aux` L549–591：`encode` → readout（可选）→ tied/untied logits → copy head（可选）。开关来自 registry：`both` = `use_attention=True, use_copy=True`（`registry.py` L86–93；`apply_flags` L161–166） | 层间开关与两者正交：不改 `variant_name()`（`config.py` L205–212，目前只映射 attention/copy），共存顺序、mask 处理见 §2.4 |

### 1.1 确认 / 需澄清 / 需修正汇总

- **确认**：第 1 条（tied 底座）、第 4 条（α=0 恒等启动）、第 6 条（三开关共存）；
  第 3 条的参数算术确认。
- **需澄清**：第 3 条 l=0 前驱口径（甲：只挂 layer 1；乙：两层都挂、l=0 退化自 K/V）。
- **需修正**：第 2 条——仓库没有层内 self-attention，层间模块挂在 LSTM 层间/之后、
  readout 之前；且逐层中间状态当前未暴露，落地需拆分骨干 LSTM。

---

## 2. 落点设计

### 2.1 新开关与 Config 字段

| 层 | 建议命名 | 落点（现状 → 改动位） |
|---|---|---|
| CLI | `--interlayer-attn`（`store_true`） | 现状 CLI 开关清单 `train.py` L43–227；新增解析位对齐 L151–155 `--tie-weights` 的写法；override 写入位对齐 L300–301 |
| Config | `interlayer_attn: bool = False` | `config.py` L110–111 旁新增字段；默认 False，保证现役 checkpoint 加载与数值路径不变（同 L114–122 各审计开关的先例） |
| Registry | 正交布尔，不改 `VariantSpec.use_attention/use_copy` | `registry.py` L30–39 `VariantSpec`；新柱仍走 `_default_builder`（L42–43），`apply_flags`（L161–166）只设现役两开关，interlayer 由 Config 布尔独立控制 |
| 模型模块 | 建议类名 `InterlayerAttention`，置于 `models.py` `CopyHead` 之后（L306 后） | 构建点对齐 readout L341–354 / copy_head L355–359 的 `if cfg.interlayer_attn else None` 写法 |

> 命名约束：新参数名必须进入 `param_breakdown`（L460–492）的新分组
> `"interlayer"`，否则 manifest 台账会把新参数落进 `"other"`（L490–491）。

### 2.2 模块内部结构（按用户定义，形状以 B=128, T=32, H=256 计）

输入：本层隐藏 `h_l [B,T,H]`，前驱层隐藏 `h_{l−1} [B,T,H]`，padding mask `[B,T]`。

```text
q_l  = h_l                                   # [B, T, H]，Q 复用本层，无 W_Q'
k'_l = h_{l−1} @ W_K'.T                      # [B, T, H], W_K' ∈ R^{H×H}, bias=False
v'_l = h_{l−1} @ W_V'.T                      # [B, T, H], W_V' ∈ R^{H×H}, bias=False
scores = (q_l @ k'_l.T) / sqrt(H)            # [B, T, T]
scores = scores.masked_fill(pad_mask, -1e9)  # mask 约定同 L284 / L531–533
w_l = softmax(scores, dim=-1)                # [B, T, T]
attended = w_l @ v'_l                        # [B, T, H]
h_l = h_l + α_l · dropout(attended)         # 残差加回；α_l 为逐层标量
```

- 投影矩阵无 bias（对齐用户定义 `2·d·d`；若实现时加 bias，参数账必须重算，见 §3）。
- dropout 复用现役 `self.dropout`（`models.py` L340），施加方式对齐 readout L254
  `self.norm(final_state + self.dropout(fused))` 的先例；本规格不新增独立 dropout 率。
- α 参数化：`self.alpha = nn.Parameter(torch.zeros(()))`，`requires_grad=True`，
  每层一个标量；不做 sigmoid/tanh 压缩（用户定义为自由标量门控），压缩与否列入
  §5 风险监控项，不在本轮实现。

### 2.3 张量形状与 mask 对齐

| 量 | 形状 | 现役参照 |
|---|---|---|
| `h_l`, `h_{l−1}` | `[B, T, H]` | `lstm_states`（`models.py` L515） |
| `W_K'`, `W_V'` | `[H, H]`，无 bias | 现役无同型层；尺寸参照 `lexical_query` 等 `Linear(H,H)`（L172–174） |
| `scores` | `[B, T, T]` | 现役 readout 为单查询 `[B,1,T]`（L213–237）；层间为全时间维两两打分 |
| padding mask | `[B, T]`，`context_ids.eq(PAD_ID)` | readout L208；copy L284；`PAD_ID=0`（`data.py` L34） |
| α | `()` 标量 × 层数 | 先例 `output_scale`（L377） |

mask 处理：K/V 来自前驱层时间维，与 context 同长 T，直接复用同一 `[B,T]` padding
mask；被 mask 位置在 softmax 前填 `-1e9`，与 L284、L531–533 同一约定，不引入新的
mask 语义。

### 2.4 与现役 `use_attention` / `use_copy` 的共存顺序

`forward_with_aux`（L549–591）现状顺序：

```text
encode(context)                       # L500–517：embedding → LSTM → final_state
  └─ [新增] 层间残差：h_l ← h_l + α_l·attended( h_l, h_{l−1} )
readout (use_attention, 可选)          # L554–559：DualViewAttentionReadout
tied/untied logits → log_probs        # L563–578
copy head (use_copy, 可选)             # L580–589：CopyHead 混合 p_vocab / p_copy
```

- 三者可共存，互不替换：readout 是读出侧单查询注意力，copy 是输出侧指针混合，
  层间是骨干层间残差。
- 层间模块的输出进入 readout 之前；copy head 读取的 `lstm_states` / `readout`
  口径不变（L581–585 `copy_reads_readout` 开关现状保留）。
- aux 记录：层间注意力权重 / α 值应进入 `aux` dict（对齐 L223、L237、L301–306），
  供 §5 监控取数；不接入 `aux_loss()`（L404–408，现役仅 readout gate penalty）。

---

## 3. 参数核算

### 3.1 现役 C1 tied baseline 台账（artifact 实测，非估算）

来源：`runs/2026-12-03-corpus-v2/c1-tied256/results/run_manifest.json :: parameters`，
V=28,181，H=256，layers=2。

| 分组 | 数值 | 算式核对 |
|---|---:|---|
| `embedding` | 7,214,336 | V×H = 28,181×256 = 7,214,336（tied 共享存储，`models.py` L317） |
| `lstm` | 1,052,672 | 每层 `4H(H+H) + 2·4H = 4·256·512 + 2,048 = 526,336`；×2 层 = 1,052,672 |
| `readout` | 855,552 | `DualViewAttentionReadout` 现役实测拆解（manifest 原值） |
| `copy_head` | 328,449 | `CopyHead` 现役实测拆解（manifest 原值） |
| `output_bias` | 28,181 | tied 输出侧 V 维 bias（L364） |
| **total** | **9,479,190** | 7,214,336 + 1,052,672 + 855,552 + 328,449 + 28,181 = 9,479,190 ✓ |

### 3.2 层间新增参数（d = H = 256）

| 项 | 每层算式 | 每层数量 |
|---|---|---:|
| `W_K'` | H×H = 256×256（无 bias） | 65,536 |
| `W_V'` | H×H = 256×256（无 bias） | 65,536 |
| 每层小计 | 2·d·d | **131,072** |
| `α_l` | 标量 ×1 | 1 |

**口径乙（用户定义：两层都挂）**：

- 矩阵：2 × 131,072 = **262,144**；α：2 个标量；新增合计 **262,146**。
- 新总参数：9,479,190 + 262,146 = **9,741,336**。
- 新增矩阵占 baseline 比例：262,144 / 9,479,190 = **2.7655%**（0.0276547）。
- 新增参数占新模型比例：262,146 / 9,741,336 = **2.6911%**（0.0269107）。

**口径甲（推荐：只挂 layer 1，l=0 不动）**：

- 矩阵：131,072；α：1 个标量；新增合计 **131,073**。
- 新总参数：9,479,190 + 131,073 = **9,610,263**。
- 新增矩阵占 baseline 比例：131,072 / 9,479,190 = **1.3827%**（0.0138273）。
- 新增参数占新模型比例：131,073 / 9,610,263 = **1.3639%**（0.0136389）。

> 若实现时给 `W_K'/W_V'` 加 bias，每层再 +2H = 512，两套账都必须重算并写进
> manifest；本规格按无 bias 核算。

### 3.3 断言写法（实现阶段落测试，本轮不写代码）

对齐 `code/tests/test_weight_tying.py` L80–85 的 `sum(p.numel() ...)` 惯例：

```python
# 口径乙示例；口径甲把期望值换成 9_610_263 / 131_073
expected_total = 9_479_190 + 262_144 + 2
total = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert total == expected_total

# α 初始化与可学习性
for alpha in model.interlayer.alpha:          # 逐层标量
    assert torch.allclose(alpha, torch.zeros(()))
    assert alpha.requires_grad is True

# 新矩阵形状与无 bias
assert model.interlayer.wk[0].shape == (H, H)
assert model.interlayer.wv[0].shape == (H, H)
```

台账侧：`param_breakdown`（`models.py` L460–492）需新增 `"interlayer"` 分组，
把 `interlayer.*` 参数从 `"other"`（L490–491）剥离；manifest 落盘路径
`training.py` L663 与 L434。

---

## 4. 恒等启动验收协议

目标：证明 `α_l = 0` 时，层间柱与 C1 baseline 在同等条件下数值等价；随后证明 α
可学习并在训练后偏离 0。

### 4.1 受控对照设置

1. **同 seed**：两模型均 `--seed 42`；`set_seed`（`utils.py` L14–21）固定
   Python / NumPy / Torch / CUDA seed，`cudnn.deterministic=True`、`benchmark=False`。
2. **同 batch 顺序**：同一 `subset-file` / `corpus-manifest` / `vocab-file` /
   `min_freq=4`（对齐 C1 队列 args，`training_queue.json` L110–117）；
   `--num-workers 0`（现役队列 L18–19 同口径），DataLoader 顺序确定性由 seed 保证。
3. **同一批评测样本**：固定验证 / Test-ID 子集，两模型跑同一批 `(context, target)`。
4. **对照组**：C1 现役模型（interlayer 模块不存在）；**探测组**：同结构 +
   `interlayer_attn=True`，α 保持初始化零（探测阶段可冻结 α 的 `requires_grad`
   或前向旁路置零，二选一，写进测试注释）。
5. **逐步比对**：前 50 个训练 step，逐步记录 NLL loss（现役损失口径
   `training.py` L508 `criterion(log_probs, target)`）；另记录同一批输入的
   logits / log-probs。

### 4.2 阈值可行性判断

- **<1e-6 逐步 loss 差：仅在受控浮点条件下可达。** CPU 单线程、float32、
  `dropout` 关闭（eval 模式或 dropout=0）、固定 batch 时，相同权重前向的算术路径
  一致，loss 差应在 fp32 舍入量级（~1e-7 或更小）。
- **CUDA 上 <1e-6 不可保证。** LSTM cuDNN 核、softmax、`scatter_add_`（copy 路径
  L295）的非确定性原子操作会使同 seed 两次前向的 loss 差落在 1e-4–1e-3 量级；
  现役 `set_seed` 只开 deterministic 后端，不消除全部原子非确定性。

### 4.3 判据（主判据 + 替代判据）

| 层级 | 判据 | 条件 | 通过线 |
|---|---|---|---|
| 主判据（结构恒等） | α=0 时层间残差项严格为零：`α_l · attended` 的范数 = 0，`h_l` 与 baseline 逐元素相同 | 任意设备 | `torch.equal` 或 max abs diff = 0（构造保证，不依赖浮点） |
| 替代判据 A（logits 级，推荐） | 同一批输入，探测组 vs 对照组 logits / log-probs max abs diff | CPU 单线程、无 dropout、float32 | max abs diff **<1e-5**；loss 差随之在 fp32 舍入内 |
| 替代判据 B（loss 级，GPU 允许） | 前 50 步逐步 loss 差 | CUDA、现役 dropout 配置 | 逐步 loss 差 **<1e-3**，且无单调发散趋势；同时附 logits 级 <1e-5 的 CPU 探测结果 |
| 可学习性 | 探测结束后解冻 α，正常训练 | 现役优化器（AdamW，`training.py` L296–315） | 早期 step α 的梯度非零；训练后 `|α_l|` 偏离 0 超出优化器噪声量级（建议阈值 `|α_l| > 1e-3`），α 轨迹写入 history JSON |

> 若 GPU 上 loss 差落在 1e-3–1e-2 之间，不得判失败：先回到 CPU 单线程跑
> 替代判据 A；logits 差 <1e-5 即视为恒等启动通过，GPU loss 差异记为非确定性噪声。

### 4.4 验收产物

- 50 步逐步 loss / logits 对照记录（两模型逐 step 差值）；
- α 初值、α 梯度范数、训练后 α 终值；
- 参数总数与 §3 台账断言输出；
- 上述产物落新柱 `results/`，不覆写 C1 现役产物。

---

## 5. 风险清单与止损条件

监控指标均须能从模型 `aux` / 梯度范数 / manifest 取数，口径对齐现役
`copy_diagnostics`（`evaluation.py` L373–402）的取数方式。

| 风险 | 机理 | 监控指标 | 止损条件 |
|---|---|---|---|
| **α 卡在 0** | α 的梯度 = `attended ⊙ ∂L/∂h_l` 的均值；若 `attended` 近零或 LSTM 饱和，`∂α≈0`，α 长期停在初始化值 | 逐 epoch `|α_l|`；α 梯度范数；`attended` 激活范数 | 连续 N（建议 N=3）个 epoch `|α_l| < 1e-4` 且 α 梯度范数 `<1e-6`：判定模块惰性，中止该柱并回写 blocked 原因 |
| **梯度消失到新矩阵** | `W_K'/W_V'` 的梯度全部经 α 回传；α≈0 时新矩阵收到近零梯度，与上一条耦合但作用在矩阵侧 | `W_K'/W_V'` 逐 epoch 梯度范数；新矩阵权重更新幅度 | 连续 3 个 epoch 新矩阵梯度范数 `<1e-7`：判定新参数未被训练，中止 |
| **与 readout / copy 抢注意力权重** | 层间残差改变 `h_l` 后，readout 融合 gate（`models.py` L240–244）与 copy 生成门 `p_generate`（L289–291）的输入分布被间接改写；三条路径竞争同一隐状态 | readout gate 均值 / `gate_penalty`（L248）；`mean_p_generate`、`mean_max_copy_attention`、`mean_copy_entropy`（`evaluation.py` L399–401）；Test-ID loss 相对 C1 的差值 | α 增长的同时 Test-ID loss 劣化超出 seed 噪声区间，且 copy/readout 指标单向漂移：暂停柱，做单层消融（关 readout / 关 copy 分别复跑）定位干扰源 |
| **两层 α 同时为负 / 爆炸** | α 是无界自由标量；负值把残差反向叠加，过大值放大 `attended` 范数，可能撑爆隐状态 | `|α_l|` 时序；隐状态范数；梯度裁剪触发频率（现役 clip=5.0，`config.py` L94；`training.py` L515）；loss 是否 NaN/Inf | `|α_l| > 5.0`、隐状态出现 NaN/Inf、或连续 step 触发梯度裁剪：立即中止；后续版本再评估是否对 α 加 `tanh`/clip 或权重衰减 |

参照基线（C1 现役实测，`both_metrics.json`）：`mean_p_generate = 0.8587`、
`mean_max_copy_attention = 0.4833`、`mean_copy_entropy = 1.5941`；新柱同类指标
与之对比，不与历史 v0 void 数字比较。

---

## 6. 本轮不做什么（Non-scope）

1. **不写实现代码**：本轮只落规格文档；`code/nwlm/*.py`、`code/train.py`、
   `code/tests/**` 零改动（硬约束）。
2. **不改 corpus / 词表 / 映射表**：不重建 lemma→form 映射，不新增语料，不动
   `data/corpus/**` 与 `runs/2026-12-03-corpus-v2/**`。
3. **不实现 lemma×form 双表头**：那是路线图末位 `tied+lemma×form` 柱，前置为
   lemma 映射重建（离线产物 `runs/2026-12-03-lemma-map-v2/`，结论位
   `report/LEMMA_MAP_V2_COVERAGE.md`，另一路负责；本文档不跑映射、不引用其
   未签核的数字）。
4. **不改 copy 机制**：copy 提名、门控、归一化口径维持 `models.py` L258–306 现状；
   copy 侧差异清单见 `SPEC_COPY_PILLAR_DIFF.md`。
5. **不新增多头 / 位置编码 / 温度项**：层间模块按单路径双投影实现；不引入
   `attn_temperature` / `attn_pos_encoding`（L120–121）式修复项，后续探测另立开关。
6. **不改优化器 / 正则化 / ASGD 口径**：不调 lr、dropout、AR/TAR 权重，不动
   `optimizer_param_groups`、`asgd_exclude_norm_bias`；α 是否进 no-decay 组
   留待实现阶段按 L296–315 分组规则决定。
7. **不启动 / 重启 / 暂停任何进程，不碰 GPU**；不修改 `state/training_queue.json`；
   队列状态推进须等本规格过审、代码落地后由编排层处理。
8. **l=0 前驱口径未定**：§3 甲/乙两套参数账在实现前必须二选一写死进队列 args；
   未选定前不得建臂。
