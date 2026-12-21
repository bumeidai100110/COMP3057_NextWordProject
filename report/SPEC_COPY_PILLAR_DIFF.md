# SPEC — Copy Pillar Difference List (`tied+copy`)

> **Scope.** Read-only difference audit for the queue slot `tied+copy`
> (roadmap order after `seed43`; `state/training_queue.json :: pillar_roadmap`).
> The question is not "can we train another copy model" but: **does a second tied
> copy arm differ from the live C1 in a code-level, falsifiable way?** This
> document inventories what the shipped copy head actually does, lists every
> candidate difference with its landing point / parameter cost / observable /
> falsification criterion, and makes the non-empty call. **No implementation
> code is written; no process, GPU, corpus artifact or existing run is touched.**
>
> **Baseline:** C1 `runs/2026-12-03-corpus-v2/c1-tied256`,
> `--variant both --tie-weights --hidden-dim 256 --tied-output-init uniform_01`,
> seed 42, v2 half-corpus, `vocab_mf4.json`, `min_freq=4`, V=28,181, H=256.
> **Date:** 2026-12-03. **Mode:** offline spec only.

---

## 1. 现状盘点：现役 `--variant both` 的 copy 到底做了什么

### 1.1 开关与构建点

- 变体映射：`both` = `use_attention=True, use_copy=True`（`registry.py` L86–93；
  `apply_flags` L161–166）。CLI `--variant` choices `basic/attn/copy/both/all`
  （`train.py` L43–48）。**C0、C1、seed43 三条现役臂 args 全是 `--variant both`**
  （`state/training_queue.json` L10–11、L95–96、L575–576），即现役两条 tied/untied
  对照臂的 attention 与 copy 都是开着的。
- 模块构建：`CopyHead(cfg.hidden_dim, embed_dim, zero_pad=cfg.zero_copy_pad)`
  （`models.py` L355–359）；类定义 L258–306。
- 现役 copy 侧仅有两个细粒度开关，且 C1 可自由使用：
  - `--copy-readout` / `copy_reads_readout`（`config.py` L104；`models.py`
    L581–585；`train.py` L91–95）：copy 读取 readout 而非 raw `final_state`；
  - `--zero-copy-pad` / `zero_copy_pad`（`config.py` L193；`models.py`
    L296–297；`train.py` L223–227）：scatter 后把 PAD 列质量清零。

### 1.2 提名怎么来（surface 级，循环状态空间打分）

`CopyHead.forward`（`models.py` L273–306）：

| 步骤 | 代码 | 口径 |
|---|---|---|
| 键投影 | L281 `projected_keys = self.key_projection(lstm_states)` | 键来自顶层 LSTM 状态 `lstm_states [B,T,H]`；`key_projection = Linear(H,H, bias=False)`（L264） |
| 查询投影 | L282 `projected_query = self.query_projection(final_state).unsqueeze(1)` | 查询来自 `final_state`；`query_projection = Linear(H,H, bias=False)`（L265） |
| 打分 | L283 `scores = self.score(tanh(projected_keys + projected_query)).squeeze(-1)` | `score = Linear(H,1, bias=False)`（L266）；打分在 **hidden 空间**，经 tanh 融合 |
| mask | L284 `scores.masked_fill(context_ids.eq(PAD_ID), -1e9)` | PAD 位置屏蔽，`PAD_ID=0`（`data.py` L34） |
| copy 注意力 | L285 `copy_attention = F.softmax(scores, dim=-1)` | 对时间维 T 归一，`[B,T]` |
| 上下文聚合 | L287 `copy_context = bmm(copy_attention.unsqueeze(1), lstm_states).squeeze(1)` | 加权循环状态 |

**提名是 surface 级**：候选词就是上下文里出现的 surface token id，后续直接按
`context_ids` 散列到表面词表（见 1.3）。代码路径中没有 lemma 概念。

### 1.3 概率怎么归一、怎么与生成概率混合

| 步骤 | 代码 | 口径 |
|---|---|---|
| 生成分布 | L293 `p_vocab = F.softmax(logits, dim=-1)` | 现役 logits 来自 tied/untied 头（L567–578） |
| copy 分布建表 | L294–295 `p_copy = zeros_like(p_vocab); p_copy.scatter_add_(1, context_ids, copy_attention)` | 把 T 维 copy 质量按 **surface id** 聚合回 V 维；同词多次出现质量累加 |
| PAD 清零（可选） | L296–297 | `zero_pad` 开关 |
| 重归一 | L298 `p_copy = p_copy / p_copy.sum(-1, keepdim=True).clamp_min(1e-12)` | 除零保护，不做 OOV 扩展（OOV 扩展只在评测侧 `evaluate_copy_oov`） |
| 生成门 | L288–291 `last_embedding = embedding(context_ids[:,-1])`；`p_generate = sigmoid(generation_gate(cat([final_state, copy_context, last_embedding])))` | 门输入 = `[H, H, E]` 三段；`generation_gate = Linear(2H+E,H) → Tanh → Linear(H,1)`（L267–271） |
| 混合 | L299 `p_next = p_generate·p_vocab + (1−p_generate)·p_copy` | 词汇生成与上下文复制的凸组合 |
| 输出 | L300 `log_probs = log(p_next.clamp_min(1e-12))` | 接 NLL |

### 1.4 训练时怎么参与梯度

- 损失口径：现役唯一监督是 `criterion(log_probs, target)`（`training.py` L508），
  随后加 gate penalty（L511，仅 readout）与 AR/TAR 正则（L513），`loss.backward()`
  L514。**copy head 没有独立辅助损失**；梯度经 L299 混合权重 `(1−p_generate)` 与
  L285 softmax 回传到打分 MLP 与门控。
- copy 诊断在评测侧产出：`copy_diagnostics`（`evaluation.py` L373–402）记录
  `mean_p_generate` / `mean_max_copy_attention` / `mean_copy_entropy`；
  `evaluate_copy_oov`（L246–313）在扩展词表上测真 OOV 复制；接线于
  `training.py` L367–371、L379–380。

### 1.5 现役基线实测值（C1 `both_metrics.json`，对照用）

| 指标 | C1 实测 |
|---|---:|
| `mean_p_generate` | 0.8587（copy 质量 ≈ 1 − 0.8587 = **0.1413**） |
| `mean_max_copy_attention` | 0.4833 |
| `mean_copy_entropy` | 1.5941 |
| Test-OOD copy `n` | 552 |
| Test-OOD copy top-1 | 0.1033 |
| Test-OOD copy top-5 | 0.1866 |
| Test-OOD copy loss / ppl | 6.0938 / 443.0945 |

### 1.6 为什么再加一条 `tied+copy` 等于 C1 的克隆

1. `--variant both` 已经把 attention 和 copy 同时打开（1.1）；C1 args 与"第二条
   tied copy 臂"之间只差一个 seed 或目录名。
2. 现役 Config 里没有任何 copy 机制变体字段：copy 路径的开关只有 `copy_reads_readout`
   与 `zero_copy_pad`（1.1），二者 C1 同样可用，不构成架构差异。
3. 不带新 flag 的 `tied+copy`，其 Config 字段、子模块类名、参数名、参数数与 C1
   逐字节相同；`variant_name()`（`config.py` L205–212）也不产生新类别。
4. 队列已有 blocked 记录 S2（`state/training_queue.json` L375–437），
   `blocked_reason` 原文：mechanism not implemented; no distinguishing flags;
   would duplicate C0。**在差异清单非空之前，不许建臂。**

---

## 2. 差异清单（核心）

候选差异按用户给定三例覆盖：① lemma 级提名；② copy 概率与 tied 输出矩阵共享嵌入；
③ copy 门控与层间注意力耦合。每项给出机制定义、改动落点、参数/算力增量、
可观测预期差异、证伪判据，以及"能否在不动 corpus/词表前提下实现"。

### 2.1 D1 — 嵌入空间 copy 打分（复用 tied 共享嵌入）｜**可落地**

**机制定义。** 现役 copy 打分在 hidden 空间由 MLP 完成（1.2：`key_projection` +
`score`，L264–266、L281–283）。差异方案：上下文位置 i 的 copy 得分改用共享嵌入
空间计算，例如

```text
score_i = (W_q · final_state) · E[context_ids_i].T      # E 即 tied 共享存储
# 可选：位置侧再加一个共享 H×H 投影，或直接用 E 原始行
copy_context = sum_i copy_attention_i · E[context_ids_i]
```

打分空间与 tied 输出头（`logits = readout @ E.T + bias`，`models.py` L568）
**同一份嵌入存储**，不再为 copy 键学一套独立的 hidden 投影。

**改动落点。**

- `CopyHead.__init__`（L261–271）：移除/旁路 `key_projection` 与 `score`；
  查询侧 `query_projection` 可保留（映射到嵌入空间）。
- `CopyHead.forward`（L273–306）：键由 `lstm_states` 改为 `embedding(context_ids)`；
  `embedding` 已在 L279 传入、L288 使用，无需新增传参。
- Config 新布尔 `copy_embed_score: bool = False`；CLI `--copy-embed-score`；
  registry 侧作为正交布尔，不改 `VariantSpec`。

**参数 / 算力增量。**

- 现役 copy_head = 328,449（manifest 实测拆解），其中
  `key_projection` 65,536 + `score` 256 = **65,792** 为被替换部分。
- 复用 tied 嵌入 `E`，**不新增 V×H 矩阵**；若保留一个共享 H×H 投影则 +65,536。
- 净参数：移除方案 ≈ **−65,792**；保留共享投影方案 ≈ **−256**。
- 算力：打分由 MLP 改为嵌入点积，T=32 量级，差异可忽略；不改变前向主路径形状。

**可观测预期差异。** copy 注意力从"循环状态邻近"转向"词汇/嵌入相似"；
`mean_max_copy_attention` / `mean_copy_entropy` 相对 C1 基线（0.4833 / 1.5941）
出现可测位移；Test-OOD 上对"同词根/近形词"的复制排序可能变化。

**证伪判据。** 同 seed、同 split 下，若 Test-OOD copy top-1/top-5 落在 C1 噪声
区间内（0.1033 / 0.1866 附近），且三项 copy diagnostics 无显著位移，则嵌入空间
打分与现役 MLP 打分等价，机制无效，D1 不构成独立臂。

**不动 corpus / 词表即可实现：是。** 嵌入存储、词表、数据管线全部复用现役路径。

### 2.2 D2 — lemma 级提名｜**阻塞：映射结论签核 ＋ 训练管线接入**

**机制定义。** 现役提名散列到 surface id（1.3，L295）。差异方案：上下文先按 lemma
归并，copy 注意力在 lemma 维度聚合（同 lemma 的多个表面形式合并质量），候选空间为
lemma，再经 form 表还原 surface。对应 registry 预留槽位 `s2_copy_lemma`
（`registry.py` L103–110，description "copy nomination lemma + gated auxiliary loss"）。

**现状缺口（代码事实）。**

- 现役 batch 只带 surface id 与 raw 字符串：`(context, target, target_raw,
  context_raw, …)`（`data.py` L688–700；评测解包 `evaluation.py` L265），**没有
  lemma 标注张量**；`data.py` / `models.py` 的下一词训练路径不加载任何 lemma 表。
- 旧谱系表已退役：`runs/2026-12-03-lemma-table-v3-r2/data/surface_map.json`
  覆盖 **10,542 surfaces / 7,220 lemmas**（coverage 块：mapped 10,542、
  unmapped 0），服务退役的 V=10,624 词表；用户前提给出旧表对旧 10,624 词表
  覆盖率 **37.42%**（该数字为前提给定，本文不重算）。
- v2 重建产物已由另一路离线产出（**本文未跑映射**）：
  `runs/2026-12-03-lemma-map-v2/`，含 `surface_to_lemma.json` / `coverage.json` /
  `spotcheck.json`，构建工具 `code/tools/build_lemma_map_v2.py`（默认读
  `data/corpus/vocab_mf4.json`，V=28,181）。`coverage.json` 实测口径：
  V=28,181、word_types 28,010；admitted_types **23,487**，
  `admitted_ratio` **0.8385**（word-type 口径）、`admitted_share_of_vocab`
  **0.8334**；degraded identity **4,523** types，`degraded_share_of_vocab`
  **0.1605**、`degraded_token_share` **0.3705**；lemma 表规模 **18,900**。
- 两道未过的闸：(a) **结论签核**——队列 roadmap 指定的结论位
  `report/LEMMA_MAP_V2_COVERAGE.md`（`training_queue.json` L654）当前不存在，
  覆盖率与 degraded 身份映射尚未验收；(b) **管线接入**——重建表目前只被离线
  工具与 morph/M2 旧路径引用（`morph_model.py :: MorphTables` L70–83），下一词
  训练 batch 尚未消费它。两道闸通过前，D2 不进入实现排期。

**改动落点（未来，映射就绪后）。** batch 构建期查表得到每位置 lemma id 张量；
`CopyHead` 的 scatter 目标从 `context_ids` 改为 lemma 空间；表面还原走 form 表
（参照 `morph_model.py :: MorphTables` L70–83 的既有表结构，仅作未来参照，本轮
不接入）。

**参数 / 算力增量。** 头内不新增矩阵（索引空间变化）；额外成本在查表与表存储，
随重建表落地。

**可观测预期差异。** 对同 lemma 不同屈折形式的目标，copy 质量不再被表面形式切散；
Test-OOD 同 lemma 复现场景的 top-1/top-5 应优于 surface 级。

**证伪判据。** lemma 级 copy 在同 lemma 复现目标上相对 surface 级无 top-1/top-5
提升，或还原 surface 后质量被 form 错误稀释到低于 C1。

**不动 corpus / 词表即可实现：否。** 重建表虽已离线产出，但结论未签核、
下一词训练管线未接入；两道闸通过前 D2 只是设计描述，不计入现役可落地差异。

### 2.3 D3 — copy 门控与层间注意力耦合｜**阻塞：等层间柱落地**

**机制定义。** 现役 `p_generate` 门输入为 `[final_state, copy_context,
last_embedding]`（1.3，L289–291）。差异方案：把门控与层间残差信号耦合——接入
层间注意力的标量门 `α_l` 或其 attended 向量，使生成/复制倾向随"上层对下层上下文
的依赖程度"变化。层间模块定义与落点见 `SPEC_INTERLAYER_ATTENTION.md` §2。

**改动落点。**

- `generation_gate` 首层输入维 `2H+E=768`（L268）扩展；信号取自
  `forward_with_aux` 的 interlayer aux（层间 aux 位见层间规格 §2.4）。
- 耦合方式二选一：拼接 attended 向量（+H），或仅拼接 α 标量（+1）。

**参数 / 算力增量。**

- 拼向量：gate 首层 `768→256`（196,864）改为 `1024→256`（262,400），
  增量 **+65,536 权重 +256 bias**。
- 拼 α 标量：首层输入 768→769，增量 +256 权重，bias 不变。

**可观测预期差异。** `p_generate` 与层间 `α_l` 时序协变；copy rate 随层间依赖
强度升降，而非独立漂移。

**证伪判据。** 训练全程 `p_generate` 分布 / copy rate 与 `α_l` 无统计协变，
耦合项惰性；或接入层间信号后 Test-ID loss 劣化而 copy 指标无改善。

**不动 corpus / 词表即可实现：代码层面是，但现役代码库内不可独立落地**——
耦合信号源（层间模块）尚不存在；必须等 `tied+interlayer` 规格过审、代码落地后，
D3 才能作为其后置差异评估。本轮不计入现役可落地差异。

### 2.4 差异项汇总

| 编号 | 差异 | 复用现有结构？ | 不动 corpus/词表？ | 阻塞依赖 | 计入现役差异？ |
|---|---|:---:|:---:|---|:---:|
| D1 | 嵌入空间 copy 打分（共享 tied 嵌入） | 是，复用 `embedding` 存储 | 是 | 无 | **是** |
| D2 | lemma 级提名 | 否，需 lemma 表与 batch 张量 | 否 | v2 映射结论签核（`LEMMA_MAP_V2_COVERAGE.md`）＋训练管线接入重建表 | 否 |
| D3 | copy 门控 × 层间注意力耦合 | 部分，gate 结构可扩展 | 是（代码内） | `tied+interlayer` 先落地 | 否 |

---

## 3. 非空判定

**判定：差异清单非空（条件性通过）。**

- 现役可落地差异仅 **D1** 一项：它在现有 `models.py` 结构上可实现，不触碰
  corpus、词表与数据管线，且有明确证伪判据。
- D2、D3 为阻塞依赖，按规则不计入现役差异；它们的存在不构成本轮建臂理由。
  D2 的重建表离线产物已存在（`runs/2026-12-03-lemma-map-v2/`），但结论未签核、
  管线未接入，状态仍为阻塞。
- **建臂前置条件**：D1 对应的真实 flag（建议 `--copy-embed-score` /
  `copy_embed_score`）必须先在代码中落地并通过规格审查，符合队列 gate 原文
  （`training_queue.json` L649）："an arm is only appended once its flag exists
  in code and its spec is approved; no placeholder arms with 'flag pending'"。

**反向情形（判空即不许建臂）。** 若评审否决 D1——例如认定嵌入点积打分与现役
hidden MLP 打分在本语料上等价、不构成独立机制——则清单为空。此时结论为：

> **不许建臂。** 现役 `--variant both` 已同时开启 attention 与 copy；第二条
> `tied+copy` 与 C1 同构，无代码级可区分 flag，训练结果只能记为 C1 的 seed 重复，
> 不得进入架构对比表。S2 blocked 记录（L437）维持有效。

---

## 4. 与 C1 的可比性

### 4.1 对齐口径

新臂基线必须写 `base=tied (--tie-weights)`，并与 C1 对齐除 D1 机制外的全部条件：
seed 42、`--early-stop-metric all`、epochs 30、`--num-workers 0`、
`--hidden-dim 256`、`--tied-output-init uniform_01`、同一 subset/manifest/vocab、
`--min-freq 4`。`--variant both` 保留（attention+copy 开启状态与 C1 一致），
架构差异只由 D1 的新 flag 承担。

### 4.2 建议 args 串（D1 落地后使用；本轮不启动）

```text
code/train.py
  --variant both
  --seed 42
  --early-stop-metric all
  --epochs 30
  --num-workers 0
  --hidden-dim 256
  --tie-weights
  --tied-output-init uniform_01
  --copy-embed-score
  --subset-file data\corpus\subsets\half_4245162_seed42.json
  --corpus-manifest data\corpus\manifest_v2.json
  --vocab-file data\corpus\vocab_mf4.json
  --min-freq 4
  --output-dir runs\2026-12-03-corpus-v2\s2-copy-embed\checkpoints
  --results-dir runs\2026-12-03-corpus-v2\s2-copy-embed\results
```

- args 中可见真实 flag `--copy-embed-score`，不存在 "flag 待定" 占位。
- 目录名 `s2-copy-embed` 与现役 blocked 槽位 `s2-copy-lemma`（D2）区分；
  D2/D3 落地时另立目录与 args。
- 若 D1 评审被否（§3 反向情形），本条 args 串不得入队。

---

## 5. 风险与止损

### 5.1 监控指标（现役取数路径已存在）

| 指标 | 来源 | C1 基线 | 关注什么 |
|---|---|---:|---|
| copy rate = `1 − mean_p_generate` | `copy_diagnostics`，`evaluation.py` L390、L399 | 0.1413（`mean_p_generate` 0.8587） | copy 质量是否在小语料上虚高 |
| `mean_max_copy_attention` | L391、L400 | 0.4833 | 注意力是否过度压到单一位置 |
| `mean_copy_entropy` | L392–393、L401 | 1.5941 | 分布是分散还是塌缩 |
| Test-OOD copy top-1 / top-5 | `evaluate_copy_oov`，L303–308 | 0.1033 / 0.1866 | 开放词表复制能力是否真的改善 |
| Test-ID loss / perplexity | 现役评测主指标 | 以 C1 Test-ID 行为准 | 复制增强是否拖垮主任务 |

> 现役 diagnostics 未直接记录"复制到 `<unk>` / 重复 surface"的占比；D1 落地时
> 应在评测侧补一个重复词 / UNK 复制质量占比指标（参照 L385–401 的循环取数方式），
> 否则虚高 copy 无法定位。

### 5.2 判负条件（满足任一即停柱回写）

1. Test-ID loss / perplexity 相对 C1 劣化超出 seed 噪声区间，而 Test-OOD copy
   top-1/top-5 未改善。
2. Test-OOD copy top-1 / top-5 低于 C1 基线（0.1033 / 0.1866）。
3. copy rate 持续 >0.5（`mean_p_generate < 0.5`）且主任务变差：copy 偷走生成质量。
4. copy 质量集中到 `<unk>` 或上下文重复 surface（待补指标 5.1），即复制到无信息词。
5. `mean_max_copy_attention` 趋近 1.0 且熵趋零：注意力塌缩到固定位置。

### 5.3 止损动作

触发判负即中止该柱，在队列记录 blocked 原因与对应指标快照；不复制历史 v0 void
结论，不与退役 31-book / V=10,624 产物对比。D2 类 lemma 方案在映射结论签核
（`report/LEMMA_MAP_V2_COVERAGE.md`）且重建表接入训练管线之前，不排入训练队列。

---

## 6. 本轮不做什么

1. 不写实现代码，不改 `code/nwlm/*.py`、`code/train.py`、`code/tests/**`。
2. 不重建 lemma→form 映射，不跑任何查表覆盖率核算（另一路负责）；本规格只引用
   其离线产物 `runs/2026-12-03-lemma-map-v2/coverage.json` 的现成数字。
3. 不接入 `morph_model.py` 的旧双表头；不改动现役 copy 头的任何现役行为。
4. 不启动 / 重启 / 暂停进程，不碰 GPU，不动 `runs/2026-12-03-corpus-v2/**`、
   `state/training_queue.json`、corpus 与词表文件。
5. D1 flag 未落地前，不把 `tied+copy` 写入待跑队列；不使用占位 flag。
