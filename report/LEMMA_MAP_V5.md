# LEMMA_MAP_V5 — v5 映射修复（lemma×form 门禁）覆盖率与准入判定

> 运行目录：`runs/2026-12-06-lemma-map-v5/`
> 基线目录：`runs/2026-12-04-lemma-map-v4/`（冻结只读，未回改）；v2、v3、v4 目录原样保留。
> 构建工具：`code/tools/build_lemma_map_v5.py`；领域规则：`code/nwlm/lexicon_v5.py`；加载契约：`code/nwlm/lemma_map.py`。
> 输入词表：`data/corpus/vocab_mf4.json`（V = 28,181，min_freq = 4；payload `vocab_sha256` 与词表文件逐字节一致）。
> 本报告只交付映射、度量与审计；`report/ARM_TREE.md` 的 1.3 行仍保持 `not run yet`，待真实臂跑完再回填。

## 1. 尺子（与 v4 一致，未改动）

| 项 | 定义 |
|---|---|
| 分子 | **可屈折词**中未映射、退化 identity（`source == identity`，仲裁器未能链接词头）的 token 数 |
| 分母 | 语料中**可屈折词** token 总数 |
| 准入门限 | 分子 / 分母 ≤ **0.0200**（未调高、未调低） |
| 排除类 | 封闭功能词、数词、纯专名、非词位、碎片；`be / have / do` 基形留在分母内 |

v5 **没有**为了过门限改动阈值、改动分母定义、或把新表面塞进排除类凑小比率。封闭类与非词位仍按 v4 的 `excluded` 策略排除在分母外。

## 2. 覆盖率：v4 → v5（本跑实读 `coverage.json`）

| 指标 | v4（冻结基线） | v5（本跑） |
|---|---:|---:|
| 可屈折词 token 总数（分母） | 3,409,537 | 3,396,987 |
| 失败 token（分子，未解决 identity 残余） | 75,109 | **39,940** |
| 失败类型 | 2,676 | 2,345 |
| **可屈折词 token 失效率** | 0.0220 | **0.0118** |
| 门限 | 0.0200 | 0.0200 |
| **准入判定** | 未通过（passed = false） | **通过（passed = true）** |

- 失败 token 净降 **35,169**；残余 39,940 ≤ 目标余量 61,000（≈0.0179），未压线。
- 分母 3,409,537 → 3,396,987 的变化来自 R3 把无同词头变体的收集器名字收回专名排除类；分子 / 分母口径本身未变。
- 确定性：两次连续构建 map payload sha256 相同（`coverage.json → determinism.byte_identical = true`）。

## 3. 本轮新增规则与回收量

两条新规则都只作用于 v4 遗留的 `identity` 残余；v4 已接纳的映射逐条保留，回归断言在 builder 内。

| 规则标签 | 类型 | 回收 token | 抽样数 | 判对 | 正确率 | 是否放行 |
|---|---:|---:|---:|---:|---:|:---:|
| `oracle_dict_link`（R1，词典认证链接） | 81 | 1,233 | 81 | 81 | **1.0000** | 放行 |
| `proper_guard_close`（R3，专名变体守卫收紧） | 87 | 23,615 | 87 | 87 | **1.0000** | 放行 |

### 3.1 R1 `oracle_dict_link`

- 取 lemminflect `getAllLemmas(surface)` 给出的候选 lemma；准入须同时满足：lemma 在词表 `word_types` 内、不是专名、且 `surface` 出现在该 lemma 自身的词典屈折表 `getAllInflections(lemma, pos)` 中（词典往返证书）。
- 覆盖样例为不规则动词过去式 / 过去分词与不规则复数（如 `stung→sting`、`mice→mouse`、`geese→goose`、`strata→stratum`、`tradesmen→tradesman` 一类）。
- form 标签按词典 POS 派生：NOUN→`s`；VERB→`irregular-past` / `vbn` / `ed`；ADJ/ADV→`er` / `est`；缺读保守记 `identity`。
- 不做后缀猜测；词干低于词表入词频率、词典缺读的表面一律留 identity。

### 3.2 R3 `proper_guard_close`

- v4 守卫只要收集器名字在词表内出现任意拼写就放回分母，不要求同词头；v5 收紧为：收集器标记、且**没有同词头已承认屈折变体**的名字，收回 `proper_noun` 排除类。
- 16 个收集器误标的常见词 / 族名 / 叹词列入 `WATCHLIST`（`english, french, christian, brock, cole, perry, gunnery, skint, vive, byass, amen, aha, hullo, hah, heigho, nos`），即使被大写收集器命中也**留在分母内**，不被 R3 关闭。

### 3.3 精度审计（`precision_audit.json`）

- 每条规则按 token 加权、固定种子 42 抽样；样本量 ≥200 型，不足 200 型时全量审计（R1 81 型、R3 87 型均全量）。
- 放行门限 **precision ≥ 0.95**；低于门限的规则本版不上，构建直接 fail。
- 本跑两条规则正确率均为 1.0000，审计记录逐行 surface / lemma / token / verdict。

## 4. v4 已有规则的既有贡献（保留，未重算）

v4 规则回收量取自冻结的 v4 `coverage.json → rule_recovery`，v5 原样继承这些裁决：

| v4 规则标签 | 类型 | 回收 token | 说明 |
|---|---:|---:|---|
| `modal_link` | 4 | 67,723 | `would→will`、`could→can`、`should→shall`、`might→may` |
| `be_suppletive` | 2 | 25,151 | `am / are` → `be` |
| `dialect-contraction` | 54 | 839 | 方言 / 古体缩约 |
| `irregular-supplemental` | 2 | 405 | `farther/furthest→far` 等 |
| `ed_regular` | 24 | 322 | 词干 Oracle 含 VERB 阅读 |
| `er_agentive_noun` | 6 | 234 | 词干含 VERB 阅读的施事名词 |
| `ing_participle` | 23 | 230 | 仅当词干含 VERB 阅读 |
| `ly_adverb` | 16 | 181 | 词干含 ADJ 阅读 |
| `est_regular` | 2 | 10 | 词干含 ADJ/ADV 阅读 |

## 5. 专名排除类的净变化

| 指标 | v4 | v5 |
|---|---:|---:|
| `proper_noun` 类型 | 3,403 | 3,674 |
| `proper_noun` token | 171,061 | 183,611 |

R3 从可屈折分母收回 87 型 / 23,615 token；净额差异同时包含 v4 已有“有变体普通名词放回分母”与本轮收紧的重分类，权威逐条证据以 v5 `closure_exclusions.json` / `excluded_audit.json` 为准。

## 6. 风险与护栏：会不会为了过门限放宽规则

**风险**：门禁只看失效率 ≤0.02，存在把模糊表面粗链接到错误词头、或把普通词误踢进排除类的诱惑；错误 lemma 标签（如 `during→dure`、`nothing→noth`）会污染辅助损失，比少恢复几个表面更难排查。

**0.95 精度审计如何挡住它**：

1. 每条新规则先在离线投影上量出回收量，再落代码；落规则必须过 token 加权抽样审计，正确率 < 0.95 直接拒绝、构建 fail，宁可少恢复也不造错 lemma。
2. R1 必须过词典往返证书（lemma 在词表、非专名、surface 回到该 lemma 的屈折表），不靠“19 世纪古体大概率是…”的猜测堆后缀规则。
3. R3 只在“无同词头已承认变体”时关闭；常见词 / 叹词 / 族名进 WATCHLIST 豁免，防止把普通词误当专名踢出分母。
4. 阈值 0.02 与分母定义冻结；排除类不新增名目凑比率。残余压不到 ≤61,000 时，应停在报告缺口与成因，而不是放宽规则硬凑。

## 7. Lemma 词表与参数账（CPU 真实构建，非减法估算）

- 词表规模 L 从 v5 payload 动态读取：`L = len(lemma_itos) = 17,172`；模型头行数 = L + 2（PAD / UNK 保留行）= **17,174**。产品代码内不出现 L 常数。
- CPU fp32 真实构建（tied@256，`both`，`uniform_01`，V = 28,181）参数锚点与分组：

| 分组 | 参数数 |
|---|---:|
| `lemma_head`（Linear 256×17,174 + bias） | 4,413,718 |
| `lemma_embedding`（Embedding 17,174×64） | 1,099,136 |
| `form_head`（Linear 64×256 + bias） | 16,640 |
| **合计（A13 on-state）** | **15,008,684** |
| 对照：`lemma_form=False` 基线（tied@256 both） | 9,479,190 |

分组和等于总数；off 臂不持有 lemma / embedding / form 任一组参数。

## 8. 产物清单

| 文件 | 内容 |
|---|---|
| `surface_to_lemma.json` | surface_id → lemma_id，head / form / source / decomp / rule label；内嵌 `coverage.gate` 供 preflight fail-closed 读取 |
| `coverage.json` | 双分母计数、桶修复表、规则回收、门限、确定性、精度审计引用 |
| `precision_audit.json` | 每条新规则的类型 / token / 抽样数 / 判对数 / 正确率 / 放行标记与逐行样本 |
| `rule_hits.json` | 按规则标签列命中 surface / lemma / form / token |
| `closure_exclusions.json` | 排除类理由、逐条 surface / token、专名证据来源 |
| `spotcheck.json` | 固定种子 60 例 v4 → v5 lemma 对照 |

## 9. 边界与未触动范围

- 只改动：`code/nwlm/lexicon_v5.py`、`code/nwlm/lemma_map.py`、`code/tools/build_lemma_map_v5.py`、数据 / 训练 / 配置接线、对应测试、本报告、v5 run 目录。
- 未触动：v2 / v3 / v4 运行目录；GPU；`state/training_queue.json` 与队列 `expected_params`（待真实臂跑完回填）；未 commit、未 push。
- 已知遗留：残余 39,940 token 主要为未被收集器阈值命中的姓氏 / 地名、词干低于 min_freq=4、词典缺读与方言碎片；属下一轮专名 / 义项仲裁范围。
