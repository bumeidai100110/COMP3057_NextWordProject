# LEMMA_MAP_V3_COVERAGE — v3 映射修订（缩约词 / 词缀链回退 / be 黏着纠偏）覆盖率与准入判定

> **SUPERSEDED METRIC — 本报告的旧尺子口径已被 v4 取代，数字仅作对照保留，不得用于新的准入判定。**
> 旧尺子（分母 = 全语料词 token / 全语料 token）把正确保留自词头的封闭功能词也算作退化，因此份额虚高。
> - v2 基线：退化 token / 词 token = **0.3705**；退化 token / corpus = 0.3074。
> - v3 实跑：退化 token / 词 token = **0.3630**；退化 token / corpus = **0.3012**（2,488,071 token）。
> 新尺子（分母 = 可屈折词 token 总数）与双分母并列报告见 [LEMMA_MAP_V4_COVERAGE.md](./LEMMA_MAP_V4_COVERAGE.md)；
> 按口径要求，lemma 覆盖率必须同时报两个分母，只报一个都会误导。v3 目录与本报告数字原样保留，未回改。

- 运行目录：`runs/2026-12-04-lemma-map-v3/`（未覆盖 `runs/2026-12-03-lemma-map-v2/` 基线）
- 输入词表：`data/corpus/vocab_mf4.json`（V = 28,181，min_freq = 4，corpus_tokens = 8,261,242）
- 构建工具：`code/tools/build_lemma_map_v3.py`
- 规则模块：`code/nwlm/lexicon_v3.py`（新增 `resolve_contraction` / `suffix_fallback_candidate`；v2 路径默认关闭两个规则包，行为不变）
- 测试：`code/tests/test_lemma_map_v3.py`（9 例）；`pytest code/tests/test_lemma_map_v3.py code/tests/test_lemma_map_v2.py code/tests/test_lexicon_v3.py -p no:cacheprovider` 全绿；`ruff check code` 通过
- 口径说明：比例均为实跑数字，保留四位小数；硬门分母锁定为 corpus_tokens = 8,261,242。

## 0. 结论（准入判定）

**硬门未达标，停在第三条柱（C1_lemma_form）开训前。**

| 指标 | v2 基线 | v3 实跑 | 门槛 |
|---|---:|---:|---:|
| 退化词类型 | 4,523（0.1615） | 3,856（0.1377） | — |
| 退化词 token | 2,539,168 | 2,488,071 | — |
| 退化 token / 词 token（6,854,206） | 0.3705 | 0.3630 | — |
| **退化 token / corpus（8,261,242）** | 0.3074 | **0.3012** | **≤ 0.1000** |
| 门槛 token 预算 | — | 826,124 | — |
| **缺口（仍超门槛）** | — | **1,661,947 token** | — |

未改口径、未降级 exploratory、未带洞开跑。v3 在 v2 基础上净回收 667 类型 / 51,097 token，但距离 10% 门限仍差 1,661,947 token，缺口主体是**正确保留自词头的封闭功能词**（见 §5），不属于本规则包可修复的形态缺口。

## 1. 目的

v2 映射中退化（lemma = surface）只占 16.15% 词类型，却吃掉 37.05% 的词 token；高频缩约词、所有格与规则词缀链大面积未映射。本修订在**不动词表（V = 28,181 锁死）、不动 min_freq、不引入词形还原库**的前提下，补三类缺口：

1. 缩约词确定性分解（`n't / 's / 're / 've / 'll / 'd / 'm` 各分支 + 不规则形）；
2. 规则词缀链回退（`-s / -es / -ies / -ed / -ied / -ing / -er / -est / -ly`），词表存在性校验；
3. be 黏着词误标所有格纠偏。

## 2. 规则包设计与理由

### 2.1 缩约词 lemma 侧表示（先定方案，再实现）

**选定方案：单头 lemma + `decomp` 元数据。**

- 表面 token 仍按原词表一个类型；lemma 头取该缩约词语法所属的助动词或主语（如 `don't → do`、`i'm → i`、`you're → you`）。
- 脱落成分（`not / are / have / will / would|had / am / is|has`）写入每条目的 `decomp` 字段（`{head, clitic}`），不作为第二个 lemma。
- **拒绝 joined lemma（`do_not`）**：lemma 头是单一 softmax 目标；`do_not` 不在任何已证词内，会击穿词表存在性守卫与实现器回环，也无法被 lemma 嵌入/词表索引。
- 形式标签 `contraction` 放在九类屈折之外：form 头在既有评估器中把未知形式映射为 -1（排除出 form 打分），lemma 族压缩仍然生效；不污染九类 form 分布。

**分支覆盖**：

- `n't`：`don't → do`、`didn't → do`、`doesn't → do`；`isn't/aren't/wasn't/weren't → be`；`haven't/hasn't/hadn't → have`；`couldn't → could`、`wouldn't → would`、`shouldn't → should`、`mustn't → must`、`mightn't → might`、`needn't → need`、`oughtn't → ought`、`daren't → dare`。
- 不规则重拼形：`can't → can`、`won't → will`、`shan't → shall`、`cannot → can`（`n't` 附着时助动词被重拼，普通去词尾恢复不出词头）。
- `'re → are`、`'ve → have`、`'ll → will`、`'d → would|had`、`'m → am`，词头限主语代词/虚词且必须在词表内。
- 单词缩约：`ma'am → madam`、`o'er → over`、`ne'er → never`、`e'er → ever`。
- 撇号：分词器已把 U+2019 折成 ASCII `'`；解析器再做一次 `’ → '` 归一，防御性覆盖两种撇号。
- 词头不在词表内 → 回退 identity，不造 lemma。

### 2.2 词缀链回退（oracle 池失败后的兜底）

- 候选来自形态规则拆分；放行条件：剥离出的 lemma 本身是**已证 Stage-1 表面**、非专有名词、长度守卫通过，且在保守拼写（词干直拼 / 静 e 还原 / y 还原）下能重现表面。
- 回环校验刻意不使用共享实现器的尾辅音双写逻辑：共享实现器对 `-or` 词干过度双写（`honor → honorred`），双写词干（`running`）已由 oracle 路径覆盖；回退只做直拼、静 e、y 还原三类。
- 当 oracle 只给出自词头 base 阅读（lemma = surface）、而守卫后的回退能恢复出已证屈折词干时，回退族链接优先于自 base。

### 2.3 be 黏着词判据（按 train 切片上下文频次决定）

- **判为 be/have 黏着**（不再是所有格）：`it's / that's / there's / he's / she's / what's / here's / where's / who's / how's / everything's`。
  - 语法依据：人称代词 / wh-词 / 虚词主语的所有格是独立词形（`its / his / her / their / whose`），不存在 `X's` 代词所有格形。
  - 上下文依据：train 切片下一词高频为 `not / been / got / gone / going / happened`、分词或形容词起 VP，而非被领属名词。
- **保留所有格**：`one's / everybody's / somebody's / nobody's / something's`——下一词压倒性为被领属名词（`self / own / life / mind / eyes / hat / arms` 等）。
- 方言碎片（`i's / you's / they's` 等）证据混合、频次极低，维持原映射，记入残余清单。

## 3. 覆盖率结果（v2 → v3）

| 指标 | v2 | v3 |
|---|---:|---:|
| 词类型 | 28,010 | 28,010 |
| 已接纳类型 | 23,487（0.8385） | 24,154（0.8623） |
| 退化 identity 类型 | 4,523（0.1615） | 3,856（0.1377） |
| 退化 token | 2,539,168 | 2,488,071 |
| 退化 token / 词 token | 0.3705 | 0.3630 |
| 退化 token / corpus | 0.3074 | 0.3012 |
| 跨 lemma 族链接类型 | — | 11,215 |
| lemma 头数量 | 18,900 | 17,379 |
| 多表面簇 lemma | 5,418 | 6,263 |
| 最大簇 | `be`（7 型） | `be`（11 型） |

**净回收（相对 v2 的 identity）**：667 类型 / 51,097 token。
- contraction 回收：72 类型；rule-fallback 回收：595 类型。
- contraction 合计在册：83 类型 / 48,615 token（11 型在 v2 已以代词所有格链接入族，本次改标为 contraction）。
- rule-fallback 合计在册：1,802 类型 / 151,311 token（含对 oracle 自 base 阅读的覆盖）。
- 无回退：v3 相对 v2 没有把任何已接纳表面打回 identity（新增 identity 集为空）。

### 3.1 退化残余分类（v3，按 token）

| 桶 | 类型 | token |
|---|---:|---:|
| bare/other（封闭功能词 + 未标专有名词 + 数词等） | 2,357 | 2,088,081 |
| `-ed/-d` | 559 | 231,050 |
| `-er` | 116 | 109,668 |
| `-s` | 530 | 42,584 |
| `-ing` | 129 | 12,712 |
| 残余缩约词（方言 / OCR / 法语碎片 / 姓氏） | 111 | 2,407 |
| `-ly` | 47 | 1,134 |
| `-est` | 7 | 435 |
| **合计** | **3,856** | **2,488,071** |

## 4. 硬门判定

- 门槛：退化 token / 8,261,242 ≤ 0.1000，即退化 token ≤ 826,124。
- 实跑：2,488,071 token，份额 0.3012，**未通过**；缺口 1,661,947 token。
- 双跑字节一致：两次构建 `surface_to_lemma.json` sha256 均为 `86f877a68a92c26b678a2634ed4257b9645f6fd41f73f4fd94cbfb2434b7f18d`（`coverage.json → determinism`）。

## 5. 卡点：每类还差多少 token，为什么不可达

### 5.1 不可压缩主体：bare/other 2,088,081 token（2,357 型）

该桶是退化 token 的 83.92%。按频次集中度：

- 前 20 个 identity 表面：1,704,299 token；
- 前 50 个：2,022,065 token；
- 前 100 个：2,089,990 token。

头部几乎全是冠词、代词、介词、连词、情态功能词（`the / and / of / a / he / that / it / you / she / with / for / at / but / him / my / me / which / all / from / if / what …`）。这些词的正确 lemma 就是自身，**不存在可压缩的屈折族**；现有守卫把它们留在自词头是正确行为，不是机制失效。

### 5.2 即使把全部可修桶回收，仍过不了门

残余屈折 + 缩约桶合计 399,990 token（占 corpus 0.0484）。假设全部修复：

- 剩余退化 ≈ bare/other 2,088,081 token；
- 份额 ≈ 0.2528，仍高于 0.1000 门槛 15.28 个百分点。

即：在锁定口径（identity = 退化，分母 8,261,242）下，**该门限对本语料数学上不可达**；要把份额压到 10% 以内，必须改变退化定义（把正确自词头的封闭功能词排除在退化统计之外）或改变分母口径——这两项都属于口径变更，按纪律未做，留待编排决策。

### 5.3 残余可修桶的现状与限制

- `-ed` 231,050 token / 559 型：含共享实现器双写误判（`honored / coloring / humoring / labored` 类）与未被 oracle 引用的规则过去式；实现器文件不在本次可动范围内，回退只覆盖直拼 / 静 e / y 还原。
- `-er` 109,668 token / 116 型：含不规则比较级替代形（`farther / furthest` 不在不规则表）与 `-or` 双写词干。
- `-s` 42,584 token / 530 型：未引用复数 / 三单；回退已放行词表内、可重现的部分。
- `-ing` 12,712 token / 129 型；`-ly` 1,134 token / 47 型；`-est` 435 token / 7 型。
- 残余缩约 2,407 token / 111 型：方言与 OCR 碎片（`a'most / i'stead / nat'ral / p'rhaps`）、法语片段（`c'est / n'est / j'ai / qu'il`）、撇号姓氏（`d'urberville / o'dowd / m'craw`）、歧义形 `ain't`（be/have 双系，未强行归并）。

## 6. be 簇变化

`be` 仍为最大簇，7 型 → 11 型：

```
be, been, being, is, was, were, aren't, isn't, wasn't, weren't, be's
```

新增的四个否定缩约形归入 be 族；`be's`（4 token）为既有所有格附着，维持原样。

## 7. 已知限制（结构层，非本次可修）

- `contraction` 形式在九类 form 头之外，form 打分排除该行；lemma 族链接保留。
- `-ly` 的 y→i 还原（`happy → happily`）可被回退放行，但共享实现器按 `lemma + ly` 直拼，解码侧无法重现该拼写；记为实现器残余缺口。
- 派生链 `-al / -ment / -ness` 等不在屈折九类内，本次不建族（`national → nation` 类维持自词头）。
- `ain't` 因 be/have 歧义未归并；方言第二人称 `yo-` 系列、名词主语 `'ll`（`mother'll / things'll`）未纳入标准分支。
- 未改动 `models.py / train.py / config.py`；未触碰 `runs/2026-12-03-corpus-v2/` 任何训练目录；构建单进程、线程上限 2。

## 8. 复现与产物

构建命令（CPU，≤2 线程）：

```powershell
$env:OMP_NUM_THREADS="2"
& 'D:\Anything\python\python.exe' code\tools\build_lemma_map_v3.py --verbose
```

产物（`runs/2026-12-04-lemma-map-v3/`）：

| 文件 | 内容 |
|---|---|
| `surface_to_lemma.json` | surface_id → lemma_id、lemma 头、form/source/decomp、非词桶；schema_version 2 |
| `coverage.json` | 覆盖率、簇分布、相对 v2 回收量、determinism、gate 块 |
| `spotcheck.json` | 固定种子 42 的高频 / 低频抽样，含解析 lemma 与 decomp |
| `README.md` | 规则包说明、判定依据、本跑覆盖率 |

改动文件清单：`code/nwlm/lexicon_v3.py`、`code/tools/build_lemma_map_v3.py`（新增）、`code/tests/test_lemma_map_v3.py`（新增）、本报告与 v2 报告顶部指引行。
