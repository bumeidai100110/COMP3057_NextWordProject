# LEMMA_MAP_V2_COVERAGE — v2 词表 surface→lemma 映射重建与覆盖率报告

> **更新指引**：v3 修订（缩约词 / 词缀链回退 / be 黏着纠偏）见 [LEMMA_MAP_V3_COVERAGE.md](./LEMMA_MAP_V3_COVERAGE.md)，对应运行目录 `runs/2026-12-04-lemma-map-v3/`；本文件保留为 v2 已交付基线，不回改其中数字。

- 运行目录：`runs/2026-12-03-lemma-map-v2/`
- 输入词表：`data/corpus/vocab_mf4.json`（V = 28,181，min_freq = 4，corpus_tokens = 8,261,242）
- 构建工具：`code/tools/build_lemma_map_v2.py`
- 核心管线：`nwlm.lexicon_v3.build_lexicon_v3`（与 v3-r2 同一套词典 oracle、守卫表与统一实现器）
- 构建时间基准：词表 `generated_at = 2026-12-03T10:57:37+08:00`；双跑字节一致（见 `coverage.json → determinism`）
- 口径说明：本报告所有比例均为实跑数字，保留四位小数；token 份额的分母为**词类型在词表内的 token 总量 6,854,206**（不含非词 1,366,045 与未登录/UNK 40,991）。

## 1. 目的

旧 v3-r2 lemma 表只覆盖旧 10,624 类型词表（10,542 词 + 82 非词），对当前 V = 28,181 的 surface 词表不够用。本任务在 v2 冻结词表上重建 surface→lemma 映射，作为第三条柱（tied + lemma×form 双表）的前置数据：

1. 用 lexicon_v3 管线对 28,181 个类型重新仲裁 lemma；
2. 把特殊 token（`<pad>`/`<unk>`、标点、数字、罗马数字、符号）明确归类隔离，不混入"未覆盖"；
3. 给出类型/token 双口径覆盖率、lemma 词表规模与多对一簇分布；
4. 固定种子抽查高频/低频各 30 个 surface，评估映射质量并归类系统性问题；
5. 结论：该映射是否足以支撑双表实验，还缺什么。

## 2. 方法

### 2.1 管线

1. 只读加载冻结词表 `vocab_mf4.json`（`itos` + `token_counts`，按索引对齐），并用词表记录的 `manifest_sha256` 与 `manifest_v2.json` 实算摘要交叉校验，不一致即 fail-closed。
2. 复用 v2 专有名词标记收集器，仅扫描 38 本 train 书的 train 切片（80%），得到大小写比例 ≥0.9 的专有名词集合（收集到 6,546 个类型，其中进入 v2 词表的 1,935 个被强制 base）。
3. 调用 `build_lexicon_v3` 仲裁：lemminflect 词典读词 → 候选词头可采信性（词头本身在词表内，或被 ≥2 个在词 surface 引用）→ 统一实现器 round-trip 准入 → 确定性排序（round-trip 优先、屈折读优先、可采信优先、词头频率降序、词头长度升序、字母序）。
4. 频率直接取自冻结 `token_counts`，不展开原始 token 流；连续构建两次，map 载荷 sha256 必须字节一致。
5. 非词类型按规则分桶隔离，不进入 lemma 头。

### 2.2 特殊 token 归类策略

| 桶 | 判定 | 处理 |
|---|---|---|
| `special_tokens` | `<pad>`、`<unk>` | 排除出 lemma 头，lemma = surface（恒等） |
| `punctuation` | `.,!?;:"'()-` | 同上 |
| `digits` | 纯数字串 | 同上 |
| `roman_numerals` | 严格罗马数字（i/v/x/l/c/d/m 合法组合） | 同上 |
| `other_non_word` | 其余非词 | 同上（本次为 0） |

非词类型**不出现在** `surface_to_lemma.json → map` 中，统一列在 `special.buckets`；双表模型对这些目标绕过 lemma 头。

### 2.3 "有映射 / 未覆盖退化"定义

- **已覆盖（admitted）**：surface 由 oracle 词典读词经实现器准入，或被显式守卫表（助动词、名词主导同形、动词词头、所有格附着、复数-only、-ed 形容词、专有名词等）受理。
- **未覆盖退化（degraded identity）**：没有任何可采信且 round-trip 的候选，lemma 退化为 surface 本身、form = `base`、source = `identity`。
- 注意：退化桶里混有两类语言性质不同的表面——(a) 封闭类功能词（代词/介词/连词/冠词/头衔），自词头本就是正确答案；(b) 真正漏回收的屈折/派生形式。第 5 节按后缀构成拆开统计。

## 3. 覆盖率总表（实跑）

### 3.1 总类型分解

| 类别 | 类型数 | 占 V 比例 |
|---|---:|---:|
| 词表总类型 V | 28,181 | 1.0000 |
| 非词类型合计 | 171 | 0.0061 |
| — special_tokens | 2 | 0.0001 |
| — punctuation | 11 | 0.0004 |
| — digits | 80 | 0.0028 |
| — roman_numerals | 78 | 0.0028 |
| — other_non_word | 0 | 0.0000 |
| 词类型合计 | 28,010 | 0.9939 |

### 3.2 词类型覆盖率

| 指标 | 类型数 | 占词类型比例 | 占 V 比例 |
|---|---:|---:|---:|
| 词类型 | 28,010 | 1.0000 | 0.9939 |
| 已覆盖 admitted | 23,487 | 0.8385 | 0.8334 |
| 未覆盖退化 identity | 4,523 | 0.1615 | 0.1605 |

Token 口径（分母 = 词类型 token 6,854,206）：

| 指标 | token 数 | 份额 |
|---|---:|---:|
| 词类型 token 合计 | 6,854,206 | 1.0000 |
| 退化 surface 对应 token | 2,539,168 | 0.3705 |

> 退化 token 份额（0.3705）显著高于类型份额（0.1615），原因是退化桶头部由高频功能词占据（见 3.5），并非退化词整体偏高频；真正漏回收的屈折形式以低频为主。

### 3.3 词头（lemma）词表规模

| 指标 | 数值 |
|---|---:|
| lemma 词表大小（去重后） | 18,900 |
| 聚合 ≥2 个 surface 的 lemma（多对一簇） | 5,418 |
| 仅含 1 个 surface 的 lemma | 13,482 |
| 真实家族链接类型（lemma ≠ surface） | 9,341 |
| 自词头类型（lemma = surface） | 18,669 |

### 3.4 多对一簇规模分布

最大簇：lemma **`be`**，簇大小 **7**，成员：`be, be's, been, being, is, was, were`。

簇大小分位数（按 lemma 簇大小）：

| 统计量 | min | p25 | 中位数 | p75 | p90 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|---:|
| 簇大小 | 1 | 1.0000 | 1.0000 | 2.0000 | 3.0000 | 4.0000 | 7 |

簇大小直方图：

| 簇大小 | lemma 数 |
|---|---:|
| 1 | 13,482 |
| 2 | 2,956 |
| 3 | 1,374 |
| 4 | 963 |
| 5 | 111 |
| 6–10 | 14 |
| ≥11 | 0 |

### 3.5 退化类型的后缀构成（规则分桶，互斥）

| 后缀桶 | 退化类型数 | 退化 token 数 |
|---|---:|---:|
| bare/other（无屈折后缀，含功能词/人名/讹变） | 2,358 | 2,090,492 |
| -s（复数/三单） | 734 | 48,839 |
| -ed/-d | 622 | 233,134 |
| -ly | 261 | 4,477 |
| contraction（含撇号缩约） | 182 | 37,476 |
| -er | 178 | 110,848 |
| -ing | 161 | 13,241 |
| -est | 27 | 661 |
| **合计** | **4,523** | **2,539,168** |

类型数与 token 数分别与 3.2 的退化总数对齐（4,523 / 2,539,168）。

### 3.6 来源（source）与形式（form）分布

来源分布（词类型 28,010）：

| source | 类型数 |
|---|---:|
| oracle | 20,656 |
| identity（退化） | 4,523 |
| proper-noun | 1,935 |
| possessive | 836 |
| possessive-identity | 21 |
| auxiliary | 14 |
| plural-only | 11 |
| ed-adjective | 9 |
| noun-dominant | 4 |
| verb-head | 1 |

形式分布（form，词类型 28,010）：

| form | 类型数 |
|---|---:|
| base | 18,669 |
| s | 3,570 |
| ed | 2,344 |
| ing | 2,039 |
| 's | 836 |
| irregular-past | 231 |
| est | 165 |
| er | 156 |
| ly | 0 |

### 3.7 与旧 v3-r2 表的重叠（实跑）

| 指标 | 数值 |
|---|---:|
| 旧表 surface 类型 | 10,542 |
| 旧表在 v2 词表内命中 | 10,489 |
| 旧表对 v2 词类型覆盖率 | 0.3745 |
| v2 词类型中旧表未覆盖 | 17,521 |
| 旧表 lemma 数 | 7,220 |
| 新映射 lemma 数 | 18,900 |

旧表 53 个 surface 已不在 v2 词表中。旧报告里的 `unmapped = 0` 仅对旧词表成立，不能代表 v2。

## 4. 质量抽查（种子 42，高频 30 + 低频 30）

样本机器可读文件：`runs/2026-12-03-lemma-map-v2/spotcheck.json`。高频池为频率前 500 取 30；低频池为最低频（freq = 4，池大小 2,528）取 30。判定分四档：**正确** / **合理**（封闭类或专有名词自词头可接受）/ **可接受但有瑕疵** / **存疑或错误**。

### 4.1 高频样本（30）

| # | surface | freq | lemma | form | source | 判定 | 备注 |
|---:|---|---:|---|---|---|---|---|
| 1 | you | 75,390 | you | base | identity | 合理 | 人称代词，封闭类，自词头正确 |
| 2 | his | 75,271 | his | base | identity | 合理 | 物主代词 |
| 3 | had | 68,580 | have | irregular-past | auxiliary | 正确 | 助动词屈折附着 |
| 4 | as | 62,174 | as | base | oracle | 正确 | — |
| 5 | an | 20,622 | an | base | identity | 合理 | 冠词 |
| 6 | one | 19,706 | one | base | oracle | 正确 | — |
| 7 | who | 17,221 | who | base | identity | 合理 | 关系代词 |
| 8 | mrs | 15,599 | mrs | base | identity | 合理 | 头衔缩写，封闭类 |
| 9 | know | 12,532 | know | base | oracle | 正确 | — |
| 10 | again | 8,943 | again | base | oracle | 正确 | — |
| 11 | down | 7,639 | down | base | oracle | 正确 | — |
| 12 | upon | 7,530 | upon | base | identity | 合理 | 介词 |
| 13 | lady | 7,244 | lady | base | oracle | 正确 | — |
| 14 | great | 6,721 | great | base | oracle | 正确 | — |
| 15 | still | 5,801 | still | base | oracle | 正确 | — |
| 16 | having | 3,845 | have | ing | auxiliary | 正确 | — |
| 17 | friend | 3,840 | friend | base | oracle | 正确 | — |
| 18 | can't | 2,916 | can't | base | identity | 存疑 | 缩约词，未分解为 can + not |
| 19 | i'll | 2,640 | i'll | base | identity | 存疑 | 缩约词，未分解 |
| 20 | whether | 2,575 | whether | base | identity | 合理 | 连词 |
| 21 | whole | 2,364 | whole | base | oracle | 正确 | — |
| 22 | least | 2,315 | less | est | oracle | 正确 | 不规则比较级家族 |
| 23 | else | 2,163 | else | base | oracle | 正确 | — |
| 24 | often | 2,141 | often | base | oracle | 正确 | — |
| 25 | children | 1,980 | child | s | oracle | 可接受但有瑕疵 | 不规则复数被粗粒度归入 s 类（九类 taxonomy 限制） |
| 26 | there's | 1,901 | there | 's | possessive | 存疑 | there + is 虚词黏着，被误标所有格 |
| 27 | nature | 1,876 | nature | base | oracle | 正确 | — |
| 28 | jane | 1,823 | jane | base | identity | 可接受但有瑕疵 | 专有名词未被守卫捕获；自词头无害 |
| 29 | daughter | 1,791 | daughter | base | oracle | 正确 | — |
| 30 | change | 1,500 | change | base | oracle | 正确 | — |

高频小结：正确/合理 25；存疑 3（can't、i'll、there's）；可接受瑕疵 2（children 不规则复数归入 s 类、jane 专有名词守卫漏标）。

### 4.2 低频样本（30，freq = 4）

| # | surface | lemma | form | source | 判定 | 备注 |
|---:|---|---|---|---|---|---|
| 1 | adage | adage | base | oracle | 正确 | — |
| 2 | bridegrooms | bridegroom | s | oracle | 正确 | — |
| 3 | clownish | clownish | base | oracle | 正确 | 派生形容词自词头 |
| 4 | cribb's | cribb's | base | proper-noun | 合理 | 专有所有格，词头未单列 |
| 5 | cromwell's | cromwell's | base | proper-noun | 合理 | 同上 |
| 6 | crucifix | crucifix | base | oracle | 正确 | — |
| 7 | deteriorating | deteriorating | base | identity | **错误** | 应为 deteriorate + ing |
| 8 | docketed | docketed | base | identity | 存疑 | 词头 docket/dock 未在词表，规则未回收 |
| 9 | dorothea | dorothea | base | identity | 合理 | 人名 |
| 10 | entrench | entrench | base | oracle | 正确 | — |
| 11 | gowned | gown | ed | oracle | 可接受但有瑕疵 | 名转动形容词 |
| 12 | harangues | harangue | s | oracle | 正确 | — |
| 13 | harmed | harm | ed | oracle | 正确 | — |
| 14 | loco | loco | base | oracle | 正确 | 借词/形容词 |
| 15 | obituary | obituary | base | oracle | 正确 | — |
| 16 | objectless | objectless | base | oracle | 正确 | 派生形容词 |
| 17 | patterned | pattern | ed | oracle | 正确 | — |
| 18 | paulina | paulina | base | proper-noun | 合理 | 人名 |
| 19 | reservoir | reservoir | base | oracle | 正确 | — |
| 20 | selections | selection | s | oracle | 正确 | — |
| 21 | separates | separate | s | oracle | 正确 | — |
| 22 | sparely | sparely | base | oracle | 正确 | -ly 派生词保留自词头，符合 v3 口径 |
| 23 | stinting | stint | ing | oracle | 正确 | — |
| 24 | subserviency | subserviency | base | identity | 合理 | 抽象名词，oracle 缺读，自词头可接受 |
| 25 | tantalized | tantalized | base | identity | **错误** | 应为 tantalize + ed |
| 26 | tweed | tweed | base | oracle | 正确 | — |
| 27 | unevenness | unevenness | base | oracle | 正确 | 派生名词 |
| 28 | waif | waif | base | identity | 合理 | 名词 oracle 缺读，自词头可接受 |
| 29 | windus | windus | base | identity | 存疑 | 疑似 OCR 讹变/姓氏，无法解析 |
| 30 | wrangler | wrangler | base | identity | **错误** | 应为 wrangle + er |

低频小结：正确/合理 25；明确错误 3（deteriorating、tantalized、wrangler）；存疑 2（docketed、windus）。

### 4.3 分类问题实例（每类 3 例，均为实跑映射）

#### （1）不规则动词

- 链接正确：`went → go`（irregular-past，6,598）、`said → say`（32,634）、`made → make`（9,387）；抽查 42 个常见不规则过去式/分词（taken、seen、gone、been、known、begun、spoken、written、given、fallen、felt、found、left、rose、shot、fell、lay、rode、ate、drank、sang、swam、ran、bought、brought、thought、caught、taught、fought、sold、told、stood、understood、spoke、broke、wore、chose、forgot、stole、froze 等）**全部链接正确**。
- 残留结构限制（非误链）：`beat → beat`、`split → split`、`spread → spread` 等同形零变化动词，过去式读法在粗粒度九类中无槽位，保留 base。

#### （2）复数

- 漏链（词头在词表内未回收）：`reflections → reflections`（应 reflection，125）、`trunks → trunks`（应 trunk，64）、`frocks → frocks`（应 frock，51）；同类还有 `occurrences`、`dares`、`scoundrels`。
- 注意：大量 -s 退化实为姓氏（charles、james、morris、barnes）或代词（yours、themselves），并非漏链复数，不能计入复数错误。

#### （3）大小写变体

- **不适用**：分词器全部转小写，词表内大写类型为 0，无大小写变体可分析。
- 连带影响：人名被小写后靠大小写比例守卫识别，少数漏网（`jane`、`dorothea`、`esther`、`rochester`）；自词头处理无害，但未归入专有名词基类。

#### （4）所有格

- 正确附着（826 个名词所有格）：`father's → father`（1,320）、`mother's → mother`（963）、`man's → man`（878）。
- 黏着语素误标：`it's → it`（3,538）、`that's → that`（1,960）、`there's → there`（1,901）；共 10 个 be 动词黏着被标成所有格。
- 词头未单列而整体保留（21 个 possessive-identity）：`lincoln's → lincoln's`（37）、`fisherman's → fisherman's`（9）、`diddulph's → diddulph's`（81）。

#### （5）缩写 / 缩约

- n't 整体保留：`don't → don't`（8,342）、`can't → can't`（2,916）、`won't → won't`（1,768）。
- 黏着缩约整体保留：`i'm → i'm`（2,911）、`i'll → i'll`（2,640）、`you're → you're`（913）。
- 头衔缩写自词头：`mr → mr`、`mrs → mrs`、`dr → dr`、`st → st`。

### 4.4 系统性影响面

- 退化 4,523 类型中，`bare/other` 2,358 类型 / 2,090,492 token 主要是高频功能词（the、and、of、a、he、she、it、you、his、with、for…），自词头本就是正确答案；这部分不应算作形态建模失败。
- 真正漏回收的屈折形式集中在 -s 734、-ed/-d 622、-er 178、-ing 161、-est 27 等桶；其中相当一部分是假后缀（another、whether、neither、whatever、something、anything、everything、during、towards 及姓氏）。
- 粗略上界：剥离词头后词头仍在词表内的可疑漏链约 **292 类型**（-s 177 + -ed 46 + -er 37 + -ing 26 + -est 6）；该数字为规则剥离估计、含误判，仅作量级参考，不作为覆盖率分子。

## 5. 对第三条柱（lemma×form 双表）的影响结论

### 5.1 是否足以支撑双表实验

**结论：足以跑通双表基线实验，但不足以宣称形态建模覆盖退化切片。**

支撑条件（均已实跑满足）：

1. **每个词类型都有确定 lemma_id**：28,010 个词类型全部入表，无未分配 surface；非词 171 个已隔离出 lemma 头。
2. **lemma 头规模固定**：18,900 个 lemma，id 稠密 0..18,899，可直接对齐嵌入/输出层。
3. **真实家族链接可用**：9,341 个类型 lemma ≠ surface，覆盖 s/ed/ing/'s/irregular-past/est/er 七个屈折类；5,418 个 lemma 聚合了 ≥2 个 surface，多对一压缩关系明确。
4. **产物可直接消费**：`surface_to_lemma.json` 提供 `surface_id → lemma_id`、`lemma_itos`、`forms`、`sources` 与非词桶；schema 见运行目录 `README.md`。
5. **可复现**：双跑字节一致；词表与 manifest 摘要已记录在案。

### 5.2 已知缺口（双表实验需在局限中写明）

1. **缩约词未分解**：182 个 contraction 类型（don't、i'm、i'll、you're…）整体自词头，未拆成助动词 + 否定/黏着语素；高频 n't 形式 token 量不小（don't 8,342）。
2. **规则词缀漏链回收有限**：约 292 类型量级的可疑规则复数/过去式/-ing/-er/-est 未挂到在词词头（见 4.4）；比较级/最高级漏链如 `older → older`、`oldest → oldest`、`farther → farther`、`furthest → furthest`、`truest → truest`。
3. **专有名词守卫召回不全**：少数小写化人名漏过大小写比例守卫，落到 identity 而非 proper-noun 基类。
4. **黏着语素与所有格混淆**：10 个 be 动词黏着（it's/that's/there's…）被标为所有格；21 个词头未单列的所有格整体保留。
5. **粗粒度 taxonomy 限制**：不规则复数（children→child）归入 s 类；同形零变化动词过去式无槽位；`are`/`am` 等现在时非三单形式保留 base；`ly` 类在本口径下为空。

### 5.3 建议

- 双表实验先用本映射跑 tied + lemma×form 基线；退化 slice 作为已知局限记录，评估时把功能词自词头与真正漏链分开报告。
- 若实验显示 lemma 头收益主要来自高频功能词、屈折家族贡献有限，再按 5.2 的缺口顺序补：缩约分解 → 规则词缀回收 → 专有名词召回；不建议在基线跑通前扩大词典工程。

## 6. 产物清单

| 路径 | 内容 |
|---|---|
| `runs/2026-12-03-lemma-map-v2/surface_to_lemma.json` | 映射主产物（schema 见该目录 README.md） |
| `runs/2026-12-03-lemma-map-v2/coverage.json` | 全部覆盖率统计、簇分布、确定性记录 |
| `runs/2026-12-03-lemma-map-v2/spotcheck.json` | 30 高频 + 30 低频抽查样本 |
| `runs/2026-12-03-lemma-map-v2/README.md` | 产物 schema 与消费方式 |
| `code/tools/build_lemma_map_v2.py` | 构建工具（本任务新增） |
| `code/tests/test_lemma_map_v2.py` | 产物一致性回归测试（本任务新增） |

回归状态：`test_lexicon_v3.py`（20 例）与 `test_lemma_map_v2.py`（7 例）全部通过；`build_lexicon_table_v3.py` 未改默认行为，`lexicon_v3.py` 仅新增可选参数 `surface_freq`（默认 None，旧路径不变）。
