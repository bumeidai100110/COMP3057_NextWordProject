# LEMMA_MAP_V4_COVERAGE — v4 映射修复（可屈折词 token 失效率）覆盖率与准入判定

> 运行目录：`runs/2026-12-04-lemma-map-v4/`
> 基线目录：`runs/2026-12-04-lemma-map-v3/`（冻结只读，未回改）；v2、v3-r2 目录原样保留。
> 构建工具：`code/tools/build_lemma_map_v4.py`；领域规则：`code/nwlm/lexicon_v4.py`；测试：`code/tests/test_lemma_map_v4.py`。
> 输入词表：`data/corpus/vocab_mf4.json`（V = 28,181，min_freq = 4，corpus_tokens = 8,261,242，词 token 总数 6,854,206，38 本书）。
>
> **柱三状态：`parked_by_user`。** 映射表已就绪，但 lemma×form 双表头不开臂、不入队、不占 GPU；本报告只交付映射与度量。

## 1. 尺子（动手前写死）

### 1.1 新尺子（准入判定使用）

| 项 | 定义 |
|---|---|
| 分子 | **可屈折词**中未映射、退化 identity（`source == identity`，仲裁器未能链接词头）的 token 数 |
| 分母 | 语料中**可屈折词** token 总数 |
| 准入门限 | 分子 / 分母 ≤ **0.0200** |

已接纳的词头（oracle 词头、auxiliary / contraction / v4-rule 链接、专名词头、`plural-only` / `ed-adjective` / `noun-dominant` 等显式裁决类）即使 `lemma == surface` 也不是失败：那是已裁决的词头，不是未解决的退化。

### 1.2 三类排除（不计入分子，也不计入分母）

| 排除类 | 理由 | 类型 | token |
|---|---|---:|---:|
| `closed_function_word` | 封闭功能词（冠词 / 代词 / 限定词 / 介词 / 连词 / 敬称 / 感叹词）：identity 即正确词头，词表内未观察到屈折家族 | 186 | 3,219,859 |
| `fragment` | 单字母碎片 + 精选方言 / OCR / 法语双字母残片，词表内无可用词头 | 107 | 16,118 |
| `numeral` | 基数 / 序数 / 月份 / 星期词，本语料无能产屈折范式 | 46 | 37,631 |
| `proper_noun` | 纯专名（Stage-1 收集器 + 低阈值大写补扫，并集）；**仅保留词表内无任何屈折变体的名字**，证据来源逐条标注 | 3,403 | 171,061 |
| `non_word` | 标点 / 数字 / 罗马数字 / 特殊 token，Stage-1 已排除出词头 | — | — |
| 排除合计 | | 3,742 | 3,444,669 |

### 1.3 留在分母内的族

`be / have / do` 三族：只有**基形** `be` / `have` / `do` 保持 identity 并不计入失败（`aux_family_kept`，3 型 / 106,634 token，仍在分母内）。其余供给式成员（`is / was / were / been / being / has / had / having / does / did / done / doing`，以及本轮新链接的 `am / are`）全部链接到词头并留在分母内。

情态动词不再整类排除：`would→will`、`could→can`、`should→shall`、`might→may` 显式链接；`can / will / may / shall / must / ought` 保持 identity 但**留在分母内**，逐条理由写入 `excluded_audit.json → modal_identity`。

### 1.4 旧尺子（仅作对照，标 `superseded`）

旧口径以全语料词 token / 全语料 token 为分母，把正确保留自词头的封闭功能词也算作退化，份额虚高，**不得用于新的准入判定**。两个口径必须并列报告，只报一个都会误导。

## 2. 两个分母并列（本跑实读 `coverage.json`）

### 2.1 新尺子（可屈折词分母）

| 指标 | 数值 |
|---|---:|
| 可屈折词 token 总数（分母） | 3,409,537 |
| 失败 token（分子，未解决 identity 残余） | 75,109 |
| 失败类型 | 2,676 |
| **可屈折词 token 失效率** | **0.0220** |
| 门限 | 0.0200 |
| **准入判定** | **未通过（passed = false）** |

> 超门限 0.0020（约 6,911 token）。按要求未改动口径、未新增排除类凑数；缺口按后缀列在第 4 节，交操作员决定下一步。

### 2.2 旧尺子（全词 token / 全语料分母，`superseded`）

| 指标 | v2 基线 | v3 冻结基线 | v4 本跑 |
|---|---:|---:|---:|
| 退化 token | 2,539,168 | 2,488,071 | 2,460,699 |
| 退化 / 词 token（6,854,206） | 0.3705 | 0.3630 | 0.3590 |
| 退化 / corpus（8,261,242） | 0.3074 | 0.3012 | 0.2979 |

> 上一版 v4 临时口径（误把真退化移出分子）的旧尺子数字 0.3627（词 token）/ 0.3009（corpus）同样标 `superseded` 保留，不再用于对照。

> v2 / v3 旧值原样保留于 [LEMMA_MAP_V3_COVERAGE.md](./LEMMA_MAP_V3_COVERAGE.md) 与 [LEMMA_MAP_V2_COVERAGE.md](./LEMMA_MAP_V2_COVERAGE.md)，未回改。

## 3. 本轮裁决与回收

### 3.1 从排除中放回分母的内容

| 组 | 类型 | token | 处置 |
|---|---:|---:|---|
| `am / are` → `be`（`be_suppletive`） | 2 | 25,151 | 链接到 `be`，不再藏在 aux-kept |
| 情态预过去式（`modal_link`） | 4 | 67,723 | `would→will`、`could→can`、`should→shall`、`might→may` |
| 情态基形 / 缺陷情态（`modal_identity`） | 6 | 52,801 | 留 identity，留在分母，逐条理由入审计 |
| 有词表变体的普通名词（专名收紧后放回） | 385 | 84,077 | 回到分母；词头 identity 为正确单数，不计失败 |

### 3.2 规则命中（清单已导出 `rule_hits.json`）

| 规则标签 | 类型 | token | 裁决依据 |
|---|---:|---:|---|
| `be_suppletive` | 2 | 25,151 | `am` / `are` → `be`，与 `is` / `was` / `been` / `being` 同族 |
| `modal_link` | 4 | 67,723 | 情态预过去式 → 现在式词头 |
| `dialect-contraction` | 54 | 839 | 方言 / 古体缩约，词头须为已证 Stage-1 表面 |
| `irregular-supplemental` | 2 | 405 | farther/furthest → far |
| `ed_regular` | 24 | 322 | 词干 Oracle 含 VERB 阅读 |
| `er_agentive_noun` | 6 | 234 | 词干含 VERB 阅读的施事名词 |
| `ing_participle` | 23 | 230 | 仅当词干含 VERB 阅读 |
| `est_regular` | 2 | 10 | 词干含 ADJ/ADV 阅读 |
| `ly_adverb` | 16 | 181 | 词干含 ADJ 阅读 |
| `s_regular` | 0 | 0 | 残余 `-s` 为未标专名或低频词干，规则零回收 |

### 3.3 歧义裁决（写死规则，可导出清单）

* **`-er`（worker 施事名词 vs faster 比较级同形）**：词干 Oracle 含 ADJ/ADV → `er_comparative`；含 VERB → `er_agentive_noun`；名词-only、词典缺读或未证词干 → 保守留 identity。
* **`-ing`（动名词 / 分词 vs 词干本身以 -ing 结尾）**：仅当词干含 VERB 阅读才收为 `ing_participle`；名词性 -ing 词留 identity。
* 每条规则命中的 surface / lemma / form / token 都落在 `rule_hits.json`。

## 4. 七个残余桶：修前 / 修后逐桶对照

修前 = v3 遗留 identity 表面按后缀分桶；修后 = 新尺子下仍计入失败的可屈折词残余。类型 / token 双列。

| 桶 | 修前类型 | 修前 token | 修后类型 | 修后 token | 规则回收类型 | 规则回收 token | 排除类型 | 排除 token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `-ed / -d` | 559 | 231,050 | 492 | 9,101 | 27 | 58,273 | 43 | 221,627 |
| `-er` | 116 | 109,668 | 67 | 2,789 | 7 | 607 | 42 | 106,272 |
| `-s` | 530 | 42,584 | 413 | 6,041 | 0 | 0 | 117 | 36,543 |
| `-ing` | 129 | 12,712 | 101 | 801 | 23 | 230 | 5 | 11,681 |
| 残余缩约 | 111 | 2,407 | 51 | 1,389 | 54 | 839 | 6 | 179 |
| `-ly` | 47 | 1,134 | 23 | 209 | 16 | 181 | 8 | 744 |
| `-est` | 7 | 435 | 3 | 93 | 3 | 42 | 1 | 300 |
| 裸形 / 其他 | 2,357 | 2,088,081 | 1,526 | 54,686 | 3 | 34,923 | 829 | 2,008,244 |

> 桶表按表面后缀归桶；`am/are`（裸形）与 `would/could/should/might`（尾 -d/-ed）的规则回收在表面后缀桶里有跨桶归并，权威规则归属以 `rule_hits.json` 为准。残余压力：裸形 / 其他 54,686 token 最大，其次 `-ed` 9,101、`-s` 6,041、`-er` 2,789；`-est`（93）、`-ly`（209）、`-ing`（801）基本清空。

## 5. 分母审计表（`excluded_audit.json`）

每个被排除类型逐条记录：surface、tokens、lemma、所属类、是否 identity、词表内变体（形式 / 表面 / 是否同词头 / 变体来源）、判定理由。构建期硬断言：

* 保留为 `proper_noun` 且仍有词表内变体 → **fail 构建**；
* `aux_family_kept` 中出现非基形成员 → **fail 构建**。

| 排除类 | 类型 | token | 其中 identity token | 有词表变体类型 | 有词表变体 token | 同词头屈折证据类型 / token | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| `aux_family_kept` | 3 | 106,634 | 106,634 | 3 | 106,634 | 2 / 57,572 | 仅 `be` / `have` / `do` 基形；`have→having`、`do→does/doing` 是同族成员，基形保留属设计内例外 |
| `closed_function_word` | 186 | 3,219,859 | 3,200,564 | 45 | 1,944,725 | 15 / 112,191 | 变体多为同形异义的另一词类（`miss/like/round/near/while/except` 的动词义、`few/near` 的比较级义、`mine` 的名词义、`one/other/nothing/nobody` 的复数）；封闭类 reading 保留，异义变体不构成该表面的屈折退化 |
| `fragment` | 107 | 16,118 | 16,118 | 45 | 10,211 | 0 / 0 | 变体为巧合拼写重叠，无同词头屈折证据 |
| `numeral` | 46 | 37,631 | 37,631 | 17 | 16,169 | 5 / 4,437 | `second/march` 动词义、`hundred/thousand/third` 数量名词复数；数词 reading 保留 |
| `proper_noun` | 3,403 | 171,061 | 147,125 | **0** | **0** | **0 / 0** | 有变体的普通名词已全部放回分母，保留者均为词表内无变体的名字 |

> 已知标签噪声（映射本身正确，留待下一轮专名 / 同形异义清理）：敬称集合把小写动词 `miss` 一并扫入封闭类；`i'll`、`wrangler` 等缩约 / 施事词带了专名标签。

## 6. 抽检（固定种子 42，高频 30 + 低频 30，共 60 例）

* 样本：`spotcheck.json`，逐行 `surface → v3_lemma → v4_lemma`、form、source、排除标签；复核结论回写 `review` / `review_note`。
* 样本构成：oracle 34、identity 16、contraction 3、proper-noun 3、auxiliary 2、rule-fallback 2。
* 人工复核：**errors = 0，doubtful = 1**。

| 复核结果 | 计数 | 说明 |
|---|---:|---|
| 正确（ok） | 59 | 映射或排除标签可接受 |
| 存疑（doubtful） | 1 | `dorothea`：漏标专名，补扫大写比阈值未命中；保守留 identity，待专名词表 |
| 错误（errors） | 0 | — |

## 7. 残余缺口与原因

修后 75,109 token / 2,676 类型计入失败，按成因归类：

1. **未被收集器阈值命中的姓氏 / 地名**：大写比低于 0.3 或计数 < 2（抽检存疑例 `dorothea`）。
2. **词干低于 min_freq = 4**：真分词 / 副词的词头在词表内未达入词频率，守卫要求词干为已证 Stage-1 表面。
3. **方言 / OCR / 法语碎片**：无可用词头，归入 `fragment` 或保守留 identity。
4. **`ain't` 一类 be / have 真歧义**：粗 taxonomy 无槽位，保守不裁决。
5. **词干未被词典 Oracle 收录**：三态守卫下缺读词干不臆造链接。
6. **封闭 / 数词同形异义未做义项切分**：`miss`、`second` 等动词 / 名词义仍随封闭 reading 保留，属下一轮义项仲裁范围。

距门限缺口：75,109 − 0.0200 × 3,409,537 ≈ **6,918 token**；主要堆在裸形 / 其他与 `-s`、`-ed` 桶。

## 8. 确定性与产物

* 双跑字节一致：两次构建 map payload sha256 相同（`coverage.json → determinism`，`byte_identical = true`）。
* 已正确条目不被改动：builder 的 `_recover` 内有回归断言，非 identity 的 v3 条目 lemma 不得变化；测试 `test_already_admitted_mappings_are_never_changed` 覆盖。
* 幂等：同一输入重复构建结果一致（测试 `test_recovery_is_idempotent`）。

| 文件 | 内容 |
|---|---|
| `surface_to_lemma.json` | surface_id → lemma_id，head、form/source/decomp/rule label |
| `coverage.json` | 双分母计数、桶修复表、规则回收、门限、确定性、抽检元数据 |
| `spotcheck.json` | 固定种子 60 例，v3 → v4 lemma 逐条对照与复核标注 |
| `closure_exclusions.json` | 排除类理由、逐条 surface / token、专名证据来源 |
| `rule_hits.json` | 按规则标签列命中 surface / lemma / form / token |
| `excluded_audit.json` | 每个排除类型的变体证据、identity 标记、理由；情态 identity 理由 |
| `README.md` | 本运行的规则包、裁决依据、覆盖率与确定性说明 |

## 9. 边界与未触动范围

* 只改动：`code/nwlm/lexicon_v4.py`、`code/tools/build_lemma_map_v4.py`、`code/tests/test_lemma_map_v4.py`、本报告、v4 run 目录。
* 未触动：`models.py` / `config.py` / `train.py` / `data.py` / `evaluation.py`（另一控制面 Agent 收尾中）；GPU；`runs/2026-12-03-corpus-v2/`（seed43 在训，heartbeat / log 未动未 kill）；`state/training_queue.json`。未 commit、未 push。
* v2 / v3 / v3-r2 运行目录原样保留，v4 不覆盖任一旧表。
