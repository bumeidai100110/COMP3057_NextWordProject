# 5-gram Kneser-Ney 基线对照小节（KenLM）

## 1. 结论速览（verdict）

- **KenLM 已在本机编译成功并完成全部评测，未降级到纯 Python 实现。**
- 编译产物位置：`D:\Desktop\作业\C++\build\kenlm\bin\lmplz.exe`、`D:\Desktop\作业\C++\build\kenlm\bin\query.exe`；CMake 3.27.9、Boost 1.80.0 源码、KenLM 源码均在 `D:\Desktop\作业\C++` 下，未污染系统盘与系统 Python。安装/编译的真实过程、失败尝试与修复见同目录 `install_log.txt`。
- 工具单命令可复现：`python code/tools/kn_baseline.py --books 8 --split test_id --history 32 --out <json>`；全量 sweep：`python code/tools/kn_baseline.py --sweep`。
- 一句话结论：在同词表、同切分、同目标口径下，5-gram KN 仍明显弱于现有 LSTM（ppl 为 LSTM 的 **1.8329–3.1451 倍**）；加入 20 本额外书后 KN 两个 split 均改善，但增益幅度小于 LSTM。

## 2. 口径对照（KN 与 LSTM 并排）

| 口径项 | LSTM（现有受保护实现） | KN 基线（本次） |
|---|---|---|
| 词表 | 10,624（min_freq=3），由 `prepare_data(cfg)` 重建 | 同一 `prepare_data` 重建，`Vocabulary.itos` 同序 |
| 数据切分 | 80/20 train-val-test，段来自同一批书 | 同一套 segments 与 train/val/test 划分 |
| 目标集 | `word_target`，排除 `punctuation_ids(vocab)` 的标点目标 | 同一排除规则，同一目标位置 |
| 目标样本数 n | test_id 102,174；test_ood 270,385 | 102,174 / 270,385，完全一致 |
| 目标位置 | `start ∈ range(len−32)`，`target = ids[start+32]` | 完全相同的位置枚举 |
| 上下文形态 | 固定 32-token 窗口，前向跑网络，隐状态跨位置传递 | token 历史流；主口径取目标前最近 32 个 token，对照口径取最近 4 个；无跨位置网络状态 |
| OOV 处理 | 映射到 `<unk>`（id=1），不丢弃 | 同口径；查询行把 `<unk>` 字面交给 KenLM 走 OOV 回退，不删除样本 |
| 概率单位 | nats（自然对数） | `query` 输出 log10，乘 `ln(10)` 转 nats |
| 区间估计 | bootstrap 1000 次，seed 20261127，2.5/97.5 百分位 | 同一 bootstrap 口径，与 `code/tools/bootstrap_delta.py` 一致 |

**可比性与边界差异说明。** KN 不是 32 窗口前向网络：它对每个目标位置独立打分，输入是该位置之前的 token 序列。为与 LSTM 对齐，主口径把历史限制为**目标前最近 32 个 token**（覆盖与 LSTM 窗口同一批词），对照口径取最近 4 个。两类模型的固有差异无法消除：LSTM 在窗口内做注意力式的压缩编码，并通过隐状态携带跨位置记忆；KN 只按 n-gram 回退插值给出局部条件概率，没有网络状态。边界上，LSTM 窗口以段首 `start` 对齐；KN 每个目标单独成行，KenLM 在行首自动补 `<s>`；由于目标从 index 32 起、段首前 32 个词内不产生目标，两侧没有段首截断差异。

## 3. 关键数字（word_target ppl，4 位小数；主口径 history=32）

| 臂 | split | n | KN ppl | bootstrap 95% 区间 | 目标 OOV n | 目标 OOV 率 | split 级 OOV 率 |
|---|---|---:|---:|---|---:|---:|---:|
| KN-8books | test_id | 102,174 | 225.1092 | [219.9881, 229.7408] | 2,029 | 0.0199 | 0.0165 |
| KN-8books | test_ood | 270,385 | 316.8526 | [312.6318, 320.9383] | 14,706 | 0.0544 | 0.0452 |
| KN-28books | test_id | 102,174 | 211.2233 | [206.2972, 215.7528] | 2,029 | 0.0199 | 0.0165 |
| KN-28books | test_ood | 270,385 | 267.1334 | [263.4472, 270.8370] | 14,706 | 0.0544 | 0.0452 |

**history=4 对照口径：** 四个组合的 ppl、区间、n、OOV 与 history=32 **完全相同**。原因：5-gram 模型实际只用到最近 4 个上下文词（5-gram 条件概率 `P(w | w_{i-4}…w_{i-1})`），更远的 28 个词不进入任何 n-gram 回退层；且目标统一从 index 32 起，段首边界在两种历史长度下没有差异。表中 h4 与 h32 同值是模型阶数与位置口径决定的预期结果，不是测量错误。上下文 OOV 计数随历史长度变化（ID：h32 44,284 / h4 7,680；OOD：h32 239,378 / h4 54,954），仅作明细记录。

## 4. 阶梯对比：unigram / bigram / 5-gram KN / LSTM（history=32 主口径）

| 臂 | split | unigram ppl | bigram ppl | KN 5-gram ppl | LSTM ppl | KN − LSTM（ppl） | KN / LSTM |
|---|---|---:|---:|---:|---:|---:|---:|
| KN-8books | test_id | 735.7335 | 279.6832 | 225.1092 | 122.8137 | +102.2955 | 1.8329 |
| KN-8books | test_ood | 616.3123 | 262.4537 | 316.8526 | 132.1327 | +184.7199 | 2.3980 |
| KN-28books | test_id | 787.5681 | 281.2393 | 211.2233 | 100.5940 | +110.6293 | 2.0998 |
| KN-28books | test_ood | 576.3113 | 218.0338 | 267.1334 | 84.9374 | +182.1960 | 3.1451 |

**解读：**

- **ID 上阶梯方向正常：** unigram > bigram > KN 5-gram，加入高阶 n-gram 单调改善。
- **OOD 上 5-gram 反超不过 bigram：** 8 本臂 OOD KN 316.8526 高于 bigram 262.4537；28 本臂 OOD KN 267.1334 高于 bigram 218.0338。小语料下 5-gram 对训练搭配过度适配，泛化到 OOD 时被高阶稀疏回退拖累。
- **KN 对 LSTM 的差距在 OOD 上更大：** 8 本臂 ID 差距 +102.2955、OOD +184.7199；28 本臂 ID +110.6293、OOD +182.1960。OOD 上 KN/LSTM 倍数（2.3980、3.1451）高于 ID（1.8329、2.0998）。
- **加 20 本书的增益对比：** KN 从 8 本到 28 本，ID ppl 225.1092→211.2233（−6.1685%），OOD 316.8526→267.1334（−15.6916%）；同期 LSTM ID 122.8137→100.5940（−18.0922%），OOD 132.1327→84.9374（−35.7181%）。数据扩充对 KN 的改善幅度小于 LSTM。
- **ID/OOD 泛化方向：** OOD 与 ID 的 ppl 比值，KN-8 为 1.4076、KN-28 为 1.2647；LSTM-8 为 1.0759，LSTM-28 为 0.8444（28 本臂 LSTM 的 OOD 反优于 ID）。KN 两个臂都是 OOD 差于 ID，泛化方向上不及 28 本臂 LSTM。

## 5. 资源代价与产物

| 阶段 | 臂 | CPU 分钟 | wall 分钟 | 峰值 RSS | 模型文件 | 训练 token 数 |
|---|---|---:|---:|---:|---:|---:|
| lmplz 训练 | KN-8books | 0.1070 | 0.5614 | 77.62 MB | ARPA 101,043,610 B（96.36 MiB） | 983,219 |
| lmplz 训练 | KN-28books | 0.3211 | 0.7953 | 256.24 MB | ARPA 380,902,679 B（363.26 MiB） | 4,512,115 |
| query 打分 | KN-8books | 0.0138–0.0464 | 0.0170–0.0408 | ≈65.9 MB | — | — |
| query 打分 | KN-28books | 0.0542–0.1289 | 0.0570–0.1190 | ≈227.7 MB | — | — |

- 训练命令（`lmplz -o 5 --text <train.txt> --arpa <model.arpa> -S 256M -T <tmp> --discount_fallback 0.5 1 1.5 --skip_symbols`）与打分命令（`query -n -v word <model.arpa>`）逐条记录在 `kn_metrics.json` 的 `train.command` / `score_command` 字段。
- 新代码仅 `code/tools/kn_baseline.py` 一个文件；未改动任何受保护的源码、run 目录、`data\`、`report\`、`state\`。
- **CPU 时间口径缺口：** Windows 下子进程退出后 psutil 无法再读取其 `cpu_times()`，`cpu_minutes` 来自进程存活期轮询快照；快速结束的子进程快照可能偏短，**耗时以 `wall_minutes` 为准**。lmplz/query 基本单线程，wall 分钟可作为 CPU 分钟的接近上界。详见 `install_log.txt` §7。

## 6. 降级路径与未实测项

- 工具内内置纯 Python `PyModifiedKN`（modified Kneser-Ney 回退插值、Goodman 折扣估计、续现计数、`<s>`/`</s>` 处理），可经 `--engine python` 触发；**本次 KenLM 成功，该路径未实际执行**，故不报告其 CPU 时间、内存与 ppl（无实测数据）。
- 若未来 KenLM 不可用而走纯 Python 降级：打分复杂度为 Python 级的 O(history × vocab)，5-gram 精确回退可实现，但 32 词历史下速度与内存代价会显著高于 C++ 版；两种实现的口径差异在于 KenLM 用 C++ 侧后缀阵列与截断回退，纯 Python 版在内存中直接建 n-gram 计数表。上述为结构性差异说明，非本次实测结论。

## 7. 纪律与偏离记录

- 未训练任何神经网络；未 commit、未 push；未运行 `agentops.py lock`；未使用 `--force-set`。
- 新增 C++ 依赖全部位于 `D:\Desktop\作业\C++`；复用了机器上既有的 `C:\TDM-GCC-64`（TDM-GCC 10.3.0），未向其写入内容；pip 零安装，系统 Python 环境未被改动。
- `query.exe` 在 stdin EOF 处以退出码 1（Windows error 109，broken pipe）结束，属良性：逐词分数在 EOF 前已全部吐出，解析器不要求退出码 0；该退出码已在 `kn_metrics.json` 中如实记录。
- 外部 KenLM 副本 `D:\Desktop\作业\C++\kenlm\CMakeLists.txt` 打过静态链接补丁（`Boost_USE_STATIC_LIBS ON`、去掉 `BOOST_*_DYN_LINK`）；COMP3057 仓库内受保护文件零改动。
