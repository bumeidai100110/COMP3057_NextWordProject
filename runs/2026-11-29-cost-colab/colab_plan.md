# Q6 Google Colab 免费算力可行性方案

> 适用对象：COMP3057 语言模型仓库（纯词级 LSTM，5.90M 参数，vocab 10,624，context 32，batch 128）。
> 纪律：本方案只做规划与代价估算，不在 Colab 上跑不可复现的关键结论；不替用户登录任何账号。
> 数字口径：实测值来自本机 20 本臂 retry6；推算值均标注依据与不确定性。

## 1. 免费层现状（截至 2026-11）

| 项目 | 免费层现状 | 证据等级与出处 |
| --- | --- | --- |
| 加速器 | 空闲时通常分配 NVIDIA T4 16 GB；高峰期可能只拿到 CPU-only 运行时；L4/A100/H100 等需付费额度 | 社区观测 2026-11：freakyjolly.com（2026-11）；官方产品页只写 "Free Compute Access"，未承诺具体卡型 |
| 会话时长 | 单次会话上限约 12 h，实际常更短；付费档才有最长 24 h 后台执行 | 官方产品页 colab.google/products（24 h background execution 列在 Pro/Pro+）；12 h 为社区观测值 |
| 空闲断开 | 空闲约 90 min 弹出 "Are you still there?" 并断开；**官方未公开确切阈值**，以下为社区观测值 | 社区观测：freakyjolly.com（2026-11）；HF Colab handbook 说明断开后运行时被回收 |
| 每周/每日额度 | 官方不公布固定额度；重度使用会被临时限制 GPU 运行时，常见 12–24 h 甚至更久，提示 "You cannot currently connect to a GPU due to usage limits" | 官方未公开；社区观测：freakyjolly.com（2026-11） |
| 状态持久性 | 运行时磁盘在会话结束/断开后清空；必须把产物写回 Google Drive；免费层不支持 SSH、远程桌面、Web UI 隧道 | 社区观测：freakyjolly.com（2026-11）；HF handbook |
| T4 规格 | Turing，2,560 CUDA 核，16 GB GDDR6，FP32 8.1 TFLOPS，FP16 65 TFLOPS，显存带宽 320 GB/s，70 W，无 BF16 | 官方：NVIDIA T4 datasheet（nvidia.com T4 Tensor Core GPU datasheet PDF） |

出处链接：
- 官方产品页：https://colab.google/products
- 社区观测（2026-11，在线核对）：https://www.freakyjolly.com/google-colab-gpu-free-tier-limits/
- T4 官方规格：https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf
- HF Colab 使用手册（运行时回收、产物需持久化）：https://huggingface.co/docs/transformers/main/ja/colab

**风险定性**：免费层是"可中断的临时环境"，掉线即丢运行时状态；任何只存在于运行时内存/本地磁盘的结果都会丢失。

## 2. 语料许可与上传体积

### 2.1 许可

`data/books/pg*.txt` 与 `data/candidates/_cache/pg*.txt` 均为 Project Gutenberg 公有领域文本，上传到个人 Colab Drive 不涉及第三方许可问题。仓库内未见附加许可限制文件。

### 2.2 实测字节数（本机 `data/` 目录统计）

| 数据集 | 字节数 | MiB（4 位小数） | 构成 |
| --- | --- | --- | --- |
| 基础 8 本 `data/books/`（10 个文件） | 7,579,801 | 7.2287 | 全部基线臂共用 |
| 20 本臂（books + 20 个 extra cache 文件） | 28,761,555 | 27.4292 | extra 21,181,754 B，无缺失 |
| 40 本臂（books + 40 个 extra cache 文件） | 50,351,065 | 48.0185 | extra 42,771,264 B，无缺失 |
| 整个 `data/` 目录 | 84,791,439 | 80.8634 | 含全部 60 个 cache 文件 |

### 2.3 上传耗时估算（推算，非实测）

按 Drive 上行 5 / 10 / 20 MB/s 三档估算，未实测本机到 Colab 的真实带宽：

| 数据集 | @5 MB/s | @10 MB/s | @20 MB/s |
| --- | --- | --- | --- |
| 20 本臂 27.4292 MiB | 5.4858 min | 2.7429 min | 1.3715 min |
| 40 本臂 48.0185 MiB | 9.6037 min | 4.8019 min | 2.4009 min |

建议：只打包当前臂需要的 `books/` + 对应 extra id 列表，不要整包上传 80.86 MiB；上传后在 notebook 内按 `data_stats.json` 的 token 数做断言校验。

## 3. 任务适配清单

### 3.1 适合放 Colab 的可重跑任务

| 任务 | 类型 | 单次时长估算 | 可中断/可续跑性 |
| --- | --- | --- | --- |
| L3 5-gram KN 建模与评测（KenLM 或纯 Python） | CPU 为主，确定性 | 10–120 CPU-min（见 cost_ladder.json L3） | 产物可直接落 Drive，无需续跑 |
| 指标套件重算：对已有 checkpoint 做 Test-ID / Test-OOD 前向、子集拆分、generation 指标 | GPU 前向，零训练 | wall 1.5000–5.0000 min；GPU 0.65–1.70 min（A 档） | 短任务，单次会话内可完成 |
| L5 AWD-LSTM / L6 Transformer 的**探索性单种子**参照跑 | GPU 训练 | 宽区间，待实测（见 cost_ladder.json L5/L6） | 必须每 epoch 落 Drive checkpoint，支持断线续跑 |
| 基线 unigram/bigram 在 20 本切分上的补评测 | CPU，确定性 | 1–10 CPU-min | 短任务 |

### 3.2 不放 Colab 的内容（红线）

- **20 本臂主结论训练**：单次完整训练 9.5774 GPU-h（in-loop）/ 约 9.64 h wall，已贴近免费层 12 h 会话上限，且空闲断开、临时限额、运行时清空任一发生都会丢状态；主结论必须在本机 4080 上复现。
- 任何"只在 Colab 跑过一次、本地无 checkpoint 无 history"的数字，不得写进报告结论。
- 多种子主张级实验（B 档）：每种子约 9.5774 GPU-h，不适合免费层排队试错。
- 需要稳定后台、Web UI、SSH 的工作：免费层不支持。

## 4. 可执行 Notebook 结构（分 cell）

> 代码与注释一律英文；用户自行连接运行时与登录 Drive，助手不代登录。

### Cell 1 — 环境自检
- 打印 `torch.__version__`、`torch.cuda.is_available()`、`torch.cuda.get_device_name(0)`、可用显存、CPU 核数、磁盘剩余。
- 断言加速器不是意外的 CPU-only（若任务需要 GPU）。

### Cell 2 — 挂载 Drive 与路径
- `drive.mount('/content/drive')`；仓库代码以 zip 形式存 Drive，解压到 `/content/repo`；产物目录指向 `/content/drive/MyDrive/comp3057/<run-tag>/`。
- 固定 `PROJECT_ROOT` 与输出目录常量。

### Cell 3 — 依赖安装
- 安装 `requirements.txt` 内既有依赖；仅 L3 路线额外安装 KenLM（C++ wheel 或源码编译），纯 Python 路线不装外部包。
- 记录安装后版本号到产物 JSON。

### Cell 4 — 语料校验
- 从 Drive 读取当前臂所需 books + extra id；按 `data_stats.json` 断言 train/val/test token 数与 windows 数一致。
- 校验失败即停止，不进入训练。

### Cell 5 — 确定性基线（L1/L2/L3）
- 依次构建 unigram、bigram、5-gram KN；输出 ppl / top1 / top5 到 Drive 的 `baselines.json`。
- 确定性模型不设种子变体。

### Cell 6 — 已有 checkpoint 指标重算（A 档）
- 从 Drive 取回本机 `both.pt`（含 `vocab_itos/stoi`、token_counts、proper_noun_ids）。
- 只做前向评测与 generation 采样；不构造优化器、不反传。
- 产物：`both_metrics.json`、token-loss 落盘文件，写回 Drive。

### Cell 7 — 可选探索性训练（L5/L6，仅参照级）
- 固定 seed；每个 epoch 结束把 checkpoint（模型、优化器、best_state、history、RNG 状态、shuffle generator）写到 Drive。
- 启动时先检查 Drive 是否存在最新 checkpoint，存在则断点续跑。
- 设置 epoch 上限与每 epoch 产物落盘；不假设会话能跑完全程。

### Cell 8 — 产物回传
- 汇总 `history.json`、`metrics.json`、checkpoint、日志为 zip，写回 Drive 指定目录。
- 本地取回后放入对应 `runs/<run-tag>/results/`，并在台账记录 Colab 来源、运行时卡型、断开次数。

### 4.1 续跑与防掉线措施

- 每 epoch 落盘一次完整可恢复状态（对齐本机 `training.py` 的 checkpoint 字段）；不要只存最终模型。
- 长任务 cell 内定期向 Drive 写心跳文件；保持浏览器标签活跃，避免合盖/锁屏。
- 会话开始即把代码、语料、上一版 checkpoint 放 Drive；运行时内不保留唯一副本。
- 明确残余风险：以上措施只能降低丢失概率，不能消除约 12 h 会话上限、约 90 min 空闲断开与临时 GPU 限额。

## 5. 本机 4080 Laptop 与 Colab T4 对照

### 5.1 规格对照

| 项目 | 本机 RTX 4080 Laptop | Colab 免费层 T4 | 依据 |
| --- | --- | --- | --- |
| 架构 | Ada | Turing | NVIDIA 官方规格页 |
| CUDA 核 | 7,424 | 2,560 | NVIDIA compare 页 / T4 datasheet |
| 显存 | 12,281.5 MiB（torch 实测） | 16 GB GDDR6 | 本机 `torch.cuda.get_device_properties`；T4 datasheet |
| 频率/功耗 | 1350–2280 MHz，TGP 60–150 W（厂商配置相关） | 70 W 板级功耗 | NVIDIA 官方页 |
| FP32 算力 | 未在本方案引用具体 TFLOPS（未取官方数值） | 8.1 TFLOPS | T4 datasheet |
| FP16 | Ada 原生支持 | 65 TFLOPS 混合精度；无 BF16 | T4 datasheet |

### 5.2 吞吐对照（实测 vs 测算）

- **本机实测派生值**（20 本臂 retry6，29 epoch）：混合吞吐 29.6439 batches/s，3,795.1619 train tokens/s；GPU 利用率 20–27%（TEST_LOG.md TRAIN-25 行），`num_workers=0`、`pin_memory=False`，主进程加载。
- **T4 侧无实测数字**：本方案未在 T4 上跑探针。定性判断：当前瓶颈是主线程 CPU loader，不是 GPU 算力；Colab 免费运行时通常仅 2 vCPU，单线程加载能力弱于本机笔记本 CPU，因此 T4 上每 batch 耗时大概率持平或慢于本机，4080 的 GPU 核数优势在本臂无法转化为吞吐。显存两侧都足够容纳 5.90M 模型 + batch 128 / context 32。
- 若后续需要 T4 实测吞吐，应在本机探针规范内做 100 batch 短测（总 GPU 时间 < 3 min），不得跑整 epoch。

## 6. 结论

1. Colab 免费层适合**短的、确定性的、可重跑的**基线建模与指标重算，以及带断点续跑的探索性参照训练。
2. 20 本臂主结论、B 档多种子训练不放在免费层；关键数字以本机 4080 复现为准。
3. 上传体积小（20 本臂 27.4292 MiB），许可无障碍；主要风险不是带宽，而是会话可中断与状态清空。
