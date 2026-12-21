> **[PRE-V2 HISTORICAL - VOID]** This document predates the v2 corpus contract (manifest_v2.json / vocab_mf4.json / half_4245162_seed42.json). Every number below (V=10,624, 31-book pool, 4,626,029 / 8,490,323 tokens, 20/31/40-book arms, A1 tie) is superseded and must not enter any conclusion table. Current contract: 40 books = 38 train + 2 test, train 8,261,242 / test 554,267 / total 8,815,509, V=28,181 (mf=4), half-corpus budget 4,245,162, untied 16,693,526 / tied 9,479,190. Archive: archive/2026-12-03-pre-v2/.

# 01 Incident Audit — 2026-12-02 GPU 会话争用与 A1 可追溯性取证

- 取证时间基准：2026-12-02（Asia/Hong_Kong, UTC+08:00）
- 取证范围：只读文件、日志、锁记录、进程台账、Windows 事件日志；**未启动任何训练，未执行任何 GPU 写操作/锁频操作**。复核用解释器：`D:\Anything\python\python.exe`（Python 3.13.0）。
- 仓库根：`D:\Desktop\作业\COMP3057\3057Project`；git HEAD = `93998d6`；`git status --porcelain` 共 32 项改动/未跟踪，**全程未 commit**。
- 时间戳口径（下文逐条标注）：
  - `[mtime]` = 文件系统修改时间，不是进程日志时间；
  - `[log]` = 进程写入日志/JSON 的时间字段；
  - `[snapshot]` = 编排层 agent 轨迹快照中留存的记录，仓库内对应文件已被覆写/清除；
  - `[event]` = `Get-WinEvent` 读取的 Windows 事件日志；
  - `[brief]` = 任务方提供的基线事实，取证中未被推翻。

> 范围说明：逐 run 的代码留存评级（VERIFIED / BACKFILLABLE / UNRETAINED）与重训清单由另一条线写入 `report/CODE_RETENTION_AUDIT.md`，本报告不重复逐 run 表格；仅在 A1 条目上引用该结论口径。

---

## 1. 时间线（四要素：谁发起 / PID / 证据文件绝对路径 / 是否可复现）

进程树通用结构（以 `code\tools\arch_arm.ps1` / `code\tools\b3_token_arm.ps1` 为准）：
detached supervisor PowerShell → keep_awake.py 子进程 → thermal wrapper `gpu_thermal_log.py` 子进程 → `code\train.py` 子进程。

### 1.1 旧臂（6.2M token ladder arm）落 epoch_05.pt

| 要素 | 内容 |
|---|---|
| 谁发起 | 会话 S1（ladder arm 守护，supervisor PID 38964），agent 席位 `s_000X71CPuTj`（TRAIN-29） |
| PID | supervisor 38964；keep_awake 41844；attempt1 wrapper 41156；train.py 24840 |
| 证据路径 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-12-02-token-ladder\arm-6200k\checkpoints\epoch_05.pt` `[mtime] 2026-12-02 14:16:09`；`...\training-attempt01.log` `[log] 14:16:12` epoch 05 行；`...\keep_awake\keep_awake.pid`；`D:\Desktop\作业\COMP3057\3057Project\runs\tests\logs\TRAIN-29-attempt01.txt` 第 25 行 |
| 可复现性 | **可复现**：checkpoint `[mtime]` 与守护日志 epoch 行可双向核对；token 量见 `results\data_stats.json`（train 6,351,770 token，尝试1/2/3 同一数据集）。 |

备注：`epoch_06.pt` `[mtime] 14:25:55`（`[log] 14:25:56`，TRAIN-29 第 26 行），是 attempt1 落的最后一个 checkpoint。

### 1.2 14:26–14:32 三次 AttachConsole + CTRL_C_EVENT 中断

| 要素 | 内容 |
|---|---|
| 谁发起 | 会话 S2（外部会话，agent 席位 `s_000XvjKCsUf` / T-0024），通过 `C:\comp3057cc\run.ps1` → `console_control.py` 对 S1 进程树执行 `AttachConsole` + `GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0)` |
| PID | 目标：supervisor 38964；attempt1 wrapper 41156 / train 24840；attempt2 wrapper 16816 / train 29024；attempt3 wrapper 40040 / train 41464；keep_awake 41844。父进程关系：41844、41156 父=38964；24840 父=41156（`C:\comp3057cc\pre_stop.txt` 进程表） |
| 证据路径 | 信号结果：`C:\comp3057cc\stop1.json` `[mtime] 14:26:04`；`...\stop2.json` `[mtime] 14:26:45`；`...\stop_wrapper.json` `[mtime] 14:32:27`；`...\stop_super.json` `[mtime] 14:32:05`；`...\stop_ka.json` `[mtime] 14:32:40`；`...\diag.json` `[mtime] 14:25:28`；`...\run.log` `[log] 14:32:41`；守护记录：`D:\Desktop\作业\COMP3057\3057Project\runs\tests\logs\TRAIN-29-attempt01.txt` 第 27–46 行；尝试日志：`...\arm-6200k\training-attempt01.log` / `training-attempt02.log` / `training-attempt03.log` |
| 可复现性 | **部分可复现**：信号是否发出、挂到了哪个 console PID、各 wrapper 退出码可由 JSON + 守护日志核对；被中断进程已退出，`AttachConsole`/`GenerateConsoleCtrlEvent` 动作本身不可重放。 |

逐条对照（信号 JSON 字段 `attach_ok` / `signal_sent` / `gen_err`）：

| # | 时间 `[mtime]` | 目标 PID | 角色 | signal_sent | gen_err | 守护侧结果 |
|---|---|---|---|---|---|---|
| 1 | 14:26:04 | 41156（wrapper attempt1） | CTRL_C_EVENT | true | 未记录 | TRAIN-29 第 27–30 行 `[log] 14:26:06` ExitCode null → 125；守护判定为可重试，从 `epoch_06.pt` 拉起 attempt2 |
| 2 | 14:26:45 | 16816（wrapper attempt2） | CTRL_C_EVENT | true | 未记录 | TRAIN-29 第 37–40 行 `[log] 14:26:47` 退出 125；attempt2 仅存活 41.0000 s（14:26:06→14:26:47） |
| 3 | 14:32:27 | 40040（wrapper attempt3） | CTRL_C_EVENT | true | 0 | `training-attempt03.log` `[mtime] 14:32:27`，子进程 exit 1；链式中断到此终止 |
| 旁 | 14:32:05 | 38964（supervisor） | CTRL_C_EVENT | true | 183 | `stop_super.json` `gen_err 183`（控制台附加后生成事件失败） |
| 旁 | 14:32:40 | 41844（keep_awake） | CTRL_C_EVENT | true | 0 | `stop_ka.json`；keep_awake 最后心跳 `[log] 14:32:01`，`powercfg-exit.txt` `[mtime] 14:33:01` |

说明：
- 第一次退出被守护脚本识别为可重试死亡（TRAIN-29 第 29 行 "Death detected; will resume"），attempt2 自动拉起；第二、三次之后链式进程树被打散。
- 两次（attempt2/3）train.py 日志分别只跑了 4 个、34 个样本即退（`training-attempt02.log` / `training-attempt03.log`）。
- Windows 事件日志：14:20–14:35 窗口内 Application 与 System 通道**无** Python / 应用错误 / WER 记录 `[event]`；与"控制台信号退出、非访问违例崩溃"的定性一致。

### 1.3 S2 起 A1（tying 臂）；落 epoch_30.pt 与 both.pt

| 要素 | 内容 |
|---|---|
| 谁发起 | 会话 S2（agent 席位 `s_000XvjKCsUf` / T-0024），TRAIN-30，`arch_arm.ps1 --variant both --tie-weights` |
| PID | supervisor 38172；keep_awake 33004；wrapper 14060；train.py 31868（后两者见 `[snapshot]` watch 记录 `TRAIN_PIDS=14060,31868`） |
| 证据路径 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-12-02-arch-a1-tie\launch.pid.json` `[log] started_at 14:49:25`；`...\keep_awake\keep_awake.pid`；`...\thermal\thermal-attempt01.json` `[log] exit_code 0, samples 1304, interval 10s`；`...\checkpoints\epoch_30.pt` `[mtime] 18:26:52`；`...\checkpoints\both.pt` `[mtime] 18:27:56`；`...\supervisor.exit.txt` `[mtime] 18:28:02`（内容 "wrapper exit 125"）；`...\both_history.json`；`D:\Desktop\作业\COMP3057\3057Project\runs\tests\logs\TRAIN-30.txt` |
| 可复现性 | **进程时序可复现；代码版本不可复现**（见第 3 节）。launch 命令行可由 thermal JSON `command` 数组还原；`both.pt` sha256 `2885e54414bb9f479656f8424834e6bdf88b4a28ee303d0a3233557d2a3b933b`（TRAIN-30 第 42 行）。 |

启动/落盘时间链：
- run 目录创建 `[brief] 14:47:50`；pid 记录来源字段 `[log] 14:48:11`；supervisor 起 `[log] 14:49:25`；keep_awake 首条心跳 `[log] 14:49:26`。
- 30 个 epoch 连续落盘，无重启记录；epoch_30 `[mtime] 18:26:52`，both.pt `[mtime] 18:27:56`，keep_awake 末条心跳 `[log] 18:27:49`，supervisor 退出 `[mtime] 18:28:02`。
- 命令行（thermal JSON `command` 数组）：`D:\Anything\python\python.exe code\train.py --variant both --seed 42 --early-stop-metric all --extra-train-ids 2432,1895,29890,4537,63569,7118,82,2590,219,1709,599,2664,3067,28629,917,153,40882,1438,4313,969,2021,720,946 --extra-data-dir ...\data\candidates\_cache --output-dir ...\arch-a1-tie\checkpoints --results-dir ...\arch-a1-tie\results --tie-weights`。

### 1.4 18:28 S2 收工，runs.lock / state.lock 未释放

| 要素 | 内容 |
|---|---|
| 谁发起 | 会话 S2（agent `s_000XvjKCsUf` / T-0024）进程树退出，未执行锁释放 |
| PID | 当时持有方：agent `s_000XvjKCsUf`，task `T-0024`；进程树即 1.3 的 A1 树（supervisor 38172） |
| 证据路径 | 当前文件：`D:\Desktop\作业\COMP3057\3057Project\state\locks\runs.lock`、`...\state\locks\state.lock` `[mtime] 2026-12-02 20:34:17`（**已被后续会话覆写**）；历史记录：`D:\Desktop\作业\COMP3057\3057Project\runs\tests\logs\TRAIN-29-attempt01.txt` 第 50 行 `[log] 20:14:16 追加备注`：lock file mtime `14:46:39`，holder `s_000XvjKCsUf / T-0024`，"holder process tree exited 18:28"；18:33:17 watch 快照 `[snapshot]`：`runs.lock` holder 同上，`expires 2026-12-03T02:46+08:00` |
| 可复现性 | **需重跑才能确认**：18:28 时刻的锁内容已不存在于仓库（当前锁文件为 20:34:17 覆写版，holder 仍为 `s_000XvjKCsUf / T-0024`，`expires 2026-12-03T08:34+08:00`）；`state.lock` 在 18:28/18:33 时刻是否同持，**仓库内无快照留存**，属证据缺口。 |

当前锁文件字段（两份内容同构）：`zone: runs`（state.lock 为 `zone: state`）；`agent: s_000XvjKCsUf`；`task: T-0024`；`expires: 2026-12-03T08:34+08:00`。`state\processes.json` 当前为 `{"entries": []}`（空注册表）。

### 1.5 18:33 起首版 A2（tying + AWD 混淆臂），18:33:35 崩溃

| 要素 | 内容 |
|---|---|
| 谁发起 | 会话 S2，TRAIN-31 首段（同一 `arch-a2-awd` 目录，后被 19:37 重跑覆写） |
| PID | 首版 supervisor PID **仓库内不可复原**：`launch.pid.json` 与 `keep_awake.pid` 均在 19:37:54 被重跑覆写；崩溃时 thermal 记录 `[snapshot]` 仅留 1 个采样、child exit 1 |
| 证据路径 | 目录 `[mtime] 18:33:10`：`D:\Desktop\作业\COMP3057\3057Project\runs\2026-12-02-arch-a2-awd\token_losses\`；`training.log` `[mtime] 18:33:35`、`wrapper.err.log` `[mtime] 18:33:32`（**现 0 字节**，traceback 已不存于仓库）；`thermal\thermal-attempt01.json` **现目录内已不存在**（`[snapshot]` 留存：1 sample，peak 48.0000 °C，2.2900 W，child exit 1）；`...\ABORTED.md`；`D:\Desktop\作业\COMP3057\3057Project\runs\tests\logs\TRAIN-31.txt`；编排轨迹 `[snapshot]` 留存 traceback 文本 |
| 可复现性 | **部分可复现**：崩溃时点（18:33:35）与退出事实可由 `[snapshot]` 与台账互证；仓库内无当日 err 日志，崩溃根因（`RuntimeError: Trying to backward through the graph a second time`，归因于 WeightDrop 未恢复 leaf 的包式直连）来自修复后叙述，**不能在仓库内独立复核**。 |

崩溃签名（`[snapshot]` 留存）：`RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of one or more layers are referenced by another Module and reused.` 该臂参数 4,967,041（tied 配置，`[snapshot]`）。

### 1.6 19:37 起 A2 重跑；20:13:08 进程退出（任务方叙述的"20:32 用户暂停"无仓库记录）

| 要素 | 内容 |
|---|---|
| 谁发起 | 会话 S2，TRAIN-31 重跑段，`arch-a2-awd` 目录 |
| PID | supervisor 38316；keep_awake 35492 |
| 证据路径 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-12-02-arch-a2-awd\launch.pid.json` `[log] started_at 19:37:54`；`...\keep_awake\keep_awake.pid`；`...\checkpoints\epoch_01.pt` `[mtime] 19:45:03`；`epoch_02.pt` `[mtime] 19:52:01`；`epoch_03.pt` `[mtime] 19:59:09`；`epoch_04.pt` `[mtime] 20:06:01`；`training.log` `[mtime] 20:13:05`；`supervisor.exit.txt` `[mtime] 20:13:08`；keep_awake 末条心跳 `[log] 20:12:19`；`TRAIN-31.txt` |
| 可复现性 | **进程存续与退出可复现**（pid / 心跳 / checkpoint `[mtime]` / exit `[mtime]`）；**"20:32 用户暂停"这一时点不可从仓库证实**：无 20:32 前后的退出/心跳/锁记录，实际进程退出 `[mtime] 20:13:08`。 |

重跑段完成 4 个 epoch，停在 epoch 05 中途；每 epoch 约 6m52s–7m08s（TRAIN-31 台账行）。

### 1.7 20:35 起 A2-awd-only；证据显示进程存续至 21:35:57（任务方叙述的"20:40 暂停"与文件证据冲突）

| 要素 | 内容 |
|---|---|
| 谁发起 | 会话 S2，TRAIN-32，`arch-a2-awd-only` 目录 |
| PID | supervisor 10788；keep_awake 42444；train.py 41844（TRAIN-32 台账行 `[log]`） |
| 证据路径 | `D:\Desktop\作业\COMP3057\3057Project\runs\2026-12-02-arch-a2-awd-only\launch.pid.json` `[log] started_at 20:35:32`；`...\keep_awake\keep_awake.pid`；`epoch_01.pt` `[mtime] 20:43:21`；`epoch_02.pt` `[mtime] 20:51:05`；`epoch_03.pt` `[mtime] 20:58:46`；`epoch_04.pt` `[mtime] 21:06:29`；`epoch_05.pt` `[mtime] 21:14:10`；`epoch_06.pt` `[mtime] 21:21:50`；`epoch_07.pt` `[mtime] 21:29:32`；`training.log` `[mtime] 21:35:49`；`supervisor.exit.txt` `[mtime] 21:35:57`；keep_awake 末条心跳 `[log] 21:35:09`；`...\PARTIAL.md`；`D:\Desktop\作业\COMP3057\3057Project\runs\tests\logs\TRAIN-32-teardown.txt`；`...\TRAIN-32.txt`；`runs\tests\TEST_LOG.md` TRAIN-32 行 |
| 可复现性 | **部分可复现**：进程存续至 ~21:35:49（epoch 08 batch 28400/36134）后整树被外部回收，有 checkpoint / 心跳 / exit / teardown 记录链；**"20:40 因审计要求暂停"在仓库内无对应退出记录**，与文件证据冲突。20:40 是否发生过指令级暂停（进程未真正停下），需查会话侧记录才能确认。 |

Teardown 记录要点（`TRAIN-32-teardown.txt`）：`wrapper.err.log` 0 字节、无 WER 转储、21:25–21:40 无 Application Error / Kernel-Power / nvlddmkm 事件、无睡眠唤醒、内存未耗尽；thermal wrapper 未走到 `finally`（thermal JSON 缺失）；supervisor exit 125 为退出码读不到时的兜底值，非训练退出码；综合判为**外部整进程树回收**，模型/训练崩溃未被证实。GPU 事后 P8 空闲，时钟锁以 `nvidia-smi -rgc` 手动解除（teardown 记录）。台账 TRAIN-32 行与 `PARTIAL.md` 均标 PARTIAL / UNRETAINED，不支撑任何架构结论。

### 1.8 事件日志补充核查

- 14:20–14:35 `[event]`：Application / System 无错误级别记录。
- 20:05–20:15 `[event]`：System 仅有一条 DistributedCOM 10016 警告（与训练无关）。
- 13:00–22:00 `[event]` 范围内的 WER / Application Error 记录均为 `LightingService.exe`（ROG 灯光服务，20:31:12 / 20:31:15，异常码 `0xc0000374`）与 MoUpdateOrchestrator / .NET Runtime 探查器噪声，**无 train.py / python.exe 崩溃记录**。

---

## 2. A1 出处与可追溯性缺口清单

A1 目录：`D:\Desktop\作业\COMP3057\3057Project\runs\2026-12-02-arch-a1-tie\`。

### 2.1 现存（已在 run 目录内找到的追溯要素）

| 要素 | 状态 | 证据 |
|---|---|---|
| 命令行 | 部分留存 | thermal JSON `command` 数组（含 variant / seed / extra-train-ids / 输出目录 / `--tie-weights`）；`launch.pid.json` 仅记录 supervisor 启动命令 `powershell -NoProfile -ExecutionPolicy Bypass -File code\tools\arch_arm.ps1` |
| seed | 留存 | `results\both_metrics.json` → `config.seed = 42`；命令行同值 |
| 解析后 config（原始字段） | 部分留存 | `both_metrics.json` → `config` 块；checkpoint `both.pt` 内嵌同一份 raw `config`；但该 config **未反映 tying 后的实际嵌入宽度**（见 3.3） |
| 训练 token 量 | 留存 | `results\data_stats.json`：train 4,626,029 token |
| 总参数量 | 留存（仅总数） | `both_metrics.json` → `parameters` 总数 4,967,041；**无分模块参数 breakdown** |
| 训练曲线 / 每 epoch 耗时 | 留存 | `both_history.json`（30 条 `seconds`/loss）；`results\both_history.json` 副本 |
| 最终产物指纹 | 留存 | `both.pt` sha256 `2885e544…3b933b`（TRAIN-30 台账）；checkpoint 内嵌 `epoch=30`、`best_val_loss`、optimizer 状态 |

### 2.2 缺口清单（缺什么 / 导致什么后果）

| # | 缺口项 | 现状 | 后果 |
|---|---|---|---|
| G1 | **git commit hash / 分支** | run 目录无任何 git 元数据；HEAD `93998d6` 为提交基线，但 A1 工作树未 commit | 无法把 A1 绑定到一个可检出的提交；产物对应的代码状态无法从版本库复现 |
| G2 | **代码指纹（models.py / training.py / config.py / train.py 的 sha256）** | run 目录无 `code_snapshot/`、无 manifest、无源码哈希清单；checkpoint 内不存源码哈希 | 事后无法证明产物与树内某一版代码逐位一致；出问题时无法区分"代码改动"还是"超参/数据问题" |
| G3 | **torch / CUDA / cuDNN / Python 版本记录** | run 目录与 metrics 均未记录；当前环境另测为 torch 2.7.1+cu118、CUDA 11.8、cuDNN 90100、Python 3.13.0，但**不能证明 A1 当时跑在同一环境** | 无法排除环境漂移导致的数值差异；resume / 复现实验无法锁定运行时栈 |
| G4 | **GPU 型号 / 驱动 / 功耗墙记录（A1 目录内）** | A1 目录无 GPU 型号字段；同机 RTX 4080 Laptop 12,282 MiB 的型号记录只出现在 TRAIN-29（ladder arm）启动日志 | 硬件代际/驱动差异无法在 A1 记录内闭环 |
| G5 | **分模块参数量 breakdown** | 仅总数 4,967,041；embedding / RNN / head 各自参数未进 metrics | 无法独立对账 tying 后嵌入表与 softmax 共享权重的维度；参数量复核只能依赖外部文档 |
| G6 | **数据选择清单哈希 / 词汇表快照** | `data_stats.json` 记录 token 量与 splits；extra-train-ids 列表在命令行，但选择清单文件与词表（`vocab` / `merged_vocab`）哈希未入 manifest | 无法复现同一数据集切片；词表版本变化会直接改变词表大小与嵌入表形状 |
| G7 | **解析后 config（tying 生效后的实际张量形状）** | 留存的是 raw `cfg`，`embed_dim` 仍记 128；实际嵌入宽度 256（见 3.3） | 下游按记录 config 构建模型会形状错配；resume 校验不会暴露该不一致 |
| G8 | **运行时随机状态 / DataLoader 洗牌种子细节** | 仅记录 `seed=42`；未记录 CUDA RNG 状态、worker 数、dropout mask 缓存等 | 严格 bit 级复现不可能；只能做同分布复现 |
| G9 | **supervisor / wrapper 脚本自身版本** | `code\tools\arch_arm.ps1`、`b3_token_arm.ps1` 在 `git status` 中为未跟踪（`??`），无提交快照；launch.txt 仅留存一条 Set-Location 路径告警 | 启动脚本（含重试、锁频、优先级、日志路径逻辑）的当日版本同样不可复原 |

### 2.3 专项：`C:\comp3057cc` 外部目录枚举、树内外哈希比对与代码出处判定

#### 2.3.1 文件枚举（绝对路径 / mtime / 大小 / sha256 / 角色）

| 绝对路径 | mtime `[mtime]` | 大小(B) | sha256 | 是否训练/启动相关代码 |
|---|---|---|---|---|
| `C:\comp3057cc\console_control.py` | 2026-12-02 14:31:14 | 4,019 | `612e327a36d8f3a551ce936c04fce6214d3439b56d466234ef5274d19209c560` | **是**，但属控制台信号助手（`AttachConsole` + `GenerateConsoleCtrlEvent`），不是训练代码 / train 包装器 |
| `C:\comp3057cc\run.ps1` | 2026-12-02 14:29:07 | 918 | `69b71ce2f18786815c7ad13c331c10d0c5d6432bad2e27a6ade50b8c37ed3e2d` | **是**，信号助手调度脚本（diag / stop 模式），不启动训练 |
| `C:\comp3057cc\diag.json` | 2026-12-02 14:25:28 | 668 | `53efe45e49d8d1cb4fee94b48b69e54846234f706bc560779ffb78b70aa048ab` | 诊断结果数据（非代码） |
| `C:\comp3057cc\stop1.json` | 2026-12-02 14:26:04 | 225 | `0ef30f7f16a54af28462121ab1081fbe2a55bf1e8f7a64b15d9929dfeb9494ea` | 信号结果数据（非代码） |
| `C:\comp3057cc\stop2.json` | 2026-12-02 14:26:45 | 224 | `9c4c8943286ff3fcd464ee7d7437c1623faa6446f37d07a9660056faab80cab0` | 信号结果数据（非代码） |
| `C:\comp3057cc\stop_wrapper.json` | 2026-12-02 14:32:27 | 264 | `990c9a45fd38b144c1ea15f84a4557c5817dc3eee08ed449d2962e6ae53dc07b` | 信号结果数据（非代码） |
| `C:\comp3057cc\stop_super.json` | 2026-12-02 14:32:05 | 250 | `f81a9a79ca44f10c7e2159890ddb29859bb4168a1df9f7aa0c170b68057564a6` | 信号结果数据（非代码） |
| `C:\comp3057cc\stop_ka.json` | 2026-12-02 14:32:40 | 248 | `4565b5c50a6e8900d5d122989d9ae5c5b9dd15f41945d1eb54a0429fb65677a2` | 信号结果数据（非代码） |
| `C:\comp3057cc\pre_stop.txt` | 2026-12-02 14:25:55 | 289 | `703c73d9e86b93efa42e6894aab1557c253f2fca8cd1afc5cd8d5f498cf2d5c7` | 中断前 GPU / 进程表快照数据（非代码） |
| `C:\comp3057cc\run.log` | 2026-12-02 14:32:41 | 100 | `425ad6c10f0bc83719091225ec3e670493d4f8e135f7c51b7f454eac39863947` | 调度脚本 stdout 日志（非代码） |

#### 2.3.2 树内外比对（三类判定）

- **完全一致**：无。`C:\comp3057cc` 内没有任何文件与仓库 `code\` 下同名/同功能文件哈希一致。
- **不一致（树外另一版）**：`console_control.py`。仓库 `code\` 下**无同名文件**；同会话 agent 工作目录副本（`...\agents\s_000XvjKCsUf\console_control.py`）sha256 `43a1d2a776aad312fa9dae4ca840c516f965d52108b065c09722ddebf259647b`，与 `C:\comp3057cc` 版 `612e327a…` **不匹配**，说明树外该助手在会话中被改过两版；两版均未进仓库。
- **仓库内无对应物（从未进过仓库）**：`run.ps1`、6 个 JSON、`pre_stop.txt`、`run.log` 全部为树外独有；仓库 `code\` 全量扫描无同名文件。

#### 2.3.3 死问题：A1 实际执行的 `train.py` / `nwlm models.py` 来自仓库内还是 `C:\comp3057cc`？

**判定：A1 执行的 `train.py` 与 `nwlm` 包来自仓库工作树（`D:\Desktop\作业\COMP3057\3057Project\code\`），不是来自 `C:\comp3057cc`；但该工作树版本未留存快照，按硬规则标 UNTRACEABLE。**

证据链：
1. **启动路径为仓库相对路径**：`arch_arm.ps1`（仓库 `code\tools\`）先 `Set-Location -LiteralPath $Repo`（脚本第 22 行），再以 `-- python code\train.py ...` 拉起 wrapper（脚本第 78 行）；A1 thermal JSON `command` 数组记录的解释器参数为相对路径 `code\train.py`，输出目录为仓库内 `runs\2026-12-02-arch-a1-tie\...`。
2. **树外目录不含训练代码**：2.3.1 枚举显示 `C:\comp3057cc` 只有信号助手 `console_control.py` / 调度 `run.ps1` 与结果数据；`run.ps1` 调用目标是 `console_control.py`，命令行日志（`run.log`）无任何 `train.py` / `python ...\nwlm` 记录；目录内无 `train.py`、无 `nwlm/` 包、无模型/训练/数据管线代码。
3. **机器上 `nwlm` 包的位置**：站点包（`D:\Anything\python\python.exe` 的 site-packages）未安装 `nwlm`；`PYTHONPATH` 指向 Doubao task-mode 资源目录，不含本项目；磁盘上另外两份 `nwlm` 位于 `D:\Desktop\作业\COMP3057\colab-trial\...`，均为 11-27 / 11-29 旧快照（`models.py` 13,512 B），不在 A1 启动路径上。
4. **导入解析**：以仓库根为 cwd 启动 Python，`sys.path[0]` 为 cwd，`from nwlm ...` 解析到仓库 `code\nwlm`；无证据显示 A1 使用了其他 `nwlm` 副本。

**判定边界（不可越界下结论的部分）**：以上证据只能证明"解析路径落在仓库内、树外目录不含训练代码"；**无法证明仓库内当日工作树字节与 A1 实际加载字节逐位一致**——无快照、无哈希清单（见 G1/G2）。因此：路径归属可判定为仓库内，版本指纹不可判定；按"训练相关代码必须全部在树内、每个 run 带 `code_snapshot/` + manifest；缺快照或哈希对不上树内版本一律 UNTRACEABLE"的硬规则，**A1 标 UNTRACEABLE**。

---

## 3. 代码版本判定（(a) 运行窗口内是否被改 / (b) 事后能否复原 —— 严格分开）

A1 窗口：14:47:50（目录创建）`[brief]` → 18:27:56（both.pt 落盘）`[mtime]`；进程退出 18:28:02 `[mtime]`。

### 3.1 (a) 运行窗口内是否有相关文件被改写 —— 结论：**窗口内未观测到改写；产物出自单一版本**

依据：
- 记录在案的源码 mtime `[brief / 文件系统]`：`train.py` 2026-12-02 14:39:00；`training.py` 14:45:44；`config.py` 14:45:56；`models.py` 18:35:20。前三者早于 A1 窗口起点（14:47:50），`models.py` 的记录 mtime 晚于窗口结束（18:27:56），**没有任何一个 mtime 落在 14:47:50–18:27:56 区间内**。
- 进程侧无异常重启：thermal record `exit_code 0`、1304 个采样连续；`both_history.json` 30 个 epoch 连续落盘；keep_awake 心跳 14:49:26→18:27:49 无中断；训练日志无 resume / 重拉记录。
- 窗口内无中间产物 / 无第二份训练目录指向另起进程。

**(a) 死结论：现有证据不支持"A1 运行期间代码被改写"；A1 产物出自运行窗口内的单一代码版本。**

证据边界：文件 mtime 只能证明"该时刻之后文件被写回"，不能排除"窗口内被读取后未回写时间戳"这类无法从文件系统观测的情形；但日志侧无异常重启、无版本切换痕迹，无证据支持该假设。

### 3.2 (b) 跑完之后被覆盖、且无版本控制 —— 结论：**A1 那一版代码不可复原**

排查过程与结果：

| 复原途径 | 排查结果 |
|---|---|
| git 历史 | HEAD `93998d6` 提交树内虽有 `models.py` / `training.py` / `config.py` / `train.py`，但那是 11-28 基线提交版；A1 工作树为未 commit 的脏状态（32 项），HEAD blob **不等于** A1 当日工作树版本 |
| 工作树当前文件 | 取证期间工作树仍被另一并发席位改写：当前 `models.py` 21:47:17、`training.py` 21:48:50、`config.py` 21:46:31、`train.py` 21:49:03 `[mtime]`；与记录在案的 18:35:20 / 14:45:44 / 14:45:56 / 14:39:00 均不同。即 `models.py` 在 A1 结束后至少被覆盖过两次（18:35:20 一版，21:47:17 又一版），当前树内文件不是 A1 版 |
| `archive\` | 仅含 `prototype\nextword.py`、`probes\`、`scratch\` 原型/实验脚本，无 `nwlm` 包当日副本 |
| `runs\**\*.py` | 全目录扫描无训练源码副本；run 目录只存 checkpoint / 日志 / 指标 |
| `__pycache__\*.pyc` | `models.cpython-313.pyc` 头记录源 mtime 2026-11-27 18:56:55、源 size 13,512 B；`training.cpython-313.pyc` 源 mtime 11-27 18:56:19、13,880 B；`config.cpython-313.pyc` 源 mtime 11-28 02:10:28、5,951 B。均为 11 月底旧构建，**不是今日 A1 加载的版本**；且 pyc 为字节码，不能反推当日源码文本 |
| backup / 临时副本 | 全仓库无 `.bak` / `.orig` / `.tmp` / `.old` / `~` / `.copy` 文件 |
| agent 工作目录副本 | 会话 `.sessions\38457880756753154\agents\*` 下无 `models.py` / `training.py` / `config.py` / `train.py` 副本；仅有信号助手与诊断脚本 |
| 其他磁盘副本 | `colab-trial` 两份 `nwlm` 为 11-27 / 11-29 旧快照（13,512 B 等），与今日工作树规模不符；site-packages 未安装 `nwlm` |
| checkpoint 内恢复 | `both.pt` 只存权重、optimizer 状态与 raw `config`，不含源码；权重无法反推源码 |

**(b) 死结论：产生 A1 的那一版 `models.py`（以及当日工作树状态的 `training.py` / `config.py` / `train.py`）不可复原。** 仓库内现存的是被覆盖后的新版本，git 里是 11-28 提交基线，二者都不是 A1 实际执行的版本；不存在可比对的中间快照。

### 3.3 合并定性（防止把 (a) 与 (b) 混成一句）

> **(a) 成立：A1 产物出自运行窗口内的单一版本，无运行中被篡改的证据；(b) 也成立：该单一版本事后被覆盖、全仓库未 commit、无任何快照，已不可复原。**
> 正确表述为：**"产物出自单一版本，但该版本不可复原（UNTRACEABLE）"**；不得表述为"运行中被篡改"，也不得表述为"可追溯"。

### 3.4 `embed_dim` 128 vs 实际 embedding 256 的不一致核实

- 记录值：`both_metrics.json` → `config.embed_dim = 128`、`config.hidden_dim = 256`、`config.tie_weights = true`；checkpoint `both.pt` 内嵌 raw `config` 同值。
- 实际值：`both.pt` `model_state_dict` 中 `embedding.weight` 形状 **(10,624, 256)**；**不存在** `output.weight`，仅有 `output_bias`（tied 共享权重）。
- 代码路径（当前树内 `code\nwlm\models.py:318-319`）：`embed_dim = cfg.hidden_dim if self.tied else cfg.embed_dim`，随后 `nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)`；即 tying 时嵌入宽度静默取 `hidden_dim`（256），而 `cfg.embed_dim` 字段仍保留 128。

**误读方式与后果**：
1. **resume 校验**：`training.py` `_config_mismatches` 逐字段比对保存 `cfg` 与当前 `cfg` 的 dict；tied / untied 两种构建的 `cfg.embed_dim` 都记 128，该校验**不会暴露实际 256 宽度**。若把 tied checkpoint 载入 untied 构建，`embedding.weight` 形状错配，而 `load_state_dict(..., strict=False)` 会**静默忽略**错配键，不会报错阻断。
2. **下游工具 / 指标对账**：按 `cfg.embed_dim=128` 推算嵌入表参数量、词表矩阵维度、embedding/RNN/head 分模块 breakdown 都会得到错误数值；与实际 256 宽嵌入表对账时差额无法解释。
3. **初始化 / 缩放假设**：任何基于 `cfg.embed_dim` 的初始化尺度、正则强度或矩阵分解假设，都会按 128 而非实际 256 计算。

---

## 4. A1 期间 GPU 共享与吞吐核查

### 4.1 持久化数据范围与局限

- 采样记录：`thermal\thermal-attempt01.json`，1304 个采样、10.0000 s 间隔；**文件内只保存汇总统计（peak / mean / min），未持久化 1304 条逐采样序列**。因此显存占用曲线、SM 利用率曲线无法从仓库文件重建；这是记录缺口，不是"曲线正常"的证据。
- 训练日志 `training.log` 不写逐采样 GPU 行；wrapper.err.log 0 字节。

### 4.2 汇总指标（thermal JSON `[log]`）

| 指标 | idle_before | in-run（peak / mean / min） | idle_after |
|---|---|---|---|
| 温度 (°C) | 52.0000 | 78.0000 / 75.8100 / 52.0000 | 61.0000 |
| 功耗 (W) | 29.7800 | 79.3800 / 75.5100 | 15.8600 |
| 时钟 (MHz) | 1950.0000 | peak 1950.0000 | 1950.0000 |
| 利用率 (%) | 0.0000 | 未持久化 | 0.0000 |
| 显存 (MiB) | 891.0000 | 未持久化 | 978.0000 |

- `clock_lock`：`requested_mhz 1950`，`acquired true`，`released true`；`warning` 字段为空。
- 编排层 watch 快照 `[snapshot]`（15:03–17:18 多个时点）：训练 PID 始终为单一树 `14060, 31868`；利用率 74.0000%–76.0000%；显存 1,482.0000–2,110.0000 MiB；时钟 1950.0000 MHz；温度 51.0000–64.0000 °C。快照中**无第二个训练 PID**，显存无台阶式跳变，利用率无被摊薄迹象。

### 4.3 每 epoch 耗时离散度（A1，30 epoch，源：`both_history.json` `seconds` 字段 `[log]`）

| 统计量 | 数值 |
|---|---|
| epoch 数 | 30 |
| 均值 (s) | 434.3624 |
| 标准差 (s) | 26.0296 |
| 最小 (s) / (min) | 405.9948 / 6.7666 |
| 最大 (s) / (min) | 498.4235 / 8.3071 |
| 均值 (min) | 7.2394 |
| 变异系数 CV | 5.9926% |

备注：任务方叙述区间为 6m46s–7m05s（406.0000–425.0000 s）；实测最小 405.9948 s 落在区间下沿，但 30 个 epoch 中有 **14 个**落在 406.0000–425.0000 s 区间之外，最大 498.4235 s（8.3071 min）。该区间只能覆盖中心带，不能代表全量 min–max。

### 4.4 三方吞吐对比（锚点反推 min/epoch/1M token）

| 臂 | 训练 token | epoch 均值 (min) | min/epoch/1M token | token/min | CV | 来源 |
|---|---|---|---|---|---|---|
| A1 `arch-a1-tie` | 4,626,029 | 7.2394 | 1.5649 | 639,009.5690 | 5.9926% | `2026-12-02-arch-a1-tie\both_history.json` |
| TRAIN-25 20-book 基线 | 4,512,115 | 19.8152 | 4.3916 | 227,709.7187 | 1.5458% | `2026-11-28-b3-20books-retry6\results\both_history.json` |
| TRAIN-27 40-book | 8,096,150 | 12.4619 | 1.5392 | 649,674.1066 | 1.7630% | `2026-11-29-b3-40books\results\both_history.json` |

对比：
- A1 vs TRAIN-27（同为 cuDNN 后端、干净锚点）：每 1M token 耗时 **+1.6689%**，吞吐 **−1.6415%**，差距在正常波动范围内。
- A1 vs TRAIN-25：每 1M token 耗时 −64.3652%，但 **TRAIN-25 不是可比锚点**：台账与 `state\STATE.md` 记录该臂为 CPU-bound 数据加载受限（util 20%–27%，epoch 19m41s–19m54s），后端/负载形态与 A1、TRAIN-27 不同。

### 4.5 结论

**在持久化证据范围内，未发现 A1 被抢算力或被限速的痕迹：**
- 训练进程树单一（快照 PID 仅 14060 / 31868）；
- 与干净的 40-book 锚点相比，单 token 成本偏离 +1.6689%，吞吐偏离 −1.6415%，自洽；
- 功耗均值 75.5100 W、温度均值 75.8100 °C、时钟锁定 1950.0000 MHz，无降频/异常温度记录。

**边界声明**：逐采样显存/利用率序列未持久化，"无共享痕迹"是基于快照 PID、汇总指标与吞吐自洽性的判定；若需排除短时、采样间隔内（10 s）的第二进程借用，需在重跑时开启逐进程 GPU 占用记录。A1 的 CV（5.9926%）高于 TRAIN-27（1.7630%），epoch 时长波动偏大，可能与笔电热环境/后台负载有关，但现有证据不足以归因到第二训练进程。

---

## 5. 可复现性评级（逐条）

| # | 事项 | 评级 | 依据 / 限制 |
|---|---|---|---|
| 1 | 14:16:09 旧臂落 epoch_05.pt | **可复现** | checkpoint `[mtime]` 与守护日志 epoch 行双向可核 |
| 2 | 14:26–14:32 三次 AttachConsole + CTRL_C 中断 | **需重跑才能确认（动作本身）**；信号结果与退出事实**可复现** | JSON 结果、守护日志、进程树快照可核；被中断进程已退出，控制台附加动作不可重放 |
| 3 | 14:49 起 A1；18:26:52 epoch_30；18:27:56 both.pt | **进程时序可复现；代码版本不可复现** | pid.json / checkpoint `[mtime]` / thermal record / history 可核；代码指纹缺失（第 2、3 节） |
| 4 | 18:28 锁未释放 | **需重跑才能确认** | 当前锁文件已被 20:34:17 覆写；18:28 持有者仅存 `[snapshot]` 与台账备注；`state.lock` 当时状态无快照 |
| 5 | 18:33:35 首版 A2 崩溃 | **需重跑才能确认（根因）**；崩溃时点与退出事实**部分可复现** | 仓库内 err 日志已被覆写/清除，traceback 仅存 `[snapshot]`；根因叙述无当日仓库记录可独立复核 |
| 6 | 19:37 A2 重跑、进程退出 | **可复现**（进程存续/退出）；"20:32 暂停"时点**不可复现** | pid / 心跳 / checkpoint `[mtime]` / exit `[mtime]` 完整；无 20:32 记录 |
| 7 | 20:35 A2-awd-only 起程 | **部分可复现** | 文件证据显示存续至 21:35:57；"20:40 暂停"与文件证据冲突，需会话侧记录核实 |
| 8 | A1 代码版本复原 | **不可复现** | 见 3.2：无 commit、无快照、pyc 为旧版、无副本、checkpoint 不含源码 |
| 9 | A1 数值/实验复现 | **不可复现（严格）**；同分布重训**需重跑才能确认** | 环境版本、数据切片哈希、RNG 细节、代码版本均未锁定（G1–G8） |
| 10 | A1 GPU 共享排除 | **需重跑才能确认（严格）** | 逐采样序列未持久化；现有快照+汇总+吞吐自洽，未见共享痕迹 |

---

## 6. 未决项与证据缺口汇总

1. 18:28 时刻 `state.lock` 持有状态：仓库内无快照，仅有 `runs.lock` 的 `[snapshot]` 记录。
2. 18:33 首版 A2 的 supervisor / keep_awake PID 与原始 err 日志：被 19:37 重跑覆写，仓库内不可复原。
3. 20:32（A2 重跑）与 20:40（awd-only）两个"暂停"时点：仓库文件证据与叙述冲突，需查会话侧指令记录。
4. A1 运行时的 torch/CUDA/cuDNN/Python 精确版本、GPU 驱动、数据清单与词表哈希：均未入 manifest。
5. 逐进程、逐采样的 GPU 占用序列：当日未持久化，无法做细粒度共享排除。
