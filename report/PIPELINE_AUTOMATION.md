# 流水线无人值守监督器（Pipeline Supervisor）

本文界定“上一臂结束 → 门禁 → 起下一臂”的全自动衔接段。监督脚本：
`code/tools/pipeline_supervisor.py`；停机条件模块：`code/tools/pipeline_stops.py`；
单测：`code/tests/test_pipeline_supervisor.py`。门禁判定在
`code/tools/post_arm_gate.py`，监督器只读取门禁 verdict 与 `stop_condition`，
不复制其阈值与硬闸逻辑。

监督器只做编排与判定落盘；它不训练、不杀进程、不改 `state/training_queue.json`。
队列臂条目由人工/编排侧写入，监督器只读。

## 1. 命令行

```text
python code/tools/pipeline_supervisor.py --chain <arm_id>[,<arm_id>...] [--dry-run]
    [--queue-file <path>] [--poll-interval <seconds>]
```

- `--chain`：有序臂链，监督器逐对处理 `(chain[i-1], chain[i])`。
- `--dry-run`：只做一次磁盘证据巡检，不跑门禁 `--apply`、不启动任何臂。
- 非 dry-run 下按 `--poll-interval`（默认 15 s）轮询上一臂的磁盘证据。

退出码：

| 退出码 | 含义 |
|---|---|
| 0 | 链处理完成，或 dry-run 巡检时上一臂仍在跑（未启动下一臂） |
| 3 | 命中停机条件；`state/control/pipeline_halt.json` 已落盘 |
| 1 | 未分类错误，fail-closed |

## 2. 状态机

每一对臂依次经过下列阶段；阶段写入心跳 `state/control/pipeline_supervisor.json`
的 `phase` 字段。

| 阶段 | 进入条件 | 动作 | 失败回退 |
|---|---|---|---|
| `waiting_prev` | 监督器启动 / 进入下一臂对 | 轮询磁盘证据，确认上一臂结束（见 §5） | 上一臂仍存活则继续等待，不启动下一臂 |
| `gating` | 上一臂已结束 | 调用 `post_arm_gate.run_gate(prev, next, apply=...)`，复用其硬闸、阈值、pytest 子集、preflight 判定 | 按 §4 自愈清单重试；连续耗尽则命中停机条件 |
| `launching` | 门禁 `cleared` / `launched` | apply 路径下门禁已通过 `train_queue.start` 拉起；dry-run 只记录 `would-launch` | 启动被队列后端拒绝计入 lease 失败计数 |
| `cooldown` | 下一臂已释放 | 读取既有 `inter_arm_cooldown.json` 做臂间冷却；此阶段状态记为 `cooldown`，**不计 idle**，语义与队列 `state="cooldown"` 一致 | 冷却不触发任何停机 |
| `next` | 冷却结束 | 推进到链中下一对臂 | — |
| `halted` | 命中任一停机条件 | 写 `pipeline_halt.json`，审计行落盘，以退出码 3 退出 | 不自动恢复，转 §7 人工接管 |

### 心跳字段（`state/control/pipeline_supervisor.json`）

```json
{
  "chain": ["seed43", "C1_copy_embed"],
  "index": 1,
  "current_arm": "seed43",
  "phase": "waiting_prev",
  "updated_at": "2026-12-04T16:24:54+08:00",
  "pid": 10228,
  "arms": [],
  "counters": {"crash_attempts": 0, "gate_holds": 0, "lease_failures": 0, "test_red": 0}
}
```

每条已结束臂的结果块在 `arms[]` 中，键固定，缺失写 `null`：

| 字段 | 来源 |
|---|---|
| `arm_id` | 臂 id |
| `exit_code` | 包装器 `finished.json` / `supervisor.exit.txt` 解析出的退出码 |
| `started_at` | `thermal/started.json` 的 `started_at`，回退活动记录 |
| `ended_at` | 监督器记录结果块的当前时间 |
| `seconds` | `ended_at - started_at` 秒数；无起始时间为 `null` |
| `standby_events` | `standby_events.window_report` 在该时间窗内读到的 Kernel-Power 506 次数；读不到为 `null` |
| `best_val_ppl` | 指标文件记录的 val ppl，缺 loss 时按 `exp(best val loss)` 推导 |
| `standby_warning` | 仅当 `standby_events > 0` 时附加：`epoch timing inflated by S0 standby; not a throughput datum` |

审计行追加到 `state/audit.log`，字段风格沿用 `train_queue.audit`：
`时间 source=pipeline_supervisor command=<事件> arm=<臂> pid=<pid> [standby=<N>]`。

### `report/ARM_RESULTS.md` 结果册

每条臂结束、写心跳 `arms[]` 的同一处，监督器把该臂结果块同步到
`report/ARM_RESULTS.md`：`## <arm_id>` 一节，两列表格（`字段 | 值`），21 个固定字段，
取不到写 `null`，不省键。字段顺序：`status / attempt / exit_code / started_at /
ended_at / wall_clock_s / standby_events / params / expected_params / best_val_ppl /
best_epoch / test_id_ppl / test_id_top1 / test_id_word_ppl / test_ood_ppl /
test_ood_top1 / test_ood_word_ppl / seed / resumed / lock_mhz / note`。

- `params` 取指标文件里 model 级实建参数；`expected_params` 取 `parse_arm` 锚点；
  两者不一致时 `note` 写 `ANCHOR_MISMATCH expected=X actual=Y`（该臂仍由门禁硬闸拦截，
  这里只留证）。
- 幂等：同一 `arm_id` 重复结束（自愈重试、resume）覆盖该节，不追加第二份；
  `attempt` 记录当前次数，重试成功保留最后一次 attempt 数据，`note` 写 `attempts=N`。
- 该文件只由监督器追加/更新；`report/TRAINING_PLAN_V2.md`（含 §13.16/13.17 结论表）
  不在此流程内，禁止改动。

### 门禁 verdict 与退出码

门禁 Stage 1 区分三种情况，各自有明确 verdict：

| Stage 1 情况 | verdict | 退出码 | 输出 |
|---|---|---|---|
| prev 仍在训练（active_run 指向它 / holder pid 存活 / 新鲜证据） | `pending` | 2 | `[gate] prev=<id> still running; wait` |
| prev 已结束但 results 缺失 / 不可解析 | `hold` | 2 | `[hard] hold: <缺哪个文件>` |
| 参数锚点不符 | `hold` | 2 | `[hard] hold: ... expected=X actual=Y` |

其余 verdict 与退出码：`test_failed`=3、`preflight_failed`=4、
`launch_refused`=5、`cleared`/`launched`=0、未分类错误=1。

门禁返回 dict 带 `stop_condition`（1..6 或 `null`）：条件 1（非有限指标）、
2（锚点 / 恒等）、3（机制有害）由门禁判定并回传；监督器读到非空
`stop_condition` 直接落 `pipeline_halt.json`，不二次判定。条件 4 / 5 / 6
由监督器自己的扫描负责；崩溃退出后的二次自愈判定留在监督器自愈循环里。

### 分支判定范围

T128 三分支表（`tie_holds_under_more_params` / `tie_holds_width_matters` /
`c1_conclusion_downgraded`，阈值 76.2272 / 70.8240）只对 untied@128 锚点臂
成立。其余臂（seed43、`C1_copy_embed`、`C1_inter_甲` 等机制臂）记为
`mechanism_arm`，唯一阈值是机制有害上限 `74.3652`（C1 锚点 70.8240 × 1.05）：
`best_val_ppl > 74.3652` → `hold` + `stop_condition=3`；`<= 74.3652` 继续走
pytest / preflight / launch。

门禁 CLI 默认就打印人类可读行（`[hard]` / `[branch]` / `[pytest]` /
`[preflight]` / `[verdict]`，`flush=True`）；`--json` 时再额外输出完整结果 JSON。

### Threshold discipline

任何用于卡流程的阈值，必须在报告里先写清三件事：**分子是什么、分母是什么、为什么某些样本该进分母 / 该被排除**；说不清分母的阈值不许用来卡流程。

- **分子**：被判定的那个量（指标、计数、差值），注明取自哪个文件、哪一级聚合。
- **分母**：阈值对照的基准（绝对下限 / 锚点 × 系数 / 成对对照臂）；没有对照基准的绝对阈值必须显式写“无”。
- **样本范围**：哪些样本进分母、哪些排除（例如 VOID 臂、带测试集泄漏的臂不进结论对照），排除理由要留痕。

## 3. 停机条件（一等公民，显式落盘 + 非零退出）

命中任一条件即写 `state/control/pipeline_halt.json`：
`{code, reason, arm_id, evidence, at}`，并以退出码 **3** 退出。禁止静默 idle。

| code | 条件 | 分子 | 分母 / 样本范围 | 触发判定 | `evidence` 数字 |
|---|---|---|---|---|---|
| 1 | 数值崩溃 / 二次崩溃 | 该臂 best val loss、best val ppl；或二次失败时的退出码 | 无（绝对有效性检查）；样本范围为该臂验证集汇总指标，不按子集拆分 | 指标 best val loss 或 ppl 为 NaN/Inf（门禁硬闸回传 `stop_condition=1`）；或非 0 退出（退出 10 暂停除外）且一次自愈后仍失败（监督器自愈循环） | 非有限 loss/ppl 值，或二次失败的退出码 |
| 2 | 锚点 / 恒等失败 | 实建参数计数 − 锚点参数；α=0 恒等路径 CPU logits 最大绝对差；tied 输出存储与嵌入是否同一对象 | 无（一致性绝对检查）；参数锚点分母为架构表 `(tied, width) → expected_params` | `parse_arm` 的 `expected_params` 与实建模型参数不符；α=0 恒等路径 CPU logits max abs diff ≥ `1e-5`；tied 臂输出存储与嵌入恒等断言失败 | 参数差值 / logits 最大绝对差 / 1.0（恒等断言失败） |
| 3 | 机制有害 | 该臂 `best_val_ppl` | 无（绝对阈值）；判据来源为 C1 锚点 `70.8240 × 1.05 = 74.3652`，不对照某一条机制臂 | tied 臂 best val ppl > `74.3652`（C1 锚点 `70.8240 × 1.05`） | 该臂 best val ppl |
| 4 | 温度升级链走完 | 台账事故计数（derate 之后新增事故数） | 无（流程状态计数）；样本范围为本次监督周期内热台账记录的全部 incident | 只读 `thermal_ladder.json` 与 `thermal_incidents.json`：台账 `halted`，或降到 1800 MHz 后再犯（derated 后第 4 起） | 事故计数 |
| 5 | 资源 / 租约 / 门禁反复 | 可用磁盘 GB；租约连续失败次数；门禁连续 hold 次数 | 磁盘下限 3 GB；自愈预算各 2 次（租约失败、门禁 hold 分别计数，不互相抵扣） | 磁盘可用 < 3 GB；run_dir 租约冲突连续两次自愈失败；门禁连续两次 hold | 可用 GB / 租约失败次数 / hold 次数 |
| 6 | 结论级反转 | `tied_ppl − untied_ppl`（同宽度一对臂） | 无（成对比较）；样本范围为同 hidden/embed 宽度、仅 tying 不同的两条臂的验证 ppl；VOID / 泄漏臂排除在对照之外 | 同宽度 tied 的 val ppl 不再优于 untied（`tied_ppl >= untied_ppl`，读两条臂的 `both_metrics.json`） | `tied_ppl - untied_ppl` |

条件 4 只读取既有热台账，监督器不写热策略、不改锁频；条件判定函数全部在
`pipeline_stops.py`，可脱离 GPU 单独单测。

## 4. 自愈清单（门槛，不停机）

下列阈值由监督器自己扛过去并重试，**不写停机记录**：

| 阈值 | 处理 | 预算 |
|---|---|---|
| 单次超温暂停（退出 10 / PAUSED） | 走既有 resume 路径在原 run_dir 续训；暂停预算由队列 `MAX_RESUMES` 管理 | 队列侧 3 次 |
| 一次 resume 失败 | 自愈重放一次门禁 / 重新 apply；第二次仍非 0 才命中条件 1 | 监督器 1 次 |
| 测试红一次 | 门禁 pytest 子集重跑一次；第二次仍红命中条件 1 | 监督器 1 次 |
| 门禁 hold / preflight 失败 / 启动拒绝 | 计入 `gate_holds`，重试；连续两次命中条件 5 | 监督器连续 2 次 |
| 租约冲突 | 计入 `lease_failures`，重试；连续两次命中条件 5 | 监督器连续 2 次 |

## 5. 上一臂结束的磁盘证据

监督器不信内存态，结束判定全部读磁盘，顺序如下：

1. 队列状态落在终态（`done / PAUSED / ABORTED / FAILED / PAUSED_FINAL`）→ 视为结束，
   退出码从 `thermal/finished.json` 或 `supervisor.exit.txt` 解析。
2. 否则查 `state/control/active_run.json` 与 run_dir 证据：supervisor pid 存活，或
   `training.log` / `thermal/heartbeat.json` 在新鲜窗口内被写过 → 仍在跑，继续等待。
3. pid 已退出且 `results/both_metrics.json`（含 `results/*_metrics.json` 回退）存在 →
   视为结束。
4. 其余情况：无终态证据，继续等待。

## 6. 待机事件标注（不参与判定）

每条臂结束时，监督器用该臂 `started.json` 时间到当前时间作窗口，调用
`standby_events.window_report(start, end)` 读取 Kernel-Power 506/507。
`standby_events > 0` 只在结果块与审计行做标注并附 `standby_warning`，
**不触发任何停机条件**，也不改变退出码。

### 6.1 显示器常亮策略（2026-12-04 变更，2026-12-05 加固）

- 现行口径：训练期间显示器必须常亮。preflight 的 resource 级别 fail-closed
  检查下列设置，任一不满足即拦截：
  - `STANDBYIDLE` / `HIBERNATEIDLE` / `VIDEOIDLE` 的 AC/DC 索引均为 `0`；
  - `LIDACTION`（合盖动作）AC/DC 均为 `0`（不采取任何操作），registry 与
    `powercfg /query SUB_BUTTONS LIDACTION` 双源交叉校验，不一致即 fail；
  - 屏保关闭：`HKCU\Control Panel\Desktop` 的 `ScreenSaveActive=0`、
    `ScreenSaveTimeOut=0`（未设置视为 0；非 0 直接 fail，detail 带实际值）。
- keep-awake 伴随进程在长期存活的主线程上持有 `ES_CONTINUOUS |
  ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED`，每个周期在同一线程重申持有，
  臂结束后在 `finally` 路径一并释放。运行期断言：启动宽限 30 s 后、之后每
  10 分钟解析自身 `powercfg /requests`，`DISPLAY:` 段必须能看到本进程树内的
  python 持有者（解析兼容中文「无。」与英文 `None.`）；看不到则写
  `keep_awake-violation.json` 标记与日志行，以非零码退出，监督器把该臂标记为
  `screen_guard_failed`（审计命令 `screen-guard-failed`），不静默继续。
- 变更时间：2026-12-04；原因：用户要求（`policy: display_always_on`）。
  2026-12-05 补入合盖、屏保、休眠 idle 检查与运行期 DISPLAY 持有者断言。
- 历史说明：旧规则曾允许熄屏——仅禁止系统进入 Modern Standby，`VIDEOIDLE`
  保留 300 s / 180 s，屏幕到点仍会关闭；该旧口径（`display_sleep_allowed`）
  已于 2026-12-04 被本策略反转取代。

### 6.2 ASUS 显示控制组件只读排查（2026-12-05）

排查对象为计划任务/进程 `ASUS Monitor Control` 与 `ASUSSmartDisplayControl`，
全程只读，未改动任何第三方配置。

| 组件 | 计划任务状态 | 触发 | 可执行文件 | 对应进程 |
|---|---|---|---|---|
| ASUS Monitor Control | Running | 登录触发（`MSFT_TaskLogonTrigger`） | `C:\Program Files\ASUS\ASUS Monitor Control\AsMonitorControl.exe` | `AsMonitorControl.exe` (PID 16036) |
| ASUSSmartDisplayControl | Running | 登录触发（`MSFT_TaskLogonTrigger`） | `C:\Program Files (x86)\ASUS\ASUS Smart Display Control\ASUSSmartDisplayControl.exe` | `ASUSSmartDisplayControl.exe` (PID 16008) |

- 安装目录内未发现 json/ini/xml/config 类配置文件；`HKLM\SOFTWARE\ASUS\`
  下两个组件的注册表键只记录版本/显示名，未发现显示超时、自动熄屏、休眠或
  屏保覆盖类取值。
- 结合组件用途（Monitor Control 为外接显示器 OSD/功能控制；Smart Display
  Control 为面板 overdrive/ELMB 类面板功能控制），未发现其携带自动熄屏或
  屏保设置；实际 idle 超时仍以 Windows 电源方案为准（已读回
  `STANDBYIDLE/HIBERNATEIDLE/VIDEOIDLE/LIDACTION` AC/DC 均为 0）。
- 结论：本次黑屏根因不指向这两个 ASUS 组件；若后续 ASUS 软件更新引入面板
  省电策略，以本节同样的只读方式复核注册表与安装目录配置即可。

## 7. 人工接管

1. **停监督器**：终止心跳 `pid` 对应进程即可；监督器不持有训练租约，不会带走训练树。
   正在跑的臂由其包装器与队列租约独立守护。
2. **查停机原因**：读 `state/control/pipeline_halt.json` 的 `code / reason / evidence / arm_id`；
   门禁细节另见 `state/gates/<prev>__<next>.json`，租约拒绝见 `state/control/last_refusal.json`。
3. **修复后恢复**：人工处理对应根因（改代码 / 修数据 / 清租约 / 解除热停机），
   删除或轮转旧的 `pipeline_halt.json`，再重新拉起监督器；它会从磁盘证据重新对齐链位置。
4. **gated / blocked 臂**：监督器不会自动释放；是否放行仍走既有门禁与人工决策。
5. **不要绕过证据判定**：不要手工把队列状态改成 `done` 来催促下一臂；结束以磁盘
   退出码与指标文件为准。

## 8. 当前链上的一次 dry-run 巡检示例

```text
$ python code/tools/pipeline_supervisor.py --chain seed43,C1_copy_embed --dry-run
[supervisor] phase=waiting_prev arm=seed43 status=running pid=15456 reason=supervisor or training evidence still live
[supervisor] dry-run: arm C1_copy_embed will not be started while seed43 is live
exit=0
```

seed43 仍在训练时，监督器识别到存活证据，不重复启动、不调用门禁。seed43 结束后，
detached 起来的监督器会：读到终态证据 → 记录 seed43 结果块（含待机标注）→ 跑门禁 →
`cleared` 后释放 `C1_copy_embed` → 进入臂间冷却，再推进链尾。

## 9. A11 两次起跑事故（2026-12-05）

### 9.1 时间线（一行一次尝试）

| 尝试 | 拉起时间 | train 起始 | 结束 / 现场 | 证据状态 | 判定 |
|---|---|---|---|---|---|
| attempt01 | 18:00:03（wrapper pid 15464） | 18:02:10 | 18:02:40 心跳后整树消失；无 `[CLEANUP] keep_awake stopped`、无 `supervisor.exit.txt`、无 `thermal/finished.json`、`wrapper.err.log` 为空 | `launch.pid.json` `job_detached: false`；目录改名隔离为 `*.attempt01-polluted`，`ATTEMPT01_NOTE.md` 留证 | 外部 job / 会话回收整棵 detachable 子树；非包装器拒绝 |
| attempt02 | 18:10:38（wrapper pid 15680） | 18:12:41 | 跑完 epoch 01–05；epoch01 train 4.9740 / val 4.5116 / ppl 91.07，`alpha 1.469670`、`log_tau -1.988431`；温度 78–80 ℃、SM 1905 MHz、DISPLAY 由 python.exe 持有 | checkpoint `epoch_01.pt`…`epoch_05.pt` 保留；队列 `PAUSED`、`pause_count=1` | 死分支被用户暂停；归档改名由主线处理，本轮代码 / 文档不碰 `runs/` |

### 9.2 attempt01 证据污染说明

- `training.log` 里 18:00:05 的 “epoch 01 | batch 1400 …” 进度行来自同期另一路
  冒烟进程 `train.py --copy-aux-loss 0.5`（pid 3540），它把输出指向同一 run
  目录；这些行早于真实 18:02:10 起始，**不能当作 A11 进度证据**。
- 目录已改名隔离 `a11-tied256-copyctx-s42.attempt01-polluted`，未删除任何文件；
  真实证据清单见其中 `ATTEMPT01_NOTE.md`。

### 9.3 launcher 修复

- `code/tools/b3_launch_detached.py` 新增 `resolve_command_head()`：裸
  `powershell` 在 PATH 被剥离 System32 的会话里 `Popen` 报 `WinError 2`
  （门禁表现为 `launch_refused: detached launcher non-zero`）；现先
  `shutil.which` 解析，回退到
  `C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe`。
- 断离 job：默认尝试 `CREATE_BREAKAWAY_FROM_JOB`；父 job 不允许 breakaway
  （`ERROR_ACCESS_DENIED`，winerror 5）时降级为隔离控制台附属路径，并在
  `launch.pid.json` 的 `breakaway` 块与旁车 `*.breakaway-audit.json` 审计记录
  中标注 `degraded` 与原因，不许静默；`--no-breakaway` 可显式跳过尝试。

### 9.4 冒烟 / 试跑路径规范

- 任何冒烟、试跑、单测前向 / 反向探针的输出目录**不得**落在仓库 `runs/`
  子树内，必须位于 `tempfile.gettempdir()` 系统临时目录下。
- 断言函数：`code/tests/smoke_dirs.py :: assert_smoke_dir_outside_runs(path)`；
  覆盖测试：`code/tests/test_smoke_dir_guard.py`（`runs/...` 被拒、临时目录
  通过、仓库非临时路径被拒）。

### 9.5 attempt03 收尾（2026-12-05）

- 起跑 19:39:03，结束 21:01:20；wrapper exit 0；early stop @epoch 11
  （best epoch 07，best_val_loss 4.261220327232928）；in-run peak 82.41 ℃。
- 热记录改名：目录在 attempt01 / attempt02 隔离后重建，wrapper 的 attempt
  计数器从 01 重新起算；原 `thermal/thermal-attempt01.json` 实际记录的就是
  本次 attempt03，已原地改名为 `thermal/thermal-attempt03.json`，内容未改动，
  改名前后 SHA256 一致。
- 状态收敛：队列 `A11_tied256_copyctx_s42` 由 `running` 收敛为 `done`；
  `results/both_metrics.json` 与 `results/rank_stats.json` 已落盘；该臂非活臂，
  不再重启。
- 收尾证据见 run 目录 `ATTEMPT03_NOTE.md`；热记录 491 个采样，mean 79.16 ℃、
  min 53.93 ℃、peak power 88.44 W。

## 10. 测试方法学：恒等测试与活性测试缺一不可

- **恒等测试（identity）**：保证改动没有改坏底座——`alpha=0` 时开 flag 模型
  与不开 flag 模型 logits 逐位一致，既有参数逐位相同。它只证明“分支不参与
  输出”，**不证明分支能被训练打开**。
- **活性测试（liveness）**：保证机制真的在动——走真实构造路径（不手工覆盖
  权重、不手填 α），跑优化步后机制专属参数必须出现非零更新。它不复核底座
  数值是否被改动。
- **本次暴露的交集缺口**：先前两条测试各测一半——恒等测试在零初始化上复核
  逐位一致；旧梯度测试靠手工把 `ctx_v/ctx_u/W_q` 填成非零、把 `alpha` 填
  0.1 再反向，证明的是“分支活着时梯度能流”，而不是“构造函数初始化后分支
  是活的”。两者交集（**真实初始化 + 优化步后参数必须动**）此前无人覆盖，
  双零冻结的死分支因此溜过门禁。
- **收口**：preflight model 级新增 `mechanism_liveness` 门禁，按臂收集机制
  专属参数（interlayer `key_proj/value_proj/alpha`；copy
  `W_q/alpha/log_tau/ctx_u/ctx_v`；lemma 头参数），优化后零更新即 fail，
  detail 报参数名；不适用臂不误报。
