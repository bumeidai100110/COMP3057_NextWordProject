# 给下一位 Agent 的接手文档

你接手的是 HKBU COMP3057 Topic 6 的词级 next-word language model 项目。本文不依赖原聊天窗口即可使用。先用仓库实际状态校准，再开始修改；不要重跑已经完成的实验来“确认环境”。

## 1. 先定位与读取

- 执行环境：Windows 本机 `client:582478:2011435169489435`，设备名“ROG没带”。云主机 `vm` 看不到本机 D 盘。
- 仓库：`D:\Desktop\作业\COMP3057\3057Project`
- Git：`D:\Desktop\作业\Git\cmd\git.exe`，不在 PATH。
- Python：`D:\Anything\python\python.exe`；不要使用没有 torch 的 bare `python`。
- 远端：`https://github.com/bumeidai100110/COMP3057_NextWordProject.git`，私有库。

本文编制基线是 `636f559`；本次 `D-0018` / `T-0008` 会在其上形成新提交。**接手时以 `git log -1`、远端位置和 `state/STATE.md` 为最终事实。**

按以下顺序读，不要全量通读历史文档：

1. `state/STATE.md`：当前状态、活动进程、待批准事项、下一步。
2. `report/PROJECT_RECOMMENDATIONS.md`：完整分析、建议和术语字典。
3. 目标区域的 `agent.md`：只读你将要修改的区域。
4. 对应决策与原始 JSON：不要从聊天或二手 Markdown 抄数字。

先执行：

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
$git = "D:\Desktop\作业\Git\cmd\git.exe"
$py = "D:\Anything\python\python.exe"
& $git status --short --branch
& $git log -5 --oneline --decorate
& $py code\tools\agentops.py sync-facts --check
& $py code\tools\agentops.py pid list
```

代码、注释、标识符和日志字符串一律使用英文。回复用户使用中文。数值结果默认保留四位小数；四位小数不是四位有效数字。

## 2. 当前最重要的结论

### 2.1 当前最佳 canonical 模型是 `both`

来源：`runs/2026-11-24-four-variant/results/comparison.json`，seed 42，WORD / `word_target` 口径。

| 变体 | Test-ID ppl | Test-OOD ppl |
|---|---:|---:|
| `basic` | 130.2244 | 147.1123 |
| `attn` | 125.0361 | 138.6625 |
| `copy` | 127.6663 | 136.1767 |
| `both` | **122.8137** | **132.1327** |

`both = attention + pointer-copy`，不是 attention + morphology。B0 的 bootstrap 只比较了 `attn` 与 `basic`，不能把它当成 `both` 的区间证明。

canonical 指标路径是 `test_id.subsets.word_target.perplexity`；不要误用 `test_id.perplexity` 的 ALL 数值。

### 2.2 数据契约

- 8 本训练书按每本连续 80/10/10 切分；Test-ID 是各书最后 10% 的尾部。
- Persuasion (`pg105`) 与 Great Expectations (`pg1400`) 完全留出为 Test-OOD，绝不参与训练、词表或调参。
- `min_freq=3`，总词表 ID 10,624，context 32，窗口不跨书或 split。
- headline 是排除标点的 WORD；同时保留 ALL、top-1、top-5。
- canonical 四变体的 best-checkpoint 选择指标是 ALL；当前训练默认是 WORD。比较时必须显式统一，不可静默混用。

### 2.3 已经否决或未成立的路线

不要在没有新证据时重开以下工作：

- B1 的 attention 温度、位置编码、二者组合：全部未获胜，`D-0015`。
- B2 层间 attention：因 B1 未获胜而条件关闭；**从未实现，不是已实验证伪**。
- B4 的 BPE 16k / 3k：两臂均否决，`D-0016`。相对 `attn` 的 Test-ID 分别差 **+45.6626% / +35.1385%**；相对当前最佳 `both` 差距更大。
- 全局 char-CNN 形态改造、字符串前缀聚类、标点粘词、额外 copy head、加长上下文、`nvidia-smi -pl`。
- 把 paired window bootstrap 说成训练 seed 方差；当前很多结果仍是 n=1。

## 3. B3 数据现状

B3 只完成“找数据”，尚未接入训练，任务卡是 `T-0007`。

- 57 个规范书名解析成功，56 本下载并通过自身头部校验，1 本源站 404。
- 40 本入选，19 个作者，共 **8,891,179 token**。
- 唯一逐本来源表：`data/candidates/manifest.csv`。
- 入选清单：`data/candidates/selection.json`。
- 格式对拍：`data/candidates/format_check.json`。
- 原始 txt 与 `GUTINDEX.ALL` 在 `data/candidates/_cache/`，已 gitignore，通过 manifest 复现。

**不要为了生成日志重跑 `pick_canonical.py`。**它可能把已校验 manifest 重新覆盖成 pending，清掉 bytes/sha256；之前已经发生过一次并修复。

建议的下一阶段是先取 `selection.json` 轮转顺序前 15 本（15 个作者、3,070,304 token）做受控数据臂，而不是直接全量 40 本。先保留原词表，分离“更多数据”和“重建词表”两种影响，并新增逐书 LOBO。该建议尚未获得训练批准。

## 4. 训练与 GPU：必须照做

### 4.1 当前纪律

决策：`D-0017`、`D-0018`。

1. 训练只串行，不并发。
2. wrapper 立即测温；**严格 `<55 °C`**才启动，等于 55 不放行。
3. 未通过时每 60 秒再测，60 分钟超时返回 125，子进程不启动。
4. 通过后 wrapper 自动锁 SM clock 到 1950 MHz。
5. 训练中每 10 秒采样；85 °C 持续 10 分钟应停止并记为热事件。
6. 子进程退出后 wrapper 在 `finally` 中自动 `-rgc`，包括非零退出。
7. `idle` 与 `in-run` 温度必须在台账中分别标注。

旧文档的“固定至少 5 分钟”没有真正落实；B4 第二臂曾以 77 °C、49% 利用率直接开始。现在不要再手动采用零等待连跑。

### 4.2 安全命令模板

先有新任务卡和用户明确的 L3 训练批准，再使用：

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
$py = "D:\Anything\python\python.exe"
$run = "runs\2026-11-28-new-run"

& $py code\tools\gpu_thermal_log.py `
  --interval 10 `
  --cooldown-below 55 `
  --cooldown-interval 60 `
  --cooldown-timeout 3600 `
  --lock-mhz 1950 `
  --label "new-run" `
  --out "$run\thermal.json" `
  -- $py code\train.py `
  --variant both `
  --early-stop-metric all `
  --output-dir "$run\checkpoints" `
  --results-dir "$run\results"

$exitCode = $LASTEXITCODE
nvidia-smi --query-gpu=clocks.sm,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader
```

`--early-stop-metric all` 用于 canonical 复现；新实验若改用 `word`，所有对照臂必须一致并在任务卡中声明。把 `$run` 改成新目录，绝不能指向已有 canonical run。

wrapper 已自动锁频/解锁，不需要外层重复执行。若 wrapper 被强制杀掉、窗口被关闭或机器异常断电，`finally` 可能无法运行，必须先查 GPU；仍处于锁定状态时手动执行 `nvidia-smi -rgc` 并记录。

温控单测不会训练或真实改时钟：

```powershell
& $py code\tests\test_gpu_thermal_log.py
```

当前记录：`THERMAL-02`，6 项测试全部通过。

## 5. 治理规则：不要绕过

- `D-0008` 是协议，`D-0012` 是 L3 分级；根目录 `agent.md` 是精简后的控制页。
- 非平凡工作先在 `state/tasks/T-####.md` 声明 `owned`、`forbidden`、`acceptance`、`budget`、`base_commit`。
- 训练、push/publish/release、不可撤销操作都是 L3；没有用户明确事先批准就是不做。
- 历史 run 只读。新 seed、数据或配置必须新目录。
- `report/M2_IMPLEMENTATION_REPORT.md`、已提交 proposal 等冻结文档不能改；`report/PROJECT_OVERVIEW.md` 是历史规划材料，不是当前事实。
- `state/DECISIONS.md` 与 `state/agents.md` 由工具生成，不手改。
- 报告数字必须能追溯到 JSON；不要从本接手文档二次转抄成新实验结论。

常用命令：

```powershell
& $py code\tools\agentops.py state-index
& $py code\tools\agentops.py sync-facts --check
& $py code\tools\agentops.py task-audit T-0007
& $py code\tools\agentops.py gate g0
& $py code\tools\agentops.py gate g1
```

更新 decision/task 元数据后重新跑 `state-index`。门禁 fail closed；不要用 `--no-verify` 绕过。

## 6. Git、远端与 CI

```powershell
$git = "D:\Desktop\作业\Git\cmd\git.exe"
& $git status --short --branch
& $git diff --check
& $git log -5 --oneline --decorate
```

- 使用 HTTPS + `D:/Desktop/作业/Git/mingw64/bin/git-credential-manager.exe`。
- `gh` 位于 `C:\Program Files\GitHub CLI\gh.exe`。调用前先 `Remove-Item Env:GITHUB_TOKEN -ErrorAction SilentlyContinue`，环境变量里的 token 属于另一账号，会让私有库 API 返回 404。
- 保持线性 `main` 历史；不要 destructive reset/clean，不要 force push。
- 下一位 agent 没有继承本次任务的 push 授权；新提交需要新的明确批准。

提交前后按门禁自身要求执行：

```powershell
& $py code\tools\agentops.py state-index
& $py code\tools\agentops.py gate g1
& $git add -A
& $git commit -m "English commit subject citing D-00xx"
& $py code\tools\agentops.py gate g2
```

G2 检查 clean tree，所以要在提交后运行；如果门禁要求的内容发生变化，先解决再 commit/push。push 后核对本地与 `origin/main` 的提交，并查看 CI，而不是只看命令返回 0。

## 7. 当前开放事项与推荐顺序

### 优先处理

1. 最终 report/video 与模型叙述统一为 `both` 最优，避免旧文档继续写 `attn` 全局最佳。
2. 用现有 checkpoint 补 `both` 相对 `basic` / `attn` / `copy` 的 paired bootstrap；这不需要重新训练。
3. Test-OOD 分书报告 Persuasion 与 Great Expectations，避免合并指标掩盖差异。
4. 若要训练，先考虑 `both` 的 seed 43/44，显式统一 early-stop 规则；再考虑 B3 的 15 本数据臂。

### 尚未拍板，不能当成已批准任务

- B3 phase 2 的 15 本或 40 本规模、词表是否重建、LOBO 具体实现。
- `min_freq` 扫描、专名特征、`'s` 拆分、连字符合并。
- 层间 attention 或更廉价的 layer mixing。当前预期值低，不应先于上述事项。
- batch-size 扫描。
- B4 是否补更多 seed；两臂差距远大于已测窗口噪声，当前已否决。
- `T-0001` 仍 open 且 expiry 已过；接手时审查是关闭、延期还是由新任务替代，不要静默忽略。

完整理由与预算估算见 `report/PROJECT_RECOMMENDATIONS.md`。

## 8. 常见坑

- PowerShell 双引号字符串中的反引号是转义符；复杂替换优先用单引号字面串或 Python 文件 API。
- `both` 是 attention+copy；`attn+morph` 才是 attention+形态双头。
- 原始 checkpoint 与部分 token-loss npz 被 gitignore，不代表可以随意删除本机文件。
- 不要编辑已填充 run 来“修正文档”；新分析写到新结果文件，并保留原输入。
- 不要把格式匹配写成风格完全匹配；B3 目前只有书目、来源与表面统计证据。
- 不要把 unknown=0 当成 perplexity 改善；B4 已直接证明两者不是一回事。
- 不要把测试窗口很多当成训练种子很多；n=1 的限制必须保留。
- 新增模型默认开关不能破坏旧 checkpoint 的加载和复现。

## 9. 本次交接新增内容

- `D-0018` / `T-0008`：温控与文档整理边界；实现提交为 `df71330`。`D-0019` 随后关闭临时文档编辑窗口，温控纪律继续有效。
- `code/tools/gpu_thermal_log.py`：55 °C 冷却、1950 MHz 自动锁频、异常自动解锁。
- `code/tests/test_gpu_thermal_log.py`：6 项无训练单测。
- `agent.md`、`README.md`、`state/README.md`：合计字节数减少 **68.6244%**。
- `report/PROJECT_RECOMMENDATIONS.md`：整体分析、建议与术语字典。
- 本文：独立接手入口。

开始时不需要恢复旧聊天。读完 `STATE.md`、相关任务卡和目标 JSON 后，就可以提出一个明确、受控的下一步。
