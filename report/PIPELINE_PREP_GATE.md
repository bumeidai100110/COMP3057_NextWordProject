# 流水线预备门禁与状态机（Post-Arm Gate）

本文界定“当前臂结果出来 → 分析判定 → 放行 / 拦下”这一段。门禁脚本：`code/tools/post_arm_gate.py`；单测：`code/tests/test_post_arm_gate.py`。阈值与退出码以代码常量为准，本文不另设一套。

## 1. 状态机：`prepared → tested → gated → preflight_passed → launched`

| 级别 | 由谁写入 | 通过条件（脚本与退出码） | 失败回退 |
|---|---|---|---|
| `prepared` 预备完成 | 执行层（worker / 人工），在当前臂训练期间提前写好下一臂代码、`arm_spec` 与原子测试，队列臂 args 定稿 | 代码与测试文件就位；臂定义可被 `parse_arm(arm)` 解析（解析校验在 `nwlm.arm_spec`，锚点取 `spec.expected_params`） | 回到“改代码”，补齐后重新进入 `prepared` |
| `tested` 测试通过 | 门禁脚本阶段 3，经 subprocess 跑 pytest 子集：`test_arm_spec.py`、`test_preflight_arm.py`、`test_training_queue.py`，带 `-p no:cacheprovider` | pytest 退出码 **0** | 任何 pytest 失败 → 回到“改代码” → 改完重跑 `tested`；对应 verdict=`test_failed`，退出码 **3**。此阶段不触发 preflight、不启动 |
| `gated` 门禁判定通过 | 门禁脚本阶段 1–2（硬闸 + 阈值判定） | 硬闸全部满足：上一条 `results/both_metrics.json` 存在且可解析；best val loss 有限（非 NaN / Inf）；`test_id`、`test_ood` 存在；参数总数与 `parse_arm(prev).expected_params` 一致；prev 的 run_dir 存在。通过后按 §2 阈值归入分支 | 任一硬闸不过 → verdict=`hold`，退出码 **2**；**不跑 pytest、不 preflight、不产生任何启动动作**。回到结果复核 / 改代码。降级分支只要求改报告措辞，不改代码，seed43 仍照跑 |
| `preflight_passed` 训练前检查通过 | 门禁脚本阶段 4，subprocess 调用 `code/tools/preflight_arm.py --arm <next>`；四级顺序 contract → data → model → resource | preflight 退出码 **0** 才放行（其失败退出码 **2**） | verdict=`preflight_failed`，退出码 **4**，不启动；回到改代码 / 修配置，重跑 `tested` |
| `launched` 已启动 | 仅 `--apply` 路径：门禁调用 `train_queue.start(source="gate")`，由队列后端守卫 blocked 臂、run_dir 占用与 lease；拒绝时理由写入 `last_refusal` | `start()` 返回 `ok: true`。dry-run 只写 `would_launch: true`，不算 `launched` | verdict=`launch_refused`，退出码 **5**；查队列守卫与 `state/control/last_refusal.json`，不跳臂、不自动重试 |

> 门禁内部执行顺序固定：硬闸 → 阈值判定 → pytest 子集 → preflight → 启动决策。任一阶段失败即停，结果写入 `state/gates/<prev>__<next>.json`。硬闸先于阈值判定；`hold` 状态下后续阶段一律不执行。

## 2. 三条阈值分支（best val ppl）

阈值常量定义在 `code/tools/post_arm_gate.py`：`T128_VAL_PPL_ABOVE_C0 = 76.2272`（C0：untied@256，16,693,526 参数）、`T128_VAL_PPL_AT_OR_BELOW_C1 = 70.8240`（C1：tied@256，9,479,190 参数）。指标文件只存 loss 时，val ppl = `exp(best val loss)`。

| 分支 | 条件（best val ppl） | 分支标识 | 结论 | code_change | 对报告的影响 |
|---|---|---|---|---|---|
| A | `ppl > 76.2272` | `tie_holds_under_more_params` | tie 收益在参数更多时仍成立 | `none` | 无需修改措辞 |
| B | `70.8240 < ppl ≤ 76.2272` | `tie_holds_width_matters` | tie 成立，但嵌入宽度有影响 | `none` | 无需修改措辞 |
| C | `ppl ≤ 70.8240` | `c1_conclusion_downgraded` | C1 的结论降级为“窄嵌入 + 共享矩阵”的联合效应 | `none` | **必须**按 JSON 中 `report_action`（level=`required`）修改报告措辞；seed43 的 args 不变，臂仍照跑 |

三个分支 `proceed_ok` 均为 `true`，即下一臂 args 都不需要改动；本轮验证的是“无代码改动直接放行”路径。边界归属：等于 76.2272 落入 B；等于 70.8240 落入 C。

## 3. 退出码对照

| 退出码 | verdict | 含义 |
|---|---|---|
| 0 | `cleared` / `launched` | dry-run 全绿（未启动）/ `--apply` 全绿（已启动） |
| 2 | `hold` | 硬闸未过，拦下 |
| 3 | `test_failed` | pytest 子集失败，回退改代码 |
| 4 | `preflight_failed` | 下一臂 preflight 未过 |
| 5 | `launch_refused` | 队列后端拒绝启动 |
| 1 | `error` | 未分类错误，fail-closed |

## 4. T128 结果出来后的命令序列（dry-run 先行）

```powershell
Set-Location -LiteralPath "D:\Desktop\作业\COMP3057\3057Project"
$py = "D:\Anything\python\python.exe"

# 1) dry-run：只判定、不启动；先看 verdict / branch / code_change / would_launch
& $py code\tools\post_arm_gate.py --prev T128 --next seed43 --json

# 2) 核对产物 state/gates/T128__seed43.json：
#    verdict=cleared、code_change=none、would_launch=true、pytest 与 preflight 均 ok

# 3) 确认无误后才 --apply，由队列后端启动下一臂
& $py code\tools\post_arm_gate.py --prev T128 --next seed43 --apply --json
```

门禁内部代跑的两条命令（人工通常不直接调用，留作排查对照）：

```powershell
& $py -m pytest code\tests\test_arm_spec.py code\tests\test_preflight_arm.py code\tests\test_training_queue.py -p no:cacheprovider -q
& $py code\tools\preflight_arm.py --arm seed43
```
