# A11 attempt03（2026-12-05 19:39:03 起跑，2026-12-05 21:01:20 结束）

Status: DONE。wrapper exit 0；early stop @epoch 11（best epoch 07，best_val_loss 4.261220327232928）；in-run peak 82.41 ℃。

## 本次跑批

- attempt03 在 attempt01（目录污染）与 attempt02（null arm）隔离后重新起跑；起跑前按门禁要求修正了 ctx_v 初始化 / ctx_u 置零。
- 训练 11 个 epoch 后触发 early stop（patience 4）；best checkpoint 为 epoch 07。
- 热记录：491 个采样，peak 82.41 ℃，mean 79.16 ℃，min 53.93 ℃，peak power 88.44 W，peak clock 1905.0 MHz；记录内 `warning` 字段为空。

## 结论数字（`results/both_metrics.json`）

- Test-ID：ppl 89.8176，Top-1 0.2427，Top-5 0.4766
- Test-OOD：ppl 97.3773，Top-1 0.2350，Top-5 0.4640
- `copy_diagnostics.mean_p_generate` 0.8547；参数锚点 9,561,112。

## 热记录文件命名说明

- 本运行目录是在 attempt01 / attempt02 被隔离后重建的，热记录 wrapper 的 attempt 计数器因此从 01 重新起算。
- 最初写成 `thermal-attempt01.json` 的文件实际记录的就是本次 attempt03（19:39:03 起跑、21:01:20 结束、exit 0、peak 82.41 ℃）；已原地改名为 `thermal-attempt03.json`，内容未改动，改名前后 SHA256 一致。

## 口径备注

- 本臂为单 seed（seed 42）单次跑批；上述数字只是这一条快照，不足以据此判定 copy-context 机制有效或无效。
