# 问题二 · 03 缺失率 / 缺失时长规律

## 1. 实验口径（受控扰动 controlled perturbation）

- 模型：冻结的 **F0v2** checkpoint（`outputs/f0v2/checkpoints/best.pt`，best epoch 6），**只读加载、无任何梯度更新**。
- 数据：`aligned_50` **valid**，n = 728；`seed=42`；同一批样本在每个条件上**重复测量**，样本自身难度被控制住。
- 条件：`position = middle`，**三模态（text+audio+vision）共享同一连续区间全部遮蔽**；区间 `[start, start+L_miss) ⊆ [0, L_shared)`，每模态至少保留 50%。
- 缺失时长口径：`aligned_50` 不提供逐帧时间戳，因此**缺失时长以连续缺失对齐位置数 $L_{\text{miss}}$ 表示**，归一化缺失比例 $r = L_{\text{miss}} / L_{\text{shared}}$。
  $L_{\text{shared}} = \min_m L_m$（$L_{\text{text}}$ 取 `text_bert.attention_mask` 非零个数，$L_{\text{audio}}/L_{\text{vision}}$ 取最后一个非零帧 +1），本实验 $L_{\text{shared}}$ 中位 = 22；15 条样本 $L_{\text{shared}} = 0$ 恒不可被掩码（其 $r$ 条件退化为 clean）。
- 指标口径同主结果：回归预测按评价口径 `clip(-3,3)`；`Δpred` = |ŷ_masked − ŷ_clean|（clean 参照 = middle / r=0）。

## 2. 缺失率 / 时长表

| r | $L_{\text{miss}}$ 中位 | MAE↓ | Corr↑ | Acc3↑ | F1_macro↑ | $R_{\text{frame}}$ | $R_{\text{energy}}$ | Δpred 中位 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0（clean 参照） | 0 | 0.6015 | 0.6328 | 0.6113 | 0.5789 | 0.0000 | 0.0000 | 0.0000 |
| 0.1 | 2 | 0.6005 | 0.6306 | 0.6140 | 0.5842 | 0.0980 | 0.0930 | 0.0294 |
| 0.3 | 7 | 0.6006 | 0.6209 | 0.6099 | 0.5788 | 0.2898 | 0.2787 | 0.0723 |
| 0.5 | 11 | 0.6113 | 0.6116 | 0.5962 | 0.5650 | 0.4813 | 0.4605 | 0.1088 |

（$R_{\text{frame}}$ = 实际帧删除率；$R_{\text{energy}}$ = 被遮位置能量占全体支持区能量之比；两者均按评价样本总体统计。）

## 3. 结论

> **总体上缺失程度增加会削弱模型性能；Corr 随 r 增加持续下降，小缺失率下 MAE/Acc/F1 存在轻微波动，r=0.5 时退化最明显。**

补充观察（不改动结论）：

- Corr 从 0.6328（r=0）单调降至 0.6116（r=0.5），Δ = −0.0212，是本组中方向最稳定的退化信号。
- MAE 在 r=0.1、0.3 与 clean 基本持平（0.6005 / 0.6006 vs 0.6015），在 r=0.5 升至 0.6113；
  Acc3 与 F1_macro 在 r=0.1 略升（0.6140 / 0.5842）、r=0.5 明显下降（0.5962 / 0.5650）——存在轻微非单调波动，因此**不描述为"所有指标严格单调下降"**。
- 预测扰动 Δpred 随 r 单调增大（0 → 0.0294 → 0.0723 → 0.1088），说明缺失确实进入了模型并改变了输出，而非被静默忽略。
- 实际删除强度低于请求强度（如 r=0.5：$R_{\text{frame}}$=0.4813、$R_{\text{energy}}$=0.4605），即掩码偏命中低能量帧，这是"退化幅度偏小"的数据侧解释之一。

## 4. 复现命令

```bash
# problem2/ 下，conda multimodal；只读 checkpoint，不重训
python -m src.mask_sweep --config configs/default.yaml \
    --checkpoint outputs/f0v2/checkpoints/best.pt --split valid \
    --regularity-dir outputs/f0v2/regularity
python scripts/redraw_final_figures.py    # 重绘正式图（仅显示层）
```

产物：`outputs/f0v2/regularity/{rate.csv, regularity.json}`；正式图 `outputs/final_problem2/figures/fig_rate_vs_metrics.png`。
9 个 (位置, r, 模态子集) 组合的双跑一致性检查全部 `identical=True`（`max_abs_pred_diff = 0.0`）。
