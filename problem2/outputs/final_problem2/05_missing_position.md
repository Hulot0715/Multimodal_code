# 问题二 · 05 缺失位置规律

## 1. 实验口径

- 模型：冻结的 **F0v2** checkpoint（best epoch 6），只读加载、无梯度更新。
- 数据：`aligned_50` **valid**，n = 728；`seed=42`；受控扰动（同一样本重复测量）。
- 条件：`r = 0.3`、**三模态共享同一连续区间全部遮蔽**，区间位置三选一：
  `front → start = 0`、`middle → start = clip(round(L_shared/2 − L_miss/2), 0, L_shared − L_miss)`、`back → start = L_shared − L_miss`。
- 只有位置改变，区间长度与模态组合完全相同（`n_changed_frames` = 15609，$R_{\text{frame}}$ = 0.2898），
  因此三个条件是**同一批样本上的同长度扰动**，位置效应可比较。

## 2. 缺失位置表

| 位置 | MAE↓ | Corr↑ | Acc3↑ | F1_macro↑ | Δpred 中位 | $R_{\text{energy}}$ |
|---|---:|---:|---:|---:|---:|---:|
| clean(r=0) 参照 | 0.6015 | 0.6328 | 0.6113 | 0.5789 | 0.0000 | 0.0000 |
| front（前部） | **0.6229** | **0.6088** | **0.5920** | **0.5526** | 0.0862 | 0.2870 |
| middle（中部） | 0.6006 | 0.6209 | 0.6099 | 0.5788 | 0.0723 | 0.2787 |
| back（后部） | 0.6130 | 0.6193 | 0.6154 | 0.5786 | 0.0818 | 0.2874 |

## 3. 结论

> **前部缺失在四项指标上均表现最差，是最稳定的位置效应；middle 与 back 差异较小且不同指标下排序不完全一致。**

补充观察（不改动结论）：

- front 相对 clean 的退化在四项上同向：MAE +0.0214、Corr −0.0240、Acc3 −0.0192、F1 −0.0263，
  是本组唯一四项一致最差的位置。
- middle 与 back 的相对排序随指标变化：MAE 上 middle（0.6006）优于 back（0.6130），
  而 Acc3 上 back（0.6154）高于 middle（0.6099）；F1_macro 两者几乎相同（0.5788 vs 0.5786）。
  因此**不写成严格 front > back > middle 的总排序**。
- Δpred 中位在三个位置分别为 0.0862 / 0.0723 / 0.0818，front 与 back 的预测扰动都大于 middle。
- 该组是三模态同时在位，与 04（单模态缺失）不可直接横向比较。

## 4. 复现命令

```bash
# problem2/ 下，conda multimodal
python -m src.mask_sweep --config configs/default.yaml \
    --checkpoint outputs/f0v2/checkpoints/best.pt --split valid \
    --regularity-dir outputs/f0v2/regularity
python scripts/redraw_final_figures.py
```

产物：`outputs/f0v2/regularity/position.csv`；正式图 `outputs/final_problem2/figures/fig_position.png`。
