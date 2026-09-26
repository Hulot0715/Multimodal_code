# 问题二 · 04 缺失模态类型规律

## 1. 实验口径

- 模型：冻结的 **F0v2** checkpoint（best epoch 6），只读加载、无梯度更新。
- 数据：`aligned_50` **valid**，n = 728；`seed=42`；受控扰动（同一样本重复测量）。
- 条件：`r = 0.3`、`position = middle`、**每次只遮蔽一个模态，其余两个模态完全干净**；
  区间长度与位置协议与缺失率实验一致（故不同模态的 `n_changed_frames` 相同，均为 5203）。
- `Δpred 中位` = |ŷ_masked,i − ŷ_clean,i| 的中位数（clean 参照 = r=0，评价口径 `clip(-3,3)`）。

## 2. 缺失模态类型表

| 被遮模态 | MAE↓ | Corr↑ | Acc3↑ | F1_macro↑ | Δpred 中位 | $R_{\text{energy}}$ |
|---|---:|---:|---:|---:|---:|---:|
| clean(r=0) 参照 | 0.6015 | 0.6328 | 0.6113 | 0.5789 | 0.0000 | 0.0000 |
| text | 0.6035 | 0.6192 | 0.6099 | 0.5771 | **0.0547** | 0.1911 |
| audio | 0.6014 | 0.6343 | 0.6071 | 0.5739 | 0.0244 | 0.0588 |
| vision | **0.5987** | 0.6335 | **0.6168** | 0.5817 | 0.0197 | 0.0288 |

（$R_{\text{energy}}$ 三个模态差异大，是因为同一区间长度下不同模态该区段的能量占比不同；该列仅为辅助解释。）

## 3. 结论

> **文本缺失对回归性能和预测输出扰动影响最大；视觉模态缺失总体影响较弱；分类 F1 在不同模态之间差异较小，因此不作绝对排序。**

补充观察（不改动结论）：

- 文本缺失时 Corr 从 0.6328 降至 0.6192（−0.0136），是三者中唯一明显下降的；Δpred 中位 0.0547，
  是 audio（0.0244）与 vision（0.0197）的 2.2–2.8 倍，即**文本缺失对预测输出的扰动最强**。
- 视觉缺失时 MAE（0.5987）与 Acc3（0.6168）均略优于 clean，F1_macro 亦略升（0.5817）；
  幅度均在 ±0.02 以内，只能表述为"视觉模态缺失总体影响较弱"，不构成"视觉不重要"的结论。
- 分类侧 F1_macro 四个条件分布在 0.5739–0.5817 之间（极差 0.0078），差异很小，故**不作 F1 的绝对排序**。
- 该组为单模态缺失；三模态同时缺失的组见 03（缺失率/时长）与 05（缺失位置）。

## 4. 复现命令

```bash
# problem2/ 下，conda multimodal
python -m src.mask_sweep --config configs/default.yaml \
    --checkpoint outputs/f0v2/checkpoints/best.pt --split valid \
    --regularity-dir outputs/f0v2/regularity
python scripts/redraw_final_figures.py
```

产物：`outputs/f0v2/regularity/modality.csv`；正式图 `outputs/final_problem2/figures/fig_modality_type.png`。
