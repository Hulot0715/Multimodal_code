# 问题二 · 01 主模型（F0v2）基础性能表

## 1. 口径声明

- 主模型：**F0v2**（完整 MR-Net：缺失感知编码 + mask-aware cross-attention + 可用性感知动态融合 + 跨模态重建辅助 + 分类/回归双头）。
- 数据集：`aligned_50`（附件2）；`seed=42`；正式缺失评测口径 **`mask_source=static`**（冻结 benchmark × 记录真值 `q`）；`p_lomo=0`。
- checkpoint：`problem2/outputs/f0v2/checkpoints/best.pt`（best epoch = 6 / 14，早停 `patience=8`，训练 411.8 s，参数量 1.98 M，md5 `d8c5581ac4329746037a78d7cb1ab8f3`）。
- 指标：MAE↓、Pearson Corr↑、三分类 Accuracy↑、F1_macro↑；Agreement = 回归符号（经 `clip(-3,3)`）与三分类预测的一致性率↑；`S_val = ¼·[(1−MAE/6) + (Corr+1)/2 + Acc3 + F1_macro]`↑。
- **valid 用于模型选择与早停，test 仅作最终结果展示**，不参与任何模型/超参决策。

## 2. 主结果表

| split | view | n | MAE↓ | Corr↑ | Acc3↑ | F1_macro↑ | Agreement↑ | S_val↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| valid | clean | 728 | **0.6015** | **0.6328** | 0.6113 | 0.5789 | 0.7788 | 0.726581 |
| valid | masked (static) | 728 | 0.610864 | 0.621292 | **0.6250** | **0.592564** | 0.7747 | **0.731600** |
| test | clean | 727 | **0.645594** | **0.668035** | **0.664374** | **0.604384** | 0.8363 | 0.748794 |
| test | masked (static) | 727 | 0.657176 | 0.657214 | 0.653370 | 0.595083 | 0.8294 | 0.741883 |

**valid 侧退化幅度（Gap，越小越好）**：`Gap_MAE +0.0094 / Gap_Corr +0.0115 / Gap_Acc −0.0137 / Gap_F1 −0.0137`
**test 侧退化幅度**：`Gap_MAE +0.0116 / Gap_Corr +0.0108 / Gap_Acc +0.0110 / Gap_F1 +0.0093`

其中 `Gap_MAE = MAE_masked − MAE_clean`、`Gap_Corr = Corr_clean − Corr_masked`、`Gap_Acc`、`Gap_F1` 同型定义（正数表示 masked 比 clean 退化）。

## 3. 观测

1. valid 上 masked 视图的 `S_val`（0.7316）**高于** clean 视图（0.7266）：Acc3（0.6113→0.6250）与 F1_macro（0.5789→0.5926）在 masked 下略升，MAE（0.6015→0.6109）与 Corr（0.6328→0.6213）略降。四项变化的绝对量均在 **0.011–0.014** 量级，属于单 seed 波动范围（见 §8.7 局限）。
2. test 上 clean→masked 四项一致轻微退化（MAE +0.0116、Corr −0.0108、Acc3 −0.0110、F1 −0.0093），方向与 valid 的 MAE/Corr 一致。
3. 冻结 benchmark 的实际扰动强度：请求缺失率中位 0.2963，实际帧删除率中位 **R_frame = 0.2857**，能量删除率中位 **R_energy = 0.2048**（`R_energy/R_frame` 中位比 0.7168 < 1，掩码偏向命中低能量帧）。因此"masked 相对 clean 变化很小"有其数据侧解释，不能据此断言模型对所有缺失强度都免疫。
4. 预测输出（评价口径 `clip(-3,3)` 之前）的最大绝对值 `raw_absmax`：valid clean 2.4510 / valid masked 2.4255；test clean 2.3960 / test masked 2.4612。全部落在 `[-3,3]` 内，最终结果仍统一按 `clip(-3,3)` 处理。

## 4. 复现命令

```bash
# problem2/ 下，conda multimodal
python -m src.train    --config configs/default.yaml --run-name f0v2
python -m src.evaluate --config configs/default.yaml --run-name f0v2 --mask-source static
```

产物：`outputs/f0v2/{valid_metrics.json, test_metrics.json, summary.json, predictions.csv}`；
static benchmark 的 `q` 记录 md5：valid `99f9fcef`、test `469a4a6f`（`outputs/f0v2/invariance_after.json`）。
