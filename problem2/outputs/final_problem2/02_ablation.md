# 问题二 · 02 消融实验（主消融 F1 / F2 / F0v2；补充消融 F3 / F4）

## 1. 口径声明

- 三个主消融 run 的 `seed=42`、`p_lomo=0`、`aligned_50`、早停准则（valid masked `S_val`）、
  AdamW(1e-4/1e-4)、batch 32、epochs 50、`patience=8`、bf16 完全一致；差异只有"数据有无缺失增强"与"结构有无缺失感知"。
- masked 视图统一为 **static benchmark**（`--mask-source static`）；**valid 用于选模，test 仅作最终展示**。
- `Gap_MAE = MAE_masked − MAE_clean`、`Gap_Corr = Corr_clean − Corr_masked`、`Gap_Acc`、`Gap_F1` 同型（**正数=退化，越小越好**）。
- `S_val = ¼·[(1−MAE/6) + (Corr+1)/2 + Acc3 + F1_macro]`（回归预测按评价口径 `clip(-3,3)`）。

## 2. run 定义

| run | 结构 | 训练数据 |
|---|---|---|
| **F1** | 完整 MR-Net 结构（不变） | 100% 干净样本（`mask_prob=0`） |
| **F2** | 无缺失感知 / 无动态门控的普通模型（4 开关全关） | 随机连续置零增强（`mask_prob=0.5`） |
| **F0v2** | 完整 MR-Net（主模型） | 同上（`mask_prob=0.5`） |
| F3（补充） | 完整 MR-Net 去重建项（`λ_rec=0`） | 同上 |
| F4（补充） | 完整 MR-Net 去主路径 cross-attention（`use_cross=false`） | 同上 |

## 3. 主消融表（valid，n=728；四指标顺序 MAE / Corr / Acc3 / F1_macro）

| 实验 | clean MAE | clean Corr | clean Acc3 | clean F1 | masked MAE | masked Corr | masked Acc3 | masked F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1（仅 clean 训练） | 0.6099 | 0.6416 | 0.6277 | 0.5895 | 0.6243 | 0.6213 | 0.6126 | 0.5765 |
| F2（仅随机连续掩码增强） | **0.5864** | **0.6644** | 0.6291 | 0.5681 | **0.6023** | **0.6366** | 0.6236 | 0.5648 |
| **F0v2（完整模型）** | 0.6015 | 0.6328 | 0.6113 | 0.5789 | 0.610864 | 0.621292 | **0.6250** | **0.592564** |

**$S_{val}$ 与 Gap**

| 实验 | $S_{val}$(clean) | $S_{val}$(masked) | Gap_MAE | Gap_Corr | Gap_Acc | Gap_F1 |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 0.73410 | 0.72392 | +0.0144 | +0.0203 | +0.0151 | +0.0131 |
| F2 | 0.73292 | 0.72659 | +0.0158 | +0.0278 | +0.0055 | +0.0033 |
| **F0v2** | 0.726581 | **0.7316** | **+0.0094** | **+0.0115** | **−0.0137** | **−0.0137** |

**test 侧（仅作最终展示）**

| 实验 | clean MAE/Corr/Acc3/F1 | masked MAE/Corr/Acc3/F1 |
|---|---|---|
| F1 | 0.6582 / 0.6666 / 0.6740 / 0.6180 | 0.6652 / 0.6554 / 0.6685 / 0.6112 |
| F2 | 0.6437 / 0.6741 / 0.6754 / 0.5858 | 0.6507 / 0.6613 / 0.6726 / 0.5940 |
| F0v2 | 0.6456 / 0.6680 / 0.6644 / 0.6044 | 0.6572 / 0.6572 / 0.6534 / 0.5951 |

## 4. 结论

> **F1→F2 表明随机连续缺失增强是主要鲁棒性来源；F2 在 MAE/Corr 上最好；F0v2 在 Acc3/F1 和综合 $S_{val}$ 上更均衡，并具有较小的缺失退化幅度。因此完整模型的价值主要体现为均衡性与稳定性，而非所有单项指标全面占优。**

补充说明（不改动结论）：

- F0v2 的 valid masked `S_val`（0.7316）是三者最高；valid clean `S_val`（0.7266）低于 F1/F2，
  这与"以 masked valid 选模"的口径一致（§1.5）。
- F0v2 的 `Gap_MAE`（+0.0094）与 `Gap_Corr`（+0.0115）是三者最小；`Gap_Acc`/`Gap_F1` 为负，
  即 masked 视图在这两项上略优于 clean，幅度（0.0137）落在单 seed 波动范围内。
- 未出现"所有缺失感知模块均显著有效"的证据：本表为**单 seed** 比较，条目间差异多在 ±0.01 量级，
  不做显著性声明。

## 5. 补充消融（F3 去重建 / F4 去 cross-attention）

| 实验 | split | clean MAE | clean Corr | clean Acc3 | clean F1 | masked MAE | masked Corr | masked Acc3 | masked F1 | $S_{val}$(masked) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F3（λ_rec=0） | valid | 0.6009 | 0.6393 | 0.6140 | 0.5695 | 0.6093 | 0.6276 | 0.6154 | 0.5734 | 0.725267 |
| F3（λ_rec=0） | test | 0.6492 | 0.6666 | 0.6671 | 0.5987 | 0.6586 | 0.6564 | 0.6479 | 0.5793 | 0.736397 |
| F4（use_cross=false） | valid | 0.6136 | 0.6312 | 0.6099 | 0.5783 | 0.6242 | 0.6184 | 0.6168 | 0.5876 | 0.727383 |
| F4（use_cross=false） | test | 0.6442 | 0.6705 | 0.6616 | 0.5967 | 0.6523 | 0.6619 | 0.6465 | 0.5889 | 0.739414 |

> **变化均处于单 seed 约 ±0.01 的波动范围内，仅作辅助观察，不作显著性结论。**

## 6. 复现命令

```bash
# problem2/ 下，conda multimodal
python -m src.train    --config configs/f1_clean_only.yaml --run-name f1
python -m src.evaluate --config configs/f1_clean_only.yaml --run-name f1
python -m src.train    --config configs/f2_mask_only.yaml  --run-name f2
python -m src.evaluate --config configs/f2_mask_only.yaml  --run-name f2
python -m src.train    --config configs/f3_no_recon.yaml   --run-name f3
python -m src.evaluate --config configs/f3_no_recon.yaml   --run-name f3
python -m src.train    --config configs/default.yaml --run-name f4 --no-cross
mv outputs/f4_ovr outputs/f4
python -m src.evaluate --config configs/default.yaml       --run-name f4
```
