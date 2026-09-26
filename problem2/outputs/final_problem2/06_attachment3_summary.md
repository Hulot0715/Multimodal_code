# 问题二 · 06 附件3 预测摘要

## 1. 预测配置

| 项 | 值 |
|---|---|
| 样本数 | 30 |
| 唯一 id 数 | 30（无重复） |
| 主模型 | F0v2（完整 MR-Net） |
| checkpoint | `problem2/outputs/f0v2/checkpoints/best.pt`（best epoch 6）<br>md5 `d8c5581ac4329746037a78d7cb1ab8f3` |
| 文本接口 | **ROUTE_A**（直接使用附件3 `text_bert` 提供的 BERT 特征，与附件2 `text` 字段一致性验证通过，相对误差 1e-6 量级） |
| 特征版本 | `aligned_50`（与附件2 训练/评测同一版式） |
| 连续零游程检测阈值 | `L_min = 2`（过滤单帧结构性零值；仅用于附件3 无标签场景的可用性推断） |
| 输出文件 | `problem2/outputs/final_problem2/problem2_attachment3_predictions.csv`（等价源文件 `problem2/results/problem2_attachment3_predictions.csv`） |

## 2. 预测分布（仅分布，无指标）

| 项 | 值 |
|---|---|
| 类别计数 | Negative **3** / Neutral **12** / Positive **15** |
| 回归强度范围 | **min −1.1386 / max 1.4711** |
| 回归强度均值 | 0.2954 |
| 强度分箱 | [−3,−2) 0；[−2,−1) 2；[−1,0) 4；[0,1) 22；[1,2) 2；[2,3] 0 |
| `n_all_missing`（text / audio / vision） | 0 / 0 / 0 |
| `n_all_modalities_missing`（三模态同时全缺失） | 0 |

## 3. 重要口径声明

1. **附件3 不提供标签**，因此本文对附件3 **只报告预测分布，不报告 Accuracy / F1 / MAE / Pearson Corr**；
   任何在附件3 上给出的指标都将是无依据的。
2. 附件3 的缺失检测是**无监督推断**（连续零游程 + `L_min=2` + 有效长度估计 $\hat L = \max\{L_{\text{text}}, L_{\text{audio-last}}, L_{\text{vision-last}}\}$）；
   当所有模态在真实序列尾部同时缺失时，该估计与 padding 在观测上**不可辨识**，这是无标签专项数据本身的信息限制。
3. 30 条样本的预测强度全部落在 `[−1.4711, 1.1386]` 内，未触及回归输出上限，也**未触发三模态全缺失兜底分支**。
4. 预测强度分布集中在 `[0,1)`（22/30）与 `[1,2)`（2/30），即专项集以弱正到中性为主；
   该分布描述**不代表**官方标签分布。

## 4. 逐样本预测

完整 30 条见 `problem2_attachment3_predictions.csv`，列：

| 列 | 含义 |
|---|---|
| `id` | 附件3 样本 id |
| `classification_prediction` | 三分类预测（0 = Negative，1 = Neutral，2 = Positive） |
| `regression_prediction` | 回归强度预测（评价口径 `clip(-3,3)`） |

## 5. 复现命令

```bash
# 1) 文本缓存（附件3 走 ROUTE_A，需 scholarflow 环境：transformers 4.48.3）
python -m src.precompute_attachment3_text
# 2) 附件3 全量预测（problem2/ 下，conda multimodal）
python -m src.predict_attachment3 --config configs/default.yaml --run-name f0v2
```
