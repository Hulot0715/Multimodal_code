# 问题二 · 09 题目要求覆盖表（Requirement Checklist）

逐条对应赛题对问题二的要求（建模原理、结构、目标函数、训练方案、关键参数、三类缺失规律、消融、验证集性能、可视化、错误归因、附件3 全量预测、分类与回归评价、可复现材料）。
完成度标记：**PASS** = 有落盘产物可查；路径为工作区相对路径；章节指 `docs/problem2_实验报告.md`（v1.7）与 `problem2/方案设计.md`（v2.6）。

| # | 题目要求 | 完成度 | 文件路径 | 文档章节 |
|---:|---|:---:|---|---|
| 1 | 鲁棒模型建模原理 | **PASS** | `problem2/src/models/`、`problem2/outputs/final_problem2/10_paper_ready_summary.md`、`docs/problem2_模型建立_数学推导.md`（论文用稿 §1–§3、§13） | 实验报告 §1.3、§5.1「总览」、§9「文献机制与本文改造」；方案设计 §14.2 |
| 2 | 网络结构（缺失感知编码 / cross-attention / 动态融合 / 双头） | **PASS** | `problem2/src/models/model.py`、`problem2/outputs/f0v2/config_resolved.json`、`docs/problem2_模型建立_数学推导.md`（§4–§8、§11、§16 代码对照表） | 实验报告 §5.2「缺失感知编码器（含 all-missing 分支）」、§5.3「Mask-aware Cross Attention」、§5.4「跨模态特征恢复」、§5.5「可用性感知动态融合」、§5.6「双头」 |
| 3 | 目标函数（F0v2 实际启用项：MSE + 0.3·CE + 0.2·重建；一致性/极性项 $\lambda_s=\lambda_p=0$） | **PASS** | `problem2/src/models/model.py::loss_components`、`problem2/configs/default.yaml`、`problem2/outputs/f0v2/summary.json`（各 loss 分量）、`docs/problem2_模型建立_数学推导.md`（§9、§12） | 实验报告 §5.7「目标函数（含表示一致性）」、§5.4（$\mathcal L_{\mathrm{rec}}$ 仅在人工遮蔽位计算）；方案设计 §14.3 |
| 4 | 训练方案（掩码增广、混合训练、选模与早停） | **PASS** | `problem2/src/{train.py, masks.py, dataset.py}`、`problem2/configs/default.yaml` | 实验报告 §6「数据管线」（§6.1–§6.5）、§7「训练与选模」（§7.1–§7.3） |
| 5 | 关键参数（超参数与协议参数） | **PASS** | `problem2/configs/default.yaml`、`problem2/outputs/final_problem2/08_reproducibility_manifest.md`（§4 参数表）、`problem2/outputs/final_problem2/03_missing_rate.csv`（$r$、$L_{\text{miss}}$ 口径） | 实验报告 §7.1「超参数」；方案设计 §14.3 |
| 6 | 缺失模态**类型**对性能的影响 | **PASS** | `problem2/outputs/final_problem2/04_missing_modality.md` / `.csv`、`outputs/f0v2/regularity/modality.csv`、`outputs/final_problem2/figures/fig_modality_type.png` | 实验报告 §8.6.5「缺失模态类型规律」；方案设计 §14.5 |
| 7 | 缺失**位置**对性能的影响 | **PASS** | `problem2/outputs/final_problem2/05_missing_position.md` / `.csv`、`outputs/f0v2/regularity/position.csv`、`outputs/final_problem2/figures/fig_position.png` | 实验报告 §8.6.6「缺失位置规律」；方案设计 §14.5 |
| 8 | 缺失**时长/缺失率**对性能的影响 | **PASS** | `problem2/outputs/final_problem2/03_missing_rate.md` / `.csv`、`outputs/f0v2/regularity/rate.csv`、`outputs/final_problem2/figures/fig_rate_vs_metrics.png` | 实验报告 §8.6.4「缺失率 / 缺失时长规律」（含 $L_{\text{miss}}$、$r=L_{\text{miss}}/L_{\text{shared}}$ 口径）；方案设计 §14.5 |
| 9 | 消融实验 | **PASS** | `problem2/outputs/final_problem2/02_ablation.md` / `.csv`、`outputs/{f1,f2,f3,f4,f0v2}/` | 实验报告 §8.6.2「主消融：F1 / F2 / F0v2」、§8.6.3「补充消融：F3 / F4」；方案设计 §14.4 |
| 10 | 验证集基础性能 | **PASS** | `problem2/outputs/final_problem2/01_main_performance.md` / `.csv`、`outputs/f0v2/valid_metrics.json` | 实验报告 §8.6.1「F0v2 正式主结果」；方案设计 §14.2–§14.3 |
| 11 | 可视化分析（≥3 张正式图） | **PASS** | `problem2/outputs/final_problem2/figures/{fig_rate_vs_metrics, fig_modality_type, fig_position}.png`（200 dpi、中文标题坐标轴、标注 valid/n=728/F0v2/controlled perturbation） | 实验报告 §8.6.7「正式图（问题二最终版）」 |
| 12 | 错误归因 | **PASS** | `problem2/outputs/final_problem2/07_error_analysis.md`、`outputs/f0v2/error_cases.md`（5 典型 + 2 缺失对照） | 实验报告 §8.6.8「典型错误案例」 |
| 13 | 附件3 全量预测（30 条） | **PASS** | `problem2/outputs/final_problem2/problem2_attachment3_predictions.csv`（30 行）、`problem2/outputs/final_problem2/06_attachment3_summary.md`、`outputs/f0v2/attachment3_stats.json` | 实验报告 §8.6.9「附件 3 最终预测摘要」（无标签 → 只报分布） |
| 14 | 分类评价（Accuracy / F1） | **PASS** | `problem2/outputs/final_problem2/01_main_performance.*`（Acc3 / F1_macro 行）、`outputs/f0v2/test_metrics.json` | 实验报告 §8.6.1、§8.6.2 |
| 15 | 回归评价（MAE / Pearson correlation） | **PASS** | `problem2/outputs/final_problem2/01_main_performance.*`（MAE / Corr 行）、`outputs/f0v2/test_metrics.json` | 实验报告 §8.6.1、§8.6.2 |
| 16 | 可复现材料（代码 / 配置 / checkpoint / 环境 / 说明） | **PASS** | 代码 `problem2/src/`；配置 `problem2/configs/`；checkpoint `problem2/outputs/f0v2/checkpoints/best.pt`（md5 `d8c5581ac4329746037a78d7cb1ab8f3`）；环境 `environment.yml`、`problem2/introduction2.md`（§环境）；复现说明 `problem2/outputs/final_problem2/08_reproducibility_manifest.md`；仓库 `README.md`（问题二无独立 README，复现说明以 08 号文件为准） | 实验报告 §2「实验环境」（§2.1–§2.3）、附录 A「关键命令」 |

## 备注

- 问题二共 **16 项**要求，全部有落盘产物与文档章节对应。
- 全部数字来自现有 `problem2/outputs/` 与 `problem2/results/` 的落盘 JSON/CSV，未重新训练、未重新评测、未改动 benchmark 与 checkpoint。
- 已知边界（不影响覆盖度）：F0-a/F0-b/F0-c 三项开关消融未单独执行（主模型已默认关闭 $\lambda_{\mathrm{con}}$ 与 $\lambda_{\mathrm{pc}}$）；F6 为简化版（不做 MixedLM / Holm）；附件3 无标签故不报指标；单 seed 结果，条目间差异多在 ±0.01 量级。

**问题二题目要求覆盖：16/16 PASS**
