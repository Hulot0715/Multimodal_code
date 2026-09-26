# 问题三 提交物清单与风险核对

> **用途**：提交前的自检清单。逐项对照赛题「附件提交要求」与论文正文条款，并给出**体积实测**与**风险分级**。
> **数据来源**：赛题原文（`problem3/reference/00_赛题原文_2026研赛E题.docx`）、实验报告 §12.3–§12.5、本文件中的体积均为**实测值**。

---

## 1. 结论摘要

| 项目 | 结论 |
|---|---|
| 应提交物是否齐备 | ✅ **齐备**（详见 §2） |
| 论文条款 §4(1)–(5) 覆盖 | ✅ **齐备**（详见 §5） |
| 附件体积 | ✅ 建议提交包实测 **11.73 MB**，限额 50 MB，余量充足 |
| 身份信息 | ✅ 直接交付物（附件 4 CSV / 解释卡 / 论文素材稿）**0 命中**；仅实验报告一处第三方机构名，见 R-3 |
| 阻塞项 | **无** |
| 需人工决策项 | 4 项（R-2 / R-3 / R-5 / R-6） |

---

## 2. 赛题「附件提交要求」逐项对照

| 应提交物 | 本项目对应产物 | 状态 |
|---|---|---|
| 问题 3 核心代码 | `problem3/src/`（配置/数据/预处理/指标/工具）+ `problem3/experiments/baseline_cross_attn/`（20 个脚本 + `models/`）+ `problem3/experiments/baseline_cross_attn/configs/` | ✅ |
| 说明文档 | `docs/problem3_实验报告.md`（v1.22）、`problem3/方案设计.md`、`docs/problem3_论文正文素材.md` | ✅ |
| 模型参数文件 | `outputs/default/checkpoints/best.pt`（6.34 MB，含 config 快照与 valid 指标） | ✅ |
| 配置文件 | `configs/default.yaml`（正式）+ 7 份对照/实验 config（`textmask.yaml`、`ablation_*.yaml`×6） | ✅ |
| 运行环境说明 | `environment.yml`、`problem3/requirements.txt`、实验报告 §2 版本表 | ✅ |
| **附件 4「预测与解释结果 CSV」** | `outputs/explain_phaseD/predictions_with_explanation.csv`（**20 行 × 125 列**，最终交付版） | ✅ |
| 附件 3 结果（问题 2 范畴） | 不在问题三范围；已核实就位于 `problem2/data/test/{对齐版本,未对齐版本}/附件3_*.pkl`（各 30 条） | 不适用 |

**配套解读材料（建议随附，非独立要求）**：`evidence_by_target.csv`（40 行长表）、`outputs/explain_phaseD/cards/`（20 张典型样本解释卡）、`outputs/explain_phaseD/figures/`（5 张图形式解释卡）、`outputs/text_evidence_v1/local_occlusion_attach4.csv`（A/V 局部时序定位，含秒与关键帧）、`local_occlusion_windows_attach4.csv`（候选窗口明细，供复算）、`outputs/paper_figures/`（论文统一导出图 8 项）。

---

## 3. 建议的提交包与体积核算（实测）

| 类别 | 路径 | 体积 |
|---|---|---:|
| 代码 | `problem3/src/` + `experiments/baseline_cross_attn/*.py`（20 个）+ `models/` + `configs/` | 0.50 MB |
| 模型参数 | `outputs/default/checkpoints/best.pt` | **6.34 MB** |
| 附件 4 主交付 | `predictions_with_explanation.csv` | 0.03 MB |
| 附件 4 配套 | `evidence_by_target.csv` + `cards/`(20) + `figures/`(5) | 1.34 MB |
| 局部证据原始表 | `local_occlusion_attach4.csv` + `local_occlusion_windows_attach4.csv` | 0.11 MB |
| 论文图 | `outputs/paper_figures/`（含 manifest） | 2.70 MB |
| 验证集分析产物 | `outputs/valid_analysis/` | 0.41 MB |
| 文档 | 实验报告 + 方案设计 + 论文素材稿 | ~0.3 MB |
| 环境 | `environment.yml` + `requirements.txt` | <0.01 MB |
| **合计** | | **≈ 11.73 MB** |

> **限额对照**：赛题要求附件总大小 **≤ 50 MB**。上表为**筛选后**体积，余量约 38 MB。

---

## 4. 风险项（按严重度排序）

### R-1（高）代码目录**不可整包提交**
`problem3/experiments/` 目录**实测 80.0 MB**——因为其下 `outputs/` 含全部 checkpoint、中间 CSV/JSON、WAV/PNG 等。**若把 `experiments/` 或整个 `problem3/` 直接打包，会瞬间超出 50 MB 限额。** 必须按 §3 清单筛选后再打包。
> 建议：另建一个干净的提交目录（如 `submit/`），只复制 §3 列出的路径。

### R-2（中）仓库根目录的审阅 ZIP **不是**赛题交付物
根目录现有 `phaseGA_final_review.zip`（**22.40 MB**），是**内部审阅包**（含 6 个消融臂的 `best.pt`）。
- **不得**把它计入附件，也**不得**把仓库根目录整体打包提交；
- 若确需给评审演示，应单独说明其为过程材料而非交付物。
> 说明：早前的 `phaseD_final_review.zip`、`phaseE_fa_final_review.zip` 当前已不在仓库根目录（本地已清理）。

### R-3（低）实验报告中的**第三方机构名**
实验报告 §17.5（本地文献核对记录）含被引论文作者的机构名（如"武汉大学""苏州大学""台州学院"等），属**第三方论文信息，不是本队身份信息**。已扫描确认：附件 4 CSV、40 行长表、20 张解释卡、论文正文素材稿中**0 命中**任何身份类关键词（队号/学号/姓名/手机/邮箱等）。
> 若评审对"严禁出现身份信息"从严解释，建议提交前删除 §17.5 的机构名或改为匿名表述。

### R-4（低）附件 4 极性输出的口径
附件 4 的极性输出采用**分类头 argmax**。Phase F-A 的中性偏置实验判定为 `keep_argmax`（未采纳），故**未使用任何决策阈值偏置**。
> 若评审问及"是否使用了决策阈值"，答复须与实验报告 §22 一致，**不得**声称使用了中性偏置。

### R-5（中）文献 [3] 的 PDF 未就位
赛题参考文献 [1]–[10] 中，本仓库 `problem3/reference/` **仅缺 [3]**（Yang Z, Li M. *Factorize, Reconstruct, Enhance: A Unified Framework for Multimodal Sentiment Analysis*. CVPR 2026）。
- 论文的**参考文献表必须完整列出 [1]–[10]**（条目可直接从赛题原文照抄，见论文素材稿 §12）；
- 本地缺的只是**核对用 PDF**；在补入前，正文中**不建议**对 [3] 作方法/页码级具体引用；
- **不应**从非授权渠道下载。

### R-6（低）`reference/` 目录中有 4 个不在赛题清单内的文件
`CMU_MOSEI_Original_ACL2018.pdf`、`Li_AlignMamba_...CVPR_2025_paper.pdf`、`第二问相关1.pdf`、`第二问相关2.pdf`。后两者实际内容是 MSA 论文、与文件名不符。
> 建议改名归类；引用时**不要**与赛题编号 [1]–[10] 混编。

### R-7（中）「材料标注」要求
赛题要求论文**统一标注所用工具与模型的名称、版本号及核心参数**。本项目对应材料为 `environment.yml`、`problem3/requirements.txt` 与实验报告 §2 版本表（Python 3.10.21 / torch 2.5.1+cu121 / transformers 4.57.3 / RTX 4060 Laptop 8GB 等）。
> **提交前须确认论文正文中已照抄标注**，不能只在仓库文件里存在。

---

## 5. 论文正文条款覆盖度（赛题 §4 五条）

| 条款 | 覆盖情况 | 出处 |
|---|---|---|
| (1) 建模原理、网络结构、目标函数、训练方案与关键参数 | ✅ 齐备 | 实验报告 §11（完整数学推导 + 代码落点 + 关键参数速查） |
| (2) 典型样本解释卡（预测结果 / 三模态作用程度 / 主要参考模态 / 关键证据定位） | ✅ 齐备 | `outputs/explain_phaseD/cards/` **20 张**（附件 4 全量，含名词速查）；图 `fig3_case_cards/` 5 张 |
| (3) 局部片段重要性分布可视化 + 三模态作用差异对比分析 | ✅ 齐备 | 图 2（全局 routing weight + 按类分组）、图 6（**主要参考模态内局部重要性分布**，3 张）；解释卡第 3 面板；`local_occlusion_attach4.csv`（含秒与关键帧） |
| (4) 附件 4 全量预测与解释结果汇总 | ✅ 齐备 | 预测 20/20 + 解释 20/20，同一 CSV（20×125） |
| (5) 验证集上的基础性能评价、可视化分析与错误归因结论 | ✅ 齐备 | 实验报告 §13 + `outputs/valid_analysis/`（12 项产物：四项指标、逐类 P/R/F1、混淆矩阵、728 条误差明细、误差四联图、误差定量统计、四类错误表） |

---

## 6. 提交前 Check-list

- [ ] 按 §3 清单筛选复制到干净目录，**实测总大小 ≤ 50 MB**（当前建议包 11.73 MB）
- [ ] 确认**未**把 `experiments/outputs/`（80 MB）或根目录审阅 ZIP（22.4 MB）打入附件（R-1 / R-2）
- [ ] 附件文件名与内容中无本队单位 / 姓名 / 队号 / 学号 / 联系方式（R-3）
- [ ] 论文参考文献表完整列出赛题 [1]–[10]；[3] 按赛题条目引用、不作页码级引用（R-5）
- [ ] 论文正文出现"**工具与模型的名称、版本号及核心参数**"标注（R-7）
- [ ] 附件 4 CSV 为**最终版 20 × 125**（`outputs/explain_phaseD/predictions_with_explanation.csv`），未误用 28 列 / 33 列的历史版本
- [ ] 论文措辞红线自检：routing weight ≠ 贡献度；局部定位为 **auxiliary**；不得出现"动态门控显著提升性能""cross-attention 对分类有害""仅按 MAE 选模已充分""F-A 宏 F1 没改善"
- [ ] 图 7 引用时标注 **valid-only** 且结论为 `keep_argmax`；图 8 引用时标注分类柱为 **MAE 最优 checkpoint** 的表现
- [ ] 消融小节已披露"**多任务训练 + 单指标选模**"的方法学限制

---

## 7. 待人工确认

1. 是否将**内部审阅 ZIP**（`phaseGA_final_review.zip`）随附给评审？（建议：不随附，R-2）
2. 实验报告 §17.5 的第三方机构名是否删除？（R-3）
3. 是否补入文献 [3] 的 PDF 原件？（R-5；不补也可完成引用）
4. `reference/` 中 4 个额外文件是否改名归类？（R-6）
