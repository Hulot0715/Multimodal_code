# 问题三：基于跨模态注意力的可解释多模态情感预测模型 —— 实验报告

> 本报告对应工程代码目录 `problem3/`，设计依据为 [`problem3/方案设计.md`](../problem3/方案设计.md)。

## 文档信息

| 项目 | 内容 |
|---|---|
| 报告名称 | 问题三实验报告 |
| 覆盖阶段 | 阶段 0（基础设施）、阶段 1（公共代码）、阶段 2（Baseline 模型）、阶段 3（训练 + E0）、阶段 4（评测）、**阶段 5（可解释性导出）**；第 11 节（模型数学底层逻辑）、第 12 节（赛题问题3符合性三轮审查）、**第 13 节（Validation 专项分析与误差归因，Phase B/B+）、第 14 节（扰动式模态归因与诊断性一致性，Phase C1）、第 15 节（IG 与 completeness，Phase C2）、第 16 节（Top-vs-Random deletion 忠实性验证，Phase C3v2）、第 17 节（可解释性文献依据与论文写作素材）、第 18 节（文本证据映射审计与文本特征接口复现，Phase T0）、第 19 节（文本局部证据链 T1–T3 + Phase D/D-L 附件 4 最终解释产物）、第 20 节（全部图表清单与逐图解读）、**第 21 节（Phase E：Text Mask Audit 与条件实验 E_textmask）、第 22 节（Phase F-A：Neutral 决策边界审计）、第 23 节（Phase G-A：Stage-6 性能消融）** |
| 阶段状态 | 阶段 0–5 已完成；**E0 主结果（test，赛题四项）：MAE 0.6348 / Corr 0.6639 / Accuracy 0.6836 / F1_macro 0.6163**；**附件 4「预测与解释结果 CSV」已产出，最终交付版为 `outputs/explain_phaseD/predictions_with_explanation.csv`（20 行 × 125 列）**；**可解释性整改与文本证据链：阶段 1 冻结 + Phase A + B/B+ + C1 + C2（completeness PASS）+ C3v2（删除检验：A/V IG 定位降级为辅助线索）+ Phase T0/T1/T2/T3（文本证据映射、候选定位、跨算子验证、附件 4 应用）+ Phase D/D-L（附件 4 最终 CSV、解释卡、A/V 局部时序定位）全部完成**；**Phase E 已完成：valid-only Text Mask Audit 判定 A1/A2 = Tier-3（E0 依赖 PAD 位置，机制在编码器自注意力无 `key_padding_mask`）、A3 = Tier-1（泄漏不在池化）；据此执行的 E_textmask 对照重训（唯一变量）valid MAE 略优 0.4% 但 Corr/Acc3/F1 略降、test 四项基本持平。阶段定位 = 对已冻结 E0 的事后接口审计（非第二轮模型选择），G1/G2 为「可比性闸门」，结论 = 该接口问题未造成实质性能损失 → Final Model 维持 E0，全部冻结产物不变**；**Phase F-A 已完成（2026-09-26，valid-only）：Neutral logit bias 201 点网格搜索，$b^*=+0.66$ 时 valid $\Delta F1_{macro}=+0.0172$ 但 $\Delta Acc3=-0.0151$，G2（$\ge-0.01$）未过 → 判定 `keep_argmax`，即保留原 argmax 决策规则、不进入 test confirmation、不调整附件 4 极性输出（该结论在任何 biased test 结果被读取之前即已得出；全网格 G1/G2 互斥，判定稳健）**；**Phase G-A 已完成（2026-09-26）：Stage-6 性能消融 BASE + 6 臂（语义 ID `ABL_*`），Step 0 双自检 PASS；核心结论 = 音/视单模态塌陷（并塌向 Positive）、文本单独 valid 最优但 test 明显更差（三模态价值在 test 泛化）、门控仅为自适应融合机制而增量有限、跨模态注意力回归收益较稳定／分类收益不稳定、unaligned 不劣于 aligned（系统级对照）；7/7 臂存在 MAE-best 与 F1-best epoch 的选模冲突，须在论文披露**；待办：E4（补文献 [3]）、P2 中多头 `nhead=1` 对照等可选完备性项；`ABL_GATENORM` / LOMO 臂 / G-B 解释消融均为 deferred |
| 依据优先级 | 赛题原文（仓库根目录 `复杂场景下多模态情感识别的数学建模与算法设计.docx`）＞ `problem3/方案设计.md` ＞ reference 文献 |
| 缓存格式 | 分目录 `.npy`（真 mmap）+ `meta.npz`（含 `raw_text` / `seq_lens`）；unaligned 与 aligned 两套 |
| 实验环境 | conda `multimodal` / Python 3.10.21 / RTX 4060 Laptop 8GB |
| 编写日期 | 2026-09-24（2026-09-25 增补第 13–16 节；2026-09-26 增补第 17 节与**第 18 节 Phase T0**、**第 19 节 Phase T1–T3 与 Phase D/D-L**、**第 20 节图表逐图解读**、**第 21 节 Phase E（Text Mask Audit + E_textmask）**、**第 22 节 Phase F-A（Neutral 决策边界审计）**、**第 23 节 Phase G-A（Stage-6 性能消融）**，第 11.9/14/15/16 节文献依据，并按 Phase A–C3 与 Phase T/D/E/F/G 实测结论同步第 1.3/9.2/9.5/10/11.9.3/12.1–12.5 节的状态与口径；2026-09-26 第二轮增补 §23.7 只读 sanity audit；第三轮修正 §1.2 范围说明（v1.22）；第四轮论文最终收口（v1.23）：新增 `docs/problem3_论文正文素材.md`、`docs/problem3_提交物清单与风险.md` 与 `outputs/paper_figures/` 统一导出图） |

---

## 1. 实验概述

### 1.1 任务定义

基于多模态信号（文本 / 音频 / 视觉）进行情感强度预测，任务同时包含回归与分类两个目标：

- **回归目标**：`label.xlsx` 的 `label` 列，取值 `[-3, 3]` 的连续情感强度；
- **分类目标（辅助）**：`annotation` 列，三分类 `{Positive, Negative, Neutral}`；
- **可解释性要求**：输出模态贡献度与交叉注意力图。

赛题的**主评价指标为四项**，分属分类与回归两类任务：

| 任务 | 赛题要求 | 本工程实现 |
|---|---|---|
| 分类（三分类情感极性） | 准确率 Accuracy、F1 值 | `Acc3`、`F1_macro` |
| 回归（情感强度） | 平均绝对误差 MAE、皮尔逊相关系数 | `MAE`、`Corr` |

**F1 口径选择**：赛题仅写「F1值」，三分类下须择一。实现以 **macro-F1** 为主指标——三类等权，不因类别不平衡而掩盖少数类（中性类）的表现；`F1_weighted`（按样本数加权）作为附注列。`micro-F1` 在单标签多分类下**恒等于 Accuracy**，故不单独上报。

**附注指标（非赛题要求，仅供对照）**：`MSE`（回归辅助）、`F1_weighted`、以及剔除中性样本的二分类 `Acc2` / `F1_2`（对应 MSA 文献惯例，05_Zhu_2025 附录 B）。附注指标不得替代主指标。

**口径说明**：赛题原文只定义了**三分类**情感极性 —— `annotation` 取值 `Negative` / `Neutral` / `Positive`，且明确「0 仅属于中性，不同时归入负向或正向」，全文未出现「二分类」。因此分类指标全部走**分类头 logits 的 argmax** 与三分类标签比较，**含中性样本**；回归指标直接用预测连续值与 `label` 原值计算。原 E1 问题已解决，详见 9.3 节。

### 1.2 本报告范围

本次实验按照方案第 7 节的分阶段计划推进。本报告**初版覆盖阶段 0–5**（§4–§8 记录阶段 0–4 的实施内容与验证结论，阶段 5 见 §12.5），**后续已增补 Phase A–G 的专项整改、可解释性验证与消融实验；当前完整范围见上方"文档信息"表与第 13–23 节**。下列为阶段 0–4 的分项：

- 阶段 0：目录架构与基础设施 —— 搭建代码骨架、声明依赖、配置忽略规则；
- 阶段 1：公共代码 —— 实现 `src/` 下配置、数据、预处理、指标、工具五个模块，并生成标准化数据缓存；
- 阶段 2：Baseline 模型 —— 实现 `experiments/baseline_cross_attn/models/` 五个模块并通过形状单测；
- 阶段 3：训练 —— 实现 `train.py` 完整训练循环，修复数据加载性能缺陷后完成 E0 正式训练；
- 阶段 4：评测 —— 实现 `evaluate.py`，产出 test 指标、附件 4 预测与 leaderboard。

**阶段 6（消融）已于 2026-09-26 完成并纳入本报告（§23，Phase G-A：BASE + 6 臂）**；阶段 5 已于 2026-09-25 完成并纳入本报告（§12.5）。

**可解释性整改与论文素材的范围说明（2026-09-25/26 增补）**：本报告第 13–16 节对应整改执行方案 Phase B → C1 → C2 → C3 的实测记录（valid 专项分析与误差归因、扰动式模态归因、IG 与 completeness、Top-vs-Random deletion 忠实性验证），全部在**冻结 E0、零改动模型**前提下完成；**第 17 节**为 2026-09-26 增补的"可解释性文献依据与论文写作素材"，把第 11.9/14/15/16 节的结论接到"多模态情感解释背景 → 模态级贡献解释 → 局部证据与忠实性验证"三层文献脉络上，并提供可直接写入论文的段落建议、引用纪律与本地文献核对记录。**第 17 节不修改任何代码、不产生新的实验数据**。**第 18–23 节**（2026-09-26 增补）依次记录 Phase T0（文本证据映射审计）、T1–T3 + Phase D/D-L（文本局部证据链与附件 4 最终解释产物）、Phase E（Text Mask Audit 与 E_textmask 条件实验）、Phase F-A（Neutral 决策边界审计）、Phase G-A（Stage-6 性能消融及其只读 sanity audit）；**第 21–23 节的实验均为对照/审计性质，不改变 E0 官方模型与其冻结产物**（详见各节"纪律与影响面"）。

**第 11 节与第 12 节的范围说明（2026-09-25 新增）**：应赛题「问题3 相关内容 (1) 建模原理、网络结构、目标函数、训练方案与关键参数」之要求，第 11 节将现有实现对号入座地还原为完整数学推导（含可解释性输出的数学定义与实测性质核验）；第 12 节按赛题原文对**问题 3 专项**做三轮符合性审查（条款逐条 / 数学校验 / 提交物覆盖度），并给出处置优先级与阶段 5 交付物清单（§12.5）。**第 11/12 节本身不修改 `problem3/` 代码；阶段 5 的代码实现（[explain.py](../problem3/experiments/baseline_cross_attn/explain.py)）记录于 §12.5。**

### 1.3 结论摘要

1. 阶段 0–4 的**全部功能性目标均已达成并通过实测验证**（阶段 2 共 27 项形状/数值断言全部通过）；
2. 预处理缓存已成功生成，三个 split 的样本数、张量形状、数据类型、标签范围、id 对齐关系**全部符合方案要求，无 NaN**；
3. 标准化统计量严格取自 train split 的有效帧，实测标准化后有效帧均值 `-0.0000`、标准差 `1.0000`，无信息泄漏；
4. **E0 正式训练完成**：13 epoch 早停（epoch 5 最优），valid MAE 0.5913；曾发现数据加载性能缺陷 P1（npz 重复读取致 20 分钟跑不完 1 个 epoch），修复后 9 秒/epoch；
5. **E0 test 主结果（赛题四项）**：**MAE 0.6348 / Corr 0.6639 / Accuracy 0.6836 / F1_macro 0.6163**，另有附注指标 MSE / F1_weighted / Acc2 / F1_2；
6. **指标已严格对位赛题（E1 已解决）**：分类用 Accuracy + F1（macro 为主、weighted 附注），回归用 MAE + Pearson 相关系数；`MSE` 与剔除中性的 `Acc2` / `F1_2` 降为附注指标；
7. 遗留问题：**阶段 6 消融已完成（§23，Phase G-A）**，原"可选阶段"亦已完成 Phase F-A 与 Phase E；L1 决议接受现状、L2 已修复、**阶段 5 已完成**；接口偏差 D1/D2/D3 已记录认知；赛题复核问题 **E1/E2/E3 均已解决或核销，仅 E4（缺文献 [3]）待处置**；新发现问题 P1/P3/P4/P5/P6/P7/P8 已修复（P2 为使用注意事项）。详见第 9 节；
8. **模型数学底层逻辑已成文（第 11 节）**：把现有实现完整还原为「预处理算子 → 单模态编码 → 跨模态注意力 → 门控融合 → 双头与目标函数 → 优化与指标 → 可解释性输出」的数学推导，并逐条给出代码落点与关键参数，回应赛题「建模原理、网络结构、目标函数、训练方案与关键参数」要求；
9. **赛题问题3专项三轮审查完成（第 12 节）**：14 项条款（R1）、13 项数学校验（R2）、提交物覆盖度（R3-1…R3-5）逐条判定。**阶段 5（`explain.py`）已落地，可解释性交付链打通**；随后 **Phase A–C3 完成整改（第 13–16 节），14 项条款中 13 项已满足，唯一剩余为可选未用的 R1-11（决策阈值/Neutral 偏置）**。原两项风险均闭环——R2-6（模态贡献语义）由 Phase C1 处置（$w$ 仅作 routing weight、模态作用程度改用扰动式 $C_m$）；关键证据定位经 Phase C2（completeness 交叉校验）与 Phase C3v2（等预算删除检验）后定为**辅助定位线索**，不得升级为"关键证据"；valid 侧可视化与错误归因由 Phase B 补齐。另记录了两次口径更正：集中度分母应为 $\log l_m$ 而非 $\log 500$（R2-13/R3-5）、C3 窗口应基于 $L_{\mathrm{eff}}$ 而非 padded 500（§16.1）；
10. **文本证据链已闭环并落地附件 4 最终产物（第 18–19 节）**：Phase T0 实证 `raw_text → bert-base-uncased → token ids → last hidden` 可完整复现 pkl 的文本特征（4870/4870 re-tokenization 精确一致、全 50 位置余弦 1.0），建立 `raw phrase ↔ char span ↔ token span` 严格回溯；T1 以「删除完整 word/phrase → BERT 全局重编码 → 冻结 E0」定位候选文本证据；T2 以**独立算子**（train-mean hidden replacement）做跨算子一致性验证（防选择/评价循环），valid→test 复现一致（cls：median gain 0.0278→0.0284、rank 0.727→0.750，bootstrap 95% CI 均不含 0）；T3 与 Phase D/D-L 产出附件 4 最终解释产物（20×125 CSV、40 行长表、20 张含名词速查的解释卡、A/V 直接局部时序定位含秒与关键帧）。详见第 19 节；全部图表逐图解读见第 20 节。
11. **Phase E 完成：文本 attention mask 问题已量化并定性（第 21 节）**。审计（valid 728，判据运行前冻结）判定 E0 **确实依赖 PAD 位置上的信息**（A1 `pad_zero` / A2 `pad_mean` 均 Tier-3），但**泄漏路径不在文本池化**（A3 `masked_pool` 为 Tier-1，median|Δpred| 仅 0.0032），而在**文本编码器自注意力缺少 `key_padding_mask`**（PAD 行作为可关注 key 污染有效行表示）。据此执行的 **E_textmask 对照重训**（唯一变量，同 seed 42 / 同超参）显示 valid MAE 0.5888（略优于 E0 0.5913）但 Corr/Acc3/F1_macro 略降、**test 四项与 E0 基本持平**（MAE −0.0005、Corr −0.0038、Acc3 −0.0041、F1_macro −0.0010）。阶段定位为**对已冻结 E0 的事后接口审计**（非第二轮模型选择）：G1/G2 仅作"可比性闸门"，结论是"该接口问题**未造成实质性能损失**"，故 **Final Model 维持 E0**、其全部冻结产物不变，text mask 作为已量化接口限制记录在案。该实现改动经 `verify_baseline --compare-frozen` 证明对 E0 **严格 no-op**（pred/cls_logits 逐位 exact，max|Δ|=0）。附件 4 无标签推理虽在 `outputs/textmask/` 自动生成过，但**从未参与模型选择/阈值选择/方法调整**，E0 官方附件 4 交付物未被修改。
12. **Phase F-A 完成：Neutral 决策边界审计（valid-only，第 22 节）**。只加共享标量中性偏置 $b\in[-2,2]$（step 0.02，201 点）做网格搜索，**不改模型参数**。运行前 abort 自检通过（类别索引与 `evaluate.py` 交叉核对；$b=0$ 逐样本复现原 argmax，Acc3/F1_macro/逐类 F1/**混淆矩阵**与 Phase B 基准一致）。结果：$b^*=+0.66$ 时 valid $\Delta F1_{\text{macro}}=+0.0172$、$\Delta F1_{\text{Neutral}}=+0.1059$，但 $\Delta Acc3=-0.0151$ 超过 G2 允许的 $-0.01$ → **判定 `keep_argmax`**；且全网格 G1 与 G2 **互斥**（要拿 +0.5pp 宏 F1 至少要付 −1.51pp 准确率），故判定稳健。据此**冻结结论：保留原 argmax 决策规则、不进入 test confirmation、不调整附件 4 极性输出**——该结论在读取任何 biased test 结果之前即已得出。F-A 的曲线/逐类 F1/混淆矩阵/$b^*$/门判定作为**诊断结果保留**（回答"Neutral 弱能否用单参数边界平移解决"）。论文措辞必须准确：**不是"宏 F1 没改善"**（$\Delta F1_{\text{macro}}=+0.0172$、$\Delta F1_{\text{Neutral}}=+0.1059$ 均为明确改善），而是**一个全局标量偏置在提高 Neutral F1 的同时必然伤害 Negative/Positive，导致整体准确率损失超出预注册容忍度**——即 global scalar boundary shift is insufficient for a Pareto-acceptable improvement（§22.6）。未重生成任何冻结产物。
13. **Phase G-A 完成：Stage-6 性能消融（BASE + 6 臂，第 23 节）**。消融臂统一改用语义 ID `ABL_*`，消除项目内三套 "E 编号" 的冲突（§23.1）。冻结协议：每臂仅一个变量、同 seed/同超参、**min valid MAE 选模、test 每臂一次且不用于选择、附件 4 全程不参与**；`ABL_BASE` 复用冻结 E0 不重训。Step 0 双自检 PASS（harness 口径复现冻结 E0，max|Δ|=3.62e-07；**aligned 与 unaligned 三 split 的 ids/回归标签/分类标签逐位置 exact**）。核心结论：① 音频/视觉单独几乎无极性判别能力（test F1_macro 0.316/0.263，Neutral F1≈0）；② **文本单独在 valid MAE 上反而最优（0.5873 < E0 0.5913），但 test 明显更差（0.6531 vs 0.6348）、F1_macro 低 3.31pp → 三模态的价值主要体现在 test 泛化而非 valid 拟合**；③ 动态门控相对固定平均增益有限（±0.5pp）→ 定位为**自适应融合机制，而非核心性能创新**（论文不得写"门控显著提升性能"）；④ **跨模态注意力的回归收益较稳定（两个 split 去掉后都变差），分类收益不稳定**（test 略好、valid 略差）——**不得**写成"cross-attention 对分类有害"；⑤ unaligned 输入不劣于 aligned，但 `ABL_ALIGNED` 同时改了位置编码参数规模（少 0.1152 M），属 `aligned-input system variant`，只能作系统级比较。全部产物隔离在 `outputs/ablation_{arm}/` 与 `outputs/ablation/`，三个冻结产物 SHA256 实测未变。图 8 与逐图解读见 §20.10。**补充只读 sanity audit（§23.7，不重训/不改 checkpoint）**：A 数据管线正常（有效帧非零率 1.0、填充帧 max|v| 恒为 0.0、train 逐维方差≈1.000）；B `ABL_AUDIO`/`ABL_VISION` 的 test 预测确实**塌向 Positive**（88.3% / 93.7%，Neutral 仅 0.28% / 0.96%）；C **7/7 个臂存在"MAE-best epoch ≠ valid-F1-best epoch"的选模冲突**（`ABL_VISION` 的 valid F1 本可再高 8.81pp）→ 证明分类列应读作"MAE 最优 checkpoint 的分类表现"，且当前设计存在 `multi-task training + single-task checkpoint selection` 的真实限制（论文须披露，本轮不据此改选）。综合判定：**未发现实现错误，这是数据与架构共同导致的 text-dominant 结构**。

### 1.4 赛题依据

本工程的需求来源为 **2026 年中国研究生数学建模竞赛 E 题《复杂场景下多模态情感预测的数学建模与算法设计》**，赛题原文见 `problem3/reference/00_赛题原文_2026研赛E题.docx`（1,004,454 B；正文 7160 字符，其余为插图）。本报告第 11/12 节的全部条款判定均以该原文为准。

> **路径核查说明（2026-09-25，对应 12.3 节 R3-1）**：本文档原引用的上述路径**是正确的**——该文件确实存在，只是 `problem3/reference/` 已被 `.gitignore` 排除，常规目录列举不显示，审查首轮一度误判为"路径不存在"，复查文件哈希后已更正。实测另发现**仓库根目录**存在一份内容完全相同的副本 `复杂场景下多模态情感识别的数学建模与算法设计.docx`（MD5 均为 `BDB4A52E0CB67227F8BE2E12DDF5870C`），属重复文件；后续引用统一以 `problem3/reference/` 下的一份为准，根目录副本建议择机删除以避免版本分叉。

赛题与问题三相关的要求摘要：

| 赛题条款 | 具体要求 | 对工程的约束 |
|---|---|---|
| 问题 3 任务 | 同时输出情感极性、情感强度，以及主要参考模态、模态作用程度、关键证据定位 | 模型须为「双头 + 可解释模块」，即方案的 `MultimodalEmotionNet` 结构 |
| 关键证据 | 「需可对应至原始文本片段、语音时段或视觉关键帧」 | **必须保留 `raw_text`**（对应 9.2 节 D2） |
| 评价指标 | 分类（情感极性）用 Accuracy / F1；回归（情感强度）用 MAE / Pearson | 三分类口径，见 1.1 节口径说明与 9.3 节 E1 |
| 特征版本 | 「须在训练、验证和专项测试中保持同一版本」 | aligned / unaligned 不可混用，E4 须为独立对照实验 |
| 阈值选择 | 「在验证集上选择模型结构、超参数与决策阈值」 | 允许通过阈值化让模型真正输出中性类 |
| 唯一数据来源 | 「以赛题提供的 CMU-MOSEI 系列数据为唯一数据来源」，不得引入其他公开或私有情感数据集 | 本项目未使用任何外部数据，合规 |
| 材料标注 | 论文须统一标注工具与模型的名称、版本号及核心参数 | `environment.yml` 与第 2 节版本记录为必需项 |
| 附件限制 | 总附件 ≤50 MB，且严禁出现身份信息 | 与「大文件不入库」的忽略规则一致 |

赛题提供的 4 个附件在本仓库的就位情况见 9.3 节 E3。

---

## 2. 实验环境

### 2.1 硬件平台

| 项目 | 实测值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| 显存 | 8.0 GB |
| 计算能力 | sm_89（Ada Lovelace 架构，40 系） |
| 操作系统 | Windows 10（10.0.26200） |
| CUDA 运行时 | 12.1 |

### 2.2 软件环境（实测）

| 组件 | 版本 |
|---|---|
| conda 环境 | `multimodal` |
| Python | 3.10.21 |
| PyTorch | 2.5.1+cu121 |
| torchvision / torchaudio | 0.20.1+cu121 / 2.5.1+cu121 |
| numpy / scipy | 2.2.6 / 1.15.3 |
| pandas / scikit-learn | 2.3.3 / 1.7.2 |
| matplotlib / pillow | 3.10.9 / 12.3.0 |
| PyYAML / openpyxl / tqdm | 6.0.3 / 3.1.5 / 4.70.1 |
| pypdf | 6.19.0（**文献阅读工具，非建模运行依赖**） |

`torch.cuda.is_available()` 与 `torch.cuda.is_bf16_supported()` 实测均为 `True`，支持 bf16 混合精度训练。

`pypdf` 仅用于读取 `problem3/reference/` 下的 PDF 文献（部分文献使用 CID 字体，需专用解析库），已一并写入 `environment.yml` 以便全组复现文献核查能力。

### 2.3 环境复现

环境统一由仓库根目录 [`environment.yml`](../environment.yml) 声明，全组复用同一套版本：

```bash
conda env create -f environment.yml     # 创建
conda activate multimodal               # 激活
conda env update -f environment.yml --prune   # 更新
```

---

## 3. 数据说明

### 3.1 数据集规模

| split | 样本数 | 负 (label<0) | 中性 (label=0) | 正 (label>0) | 中性占比 |
|---|---|---|---|---|---|
| train | 3395 | 967 | 758 | 1670 | 22.3% |
| valid | 728 | 206 | 184 | 338 | 25.3% |
| test | 727 | 207 | 158 | 362 | 21.7% |
| **合计** | **4850** | **1380** | **1100** | **2370** | **22.7%** |

划分方式：以 `label.xlsx` 的 `mode` 列为准，与方案 §1.1 声明的 `train 3395 / valid 728 / test 727` 完全一致。

标签为 `[-3, 3]` 区间的连续浮点值（实测含大量非整数值），非离散等级。

### 3.2 标签一致性校验

实测交叉验证结论：**`label == 0` 与 `annotation == 'Neutral'` 完全等价**（三个 split 均一一对应，无交叉污染）。因此 `cls_label ∈ {0,1,2}` 本质上是同一份连续标签的三档离散化，后续报告中 Acc-3 与 MAE 属同源指标，需注意表述。

### 3.3 特征张量规格

| 模态 | 缓存形状 | 原始 dtype | 缓存 dtype | 有效长度范围 |
|---|---|---|---|---|
| text | (N, 50, 768) | float32 | float32 | 定长 50，无长度字段 |
| audio | (N, 500, 74) | float64 | float32 | train 8–500 / valid 12–500 / test 23–500 |
| vision | (N, 500, 35) | float64 | float32 | train·valid 1–500 / test 1–456 |

音频与视觉序列为零填充至定长 500，有效长度逐样本不同，必须配合 mask 使用。

### 3.4 id 对齐关系

原始 pkl 的 `id` 字段格式为 `"{video_id}$_${clip_id}"`，与 `label.xlsx` 的 `(video_id, clip_id)` 组合键匹配。预处理阶段对三个 split 逐一校验未匹配样本数，实测均为 **0**；缓存中的标签分布与 `label.xlsx` 统计结果逐项一致（见第 5.4 节），可确认对齐正确。

---

## 4. 阶段 0：目录架构与基础设施

### 4.1 阶段目标

建立可运行的空骨架与依赖声明，使后续所有实验有统一的目录约定和一致的运行环境。

### 4.2 实施内容

**（1）目录骨架**

采用「公共代码 + 独立实验目录」的组织方式，保证后续新增对比模型时互不污染：

```
problem3/
├── src/                              # 公共代码，所有实验复用
│   ├── __init__.py
│   ├── config.py      dataset.py     preprocess.py
│   ├── metrics.py     utils.py
├── experiments/
│   └── baseline_cross_attn/          # 本次 baseline，自包含
│       ├── configs/default.yaml
│       ├── models/                   # encoders / cross_attention / fusion / heads / model
│       ├── train.py   evaluate.py    explain.py
│       └── outputs/                  # checkpoints / logs / explanations / figures
└── results/                          # 跨实验汇总（.gitkeep 占位）
```

**（2）依赖声明**：新增 `problem3/requirements.txt`，声明 `pandas / scikit-learn / matplotlib / pyyaml / openpyxl / tqdm`（torch 系列由 `environment.yml` 统一管理）。

**（3）仓库忽略规则**：在根 `.gitignore` 中追加数据与产物忽略项，避免大文件入库：

| 忽略规则 | 覆盖内容 |
|---|---|
| `problem3/data/` | 原始数据与缓存（含 `data/cache/`） |
| `problem3/experiments/*/outputs/` | 各实验的 checkpoints、logs、figures |
| `problem3/reference/` | 参考文献 |

### 4.3 验证结果

| 验证项 | 要求 | 实测结果 | 结论 |
|---|---|---|---|
| 目录完整性 | 五个目录均存在 | `src/`、`configs/`、`models/`、`outputs/`、`results/` 全部存在 | 通过 |
| `outputs/` 子目录 | 四个产物子目录 | checkpoints、logs、explanations、figures 齐备 | 通过 |
| 骨架可导入 | `import src.*` 不报错 | `src.utils / config / dataset / metrics / preprocess` 全部导入成功 | 通过 |
| 依赖安装 | 6 个包可用 | 版本实测见 §2.2，均可正常导入 | 通过 |

### 4.4 阶段小结

阶段 0 目标全部达成。产出物为「可导入、依赖齐备、忽略规则到位」的工程骨架，未发现遗留问题。

---

## 5. 阶段 1：公共代码（`src/`）

### 5.1 阶段目标

实现所有实验复用的五个公共模块，并一次性生成标准化数据缓存，令后续实验无需重复加载 2.9 GB 原始 pkl。

### 5.2 模块实现清单

| 模块 | 行数 | 对外接口 | 状态 |
|---|---|---|---|
| `src/utils.py` | 41 | `set_seed` / `get_logger` / `lengths_to_mask` / `count_params` | 部分完成（缺计时器） |
| `src/config.py` | 72 | 4 个嵌套 dataclass + `load_config(path)` | 完成 |
| `src/dataset.py` | 62 | `MOSEIDataset` / `load_unlabeled_sample` | 完成 |
| `src/metrics.py` | 42 | `regression_metrics` / `binary_metrics` / `acc3` / `compute_all` | 完成 |
| `src/preprocess.py` | 98 | `load_label_table` / `masked_stats` / `standardize` / `main` | 完成 |

### 5.3 预处理设计要点

预处理实现了方案 §1.3 的五项决策，每项的设计理由与实现落点如下：

| 编号 | 决策 | 实现落点 | 设计理由 |
|---|---|---|---|
| 1 | float64 → float32 | `preprocess.py` 标准化后统一 `astype(np.float32)` | 与模型权重类型一致；显存占用减半，适配 8 GB 显卡 |
| 2 | 生成 padding mask | `utils.lengths_to_mask`，`arange(max_len) < length` | 未对齐数据零填充至 500，不屏蔽会污染 self-attention、cross-attention 与池化三处 |
| 3 | 不做硬对齐 | 三模态保持 50 / 500 / 500 定长输入 | 用 cross-attention 做可学习的软对齐，避免时间轴错位噪声 |
| 4 | 仅 audio/vision 做 z-score | `masked_stats` 只用 train 有效帧统计 | 各维度量纲差异大；仅用 train 统计量可防止 valid/test 信息泄漏 |
| 5 | 标签原值 + 派生三分类 | `load_label_table`，`CLS_MAP = {Negative:0, Neutral:1, Positive:2}` | 保留强度语义以便与文献对比；分类映射固定以保证跨实验口径一致 |

两处实现细节值得记录：

1. **统计量只统计有效帧**。`masked_stats` 用 mask 加权重算均值与方差，排除零填充帧，避免数以万计的填充零值把均值和方差拉偏；
2. **标准化后重新置零**。`standardize` 在 z-score 之后把填充帧重新置 0，从而在缓存中保持「零填充 + mask」语义，而非「非零噪声 + mask」。

### 5.4 验证结果（实测证据）

**（1）缓存产物**

缓存采用**分目录结构**：大数组单独存 `.npy`（支持真正的 mmap，DataLoader worker 可按行读取，无需复制整个数据集），小数组存 `meta.npz`。

| 路径 | 大小 | 说明 |
|---|---|---|
| `data/cache/train/` | 1225.0 MB | train split（text 497.3 / audio 479.2 / vision 226.6 / meta 21.8 MB） |
| `data/cache/valid/` | 262.4 MB | valid split |
| `data/cache/test/` | 259.3 MB | test split |
| `data/cache/stats.npz` | ~2 KB | train 有效帧的标准化统计量 |
| `data/cache_aligned/` | 839.2 MB | aligned 版本缓存（供 `ABL_ALIGNED` 消融，见 §23；旧称 E4，其形状来源为 §9.3 的赛题复核问题 E2） |

`meta.npz` 字段：`ids / raw_text / audio_lengths / vision_lengths / seq_lens / labels / cls_labels`。

> 历史说明：早期实现将三个 split 存为单个 `{split}.npz`（train 1.18 GiB）。因 npz 是 zip 容器、`mmap_mode` 无效且每次按键访问都会解压整个成员（P1），后改为当前的分目录 `.npy` 方案；`raw_text` 亦在此次改造中补入（P7）。

**（2）缓存内容校验**

| 验证项 | 方案要求 | 实测结果 | 结论 |
|---|---|---|---|
| 样本数 | 3395 / 728 / 727 | 3395 / 728 / 727 | 通过 |
| 张量形状 | text(50,768)、audio(500,74)、vision(500,35) | 三个 split 全部一致 | 通过 |
| 数据类型 | 统一 float32 | text / audio / vision 均为 float32 | 通过 |
| NaN | 无 | 三个 split 均为 `False` | 通过 |
| 标签范围 | `[-3, 3]` | 精确 `[-3.000, 3.000]` | 通过 |
| id 唯一性 | 无重复 | 三个 split 的 id 均唯一 | 通过 |
| id 对齐正确性 | 未匹配数为 0 | 缓存标签分布（758/967/1670 等）与 `label.xlsx` 逐项吻合 | 通过 |
| 分类标签一致性 | `label==0` ↔ `Neutral` | 三个 split 均为 `True` | 通过 |
| 零填充语义 | 填充帧为 0 | 填充帧实测全为 0 | 通过 |
| **raw_text 覆盖** | 问题3 关键证据回溯用 | 三个 split 与 `label.xlsx` 的 `text` **逐条 100% 一致**（3395 / 728 / 727） | 通过 |
| **序列长度元数据** | 兼容 aligned / unaligned | `seq_lens` 实测 (50, 500, 500)；aligned 缓存为 (50, 50, 50) | 通过 |

**（3）标准化正确性**

对 train split 有效帧实测：`mean = -0.0000`、`std = 1.0000`，逐维均值亦为 0，确认 z-score 生效且未使用全量数据的统计量。`stats.npz` 中保存的 `audio_mean` 首维实测量级为 `175.49`，为真实声学特征量纲（若误用全量或含填充帧统计，该值会显著偏小）。

**（4）DataLoader 可用性**

以 `batch_size=8`、`num_workers=0` 迭代一个 batch，实测输出：

| 字段 | 形状 | 类型 |
|---|---|---|
| id | 长度 8 的 list | str |
| text | (8, 50, 768) | float32 |
| audio | (8, 500, 74) | float32 |
| vision | (8, 500, 35) | float32 |
| audio_mask / vision_mask | (8, 500) | bool |
| label | (8,) | float32 |
| cls_label | (8,) | int64 |

mask 语义实测正确：第 0 个样本 `audio_mask` 有效帧数为 295、`vision_mask` 为 221，符合「`True` = 有效帧」约定。

**（5）无标签测试集加载**

`load_unlabeled_sample` 对 `data/test/未对齐版本/01.pkl` 实测可正常加载，返回 `text(50,768) / audio(500,74) / vision(500,35)` 及对应的 mask，说明测试集推理路径的加载逻辑已就绪。

### 5.5 阶段小结

阶段 1 的五个模块与三项验证（预处理跑通、缓存规格校验、DataLoader 迭代）**全部通过**，数据管线已具备下游训练可用性。发现 2 项遗留未完成项与 2 项接口偏差，见下节。

---

## 6. 阶段 2：Baseline 模型（`experiments/baseline_cross_attn/models/`）

### 6.1 阶段目标

按方案 §2 与 §4.2 自底向上实现五个模型模块，每层通过形状单测，最终 `MultimodalEmotionNet` 可对随机张量完成 forward + backward。

### 6.2 模块实现清单

| 模块 | 行数 | 核心结构 | 对应方案 |
|---|---|---|---|
| `encoders.py` | 28 | `Linear 投影 + trunc_normal 可学习位置编码 + nn.TransformerEncoder(pre-LN, 2层4头) + LayerNorm` | §2.1 |
| `cross_attention.py` | 34 | `nn.MultiheadAttention(need_weights=True, average_attn_weights=False) + 残差 + LayerNorm`，多层堆叠 | §2.2 |
| `fusion.py` | 39 | `masked_mean 池化 + softmax(MLP(concat)) 门控 + Linear+LayerNorm`；`mode="mean"` 为 `ABL_MEAN` 消融（旧称 E3，映射见 §23.1） | §2.3 |
| `heads.py` | 27 | 回归头 `(B,d)→(B,)`；三分类头 `(B,d)→(B,3)`，均为 `Linear-GELU-Dropout-Linear` | §2.4 |
| `model.py` | 99 | 组装上述模块；mask 在内部统一取反为 `key_padding_mask`；消融开关 `modalities / use_cross / fusion_mode / use_reverse_cross` | §4.2 |

三条关键实现决策与方案红线一致：编码器 `need_weights=False` 走 SDPA 高效路径（§1.5 红线 1）；mask 统一用布尔 `key_padding_mask`（红线 2）；cross-attention `average_attn_weights=False` 保留多头供解释（§6 实现注意事项）。

### 6.3 验证结果（实测，RTX 4060 / cuda）

按方案阶段 2 验证要求，构造 B=4 随机张量（含 mask）逐项断言，**27 项全部 PASS**：

| 验证项 | 要求 | 实测 |
|---|---|---|
| ModalityEncoder | (B,50,768)→(B,50,128)；(B,500,74)→(B,500,128) | PASS / PASS |
| CrossAttentionBlock | out (B,50,128)；attn (B,4,50,500)；行和=1；屏蔽位置权重=0 | PASS ×4（eval 模式） |
| DynamicGatedFusion | z_fuse (B,128)；w (B,3) 每行和=1；mean 模式 w=1/3；masked_mean 与 mean 等价 | PASS ×4 |
| Heads | reg (B,d)→(B,)；cls (B,d)→(B,3) | PASS / PASS |
| 整模型 forward | pred (B,)、cls_logits (B,3)、explain 四键齐全、attn_a2t (B,4,50,500) | PASS ×5 |
| 反向传播 | `loss.backward()` 无报错；115/115 可训练参数均有梯度 | PASS ×2 |
| bf16 autocast | forward + backward 无报错 | PASS |
| E1 text_only / audio_only | forward 正常、无 attn 键、w 维数=1 | PASS ×2 |
| E2 no_cross | forward 正常、无 attn 键 | PASS |
| E3 mean_fusion | w=1/3、attn 键保留 | PASS |
| E5 reverse | attn_t2a / attn_t2v 形状 (B,4,500,50) | PASS |

**参数量实测 1.65 M**，与方案 §1.5 预估的 ≈1.7 M 吻合（分项：text_only 0.55M、audio_only 0.52M、no_cross 1.52M、reverse 1.79M）。

### 6.4 阶段小结与注意事项

阶段 2 **完成**。两处使用注意事项（非缺陷，但需在阶段 4/5 遵守）：

1. **解释权重必须在 eval 模式下导出**：`MultiheadAttention(dropout=0.1)` 在 train 模式下返回的注意力权重含 dropout 噪声（实测行和≠1）；`evaluate.py` / `explain.py` 天然运行于 `model.eval()`，不受影响，但任何手动取权重的调试须先 `.eval()`；
2. **`cross_layers>1` 时 explain 仅保留最后一层**的注意力图（默认 `cross_layers=1`，当前无影响）。

另有一处与 torch 版本相关的无害告警：`norm_first=True` 时 `enable_nested_tensor` 自动关闭（UserWarning），不影响功能。

---

## 7. 阶段 3：训练（`train.py`）

### 7.1 阶段目标

实现完整训练循环：`MSE + λ·CE` 损失、AdamW、梯度裁剪、bf16 AMP + TF32、valid MAE 早停、最优 checkpoint 与训练产物落盘；验证方式为 `--epochs 2` 小跑确认无报错、loss 下降。

### 7.2 实现清单（159 行，已完整实现）

| 方案要求 | 实现位置 | 状态 |
|---|---|---|
| `L = MSE + λ·CE`（λ=0.3 可配） | `run_epoch` L54–56 | ✅ |
| AdamW + weight_decay | `main` L106–107 | ✅ |
| grad clip 5.0 | L61 | ✅ |
| bf16 AMP（`torch.autocast`，无 GradScaler）+ TF32 | L51–52、L85 | ✅ |
| valid MAE 早停 patience=8 | L122–134 | ✅ |
| best.pt 含 config 快照 / epoch / valid 指标 | L124–128 | ✅ |
| 日志 `logs/train.log` + 每 epoch 指标 | logger 全程 | ✅ |
| `history.csv` + `figures/loss_curve.png` | L136–154 | ✅ |
| 固定 seed=42 | L84（`set_seed`） | ✅ |
| Windows `__main__` 保护 + `sys.path` 注入 | L25、L158 | ✅ |
| `--config` / `--epochs` / `--batch-size` / `--lr` 命令行参数 | L79–87（覆盖逻辑 L90–100） | ✅（L2 已全部解决，带覆盖时产物落 `outputs/<配置名>_ovr/`） |
| 每 epoch 计时 | L111、L120（内联 `time.time()`，L1 的实际需求已满足） | ✅ |

产物目录为 `outputs/<配置文件名>/`（如 `outputs/default/`），与方案 §3「产物按 `outputs/<config_name>/` 区分」的消融隔离约定一致，但与方案阶段 3 文字中 `outputs/checkpoints/best.pt` 的直写路径不同，登记为偏差 D3。

### 7.3 冒烟验证结果（epochs=2，batch=32，num_workers=0）

**已验证通过的部分**：

- 脚本以 `--config` 正常启动，`device=cuda`，模型构建成功（1.65 M 参数）；
- GPU 显存占用 2.3 GB / 8 GB（与方案 §1.5 预算 1–2.5 GB 吻合），**无 OOM**；
- 训练循环实际在推进（GPU 利用率 22–33%，CPU 持续消耗），说明 forward/backward/优化器路径可运行。

**发现严重性能缺陷 P1，冒烟未能在合理时间内完成**：

| 观测 | 数据 |
|---|---|
| epoch 1（107 batch）耗时 | **> 20 分钟仍未完成**（按此速度 50 epoch + 早停完全不可行） |
| GPU 利用率 | 22–33%（瓶颈不在模型） |
| 进程内存 | 峰值 **18.5 GB**，GC 后仍 15 GB |

**根因**（[dataset.py](../problem3/src/dataset.py) L29）：`np.load(path, mmap_mode="r")` 作用于 `.npz` 时 **mmap 参数无效**（npz 是 zip 容器而非内存映射文件），且 `NpzFile` 的每次按键访问（`d["text"]` 等）都会**从磁盘重新读取整个数组成员**（text 成员约 500 MB）。每个样本 `__getitem__` 访问 6 个键 → 每个 batch 触发约 192 次全量数组成员读取，IO 与 memcpy 成为绝对瓶颈。

**修复方案（已实施）**：由 `preprocess.py` 改存分目录 `.npy`，以获得**真正的 mmap** 能力（见下文），取代早期的"一次性读入内存"过渡方案。

**因此未能验证的项目**：loss 是否下降、早停触发、checkpoint / history.csv / loss_curve.png 的实际落盘内容。阶段 3 判定为**代码完成、验证受阻于 P1**。

**P1 修复（已实施并复验通过）**：

1. **`preprocess.py` 改存分目录 `.npy` + `meta.npz`（最终方案）**：npz 是 zip 容器，`mmap_mode` 对其无效、且每次按键访问都会解压整个成员（text 成员约 500 MB），逐样本访问时每 batch 触发约 192 次全量解包。改为 `.npy` 后可获得**真正的 mmap**：worker 按行读取、不复制数据集；
2. **`dataset.py` 改为惰性 mmap**：大数组在进程内首次访问时惰性打开（mmap 句柄无法 pickle 给 Windows spawn 的 worker），`meta.npz` 中的小数组（ids / raw_text / lengths / labels）一次读入；
3. **`num_workers` 置 0**（`config.py` 与 `default.yaml` 同步）：改为 mmap 后多 worker 已安全（不再复制整个数据集），但数据侧速度已远超 GPU 消耗（训练约 13–14 it/s），单进程读取最简单，故保持 0；
4. **`train.py`**：修复冒烟暴露的 bug——train 模式下 `pred` 带梯度，`torch.cat(preds).numpy()` 报 `Can't call numpy() on Tensor that requires grad`，两处 append 补 `.detach()`。

> 注：第 1 项的分目录改造同时补入了 `raw_text`（P7）与 `seq_lens`（E2），三项改动在缓存布局上一次完成。

**修复后复验（epochs=2，batch=32，num_workers=0）全部通过**：

| 验证项 | 结果 |
|---|---|
| epoch 耗时 | **约 9 秒/epoch**（train 13.8 it/s，valid 34 it/s；修复前 >20 分钟未完成 1 epoch） |
| loss 下降 | train 1.1915 → 0.9084；valid 0.9750 → 0.9209 ✅ |
| valid MAE | 0.6404 → **0.6174**（方案合格线 0.6–0.9 之内）✅ |
| 其他指标 | valid Corr 0.634、Acc3 0.598，附注 Acc2 0.794 / F1_2 0.843 |
| checkpoint | `best.pt`（6.3 MB）含 `model_state / config_path / epoch / valid_metrics` 四键 ✅ |
| 产物落盘 | `history.csv`（17 列指标）、`loss_curve.png` 均生成 ✅ |

注：冒烟配置的 `config_path` 指向临时文件属预期（冒烟用临时 yaml）；正式训练使用 `configs/default.yaml` 即无此问题。

### 7.4 阶段小结

阶段 3 **完成**：训练代码 13 项要求全部实现，P1 修复后冒烟验证全部通过，训练速度约 9 秒/epoch（50 epoch + 早停预计 10–15 分钟），已具备正式训练条件。

### 7.5 E0 正式训练结果与分析（default.yaml，2026-09-24 执行）

**执行命令**：

```bash
python experiments/baseline_cross_attn/train.py --config experiments/baseline_cross_attn/configs/default.yaml
```

**（1）训练质量核对**

| 检查项 | 结果 |
|---|---|
| 早停逻辑 | ✅ epoch 5 最优（valid MAE 0.5913），epoch 6–13 连续 8 个 bad epoch 后正确触发 patience=8 |
| checkpoint 选模 | ✅ `best.pt` 保存于 epoch 5（拐点），而非最后一个 epoch |
| loss 形态 | ✅ train loss 单调下降（1.1915 → 0.2831），valid loss 于 epoch 5 触底（0.8945）后回升至 1.0768——典型「先拟合后过拟合」形态 |
| 指标一致性 | ✅ `history.csv` 与 `train.log` 逐 epoch 数值一致，无 NaN、无异常跳变 |
| 训练速度 | 13 epoch 共约 80 秒（5–9 s/epoch），P1 修复后的管线完全兑现 |

注：train.log 中有三次启动记录（19:19、19:20、21:24），前两次打印参数量后即中断，为人工中止，不影响结果。

**（2）E0 主结果（valid，epoch 5 最优）**

赛题四项主指标：

| 任务 | 指标 | 值 | 参照 |
|---|---|---|---|
| 回归 | **MAE** | **0.5913** | 方案合格线 0.6–0.9，**优于下沿** |
| 回归 | Corr（Pearson） | 0.6521 | — |
| 分类 | **Acc3** | **0.6126** | 多数类基线 0.464（Positive 338/728），提升约 15 个百分点 |
| 分类 | **F1_macro** | **0.5705** | 三类等权平均 |

附注指标（非赛题要求）：

| 指标 | 值 |
|---|---|
| MSE | 0.6359 |
| F1_weighted | 0.6013 |
| Acc2 / F1_2（剔中性二分类，文献对照） | 0.7996 / 0.8395 |

> 本表为 valid 的 **fp32** 指标（选模口径已与 `evaluate.py` 统一，见 9.4 节 P3）。

**（3）收敛过程摘要**

- epoch 1→5：train MAE 0.721 → 0.519，valid MAE 0.640 → **0.591**（单调改善，正常拟合阶段）；
- epoch 6→13：train MAE 继续降至 0.311，valid MAE 停滞并回升于 0.59–0.64 区间，train/valid gap 接近一倍——模型容量（1.65 M）相对训练样本量（3395）偏富余，出现过拟合；
- 早停在拐点后第 8 个 epoch 触发，**有效模型为 valid 最优的 epoch 5 权重**，过拟合未影响最终产物。

**（4）与文献的量级对比（仅供参考，不可直接对标）**

05_Zhu（ACL 2025）表 1 报告的 MOSEI 各模型（MISA / Self-MM / MMIM / P-RMF）MAE 为 **0.66–0.78**、Corr 0.50–0.59。本模型 valid MAE 0.5913 / Corr 0.6520 在量级上可比甚至略优。不可直接对标的原因：其一，文献为**模态缺失**设定且使用标准 MOSEI 划分（约 16k 训练样本），本赛题为 4850 条子集、完整模态；其二，本表为 valid 指标，正式对比须待 test 集评测（阶段 4）。

**（5）结论与后续建议**

E0 baseline **达标且可直接进入后续阶段**，不建议回头调参。按优先级：

1. ~~**实现 `evaluate.py`（阶段 4）**~~：**已完成**，test 指标与 leaderboard 见第 8 节；
2. ~~**落实 E1 口径修复**~~：**已完成**，评价指标严格对位赛题四项（分类 Accuracy + F1、回归 MAE + Pearson），`MSE` 与剔中性二分类降为附注；
3. ~~**执行消融（阶段 6）**~~：**已完成（2026-09-26，Phase G-A，§23）**——消融臂改用语义 ID `ABL_*`（BASE + 6 臂），产物隔离在 `outputs/ablation_*/`，并附只读 sanity audit（§23.7）；**未执行 LOMO 臂 / gate-norm / G-B 解释消融**（deferred，§23.1）；
4. **若消融完成后仍需压低 MAE**：针对过拟合形态优先调正则（`weight_decay` 1e-4→1e-3、`dropout` 0.1→0.2），而非增大结构。

训练曲线图已生成于 `outputs/default/figures/loss_curve.png`。

---

## 8. 阶段 4：评测（`evaluate.py`）

### 8.1 实现要点

按方案 §7 阶段 4 要求实现，三个功能：

1. **test split 指标**（727 条有标签）：加载 `best.pt`，`model.eval()` 推理，指标**全部调用 `src.metrics.compute_all`**（未另写口径）；
2. **附件 4 无标签推理**：`data/test/未对齐版本/*.pkl` 共 20 条逐样本推理，导出 `outputs/<配置名>/predictions.csv`（`id, pred, cls_pred_idx, cls_pred`）；
3. **leaderboard**：向 `results/leaderboard.csv` 写入 `exp_name, config摘要, seed, epoch` 四个元信息列，随后为**赛题四项主指标** `MAE, Corr, Acc3, F1_macro`，最后为附注指标 `MSE, F1_weighted, Acc2, F1_2`（主口径在前、附注在后）；同 `exp_name+seed` 重跑时**原位覆盖**。

工程细节：checkpoint 默认路径 `outputs/<配置名>/checkpoints/best.pt`（遵循 D3 偏差约定，可用 `--checkpoint` 覆盖）；推理在 `torch.no_grad()` + fp32 下进行（评测不走 autocast，数值更稳）；去重比较时 `seed` 按字符串处理（CSV 读出为 str、内存中为 int，否则重跑会残留旧行，见 9.4 节 P5）。

### 8.2 E0 test 结果（epoch 5 checkpoint，727 条）

| 任务 | 指标 | 口径 | valid（选模） | **test（正式）** | 变化 |
|---|---|---|---|---|---|
| 回归 | **MAE** | **赛题主指标** | 0.5913 | **0.6348** | +0.0435（正常泛化间隙） |
| 回归 | **Corr**（Pearson） | **赛题主指标** | 0.6521 | **0.6639** | +0.0118 |
| 分类 | **Acc3** | **赛题主指标** | 0.6126 | **0.6836** | +0.0710 |
| 分类 | **F1_macro** | **赛题主指标** | 0.5705 | **0.6163** | +0.0458 |
| 回归 | MSE | 附注 | 0.6359 | 0.7594 | +0.1235 |
| 分类 | F1_weighted | 附注 | 0.6013 | 0.6699 | +0.0686 |
| 分类 | Acc2 / F1_2 | 附注（剔中性二分类，文献对照） | 0.7996 / 0.8395 | 0.8489 / 0.8825 | — |

> **加粗四项为赛题主指标**（分类：`Acc3` / `F1_macro`；回归：`MAE` / `Corr`），其余为附注。valid 与 test 均为 fp32 口径，可直接比较。

**逐类表现与 F1 口径差异来源（test，分类头）**：

| 类别 | 样本数 | 占比 | F1 |
|---|---|---|---|
| Negative | 207 | 28.5% | 0.6776 |
| **Neutral** | 158 | 21.7% | **0.3788** |
| Positive | 362 | 49.8% | 0.7927 |

混淆矩阵（行 = 真实，列 = 预测）：

| 真实 \ 预测 | Negative | Neutral | Positive |
|---|---|---|---|
| Negative | **145** | 30 | 32 |
| Neutral | 42 | **50** | 66 |
| Positive | 34 | 26 | **302** |

中性类 158 条中仅 50 条判对（66 条误判为 Positive）——**这是 macro-F1（0.6163）明显低于 weighted-F1（0.6699）与 Accuracy（0.6836）的根本原因**：macro 让只占 21.7% 的中性类获得与 Positive 同等权重，因此对少数类短板更敏感、也更诚实。论文中应据此展开「中性类边界模糊、易被正向吸收」的误差分析。

分析：

- test MAE 0.6348 仍落在方案合格线 0.6–0.9 内；除 MAE/MSE 外其余指标 test 均**高于** valid——test split 相对更「容易」，整体无异常；
- 与 05_Zhu（ACL 2025）表 1 的 MOSEI 量级（MAE 0.66–0.78、Corr 0.50–0.59）相比，本模型 **MAE 0.6348 / Corr 0.6639** 量级占优（仍不可直接对标，原因见 7.5 节）；
- **论文主表数字自此取 test 列**（`leaderboard.csv` 已有 E0 行：`default,d128_h4_L2_x1_mtav_cross1_gated_rev0,42,5,0.6348,0.6639,0.6836,0.6163,0.7594,0.6699,0.8489,0.8825`，其中前四个数值即赛题四项主指标）；

### 8.3 附件 4 预测结果（20 条无标签）

- `predictions.csv` 共 20 行，pred 范围 **[-2.0853, 1.3889]**（均在 [-3, 3] 内，符合方案验证标准）；
- 极性分布：Positive 12 / Negative 7 / Neutral 1；
- 观察到一处**双头分歧**：13 号样本回归值 +0.2039（弱正）但分类头判 Neutral——属边界样本的正常现象；**提交口径建议统一为「极性取分类头 argmax、强度取回归值」**，并在论文中说明双头独立输出的设计。

### 8.4 阶段 4 验证清单（方案 §7 要求）

| 方案验证项 | 结果 |
|---|---|
| leaderboard 出现 E0 行 | ✅ `results/leaderboard.csv` 1 行 |
| predictions.csv 20 行且取值在 [-3,3] 附近 | ✅ 20 行，[-2.09, 1.39] |
| 指标调用 src/metrics.py | ✅ `compute_all`，未另写 |

---

## 9. 遗留问题与偏差记录

### 9.1 未完成项（非阻塞）

| 编号 | 问题 | 影响 | 建议 |
|---|---|---|---|
| L1 | `utils.py` 未实现独立「计时器」函数 | 方案的条目级要求未落地；但 `train.py` 已用内联 `time.time()` 满足「记录耗时」的实际需求 | **决议：接受现状**（内联计时已满足实际需求，不再单独实现） |
| L2 | ~~配置缺超参级命令行覆盖~~ **已解决** | `train.py` 已支持 `--config` + `--epochs` / `--batch-size` / `--lr` 单参数覆盖；带覆盖时产物写入 `outputs/<配置名>_ovr/`，防止冒烟跑覆盖正式 checkpoint | **已修复并实测**：`--epochs 1` 冒烟约 7.1 秒/epoch（`.npy` mmap 数据管线），产物落 `outputs/default_ovr/`，正式 `outputs/default/` 未受影响 |

### 9.2 接口偏差（需在后续实现中统一认知）

| 编号 | 偏差 | 说明 |
|---|---|---|
| D1 | `MOSEIDataset` 构造签名与方案 §4.1 不一致 | 方案为 `MOSEIDataset(pkl_path, label_path, split, audio_mean, ...)`，实现改为 `MOSEIDataset(cache_dir, split)`，改为直接读预处理缓存。该变更可避免每次加载 2.9 GB 原始 pkl，属合理优化，但后续代码须按新签名调用 |
| D2 | ~~缓存未保存 `raw_text`~~ **已解决** | 赛题问题 3 要求「关键证据需可对应至原始文本片段」。核查发现两点：① 缓存原确实未保存 `raw_text`（早期 npz 仅存 `ids / text / audio / vision / lengths / labels / cls_labels`）；② 但该字段**随时可得**——`label.xlsx` 的 `text` 列与 pkl 的 `raw_text` 实测**逐条 100% 相同**（抽样 699 条、零差异），且与三个 split 的 ids **100% 对齐**。因此原「阻塞阶段 5」的定性过重，实为普通待办。现已在缓存改造中落地：`meta.npz` 新增 `raw_text` 字段，`MOSEIDataset.raw_texts` 可直接按索引取用。**原遗留（帧→绝对时间换算）已于 Phase D-L 解决**——`run_local_occlusion.py` 直接以局部扰动效应定位 A/V 关键片段，并由附件 4 mp4 时长映射为秒与关键帧（§19.10）；文本侧的 `token → char → raw_text` 严格回溯亦已由 Phase T0/T1 建立（§18.4/§19.3）|
| D3 | 训练产物目录为 `outputs/<配置名>/` 而非方案阶段 3 文字的 `outputs/checkpoints/` | 与方案 §3「消融实验产物按 `outputs/<config_name>/` 区分」一致，属合理偏差；`evaluate.py` 读取 checkpoint 时须按 `outputs/<配置名>/checkpoints/best.pt` 寻址 |

### 9.3 赛题复核发现的问题

以赛题原文（`00_赛题原文_2026研赛E题.docx`）为准逐条复核后共发现 4 项。其中 **E1/E2 已解决、E3 已核销（附件 3 实际在位，见下表）**，仅 **E4（reference 缺文献 [3]）待处置**。

| 编号 | 问题 | 证据 | 影响与建议 |
|---|---|---|---|
| E1 | ~~**指标口径与赛题不符**~~ **已解决** | 赛题全文检索：`二分类` 命中 **0 次**、`三分类` 命中 1 次（附件 2 字段表「文字极性、**三分类标签**、连续情感强度」）、`极性` 命中 5 次且均定义为 `Negative / Neutral / Positive` 三值；并明确「0 仅属于中性，不同时归入负向或正向」。赛题要求「分类任务（情感极性）采用准确率（Accuracy）、F1值评价」 | **已修复**：`metrics.py` 以**赛题四项为主口径**——分类 `Acc3` + `F1_macro`（`F1_weighted` 作附注；`micro-F1` 恒等于 Accuracy 故不单列），回归 `MAE` + `Corr`；`MSE` 与剔除中性的 `Acc2` / `F1_2` 降为文献对照附注。`train.py` 日志、`evaluate.py` 的 leaderboard 列序（赛题主指标在前）、报告 1.1 / 7.5 / 8.2 节均已同步 |
| E2 | ~~**aligned 版本形状与实现不兼容**~~ **已解决** | 赛题表 1：`aligned_50.pkl` 语音/视觉为 **(N, 50, 74) / (N, 50, 35)**，unaligned 为 (N, 500, 74) / (N, 500, 35)；实测 `data/test/对齐版本/*.pkl` 0.19 MB、`未对齐版本/*.pkl` 0.56 MB，比例与 50/500 吻合。**进一步实测更正了原记录**：真实障碍不是「断言失败」，而是 `KeyError: 'audio_lengths'` —— aligned 版本三模态已对齐到统一 50 长度，**根本不含 length 字段**（其字段仅 `raw_text / audio / vision / id / text_bert / text / classification_labels / regression_labels`），代码在 `masked_stats(tr["audio"], tr["audio_lengths"])` 处即报错，走不到断言 | **已修复**：`preprocess.py` 新增 `get_lengths()`（字段缺失时用序列全长填充，aligned 下全部位置有效、mask 全 True）、断言改为按 `FEATURE_DIMS` 动态校验、`meta.npz` 新增 `seq_lens`；`dataset.py` 的 mask 长度与 `load_unlabeled_sample` 均改为按缓存/实际序列长取值，不再硬编码 500。**验证**：`python -m src.preprocess --pkl data/train/aligned_50.pkl --cache-dir data/cache_aligned` 成功生成（序列长度正确识别为 50/50/50），两套缓存均可被 dataset 正常读取（aligned 的 mask 全 50 有效）。**遗留**：E4 消融时还需在配置中将 `audio_len` / `vision_len` 设为 50 以匹配位置编码长度 |
| E3 | ~~**附件 3（模态局部缺失专项测试集）未就位**~~ **已核销（2026-09-25）** | 赛题提供 4 个附件。实测：附件 1 在 `problem1/data/`（37 个 video_id 目录，与赛题描述一致）；附件 2 在 `problem3/data/train/`（aligned / unaligned 两版）；附件 4 在 `problem3/data/test/{对齐版本,未对齐版本}/`（各 20 个 pkl + `videos/` 20 个 mp4）。**原记录"全仓库未找到附件 3"有误**——附件 3 实际位于 `problem2/data/test/{对齐版本,未对齐版本}/附件3_*.pkl`，两版**各 30 条**（未对齐 494 KB/条、对齐 50 KB/条） | 原判定的"问题 2 无法完成最终推理与提交"风险**解除**；后续问题 2 实现时按该路径接入即可。**教训**：`problem2/data/`、`problem3/data/`、`problem3/reference/` 均在 `.gitignore` 中，常规目录列举不可见，核验附件就位情况须用文件系统直查而非忽略规则过滤后的列表 |
| E4 | **reference 文献集与赛题清单不一致** | 赛题尾部列出参考文献 [1]–[10]，与 `problem3/reference/` 编号一一对应，但：**缺 [3]**（赛题原文条目为「Yang Z, Li M. Factorize, Reconstruct, Enhance: A Unified Framework for Multimodal Sentiment Analysis[C]//CVPR. 2026.」）；另多出 4 篇不在赛题清单（`CMU_MOSEI_Original_ACL2018.pdf`、`Li_AlignMamba_...CVPR_2025_paper.pdf`、`第二问相关1.pdf`、`第二问相关2.pdf`） | **处置口径（2026-09-26 明确）**：① 论文参考文献表**按赛题原文完整列出 [1]–[10]**——引文完整性不依赖本地是否存有 PDF，[3] 条目可直接照抄（清单见 `docs/problem3_论文正文素材.md` §12）；② 本地缺的**只是核对用 PDF**，故在补入前**不对 [3] 作方法/页码级具体引用**；③ **不从非授权渠道下载**该文献；④ 4 个额外文件**不得**与赛题编号 [1]–[10] 混编，「第二问相关1/2」实际内容为 MSA 论文、与文件名不符，建议改名归类 |

### 9.4 阶段 1–4 复核发现的新问题

| 编号 | 严重度 | 问题 | 证据 | 建议 |
|---|---|---|---|---|
| P1 | **阻塞训练** | `dataset.py` 数据加载性能缺陷：npz 的 mmap 无效 + 按键访问重复读取整个成员 | 冒烟实测：20 分钟未完成 1 epoch（107 batch）、GPU 22–33%、进程内存峰值 18.5 GB。详见 7.3 节 | **已修复**（缓存改分目录 `.npy` 获得真 mmap + `dataset.py` 惰性 mmap + `detach`），复验 9 秒/epoch，见 7.3 节 |
| P2 | 注意事项 | `MultiheadAttention` 的 attn dropout 在 train 模式污染解释权重 | 实测 train 模式下 attn 行和≠1，eval 模式行和=1 | 阶段 5 导出解释时确保 `model.eval()`（默认路径已满足） |
| P3 | 口径一致性 | **选模用 bf16、评测用 fp32**：`train.py` 的 `run_epoch` 让 valid 也走 `torch.autocast(bfloat16)`，而 `evaluate.py` 为 fp32 | 差异实测（valid epoch 5）：MAE 0.591344 vs 0.591260、Acc3 0.611264 vs **0.612637**、F1_macro 0.568984 vs **0.570517** | **已修复**：`train.py` 改为 `enabled=(train and ...)`，仅训练阶段启用 bf16；重训后 valid 指标与 fp32 评测完全一致（0.591254 / 0.612637 / 0.570517） |
| P4 | 产物完整性 | `loss_curve.png` 为上一轮训练的旧图（时间戳 21:25，而重训完成于 23:04）；且 train.log 末行为「早停触发」、缺「训练完成」，说明上次重训在绘图前被中断 | 文件时间戳对比 + 日志末行核对 | **已修复**：重训完整跑完后图已重新生成（01:05），「训练完成」日志正常输出 |
| P5 | 数据完整性 | **leaderboard 去重失效产生重复行**：CSV 读出的 `seed` 为字符串 `"42"`，与内存中的 int `42` 比较恒为 False，导致同实验旧行未被覆盖 | 口径变更后首次重跑出现 2 行：一行旧列结构（`F1_macro`/`F1_2` 为空）、一行新列结构 | **已修复**：去重比较改为 `str(r.get("seed")) == str(row["seed"])`；复跑后 leaderboard 恢复为 1 行且无空值 |
| P6 | **阻断数据管线** | `preprocess.py` 使用**未定义**的 `AUDIO_LEN` / `VISION_LEN`：缓存格式重构时这两个常量被 `FEATURE_DIMS` 取代，但形状断言未同步修改 | AST 静态分析确认两名字在模块级均无定义（`AUDIO_LEN` / `VISION_LEN` 出现在未定义名字列表中）；运行会在首个 split 处抛 `NameError` | **已修复**：断言改为按 `FEATURE_DIMS` 动态校验 `shape[0]==n and shape[2]==FEATURE_DIMS[name]`；实测 `python -m src.preprocess` 跑通并正确输出序列长度 |
| P7 | 需求缺失 | 同文件 docstring 声明「meta.npz 额外保存 raw_text（赛题要求关键证据可对应至原始文本片段）」，但实现**未写入该字段**——意图与落地不符 | 重建前 `meta.npz` 的 keys 仅 `ids / audio_lengths / vision_lengths / labels / cls_labels` | **已修复**：`meta.npz` 补写 `raw_text`，三个 split 与 `label.xlsx` 逐条 100% 一致；`MOSEIDataset.raw_texts` 已接通（见 9.2 节 D2） |
| P8 | 注释过期 | `config.py` 与 `default.yaml` 的 `num_workers: 0` 注释理由为「数据集常驻内存、spawn 下需各复制 1.2 GB」，但 `dataset.py` 已改为 `.npy` 惰性 mmap（worker 间共享、不复制数据集） | 代码与注释对照 | **已修复**：注释更正为「缓存为 .npy + 惰性 mmap，worker 间共享不复制」；取值保持 0（数据侧已足够快） |

### 9.5 后续阶段的前置依赖状态

| 阶段 | 内容 | 当前状态 |
|---|---|---|
| 阶段 3 收尾 | 冒烟验证 + E0 正式训练 | **完成**（13 epoch 早停，valid MAE 0.5913，见 7.5 节）；`best.pt`（epoch 5）已被阶段 4 使用 |
| 阶段 4 | `evaluate.py` | **完成**：test 727 条产出赛题四项 + 附件 4 推理 + leaderboard（见第 8 节），MAE 0.6348 / Corr 0.6639 / Accuracy 0.6836 / F1_macro 0.6163 |
| 阶段 5 | `explain.py` | ✅ **已完成（2026-09-25；2026-09-26 出措辞修正版 `explain_fix_v2`）**：模态贡献/主要参考模态/关键证据定位全部落地，产出附件 4「预测与解释结果 CSV」（阶段 5 原始版 **28 列**、Phase A 修复版 **33 列**，见 §12.5）；`explain_fix_v2` 仅修正图例/标题措辞（`evidence segment`→`candidate segment (auxiliary localization)`、`main modality`→`main routing modality`），CSV 与 v1 逐行一致；**D2 已解决** |
| 阶段 5++（文本证据链 T0–T3 + 附件 4 最终产物 Phase D/D-L） | `audit_text_mapping.py` / `run_text_evidence.py` / `run_text_cross_validation.py` / `run_local_occlusion.py` / `build_explain_report.py` | ✅ **已完成（2026-09-26）**：T0 文本证据映射审计（§18）；T1 word/phrase 删除重编码定位、T2 跨算子一致性验证、T3 附件 4 应用（§19.2–19.8）；Phase D 产出附件 4 **最终交付版** `outputs/explain_phaseD/predictions_with_explanation.csv`（20 行 × **125 列**）+ `evidence_by_target.csv`（40 行）+ 20 张解释卡 + 5 张图；Phase D-L 直接局部时序定位 `local_occlusion_attach4.csv`（80 行，含秒与关键帧）。详见 §19.9/§19.10 |
| 阶段 5+（可解释性整改 Phase A–C3） | `analyze_valid.py` / `attribution.py` / `run_attribution.py` / `verify_baseline.py` / `tests/` | ✅ **已完成**：Phase A 修正 A1–A5 证据口径并证明 E0 pred/logits 逐位一致（max $|\Delta|$=0）；Phase B 补齐 valid 专项分析与错误归因；Phase C1 扰动式模态归因 + gate 一致性诊断；Phase C2 IG 与 completeness 交叉校验；Phase C3v2 等预算 Top-vs-Random deletion。详见第 13–16 节 |
| 阶段 6 / Phase G-A（= Stage-6 性能消融） | `configs/ablation_*.yaml` / `run_ablation.py` | ✅ **已完成（2026-09-26，BASE + 6 臂）**：消融臂统一改用语义 ID `ABL_*`（旧号映射见 §23.1，消除三套 E 编号冲突）。Step 0 双自检 PASS（harness 口径复现冻结 E0，max\|Δ\|=3.62e-07；aligned/unaligned 三 split 的 ids+回归标签+分类标签 exact）。结果：音/视单模态塌陷（test F1_macro 0.316/0.263）；**`ABL_TEXT` valid MAE 最优（0.5873）但 test 明显更差（0.6531）→ 三模态价值在 test 泛化**；`ABL_MEAN` ≈ `ABL_BASE`（门控仅为自适应融合机制、增量有限）；`ABL_NOCROSS` 回归两 split 均变差而分类两 split 方向不一致（**回归收益较稳定、分类收益不稳定**）；`ABL_ALIGNED` 略差于 unaligned（系统级对照）。详见 §23；图 8 解读见 §20.10。**LOMO 臂 / gate-norm / G-B 解释消融均 deferred**。**补充只读 sanity audit（§23.7，不重训/不改 checkpoint）**：A 数据管线正常；B `ABL_AUDIO`/`ABL_VISION` 的 test 预测塌向 Positive（88.3%/93.7%）；C **7/7 臂的 MAE-best 与 valid-F1-best epoch 不重合**（`ABL_VISION` 的 F1 本可再高 8.81pp）→ 论文须披露 `multi-task training + single-task checkpoint selection` 限制；综合判定 **未发现实现错误，是 text-dominant 结构**。另更正 `ABL_ALIGNED` 定位为 `aligned-input system variant`（位置编码参数规模同变） |
| Phase E（Text Mask Audit + E_textmask 条件实验） | `audit_text_mask.py` / `make_text_mask.py` / `configs/textmask.yaml` | ✅ **已完成（2026-09-26）**：审计判定 A1/A2 = Tier-3（E0 依赖 PAD 位置，机制在编码器自注意力无 `key_padding_mask`）、A3 `masked_pool` = Tier-1（泄漏不在池化）；E_textmask 对照重训（同 seed/同超参/唯一变量）valid MAE 0.5888（略优于 E0 0.5913）但 Corr/Acc3/F1_macro 略降、test 四项基本持平。**定位 = 对已冻结 E0 的事后接口审计（非第二轮模型选择）**：G1/G2 为「可比性闸门」，结论 = 该接口问题未造成实质性能损失 → **Final Model 维持 E0**（由事前冻结事实决定，非"test 没更好所以不换"）。改动经 `verify_baseline --compare-frozen` 证明对 E0 严格 no-op（pred/logits 逐位一致）；附件 4 仅在 `outputs/textmask/` 自动生成过无标签推理，**未参与任何选择/调参**，E0 官方交付物未修改。详见 §21 |
| Phase F-A（Neutral 决策边界审计） | `search_neutral_bias.py` | ✅ **已完成（2026-09-26，valid-only）**：仅加共享标量中性偏置 $b\in[-2,2]$（step 0.02，201 点）网格搜索，不改模型参数。Step 0 abort 自检通过（类别索引交叉核对 + $b=0$ 逐样本复现 argmax + 与 Phase B valid 基准一致）。$b^*=+0.66$：$\Delta F1_{\text{macro}}=+0.0172$、$\Delta F1_{\text{Neutral}}=+0.1059$，但 $\Delta Acc3=-0.0151$ 超 G2（$\ge-0.01$）→ **判定 `keep_argmax`**；全网格 G1/G2 互斥，判定稳健。**冻结结论：保留 argmax、不进入 test confirmation、不调整附件 4 极性输出**（在任何 biased test 结果被读取前得出）；未重生成任何冻结产物。详见 §22 |
| 指标接线 | `evaluate.py` 调用 `src.metrics.py` | **完成**（train.py 与 evaluate.py 均已接线 `compute_all`，口径统一为 fp32） |

---

## 10. 结论

1. **阶段 0 完成**：工程骨架、依赖声明、忽略规则全部到位，骨架可正常导入，无遗留问题；
2. **阶段 1 完成**：`src/` 五个模块实现完毕，预处理缓存成功生成并通过全部规格校验；数据规模（3395/728/727）、张量形状、数据类型、标签范围、id 对齐、零填充语义、标准化统计口径均与方案设计一致；缓存已改为**分目录 `.npy`（真 mmap）+ `meta.npz`**，并含 `raw_text` 与 `seq_lens`，同时提供 aligned 版本；
3. **阶段 2 完成**：五个模型模块与方案 §2 结构逐条对应，27 项形状/数值断言全部通过，参数量 1.65 M 与方案预估吻合，四个消融开关实测可用（旧称 E1/E2/E3/E5 → 现 `ABL_TEXT`/`ABL_AUDIO`/`ABL_VISION`、`ABL_NOCROSS`、`ABL_MEAN`、`use_reverse_cross`；命名映射与消融结果见 §23）；
4. **阶段 3 完成（含 P1 修复）**：训练循环 13 项要求全部实现；冒烟测试曾发现数据加载性能缺陷 P1（npz 重复读取致 20 分钟跑不完 1 个 epoch），最终以「缓存改分目录 `.npy`（真 mmap）+ 惰性 mmap + detach」修复后复验全部通过——**9 秒/epoch、loss 正常下降、valid MAE 0.6174 已落入方案合格线 0.6–0.9、checkpoint 与产物全部落盘**；
5. **E0 正式训练完成**：13 epoch 早停（epoch 5 最优），**valid MAE 0.5913 / Corr 0.6521 / Acc3 0.6126 / F1_macro 0.5705**，优于方案合格线下沿；train/valid 出现过拟合形态但被早停正确控制，详见 7.5 节；
6. **阶段 4 评测完成**：test 727 条正式产出**赛题四项**主指标 **MAE 0.6348 / Corr 0.6639 / Accuracy 0.6836 / F1_macro 0.6163**（论文主表数字），另有逐类 F1 与混淆矩阵分析；附件 4 推理 20 条全部落盘，`leaderboard.csv` 已有 E0 行，详见第 8 节；
7. **技术可信度**：标准化仅使用 train 有效帧（实测 mean=-0.0000、std=1.0000），从根本上排除了 valid/test 信息泄漏，为后续指标的可信性提供了保障；
8. **赛题符合性（含指标口径）**：数据规格、样本规模、唯一数据来源、忽略规则均与赛题一致；**评价指标已严格对位赛题四项**——分类用 Accuracy（0.6836）与 F1（macro 0.6163，weighted 0.6699 作附注），回归用 MAE（0.6348）与 Pearson 相关系数（0.6639）；`MSE` 与 `Acc2` / `F1_2` 为非赛题附注指标；
9. **风险提示（2026-09-26 Phase T/D/E/F/G 后更新，按优先级）**：**问题 3 侧原两项风险均已闭环**——R2-6（模态贡献度语义）由 Phase C1 处置（$w$ 降为 routing weight、模态作用程度改由扰动式 $C_m$ 承担，见 §14）；关键证据定位由 Phase C2 给出数值自洽的 IG 归因（completeness 中位 $0.21\%\sim0.51\%$）、Phase C3v2 等预算删除检验给出定级（§15/§16），最终表述为**辅助定位线索**；valid 侧可视化与错误归因亦已于 Phase B 补齐（§13）；**Text Local Evidence 缺口已由 Phase T0–T3 闭环**（§18/§19），附件 4 最终解释产物已落地（20×125，§19.9）；A/V 局部时序坐标由 Phase D-L 直接局部扰动给出（§19.10）。**当前剩余为可选/待执行**：E4（reference 缺文献 [3]）、P2 中的可选改进（多头 `nhead=1` 对照、回归头值域约束）；**Phase G-A（Stage-6 性能消融，§23）已完成**，`ABL_GATENORM` / LOMO 臂 / G-B 解释消融均为 deferred。**已闭环**：阶段 5、Phase A/B/C1/C2/C3v2、Phase T0/T1/T2/T3、Phase D/D-L、**Phase E（Text Mask Audit + E_textmask：接口问题未造成实质性能损失，Final Model 维持 E0，§21）**、**Phase F-A（Neutral 决策边界审计：判定 `keep_argmax`，保留 argmax 决策规则，§22）**、**Phase G-A（Stage-6 性能消融，§23）**、L1/L2、E1/E2/E3、D2 与 P1/P3/P4/P5/P6/P7/P8（E3 附件 3 经复查实际在位），P2 中的 `model.eval()` 项为使用注意事项。**三条教训**：① `data/`、`reference/` 等目录均在 `.gitignore` 中，核验数据就位必须直查文件系统；② **归一化/分段的基准必须与被度量的支撑集一致**（集中度曾误用 $\log500$ 致 $0.227$ 的虚高，正确值 $0.012\!\sim\!0.036$；C3 窗口曾误建在 padded 长度 500 上，已修正为基于 $L_{\mathrm{eff}}$ 的 v2，见 §16.1）；③ **解释指标必须先区分"数值实现正确"与"证据强度"**——completeness 通过只说明积分总账算对（§15.3），不能替代删除式忠实性检验（§16），更不能替代跨算子一致性验证（§19.5）。

---

## 11. 模型数学底层逻辑（问题三完整推导）

> 本章回应赛题「四（一）4. 问题3 相关内容 (1)：可解释性模型的**建模原理、网络结构、目标函数、训练方案与关键参数**」，把 `problem3/` 现有 baseline 实现逐行还原为数学表达。所有公式与实测数值均对应当前代码与 `outputs/default/checkpoints/best.pt`（epoch 5）的真实前向结果，未引入实现中不存在的结构。

### 11.1 符号约定与总体映射

| 符号 | 含义 | 取值（本工程实现） |
|---|---|---|
| $B$ | batch 大小 | 32 |
| $m$ | 模态索引，$m\in\{\mathrm{t},\mathrm{a},\mathrm{v}\}$ | 文本 / 语音 / 视觉 |
| $L_m$ | 模态序列位置数 | $L_t=50$、$L_a=500$、$L_v=500$ |
| $d_m$ | 模态原始特征维度 | $d_t=768$、$d_a=74$、$d_v=35$ |
| $d$ | 公共隐藏维度 | 128 |
| $h$ | 注意力头数 | 4 |
| $d_h$ | 单头维度 $d/h$ | 32 |
| $l^{(i)}_m$ | 第 $i$ 个样本第 $m$ 模态的**有效帧数** | 逐样本不同（$l_a,l_v\le 500$） |
| $\mathbf X^{(m)}$ | 第 $m$ 模态输入张量 | $\mathbf X^{(\mathrm t)}\in\mathbb R^{B\times 50\times 768}$ 等 |
| $y^{(i)}\in[-3,3]$ | 连续情感强度（回归标签） | `label.xlsx` 的 `label` |
| $c^{(i)}\in\{0,1,2\}$ | 三分类极性标签（Negative/Neutral/Positive） | `annotation` 的固定映射 |

可解释性模型整体是一个**可微映射**

$$
\mathcal F:\big(\mathbf X^{(\mathrm t)},\mathbf X^{(\mathrm a)},\mathbf X^{(\mathrm v)};\mathbf M^{(\mathrm a)},\mathbf M^{(\mathrm v)}\big)\;\longrightarrow\;\big(\hat y,\ \mathbf o,\ \mathcal E\big),\qquad \mathcal E=\{w,\ \mathbf A^{\mathrm a},\ \mathbf A^{\mathrm v},\ m^\star,\ \mathcal C\}
$$

其中 $\hat y\in\mathbb R$ 为情感强度、$\mathbf o\in\mathbb R^3$ 为极性 logits、$\mathcal E$ 为可解释性结果（模态作用程度 $w$、跨模态注意力图 $\mathbf A$、主要参考模态 $m^\star$、关键证据定位 $\mathcal C$）。

> **术语更正（2026-09-26，以 §14/§15/§16 为准）**：本节按阶段 5 实现给出 $\mathcal E$ 的原始构成，其中两处命名已被后续整改取代——① $w$ **不称"模态作用程度"，改称 routing weight（路由权重）**，模态作用程度由扰动式 $C_m$ 承担（§14）；② $\mathcal C$ 所代表的"关键证据"**降级为辅助定位线索**（auxiliary localization cue），其证据强度经 C3v2 删除检验判定（§16.3），局部归因方法亦由输入×梯度显著度升级为 IG（§15）。阅读第 11 节时请以 §14–§16 的口径为准。

该映射按算子复合分解为

$$
\mathcal F \;=\; \underbrace{\mathrm{Head}}_{\text{双头}}\circ\underbrace{\mathrm{Fuse}}_{\text{动态门控}}\circ\underbrace{\mathrm{Cross}}_{\text{跨模态注意力}}\circ\underbrace{\mathrm{Enc}}_{\text{单模态编码}}\circ\underbrace{\mathrm{Norm}}_{\text{预处理}}
$$

代码落点：[model.py](../problem3/experiments/baseline_cross_attn/models/model.py) 的 `forward`（L57–L99）依次执行上述五步。

### 11.2 预处理算子：标准化与掩码（$\mathrm{Norm}$）

**（1）有效帧掩码的定义。** 设第 $i$ 个样本第 $m$ 模态有效长度为 $l^{(i)}_m$，则

$$
M^{(i,m)}_{j}=\mathbb 1\big[j<l^{(i)}_m\big],\qquad j=0,\dots,L_m-1
$$

$M=1$ 表示有效帧（本工程约定，见 [utils.py](../problem3/src/utils.py#L40-L47) 的 `lengths_to_mask`）。文本模态无长度字段、50 个位置全部有效，故 $\mathbf M^{(\mathrm t)}\equiv \mathbf 1$。

**（2）仅用 train 有效帧估计的 z-score。** 对 $m\in\{\mathrm a,\mathrm v\}$，逐特征维 $d$ 统计

$$
\mu^{(m)}_{d}=\frac{\sum_{i,j}M^{(i,m)}_{j}\,X^{(i,m)}_{jd}}{\sum_{i,j}M^{(i,m)}_{j}},\qquad
\sigma^{(m)}_{d}=\sqrt{\frac{\sum_{i,j}M^{(i,m)}_{j}\,\big(X^{(i,m)}_{jd}-\mu^{(m)}_{d}\big)^{2}}{\sum_{i,j}M^{(i,m)}_{j}}}
$$

其中求和只遍历 **train split**。标准化与填充复位为

$$
\tilde X^{(i,m)}_{jd}=\frac{X^{(i,m)}_{jd}-\mu^{(m)}_{d}}{\max(\sigma^{(m)}_{d},10^{-8})}\cdot M^{(i,m)}_{j}
$$

**为什么必须带掩码求和（数学后果）**：未对齐特征按零填充到 $L_m=500$。若把填充帧计入统计量，则

$$
\mu'_{d}=\frac{\sum_{j<l}X_{jd}}{L_m}=\frac{l}{L_m}\mu_d\;\;(<\mu_d),\qquad
\sigma'^{2}_{d}=\frac{l}{L_m}\sigma_d^{2}+\frac{l(L_m-l)}{L_m^{2}}\mu_d^{2}
$$

即均值被按有效帧占比压缩，方差被"零值与均值混合"额外抬高（后一项 $>0$），标准化后真实帧的分布被人为缩小。实测 `stats.npz` 的 `audio_mean` 首维量级为 $175.49$，与真实声学特征量纲一致，证明未混入填充帧。代码落点：[preprocess.py](../problem3/src/preprocess.py#L55-L71) 的 `masked_stats` / `standardize`。

**（3）文本不做标准化。** `text` 已是预计算 BERT 类句向量，各维近似零均值、单位方差，再由模型内部的 `LayerNorm` 归一，故不重复标准化（对应方案 §1.3 决策 4）。

**（4）填充帧为 $\pmb 0$ 的三处污染与掩码的对应关系。** 设填充帧经投影后为 $\mathbf b=\mathbf W_p\mathbf 0+\mathbf b_p$，经位置编码与 LayerNorm 后仍非零向量 $\mathbf n\neq\mathbf 0$，因此必须在三个位置显式屏蔽：

| 污染位置 | 形式化后果 | 屏蔽手段 |
|---|---|---|
| 自注意力（encoder） | 填充帧作为 key 稀释权重 $\sum_j A_{ij}<1$，真实帧注意力被摊薄 | `src_key_padding_mask`（softmax 前置 $-\infty$） |
| 跨模态注意力 | 填充帧作为伪 K/V，污染 $\mathbf A$ 的解释含义 | `key_padding_mask`（前置 $-\infty$） |
| 模态级池化 | 分母误用 $L_m$ 而非 $l_m$，引入逐样本幅度噪声 | `masked_mean` 以 $l_m$ 为分母 |

### 11.3 单模态编码（$\mathrm{Enc}$）

每个模态一个**参数独立、结构同构**的编码器，把不同维度的原始特征映射到公共隐空间并建模模态内时序上下文。

**（1）输入投影 + 可学习位置编码**（[encoders.py](../problem3/experiments/baseline_cross_attn/models/encoders.py#L24-L27)）：

$$
\mathbf A^{(m)}_0=\mathbf X^{(m)}\mathbf W_p^{(m)\top}+\mathbf b_p^{(m)}+\mathbf P^{(m)}_{1:L_m},\qquad
\mathbf W_p^{(m)}\in\mathbb R^{d\times d_m},\ \ \mathbf P^{(m)}\in\mathbb R^{L_m^{\max}\times d}
$$

$\mathbf P^{(m)}$ 为可学习参数，按 $\mathcal N_{\text{trunc}}(0,0.02^2)$ 初始化。

**（2）pre-LN Transformer 编码器**（$N=2$ 层、$h=4$ 头、FFN 维度 $4d=512$、dropout $0.1$）。逐层递推为

$$
\mathbf U=\mathrm{LN}\big(\mathbf H^{(l-1)}\big),\qquad
\mathbf H^{(l)}=\mathbf H^{(l-1)}+\mathrm{Drop}\big(\mathrm{MHA}(\mathbf U,\mathbf U,\mathbf U;\mathbf M^{(m)})\big)
$$

$$
\mathbf H^{(l+\frac12)}=\mathbf H^{(l)}+\mathrm{Drop}\Big(\mathrm{FFN}\big(\mathrm{LN}(\mathbf H^{(l)})\big)\Big),\qquad \mathrm{FFN}(\mathbf z)=\mathbf W_2\,\mathrm{GELU}(\mathbf W_1\mathbf z+\mathbf b_1)+\mathbf b_2
$$

其中多头自注意力对第 $k$ 个头（$k=1,\dots,h$）为

$$
\mathbf A^{(k)}_{ij}=\frac{\exp\Big(e^{(k)}_{ij}\Big)}{\sum_{j'\in\mathcal V^{(m)}}\exp\Big(e^{(k)}_{ij'}\Big)},\qquad
e^{(k)}_{ij}=\frac{\mathbf q^{(k)}_i\cdot\mathbf k^{(k)}_j}{\sqrt{d_h}},\qquad \mathcal V^{(m)}=\{j':M^{(m)}_{j'}=1\}
$$

$$
\mathrm{MHA}(\mathbf U)=\Big[\mathbf A^{(1)}\mathbf V^{(1)};\dots;\mathbf A^{(h)}\mathbf V^{(h)}\Big]\mathbf W_O,\qquad
\mathbf Q=\mathbf U\mathbf W_Q,\ \mathbf K=\mathbf U\mathbf W_K,\ \mathbf V=\mathbf U\mathbf W_V
$$

**（3）输出归一化**：torch 的 `norm_first=True` 编码器不在堆叠末端追加归一化，故实现显式补一层：

$$
\mathbf H^{(m)}=\mathrm{LN}\big(\mathbf H^{(N)}\big)\in\mathbb R^{B\times L_m\times d}
$$

**（4）两条与显存/数值相关的实现约束（对应方案 §1.5 红线）**：

1. 编码器自注意力恒以 `need_weights=False` 调用，使 torch 走 **SDPA（flash / memory-efficient）内核**，**不显式物化** $L_m\times L_m$ 矩阵。若物化，(B,h,500,500) 在 $B=32$、bf16 下单张量即 $\approx 6.4$ GB，"audio+vision 各 2 层并保留反向"会远超 8 GB；
2. 掩码统一只用布尔 `key_padding_mask`，不用 float `attn_mask`，以免改变 SDPA 的 dispatch 行为。

**（5）一个必须说明的实现细节**：PyTorch 的 padding 掩码只作用于 **key**，不作用于 **query**，因此填充位置作为 query 仍会产生输出向量（其值由有效帧的注意力决定，非零）。这决定了：

- 填充帧**不能**参与池化 → 音频/视觉的模态级向量必须用 `masked_mean`；
- 填充帧**必须**在跨模态注意力中作为 key 被屏蔽（否则 $\mathbf A$ 的解释含义被伪 K/V 污染）——实测该屏蔽严格生效（见 11.9.5）；
- 文本模态 50 个位置全部有效，故 $z_{\mathrm t}$ 可直接取均值（实测 `text.npy` 中**不存在全零 token 行**：train 前 800 条、test 全部 727 条均为 0 条，故该路径当前无隐患）。

### 11.4 跨模态注意力（$\mathrm{Cross}$）

**（1）以文本为语义锚点的交互定义**（[model.py](../problem3/experiments/baseline_cross_attn/models/model.py#L75-L88)）：

$$
\mathbf H_{\mathrm a\to\mathrm t}=\mathrm{CrossAttn}\big(\mathbf Q=\mathbf H^{(\mathrm t)},\ \mathbf K=\mathbf H^{(\mathrm a)},\ \mathbf V=\mathbf H^{(\mathrm a)};\ \mathbf M^{(\mathrm a)}\big)\in\mathbb R^{B\times 50\times d}
$$

$$
\mathbf H_{\mathrm v\to\mathrm t}=\mathrm{CrossAttn}\big(\mathbf Q=\mathbf H^{(\mathrm t)},\ \mathbf K=\mathbf H^{(\mathrm v)},\ \mathbf V=\mathbf H^{(\mathrm v)};\ \mathbf M^{(\mathrm v)}\big)\in\mathbb R^{B\times 50\times d}
$$

反向交互（$t\to a$、$t\to v$，$L_q=500$、$L_{kv}=50$）由 `use_reverse_cross` 开关控制，默认关闭（E5 消融）。

**（2）单层残差归一化块**（[cross_attention.py](../problem3/experiments/baseline_cross_attn/models/cross_attention.py#L26-L35)）：

$$
\mathbf H_{\mathrm{out}}=\mathrm{LN}\Big(\mathbf H^{(q)}+\mathrm{Drop}\big(\mathrm{MHA}(\mathbf H^{(q)},\mathbf H^{(kv)},\mathbf H^{(kv)})\big)\Big)
$$

注意这是 **post-LN**（残差后归一化），与编码器的 **pre-LN** 不同。$N_{cross}=1$ 层时二者在表达能力上等价、在优化稳定性上差异可忽略，但此处如实记录为实现在风格上的一处不统一（见 12.2 节 R2-3）。多层堆叠时 `out` 逐层更新而 $\mathbf K,\mathbf V$ 始终固定为 $\mathbf H^{(m)}$。

**（3）注意力图的定义与形状。** 第 $k$ 头、第 $i$ 行（第 $i$ 个文本 token）、第 $j$ 列（第 $j$ 个音频帧）的权重为

$$
\mathbf A^{(k)}_{ij}=\frac{\exp\big(e^{(k)}_{ij}\big)}{\sum_{j'\in\mathcal V^{(\mathrm a)}}\exp\big(e^{(k)}_{ij'}\big)},\qquad
\sum_{j=0}^{L_a-1}\mathbf A^{(k)}_{ij}=1,\qquad \mathbf A^{(k)}_{ij}=0\ \ (j\notin\mathcal V^{(\mathrm a)})
$$

$$
\mathbf A^{\mathrm a}\in\mathbb R^{B\times h\times 50\times 500},\qquad \mathbf A^{\mathrm v}\in\mathbb R^{B\times h\times 50\times 500}
$$

**（4）为什么把可解释性放在跨模态层而非自注意力层（定量理由）**：

$$
\underbrace{B\cdot h\cdot L_t\cdot L_a}_{\mathbf A^{\mathrm a}\text{ 元素数}}=32\times4\times50\times500=3.2\times10^{6}
\ \ \ll\ \ 
\underbrace{B\cdot h\cdot L_a\cdot L_a}_{\text{self-attn}}=\ 3.2\times10^{7}
$$

即跨模态图比自注意力图小 **10 倍**；fp32 下 $\mathbf A^{\mathrm a}$ 仅 $12.8$ MB。同时跨模态图天然是"**文本 token ↔ 音频帧/视觉帧**"的对应关系，正是赛题要求的"关键词对应哪段语音/哪个表情"的证据形式，而 50×500 的规模使其可安全导出（`need_weights=True` 会退回 math 内核、物化矩阵，但规模可承受）。

**（5）维度正确性（与实测一致）**：
$\mathbf A^{\mathrm a}$ 形状 $(B,4,50,500)$（$h=4$ 头全保留）、$\mathbf A^{\mathrm v}$ 形状 $(B,4,50,500)$、$\mathbf H_{\mathrm a\to t},\mathbf H_{\mathrm v\to t}$ 形状 $(B,50,d)$、反向开启时 $\mathbf A^{t2a}$ 为 $(B,4,500,50)$。

### 11.5 模态级池化与动态门控融合（$\mathrm{Fuse}$）

**（1）掩码感知均值池化**（[fusion.py](../problem3/experiments/baseline_cross_attn/models/fusion.py#L10-L15)）：

$$
\mathbf z_{\mathrm t}=\frac{1}{L_t}\sum_{j=0}^{L_t-1}\mathbf H^{(\mathrm t)}_j,\qquad
\mathbf z_m=\frac{\sum_{j}\mathbf H_{\mathrm{out},j}^{(m)}\cdot M^{(m)}_j}{\max\big(\sum_j M^{(m)}_j,\ 1\big)},\quad m\in\{\mathrm a,\mathrm v\}
$$

$\max(\cdot,1)$ 的截断保证 $l_m=0$（极端缺失）时输出零向量而非 `NaN`。

> **语义澄清（对可解释性至关重要）**：默认配置下 $\mathbf z_{\mathrm a},\mathbf z_{\mathrm v}$ 取自**文本查询后的**交互表示 $\mathbf H_{\mathrm a\to t},\mathbf H_{\mathrm v\to t}$，而非模态自身的编码表示 $\mathbf H^{(\mathrm a)},\mathbf H^{(\mathrm v)}$。因此后续 $\mathbf w$ 度量的是「**被文本检索到的该模态信息**对最终表示的贡献」，而不是该模态原始表示的贡献。这一语义必须在论文中显式声明，否则"音频模态作用程度"的解释会被质疑。

**（2）门控网络**：

$$
\mathbf s=\big[\mathbf z_{\mathrm t};\mathbf z_{\mathrm a};\mathbf z_{\mathrm v}\big]\in\mathbb R^{3d},\qquad
\mathbf u=\mathbf W_2\,\mathrm{ReLU}(\mathbf W_1\mathbf s+\mathbf b_1)+\mathbf b_2\in\mathbb R^3
$$

$$
w=\mathrm{softmax}(\mathbf u)=\Big(w_{\mathrm t},w_{\mathrm a},w_{\mathrm v}\Big),\qquad
w_m=\frac{e^{u_m}}{\sum_{m'}e^{u_{m'}}}\ \Rightarrow\ w_m\ge 0,\ \ \sum_m w_m=1
$$

即 $\mathbf w\in\Delta^2$（概率单纯形）。**实测**：$B=4$ 与全 727 条样本上 $\sum_m w_m=1.000000$（精确成立）。

**（3）加权融合与输出投影**：

$$
\mathbf z=\sum_{m\in\{\mathrm t,\mathrm a,\mathrm v\}} w_m\,\mathbf z_m,\qquad
\mathbf z_{\mathrm{fuse}}=\mathrm{LN}\big(\mathbf W_o\mathbf z+\mathbf b_o\big)\in\mathbb R^{B\times d}
$$

**（4）$\mathbf w$ 的解释含义与其局限（重要）**：$\mathbf w$ 是**逐样本、逐模态的门控分配比例**，其"重要性"语义有两个内在限制，必须与论文结论一同声明：

1. **尺度不可比**：三个 $\mathbf z_m$ 处于不同尺度（$\mathbf z_{\mathrm a},\mathbf z_{\mathrm v}$ 是跨模态注意力输出且经 post-LN，$\mathbf z_{\mathrm t}$ 是 50 个编码器输出的均值），而门控 MLP 的输入是直接拼接、未做尺度归一化。因此 $w_m$ 同时编码了「信息重要性」与「输入尺度差异」，严格说它是**门控分配比例**而非严格意义的信息重要性度量。实测统计呈视觉主导（$\bar{\mathbf w}=(0.1916,0.2685,0.5400)$，79% 样本 $m^\star=$ vision），与 MSA 文献"文本主导"的常识相悖，正是这一效应的可疑信号（详见 12.2 节 R2-6）；
2. **非博弈论归因**：$\mathbf w$ 不含模态间的交互补偿概念，与 Shapley 值等公理化归因不等价。建议补充**留一法（Leave-One-Modality-Out, LOMO）**作为第二类归因证据：

$$
\Delta_m^{(i)}=\Big|\hat y^{(i)}\big(\mathbf X^{(\mathrm t)},\mathbf X^{(\mathrm a)},\mathbf X^{(\mathrm v)}\big)-\hat y^{(i)}\big(\text{去掉模态 }m\big)\Big|
$$

以 $\Delta_m$ 与 $w_m$ 的一致性作为可解释性稳健性的交叉验证（当前尚未实现）。

### 11.6 双头预测与目标函数（$\mathrm{Head}$）

**（1）回归头**（情感强度）：

$$
\hat y=\mathbf w_3^{\top}\,\mathrm{GELU}\big(\mathbf W_3\mathbf z_{\mathrm{fuse}}+\mathbf b_3\big),\qquad \mathbf z_{\mathrm{fuse}}\in\mathbb R^{128}\to\mathbb R^{64}\to\mathbb R^{1}
$$

**（2）三分类头**（情感极性）：

$$
\mathbf o=\mathbf W_5\,\mathrm{GELU}\big(\mathbf W_4\mathbf z_{\mathrm{fuse}}+\mathbf b_4\big)\in\mathbb R^{3},\qquad
\hat c=\arg\max_{k\in\{0,1,2\}} o_k
$$

**（3）联合目标函数**（[train.py](../problem3/experiments/baseline_cross_attn/train.py#L53-L58)）：

$$
\mathcal L=\underbrace{\frac{1}{N}\sum_{i=1}^{N}\big(\hat y^{(i)}-y^{(i)}\big)^2}_{\text{回归 MSE}}+\lambda\underbrace{\Big(-\frac{1}{N}\sum_{i=1}^{N}\log\frac{e^{o^{(i)}_{c^{(i)}}}}{\sum_{k}e^{o^{(i)}_{k}}}\Big)}_{\text{分类交叉熵}},\qquad \lambda=0.3
$$

**（4）多任务设计的数学依据**：由第 3.2 节的实测校验，`label = 0` 与 `annotation = Neutral` **完全等价**，即 $c^{(i)}$ 是 $y^{(i)}$ 的三档离散化。因此

$$
c^{(i)}=0\iff y^{(i)}<0,\qquad c^{(i)}=1\iff y^{(i)}=0,\qquad c^{(i)}=2\iff y^{(i)}>0
$$

两个监督信号**同源**，共享同一个 $\mathbf z_{\mathrm{fuse}}$ 不产生标签冲突；分类支路相当于对回归支路施加"极性判别"的辅助监督（多任务正则），并可缓解中性类边界（$|y|$ 很小）样本的噪声影响。$\lambda=0$ 时退化为纯回归。

**（5）回归头的值域问题**：$\hat y$ 为无界线性输出，理论上可越出 $[-3,3]$。实测附件 4 的 20 条预测落在 $[-2.0853,\,1.3889]$，未越界。可选改进为 $\hat y=3\tanh(\cdot)$，但会牺牲梯度尺度与极端值表达，当前不作改动，仅在报告中声明。

### 11.7 优化与训练方案

| 环节 | 数学表述 | 实现取值 |
|---|---|---|
| 优化器 | AdamW 解耦权重衰减：$\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\big(\hat{\mathbf m}/(\sqrt{\hat{\mathbf v}}+\epsilon)+\lambda_{wd}\boldsymbol\theta\big)$ | $\eta=10^{-4}$，$\lambda_{wd}=10^{-4}$，$(\beta_1,\beta_2)=(0.9,0.999)$ |
| 梯度裁剪 | $\mathbf g\leftarrow\mathbf g\cdot\min\big(1,\ c/\|\mathbf g\|_2\big)$（全局 L2 范数） | $c=5.0$ |
| 混合精度 | 训练前向/反向以 $bfloat16$ 计算（8 位指数、无需 loss scaling）；**验证与评测走 fp32** | `torch.autocast(bfloat16, enabled=(train and amp))` |
| TF32 | `matmul` 以 TF32 精度累加 | `allow_tf32=True` |
| 早停 | $\text{best}=\arg\min_{e}\ \mathrm{MAE}_{\text{valid}}(e)$，连续 $\ge 8$ 轮无改善即停 | patience $=8$ |
| 选模 | 以 valid MAE 为唯一准则保存 `best.pt`（含 config 快照、epoch、valid 指标） | epoch 5（MAE 0.5913） |
| 随机性 | 固定 $\text{seed}=42$（python / numpy / torch / cuda）+ `cudnn.deterministic=True` | 见 [utils.py](../problem3/src/utils.py#L10-L19) |

**选模准则与赛题的对应**：赛题要求「在验证集上选择模型结构、超参数与决策阈值」。本工程以 valid MAE 完成"结构 + 超参数"的选择（MAE 本身即赛题回归主指标）；**"决策阈值"这一自由度已由 Phase F-A 在 valid 上实际检验**（201 点 Neutral logit bias 网格搜索，判定 `keep_argmax` → 保留原 argmax 决策规则，见 §22 与 12.1 节 R1-11）。

### 11.8 评价指标的数学定义

设 $N$ 为样本数，$\bar{\hat y},\bar y$ 为均值。

$$
\text{MAE}=\frac{1}{N}\sum_{i}\big|\hat y^{(i)}-y^{(i)}\big|,\qquad
\text{MSE}=\frac{1}{N}\sum_{i}\big(\hat y^{(i)}-y^{(i)}\big)^{2}
$$

$$
\text{Corr}=\frac{\sum_i(\hat y^{(i)}-\bar{\hat y})(y^{(i)}-\bar y)}{\sqrt{\sum_i(\hat y^{(i)}-\bar{\hat y})^2}\ \sqrt{\sum_i(y^{(i)}-\bar y)^2}}
$$

$$
\text{Accuracy}=\frac{1}{N}\sum_{i}\mathbb 1\big[\hat c^{(i)}=c^{(i)}\big]
$$

$$
F1_k=\frac{2P_kR_k}{P_k+R_k},\quad P_k=\frac{TP_k}{TP_k+FP_k},\quad R_k=\frac{TP_k}{TP_k+FN_k}
$$

$$
F1_{\text{macro}}=\frac{1}{3}\sum_{k=0}^{2}F1_k,\qquad
F1_{\text{weighted}}=\sum_{k=0}^{2}\frac{n_k}{N}F1_k
$$

主口径即赛题四项：回归 $\{\text{MAE},\text{Corr}\}$、分类 $\{\text{Accuracy},F1\}$（F1 取 macro，理由见 1.1 节）。附注口径：$\text{MSE}$、$F1_{\text{weighted}}$，以及剔除 $y=0$ 样本后的 $\text{Acc2}/F1_2$。**micro-F1 在单标签多分类下恒等于 Accuracy**，可验证：

$$
F1_{\text{micro}}=\frac{2\sum_k TP_k}{2\sum_k TP_k+\sum_k FP_k+\sum_k FN_k}=\frac{2\sum_k TP_k}{2N}=\frac{\sum_k TP_k}{N}=\text{Accuracy}
$$

故不单独上报。代码落点：[metrics.py](../problem3/src/metrics.py)（唯一口径来源，禁止在实验目录内另写）。

### 11.9 可解释性输出的数学刻画

赛题要求的三类可解释输出——**模态作用程度、主要参考模态、关键证据定位**——在数学上分别对应如下定义。

> **文献依据（2026-09-26 增补）**：多模态情感模型的"黑盒"问题及其解释方法并非本工程自设议题，而是该领域的公认开放问题。Zhang 等（2024，*Expert Systems With Applications* 237:121692）在系统综述中把"轻量化与**可解释**深度模型"明确列为 Open issues，给出的解决方向为 "global and local interpretation methods"，并把其目标表述为"理解模型在训练过程中**真正学到了何种内部表示**"（"to address the black-box problem of deep learning methods, developing advanced explainable deep learning models ... deserves a depth-in study"，原文已核对，见 §17.5）。本节以下三类输出即按"全局（模态级）→ 局部（帧级）"两级解释组织。完整文献清单、核对状态与引用纪律见 **§17**。

#### 11.9.1 模态作用程度

$$
\mathbf w^{(i)}=\big(w^{(i)}_{\mathrm t},w^{(i)}_{\mathrm a},w^{(i)}_{\mathrm v}\big)\in\Delta^{2},\qquad \sum_m w^{(i)}_m=1
$$

即 11.5 节门控输出。全测试集统计量（$\bar{\mathbf w}$、$\mathrm{std}$、按类别分组）与主要模态计数构成"全局/分组模态重要性"分析的数据基础。

> **文献依据与命名更正（2026-09-26 增补）**：把融合权重直接当作"模态作用程度"的做法，源头是 CMU-MOSEI 的 DFG（Zadeh et al., ACL 2018, pp. 2236–2246）——该文以可解释的动态融合图（Dynamic Fusion Graph）"研究跨模态动态的本质"，并以连接上的 **efficacy** 使融合过程"easily interpretable"（原文已核对，见 §17.5），本工程方案 §2.3 的门控设计即源于此。但后续研究对该等价性给出了明确限定：DIME（Lyu et al., AIES 2022）主张多模态解释应区分**单模态贡献（unimodal contribution）与跨模态交互（multimodal interaction）**，把二者压成一个"重要性"数字会掩盖语义差异；EMOE（Fang et al., CVPR 2025）虽同样以 router network"评估各模态重要性"，却必须额外引入路由熵损失来"address modality dominance"，说明样本级路由权重受模态主导现象影响、不宜直接等同于贡献度。因此本报告自 §14 起把 $w$ 一律称为 **routing weight（路由权重）**，模态作用程度改由扰动式 $C_m$ 度量；本节以下对 $\mathbf w$ 的数学刻画仅描述模型内部融合行为，**不构成模态贡献度结论**（实测分歧见 §14.2–§14.3）。

#### 11.9.2 主要参考模态

$$
m^{\star(i)}=\arg\max_{m\in\{\mathrm t,\mathrm a,\mathrm v\}}\ w^{(i)}_m
$$

**实测（test 727 条，`best.pt` epoch 5）**：$\bar{\mathbf w}=(0.1916,\,0.2685,\,0.5400)$，std $=(0.1278,0.0832,0.1841)$；主要模态计数 $\{$text: 78, audio: 74, vision: 575$\}$（vision 占 79.1%）。按真实极性分组：

| 真实类别 | $n$ | $\bar w_{\mathrm t}$ | $\bar w_{\mathrm a}$ | $\bar w_{\mathrm v}$ |
|---|---|---|---|---|
| Negative | 207 | 0.3010 | 0.3020 | 0.3969 |
| Neutral | 158 | 0.1766 | 0.2685 | 0.5548 |
| Positive | 362 | 0.1355 | 0.2492 | 0.6153 |

> ⚠️ 该分布与 MSA 文献中"文本主导情感判断"的普遍结论相悖，需与 11.5(4) 的尺度可比性局限一并解释，并在 12.2 节 R2-6 中处置。**在完成尺度归一化对照或 LOMO 交叉验证前，不应把"视觉是主要参考模态"作为结论写入论文。**
>
> **处置结果（2026-09-26）**：R2-6 已由 **Phase C1（§14）** 处置——$w$ 一律改称 routing weight，本节的 $m^\star=\arg\max_m w_m$ 仅作**路由侧记录**；赛题「主要参考模态」改用 **attribution 口径**（`main_contributing_modality_reg` / `main_contributing_modality_cls`，test 计数 reg 525/34/168、cls 560/19/148，见 §14.2）。因此"视觉主导"既不得作为模态贡献结论，也不得作为路由权重之外的任何推断。

#### 11.9.3 关键证据定位

**（a）主证据：输入×梯度显著度（`gradient_x_input`）——已于 Phase C2 升级为 IG。** 对第 $i$ 个样本、模态 $m$ 的第 $k$ 帧，定义

$$
s^{(i,m)}_k=\left\|\frac{\partial \hat y^{(i)}}{\partial \mathbf x^{(i,m)}_k}\odot \mathbf x^{(i,m)}_k\right\|_1,\qquad
\tilde s^{(i,m)}_k=\frac{s^{(i,m)}_k}{\sum_{k'<l_m}s^{(i,m)}_{k'}}\cdot\mathbb 1\big[k<l_m\big]
$$

即对回归输出 $\hat y$ 求输入梯度后逐帧取 L1 归集并归一化，得**帧上的良定义概率分布**（$\sum_k\tilde s_k=1$）。填充帧输入为 0、padding 位置梯度被 mask 屏蔽，故 $\tilde s$ 自然落在有效帧上。取 Top-$r$（$r=5$）帧并合并相邻帧即得关键证据时段。

> 方法披露：预测头与主干为分段线性/平滑激活，$\hat y$ 对输入的局部敏感度是标准显著度口径；已知局限是**梯度饱和**（ReLU/GELU 负区间梯度为 0 会使部分帧显著度被低估），故建议以遮挡/扰动（occlusion）或 LOMO 作为交叉验证（见 12.4 节 P2）。
>
> **处置结果（2026-09-26）**：上述建议已落地——**主局部归因方法由单点 `gradient_x_input` 升级为路径积分式 IG**（§15，$K=32$ 中点求积，completeness 中位相对误差 $0.21\%\sim0.51\%$），并以 **C3v2 等预算 Top-vs-Random deletion** 完成忠实性检验（§16），最终定级为**辅助定位线索**。因此本节 (a) 的 $\tilde s_k$ 只应视为该升级的阶段性基线，论文中的帧级证据一律以 §15/§16 的表述为准。

**（b）备查证据：cross-attention 帧分布——实测"近乎均匀"，故不作定位依据。** 注意力侧可定义

$$
s^{\mathrm a}_k=\frac{1}{h\,L_t}\sum_{k'=1}^{h}\sum_{j=0}^{L_t-1}\mathbf A^{(k')}_{jk},\qquad k=0,\dots,L_a-1
$$

由 $\sum_k \mathbf A_{jk}=1$ 得 $\sum_k s^{\mathrm a}_k=1$，形式上也是良定义分布。但实测表明它**几乎就是有效帧上的均匀分布**：

$$
\text{Conc}=1-\frac{\mathbb E_{j,k'}[H_{j,k'}]}{\log l_m},\qquad H=-\sum_{k\in\mathcal V}s_{k}\log s_{k}
$$

| 口径 | 实测值 | 判读 |
|---|---|---|
| 全 test 集（727 条，a→t 与 v→t 合并） | $\text{Conc}=0.0360$，Top-5 帧质量 $0.1243$ | 有效帧数大时 Top-5 质量天然偏高，不足以说明定位能力 |
| **附件 4（20 条，a→t）** | $\text{Conc}=0.0173$，Top-5 质量 $0.0544$（均匀基线 $0.0347$） | 仅为均匀基线的 **1.6 倍** → 定位能力弱 |
| **附件 4（20 条，v→t）** | $\text{Conc}=0.0118$，Top-5 质量 $0.0617$（均匀基线 $0.0428$） | 同上 |
| 附件 4，把 token 聚合由 mean 换成 max | $\text{Conc}=0.0048$ | **换聚合方式无改善** |

> ⚠️ **两项必须记录的口径更正与结论**：
> 1. **集中度的分母必须取"该样本有效帧数"**（$\log l_m$）。此前审查中曾用 $\log 500$ 作分母得到 $\text{Conc}=0.227$ 并据此判"具备定位能力"——该口径**失真**（有效帧约 100–200，远少于 500，把熵与 $\log 500$ 相比会系统性虚高集中度）。更正后 $\text{Conc}\approx0.012\sim0.017$。
> 2. 由此得出**实质结论**：本模型的 cross-attention 图**不携带可用的局部定位信息**，因此 `explain.py` **不把它作为关键证据来源**，仅按原样导出（CSV 的 `attn_*` 列与解释卡中的热力图）供审查；关键证据定位改由 (a) 的显著度给出。论文中不得出现"注意力图定位到某帧"这类表述。

> **文献依据（2026-09-26 增补）**：把 attention 权重降级为诊断信息，与 Jain & Wallace（NAACL 2019）"attention is not explanation"这一方法论警示方向一致：注意力权重与输入特征重要性之间不存在天然等价关系，未经验证不能直接充当解释。**须区分文献依据与实测依据**——文献只支持"不应默认 attention 可作解释"这一原则性判断；本模型 attention 近均匀的判断本身完全来自 §11.9.3(b) 的实测集中度（test 0.0360、附件 4 a→t 0.0173 / v→t 0.0118），不得以文献代替实测。完整清单见 §17.2。

**（c）帧索引 → 绝对时间（关键证据对应"语音时段 / 视觉关键帧"的唯一桥梁）。**

$$
t_k=\frac{k}{l_m}\cdot T,\qquad k=0,\dots,l_m-1
$$

其中 $T$ 为样本视频时长、$l_m$ 为该模态有效帧数（有效帧占前 $l_m$ 帧，填充在后）。连续证据区间由相邻高重要帧合并得到：$\mathcal C^{\mathrm a}=\bigcup_{k\in\text{Top-}r}\ [t_k,t_{k+1}]$。

**已实现（阶段 5）**：$T$ 由 `explain.py` 的 `probe_duration_sec()` 直接从附件 4 配套 mp4 的 `moov/mvhd` 盒解析（纯 Python，无第三方依赖）；实测 20 条全部解析成功，$T\in[3.700,\,24.134]$ 秒。

> ⚠️ **该映射是近似值，须在论文中声明**：它假设"有效帧在整段视频上均匀分布"。实测附件 4 的 $T/l_m$ **逐样本不同**（语音 50.3–114.1 ms、视觉 66.7–150.7 ms），说明特征并非恒帧率提取（或存在段级截断），故 $\hat t_k$ 只有"量级正确"的可靠性，而**帧索引是精确的**。CSV 同时输出 `duration_sec` / `frame_step_ms` / `ev*_frames`，便于按其他约定重算。

**（d）文本侧证据口径（已由 Phase T0/T1 更新为"可严格回溯"）。** `text` 是 $50\times768$ 的预计算 BERT 类特征，附件 2/4 **不含 tokenizer 输出**。

> **⚠️ 本节原结论已过期（2026-09-26 更正）**：早期阶段的判断是「无 word↔subword 对齐信息，故"第 $j$ 个文本 token"无法严格还原为原始英文片段，只能以音频/视觉为主证据」。**Phase T0 已实证该判断不成立**：`bert-base-uncased` 可完整复现 pkl 的文本特征（三 split 全量 re-tokenization **4870/4870 精确一致**；对 `(ids, attention_mask)` 重前向在**含 PAD 的全部 50 个位置**与 pkl `text` 逐位一致，`max|Δ|=5.3\times10^{-5}`、余弦 $1.0000$，见 §18.2–18.4）；Phase T1 进一步建立 **`raw phrase ↔ char span ↔ token span` 严格回溯**（`raw_phrase == raw_text[char_start:char_end]` 逐行成立，见 §19.3）。

因此当前口径为：

1. **文本局部证据已可直接给出**：以「删除完整 word / 2–3 word phrase → 用 bert-base-uncased 全局重编码 → 输入冻结 E0」定位候选片段（T1），并以**独立算子**（train-mean hidden replacement）做跨算子一致性验证（T2）。valid→test 复现一致（分类 median gain $0.0278\to0.0284$、median rank $0.727\to0.750$，bootstrap 95% CI 均不含 0），结论为"**稳定但幅度有限**的跨扰动算子一致性"（§19.6）。
2. **主证据按 target-specific 主贡献模态分派**：Text-main → `raw phrase + char span + T2 跨算子状态`；Audio/Vision-main → D-L 直接局部时序扰动 + 时间区间 / 关键帧（§19.9/§19.10）。
3. **注意力相关量一律降级为诊断**：cross-attention 图与文本 token Top-3 只作 diagnostic，不作关键证据。

> **历史处置记录（保留）**：早期曾按赛题"三选一"口径以音/视为主证据，并在 $m^\star=\text{text}$ 时把证据模态回退到 a→t / v→t 中集中度更高者。该回退逻辑已于 Phase A 修正（A4：不再由注意力决定证据模态，改为显著度分布质量更高侧），并最终被上述 T1/T2 链取代。

#### 11.9.4 决策阈值（赛题允许、当前未使用的自由度）

赛题允许在验证集上选择"决策阈值"。一个自然的阈值化形式为

$$
\hat c^{(i)}=\begin{cases}
0, & \hat y^{(i)}<\tau_-\\
1, & \tau_-\le \hat y^{(i)}\le\tau_+\\
2, & \hat y^{(i)}>\tau_+
\end{cases}\qquad
(\tau_-,\tau_+)=\arg\max_{\tau_-,\tau_+}\ \text{F1}_{\text{macro}}^{\text{valid}}(\tau_-,\tau_+)
$$

（等价地可对 logits 加类别偏置 $\mathbf b$：$\hat c=\arg\max_k(o_k+b_k)$，因为任意三分类阈值规则都可由仿射偏置表示。）

**当前实现**等价于 $\mathbf b=\mathbf 0$（即 $\tau_-=\tau_+=0$ 的 logits argmax 版本）。实测 Neutral 类 $F1$ 仅 $0.3788$，说明该自由度值得检验。**该检验即 Phase F**，其中 **Phase F-A（valid-only）已于 2026-09-26 执行**：201 点 Neutral logit bias 网格搜索中 $b^*=+0.66$ 可把 valid $F1_{macro}$ 提到 $0.587728$（$+0.0172$），但 $Acc3$ 同时下降 $0.0151$，超出预注册的 G2（$\ge-0.01$），且全网格内 G1 与 G2 **互斥**，故判定 `keep_argmax`——**保留原 argmax 决策规则，不进入 test confirmation**（§22）。Phase B 的 valid 误差归因（§13.2–§13.4）指出 Neutral 短板在**分类头决策边界与置信校准**；F-A 的结果则把它**定量**下来：单纯把边界推向 Neutral 可令 $F1_{\text{Neutral}}$ 大涨（$0.3574\to0.4633$），说明**决策边界确有成分**，但同一全局标量会伤害 Negative/Positive，整体准确率损失超出预注册容忍度——即 global scalar boundary shift is insufficient for a Pareto-acceptable improvement（§22.6）。

#### 11.9.5 可解释性输出的实测数学性质（核验证据）

对 `best.pt`（epoch 5）在 eval 模式下核验：

| 性质 | 理论要求 | 实测值 | 结论 |
|---|---|---|---|
| 门控行归一 | $\sum_m w_m=1$ | 偏差 $\le2\times10^{-7}$；$\bar{\mathbf w}=(0.1916,0.2685,0.5400)$ | 通过 |
| 注意力行归一 | $\sum_j A_{ij}=1$ | 最大偏差 $2.384\times10^{-7}$（全 test 727 条 × 2 模态） | 通过 |
| 屏蔽位权重 | $A_{ij}=0,\ \forall j\notin\mathcal V$ | $\max=0.0$ | 通过 |
| explain 键完整 | 四键 | `attn_a2t / attn_v2t / modality_weight / modality_names` | 通过 |
| 注意力图形状 | $(B,h,50,500)$ | $(4,4,50,500)$（a→t、v→t 均同） | 通过 |
| **注意力证据集中度** | 明显 $>0$ | 逐样本归一化 $\text{Conc}=0.0360$（test）/ $0.017$（附件4 a→t）/ $0.012$（附件4 v→t） | **未通过**（近均匀 → 不作定位依据，见 11.9.3(b) 与 R2-13） |
| 显著度集中度（`gradient_x_input`） | —— | 附件4 Top-5 质量 $0.030\sim0.135$（均匀基线 $0.035\!\sim\!0.043$） | 优于注意力但**仍偏弱**，须如实披露。**Phase C2 已改用 IG 并给出逐样本 lift 校正**（test 中位 $Top5Lift\approx1.40$，见 §15.4） |
| **多头多样性** | 各头应有差异 | 头间标准差均值 $7.1\times10^{-4}$ | **未通过**（多头近同质，见 R2-5） |
| 附件 4 时间映射覆盖 | 每条可定位 | $20/20$ 条解析出视频时长并给出时段 | 通过 |
| `predictions_with_explanation.csv` 列齐备 | 赛题解释要素 | **最终交付版 20 行 × 125 列**（`outputs/explain_phaseD/`，含 routing / 扰动式贡献 / joint 汇总 / 按任务分开的主证据定位含帧·秒·keyframe 与方向 / 文本候选证据与 T2 跨算子状态 / A/V 局部诊断与忠实性量 / 注意力诊断列）；历史版本仅作演进记录：阶段 5 版 28 列、Phase A 修复版 33 列 | 通过 |

> 说明：以上数值由 `python experiments/baseline_cross_attn/explain.py --config .../default.yaml` 于 2026-09-25 实测产出，日志见 `outputs/default/logs/explain.log`。

### 11.10 复杂度与显存预算

**（1）参数量**（实测 1.65 M）：

$$
\underbrace{3\times\big[\,d_m d + L_m^{\max}d + N(4d^2+2\cdot4d^2)+2d\,\big]}_{\text{三模态编码器}}+\underbrace{2\times(4d^2+4d)+2d}_{\text{跨模态块}}+\underbrace{(3d\cdot d+d\cdot3)+d^2+2d}_{\text{门控与输出投影}}+\underbrace{(128\cdot64+64\cdot1)+(128\cdot64+64\cdot3)}_{\text{双头}}
$$

**（2）时间与空间复杂度**：

| 子模块 | 时间复杂度 | 显存（$B=32$，bf16） |
|---|---|---|
| 音频自注意力 | $O(B\,L_a^2\,d)=O(32\cdot500^2\cdot128)$ | SDPA 不物化：约 0.5–1.5 GB（全部激活） |
| 视觉自注意力 | 同上 | 同上 |
| 跨模态注意力 | $O(B\,L_t L_a d)$ | 物化 $\mathbf A$：$32\cdot4\cdot50\cdot500\cdot\text{bytes}$ |
| 融合 + 双头 | $O(B d^2)$ | 可忽略 |

**解释图显存定量**：fp32 下 $\mathbf A^{\mathrm a}$ 单层单模态为 $32\times4\times50\times500\times4\text{B}=12.8$ MB；即使同时保留 a→t 与 v→t 也仅 $\approx25.6$ MB。**关键结论**：把可解释性放在跨模态层，是在 8 GB 显存下把"注意力可导出"与"不物化自注意力矩阵"同时成立的唯一可行方案——若在自注意力层开 `need_weights=True`，(B,h,500,500) 单张量即 6.4 GB（bf16）/$12.8$ GB（fp32），必然 OOM。

### 11.11 数学推导与代码的逐条对照

| 数学环节 | 公式 | 代码落点 |
|---|---|---|
| 有效帧掩码 | $M^{(i,m)}_j=\mathbb 1[j<l_m]$ | [utils.py `lengths_to_mask`](../problem3/src/utils.py#L40-L47) |
| 仅 train 有效帧统计 | $\mu_d,\sigma_d$ | [preprocess.py `masked_stats`](../problem3/src/preprocess.py#L55-L63) |
| 标准化 + 填充复位 | $\tilde X=(\mathbf X-\mu)/\sigma\cdot M$ | [preprocess.py `standardize`](../problem3/src/preprocess.py#L66-L71) |
| 输入投影 + 位置编码 | $\mathbf A_0^{(m)}$ | [encoders.py](../problem3/experiments/baseline_cross_attn/models/encoders.py#L15-L17) |
| pre-LN 自注意力编码 | 11.3(2) | [encoders.py](../problem3/experiments/baseline_cross_attn/models/encoders.py#L18-L28) |
| 跨模态注意力（post-LN 残差） | 11.4(2) | [cross_attention.py](../problem3/experiments/baseline_cross_attn/models/cross_attention.py#L26-L35) |
| 掩码均值池化 | $\mathbf z_m$ | [fusion.py `masked_mean`](../problem3/experiments/baseline_cross_attn/models/fusion.py#L10-L15) |
| 门控 softmax | $w=\mathrm{softmax}(\mathbf u)$ | [fusion.py](../problem3/experiments/baseline_cross_attn/models/fusion.py#L31-L40) |
| 双头 | $\hat y,\mathbf o$ | [heads.py](../problem3/experiments/baseline_cross_attn/models/heads.py) |
| 联合损失 | $\mathcal L=\text{MSE}+\lambda\text{CE}$ | [train.py](../problem3/experiments/baseline_cross_attn/train.py#L56-L58) |
| AdamW + 裁剪 | 11.7 表 | [train.py](../problem3/experiments/baseline_cross_attn/train.py#L61-L64) |
| 早停选模 | $\arg\min\text{MAE}_{\text{valid}}$ | [train.py](../problem3/experiments/baseline_cross_attn/train.py#L126-L138) |
| 指标定义 | 11.8 各式 | [metrics.py](../problem3/src/metrics.py) |
| 可解释输出组装 | $\mathcal E$ | [model.py](../problem3/experiments/baseline_cross_attn/models/model.py#L73-L94) |
| 帧级显著度（输入×梯度） | 11.9.3(a) | [explain.py](../problem3/experiments/baseline_cross_attn/explain.py) 的 `frame_saliency` |
| 证据时段与集中度 | 11.9.3(a)(b) | [explain.py](../problem3/experiments/baseline_cross_attn/explain.py) 的 `top_segments` / `attention_stats` |
| 帧索引 → 时间 | 11.9.3(c) | [explain.py](../problem3/experiments/baseline_cross_attn/explain.py) 的 `probe_duration_sec` |

**关键参数速查**：$d=128$、$h=4$、$N=2$、$N_{cross}=1$、$\text{FFN}=512$、dropout $0.1$、$\lambda=0.3$、$\eta=10^{-4}$、$\lambda_{wd}=10^{-4}$、$c=5.0$、batch $32$、patience $8$、seed $42$、BF16（仅训练）+ TF32。以上均在论文"关键参数"表中如实标注。

---

## 12. 赛题问题3符合性三轮审查

> 审查依据：赛题原文 `复杂场景下多模态情感识别的数学建模与算法设计.docx`（2026 研赛 E 题）问题 3 正文、第四条「结果与提交说明」之「（一）4. 问题3 相关内容」与「（二）附件提交要求」。本章为**问题 3 专项审查**，不含问题 1/2。所有判定均以代码与可复现实测为依据，不采信文档自述。

### 12.1 第一轮：赛题条款逐条符合性

| 编号 | 赛题条款（原文要点） | 现状证据 | 判定 |
|---|---|---|---|
| R1-1 | 模型须**同时输出**情感极性、情感强度 | 双头同源于 $\mathbf z_{\mathrm{fuse}}$：`pred`(B,) + `cls_logits`(B,3)；附件 4 实测 20 条两列齐备 | ✅ 满足 |
| R1-2 | 输出**模态作用程度** | ✅ **已满足（阶段 5 落地）**：$\mathbf w\in\Delta^2$ 实测行和偏差 $\le2\times10^{-7}$；`explanations/modality_contribution.csv`（727 行）与 `predictions_with_explanation.csv`（20 行）均含 `w_text/w_audio/w_vision` | ✅ 满足 |
| R1-3 | 输出**主要参考模态** | ✅ **已满足（含 Phase C1 定义升级）**：阶段 5 版 $m^\star=\arg\max_m w_m$ 已落盘（`main_modality` 列，附件 4 用中文标签；test 集计数 text 78 / audio 74 / vision 575）。**Phase C1 后该定义升级**：$w$ 仅作 routing weight，`outputs/attribution_v1/modality_contribution_*.csv` 另提供 `main_routing_modality` 与 attribution 口径的 `main_contributing_modality_reg` / `main_contributing_modality_cls`（test 计数 reg 525/34/168、cls 560/19/148），赛题「主要参考模态」按 §14 优先采用 **attribution 口径** | ✅ 满足 |
| R1-4 | **关键证据定位**，且「可对应至原始文本片段、语音时段或视觉关键帧」 | ✅ **已满足（三选一→三者齐备，Phase T/D 后最终口径）**：**Text-main 样本** → raw phrase + char span + T2 跨算子一致性状态（§19.3/§19.6）；**Audio/Vision-main 样本** → Phase D-L 直接局部时序扰动给出的**时间区间 + 关键帧**（$t_s=sT/L_m$、$t_e=(s+r)T/L_m$、keyframe 取窗口中心；附件 4 实测 20/20 可定位，§19.10）。**证据强度分级明确**：文本证据经跨算子验证为 `candidate_*`（confidence 多为 weak，$K<19$ 时标 `insufficient_matched_pool`）；A/V 局部定位因 C3v2 删除检验未通过而统一为 **auxiliary 辅助线索**（§16.3、§19.11）；负 margin drop 的窗口另标 `suppressive`（反证/抑制性线索），不得读作"支持性关键证据" | ✅ 满足（文本=候选级、A/V=auxiliary 级） |
| R1-5 | 对**附件 4** 完成推理，提交「预测**与解释**结果 CSV」 | ✅ **已满足**：**正式最终交付版 = `outputs/explain_phaseD/predictions_with_explanation.csv`（20 行 × 125 列）**，另附长表 `evidence_by_target.csv`（40 行，显式含 `evidence_target`∈{classification, regression}）。含预测（`pred`/`cls_pred`）、routing 权重、扰动式模态贡献、joint 汇总与 `main_reference_modality`、**按任务分开的主证据定位**（`primary_evidence_modality/type/location` + 帧/秒/keyframe + `primary_evidence_direction`）、文本候选证据与 T2 跨算子状态、A/V 局部诊断与忠实性量、注意力诊断列。历史 28 列（阶段 5）/ 33 列（Phase A）版本仅保留为**版本演进记录** | ✅ 满足 |
| R1-6 | 论文 §4(1)：**建模原理、网络结构、目标函数、训练方案与关键参数** | 网络结构与关键参数在 §6/§7 齐备；**目标函数与建模原理此前仅有一行文字，缺数学推导** | ⚠️ 本轮补齐（第 11 节） |
| R1-7 | 论文 §4(2)：**典型样本解释卡**（预测结果、三模态作用程度、主要参考模态、关键证据定位） | ✅ **已满足（Phase D 升级）**：`outputs/explain_phaseD/cards/card_*.md` 共 **20 张**（附件 4 全量），分区为「名词速查 → 预测结果 → **关键证据定位（分类/回归分开，含坐标+效应+方向+验证状态）** → 报告层主要参考模态 → 支撑性诊断（routing/贡献/文本/IG/occlusion）→ 证据状态」；`figures/case_*.png` 5 张为图形式解释卡（attention 已标注 diagnostic）| ✅ 满足 |
| R1-8 | 论文 §4(3)：**局部片段重要性分布可视化** + **三模态作用差异对比分析** | ✅ **已满足**：`figures/modality_contribution.png`（全局均值±std + 按情感类别分组对比）；局部片段重要性见各解释卡第 3 面板 | ✅ 满足 |
| R1-9 | 论文 §4(4)：附件 4 **全量预测与解释结果汇总** | ✅ **已满足**：预测 20/20 + 解释 20/20（同一 CSV 内） | ✅ 满足 |
| R1-10 | 论文 §4(5)：**验证集**上的基础性能评价、可视化分析、**错误归因结论** | ✅ **已满足（Phase B，§13）**：valid 四项主指标 + 逐类 P/R/F1 + 混淆矩阵（CSV/PNG）+ 728 条逐样本误差明细 + 四联误差分析图 + 误差定量统计（逐类回归 MAE、极值收缩比、$|e|$ 与序列长度/强度的 Pearson·Spearman）+ Top-20 回归错误 / Top-20 高置信分类错误 / Neutral→Positive / Neutral→Negative 四张错误表，共 12 项产物落盘 `outputs/valid_analysis/` | ✅ 满足 |
| R1-11 | 「在**验证集**上选择模型结构、超参数与**决策阈值**」 | 结构/超参按 valid MAE 选取；**决策阈值自由度已由 Phase F-A 在 valid 上实际检验**（201 点 Neutral logit bias 网格，$b^*$ 处 $\Delta Acc3$ 超 G2 且全网格 G1/G2 互斥 → 判定 `keep_argmax`，保留 argmax） | ✅ **已审计（§22）** |
| R1-12 | 唯一数据来源为赛题 CMU-MOSEI 系列数据 | 数据管线仅读取赛题附件 2/4，无外部数据、无预训练微调 | ✅ 满足 |
| R1-13 | 训练/验证/专项测试**保持同一特征版本与输入接口** | 全链路 unaligned（50/500/500），附件 4 取 `未对齐版本/`；aligned 缓存仅作 E4 对照 | ✅ 满足 |
| R1-14 | 附件 ≤50 MB、无身份信息 | 模型 6.3 MB + CSV 为 KB 级；文件名与内容无单位/姓名/队号 | ✅ 满足 |

**第一轮结论（2026-09-26 Phase T/D/F 后复核）**：**14 项条款全部满足**（R1-1～5、R1-7～14），R1-6 已由第 11 节补齐；原"允许项未用"的 **R1-11（决策阈值）已由 Phase F-A 在 valid 上实际检验并作出结论**——判定 `keep_argmax`、保留 argmax 决策规则（§22），故该"允许项"已被**审计并作出明确决定**，不再计为未用。原判定为"整体短板"的可解释性交付侧（R1-2/3/4/5/7/8/9）与 valid 侧（R1-10）**已全部关闭**；R1-4 的证据强度分级为：文本=**候选级**（跨算子验证）、A/V=**auxiliary 级**（删除检验未通过），措辞另受 §16.3 与 §19.11 约束。

### 12.2 第二轮：数学与实现正确性核验

| 编号 | 核验项 | 结论与实测证据 |
|---|---|---|
| R2-1 | 掩码在 encoder → cross-attn → 池化三处是否贯通 | ✅ 通过。实测 $\mathbf A$ 行和 $=1.000000$、屏蔽位最大权重 $=0.0$；`masked_mean` 分母含 $\max(\cdot,1)$ 防零除 |
| R2-2 | 文本无掩码池化是否有隐患 | ✅ 当前不成立。实测 `text.npy` 全零 token 行数：test $0/727$、train 前 800 条 $0$。**接口未做防御**，换数据需复查 |
| R2-3 | 编码器 pre-LN 与跨模态层 post-LN 风格不统一 | ⚠️ 属实（[encoders.py](../problem3/experiments/baseline_cross_attn/models/encoders.py#L18-L22) vs [cross_attention.py](../problem3/experiments/baseline_cross_attn/models/cross_attention.py#L34)）。$N_{cross}=1$ 时影响可忽略，记录不整改 |
| R2-4 | 注意力图规模与显存是否安全 | ✅ 通过。(B,4,50,500) fp32 仅 12.8 MB；自注意力层严格 `need_weights=False` 走 SDPA |
| R2-5 | 「保留多头以便分析」是否有实际收益 | ❌ **未通过**。实测头间标准差均值 $7.1\times10^{-4}$，4 个头近乎同质（冗余）。**处置**：解释图统一报"头平均" $\bar{\mathbf A}$，论文不宣称"不同头捕捉不同证据"，或补 `nhead=1` 对照 |
| R2-6 | 模态贡献度 $\mathbf w$ 的语义是否可靠 | ✅ **已处置（Phase C1，§14；原判"未通过"）**。实测 $\bar{\mathbf w}=(0.1916,0.2685,0.5400)$、79.1% 样本主要模态为 vision，与 MSA "文本主导"常识相悖；机制上 $\mathbf z_{\mathrm a},\mathbf z_{\mathrm v}$ 来自 cross-attn 输出（post-LN）、$\mathbf z_{\mathrm t}$ 来自 encoder 输出均值，尺度不同且门控输入未归一化。**处置结果**：① $w$ 一律改称 **routing weight**，不再作为模态贡献度；② 模态作用程度改由扰动式 $C_m$ 承担（同一 reference 下 $x_{m\leftarrow \mathrm{ref}_m}$ 的替换敏感度）；③ 统计 gate-vs-attribution **诊断性**一致性（test reg agreement $0.3246$ vs 独立基线 $0.2650$、Cohen's $\kappa\approx0.081$、样本内 3 点 Spearman 均值为负）并据《执行方案》§8 只作"语义不同构"的记录、不宣称 gate=贡献度；④ 论文表述红线：不得宣称"视觉主导"、不得称 $C_m$ 为因果效应。**仍为可选**：$\mathbf z_m$ 先 L2 归一化再门控的对照实验（《执行方案》§21 门控归一化消融）未做 |
| R2-7 | 回归输出越界风险 | ⚠️ 无界线性头。实测附件 4 预测 $[-2.0853,1.3889]$ 未越界；已在 11.6(5) 声明，可选 $3\tanh$ 约束 |
| R2-8 | 附注指标 `Acc2` 的边界处理 | ⚠️ `pred>=0` 判为正，使 $\hat y=0$ 归入正向；属附注口径，影响可忽略，记录不整改 |
| R2-9 | 标准化是否有信息泄漏 | ✅ 通过。统计量仅取 train 有效帧，标准化后 train 有效帧 $\mu\approx0$、$\sigma\approx1$；`audio_mean` 首维 $175.49$ 符合真实量纲 |
| R2-10 | 选模与评测口径是否一致 | ✅ 通过。P3 已修：bf16 仅用于训练，valid 与 test 均 fp32 |
| R2-11 | 选模准则是否贴合赛题 | ✅ 通过。以 valid MAE（赛题回归主指标）为唯一早停/选模准则 |
| R2-12 | 可复现性 | ✅ 通过。四种子 + `cudnn.deterministic`；同一环境两次 E0 指标一致。TF32/BF16 跨机型不保证逐位一致，已在 §2.2 与方案 §6 声明 |
| R2-13 | 证据集中度是否支持"定位"声称 | ❌ **未通过（本轮更正）**。原判据"平均行熵 $4.8018$ vs $\log 500=6.2146$ → 集中度 $0.227$"**口径失真**：分母应取该样本有效帧数 $\log l_m$（有效帧约 100–200，远小于 500）。更正后：全 test 集 $\text{Conc}=0.0360$；附件 4 a→t $0.0173$、v→t $0.0118$，Top-5 帧质量仅为均匀基线的约 1.6 倍，且 token 聚合 mean→max 无改善（$0.0048$）。**结论：cross-attention 图不携带可用的局部定位信息**，阶段 5 已改用输入×梯度显著度作为主证据，注意力仅作备查导出（Phase A 进一步更名 `attn_diagnostic_*`）；**后续处置（Phase C2/C3）**：局部证据改由 IG 承担（§15，completeness 交叉校验 PASS），并经 C3v2 等预算删除检验定级为**辅助定位线索**（§16） |

**第二轮结论（2026-09-26 Phase C1–C3 后复核）**：数学实现的主干（掩码贯通、标准化无泄漏、口径一致、可复现）**全部正确**；共 **3 项实质缺陷**，现全部处置完毕——R2-5（多头冗余：解释图统一报头平均，`nhead=1` 对照仍属可选）、**R2-6（模态贡献语义不可靠 → 已由 Phase C1 处置：$w$ 降为 routing weight、模态作用程度改由 $C_m$ 承担，§14）**、**R2-13（注意力无定位能力，已绕过；局部定位改由 IG 承担并经 C3v2 定级为 auxiliary，§15/§16）**，另有 3 项记录级偏差（R2-3/7/8）。

### 12.3 第三轮：提交物与论文条款覆盖度核验

**（1）附件提交物清单核对**（赛题「（二）附件提交要求」）

| 应提交物 | 现状 | 缺口 |
|---|---|---|
| 问题 3 核心代码 | ✅ `problem3/{src,experiments,configs}` | 无 |
| 说明文档 | ✅ `docs/problem3_实验报告.md`、`problem3/方案设计.md` | 无（阶段 5 已实现并回写文档） |
| 模型参数文件 | ✅ `outputs/default/checkpoints/best.pt`（6.3 MB，含 config 快照） | 无 |
| 配置文件 | ✅ `configs/default.yaml` | 无 |
| 运行环境说明 | ✅ `environment.yml`、`requirements.txt`、§2 版本表 | 无 |
| **附件 4「预测与解释结果 CSV」** | ✅ **已产出，正式最终交付版 = `outputs/explain_phaseD/predictions_with_explanation.csv`（20 行 × 125 列）**，另附长表 `evidence_by_target.csv`（40 行，`evidence_target` 显式区分 classification / regression）、20 张解释卡、5 张解释卡图 | 无；历史 28 列（`outputs/default/`）与 33 列（`outputs/explain_fix_v1/`）版本仅作**版本演进记录**，`predictions.csv` 四列版保留为纯预测口径 |
| 附件 3 结果（问题 2 范畴） | 不在本次范围 | **附件 3 已核实就位**：`problem2/data/test/{对齐版本,未对齐版本}/附件3_*.pkl` 各 30 条（原记录"未就位"已核销，见 9.3 节 E3） |

**（2）论文正文 §4(1)–(5) 覆盖度**

| 条款 | 覆盖情况 |
|---|---|
| (1) 建模原理/网络结构/目标函数/训练方案/关键参数 | ✅ **已齐**：原理与目标函数见第 11 节；结构见 §6.2；训练方案见 §7.2 与 11.7；关键参数速查见 11.11 |
| (2) 典型样本解释卡 | ✅ **已产出（Phase D 升级）**：`outputs/explain_phaseD/cards/card_*.md` **20 张**（附件 4 全量，含名词速查与 target-specific 主证据区块）+ `figures/case_*.png` 5 张图形式解释卡 |
| (3) 局部片段重要性分布可视化 + 三模态作用差异对比 | ✅ **已产出**：`figures/modality_contribution.png`（全局 + 按类分组）+ 各解释卡第 3 面板（双模态重要性曲线与候选时段）+ 附件 4 的 A/V 局部时序定位（`local_occlusion_attach4.csv`，含时间区间与关键帧） |
| (4) 附件 4 全量预测与解释汇总 | ✅ 预测 20/20 + 解释 20/20 |
| (5) **验证集**上的基础性能评价、可视化与错误归因 | ✅ **已齐（Phase B，§13）**：valid 四项主指标、逐类 P/R/F1、混淆矩阵（CSV/PNG）、728 条误差明细与四联误差图、误差定量统计、Top-20 回归错误 / Top-20 高置信分类错误 / Neutral→Positive / Neutral→Negative 错误表，全部落盘 `outputs/valid_analysis/` |

**（3）文档一致性核验**

| 编号 | 问题 | 证据 | 处置 |
|---|---|---|---|
| R3-1 | 赛题原文**存在两份字节一致的副本**（冗余，非缺陷） | `problem3/reference/00_赛题原文_2026研赛E题.docx` 与根目录 `复杂场景下多模态情感识别的数学建模与算法设计.docx` 的 MD5 均为 `BDB4A52E0CB67227F8BE2E12DDF5870C`、大小均 1,004,454 B。**审查过程备注**：首轮曾因 `problem3/reference/` 被 `.gitignore` 排除、常规目录列举不可见而误判为"路径不存在"，复查哈希后更正——**原引用路径本来就是对的** | 已在 §1.4 更正说明；建议保留 `problem3/reference/` 一份，根目录副本择机删除 |
| R3-2 | 方案 §2.3 预判的"Neutral 更依赖文本"与实测相反 | 实测 Neutral $\bar w_{\mathrm t}=0.1766$（三类中最低）、$\bar w_{\mathrm v}=0.5548$（最高） | 记录；在 R2-6 解决前不作为结论 |
| R3-3 | ~~`predictions.csv` 无解释列~~ **已解决** | `predictions_with_explanation.csv` 已产出：**最终交付版 20 × 125 列（`outputs/explain_phaseD/`）**；历史阶段 5 版 20 × 28 列（`outputs/default/`）、Phase A 修复版 20 × 33 列（`outputs/explain_fix_v1/`）仅作演进记录 | 关闭 |
| R3-4 | 附件 4 视频已用于时间映射 | `probe_duration_sec()` 解析 20 个 mp4 的 `moov/mvhd`，$T\in[3.700,24.134]$ 秒 | 关闭（P1 完成） |
| R3-5 | **审查过程自身的口径错误（新增）** | 原 R2-13 用 $\log 500$ 作集中度分母，得到虚高的 $0.227$ 并判"具备定位能力"；阶段 5 实测更正为逐样本 $\log l_m$，得 $0.012\!\sim\!0.036$ | 已在 11.9.3(b)、11.9.5、R2-13 更正；方法论文档化：**归一化指标的分母必须与被归一化的支撑集一致** |

### 12.4 三轮审查汇总与处置优先级

| 优先级 | 事项 | 依据 | 状态（2026-09-26 Phase A–C3 后） |
|---|---|---|---|
| **P0** | 实现 `explain.py`：导出模态贡献、主要参考模态、帧级证据与时间区间；输出**附件 4 预测与解释 CSV** | R1-2/3/4/5/7/8/9、R3-3 | ✅ **已完成**（本报告 §12.5） |
| **P0** | 处置 R2-6：$w$ 的"贡献度"语义与 gate 解耦 + LOMO/扰动归因交叉验证 | R2-6（可解释性可信度） | ✅ **已闭环（Phase C1，§14）**：$w$ 改称 routing weight，模态作用程度改由扰动式 $C_m$ 承担，并统计 gate-vs-attribution 诊断性一致性（test reg agreement $0.3246$、$\kappa\approx0.081$、Spearman 均值为负）；**"$\mathbf z_m$ 先 L2 归一化再门控"对照仍为可选**（《执行方案》§21） |
| **P1** | 帧索引→绝对时间映射（从 mp4 读时长） | R1-4、R3-4 | ✅ 已完成 |
| **P1** | 典型样本解释卡与局部片段重要性可视化 | R1-7/8 | ✅ 已完成（5 张） |
| **P1** | valid 集可视化与错误归因（混淆矩阵、逐类 F1、按类分布） | R1-10 | ✅ **已完成（Phase B，§13）**：12 项产物落盘 `outputs/valid_analysis/` |
| **P2** | 决策阈值在 valid 上搜索（Neutral $F1$ 仅 $0.3788$） | R1-11、11.9.4 | ✅ **已完成（Phase F-A，§22）**：valid-only 201 点 Neutral logit bias 网格，$b^*=+0.66$ 使 $\Delta F1_{macro}=+0.0172$ 但 $\Delta Acc3=-0.0151$ 超 G2，且全网格 G1/G2 互斥 → 判定 `keep_argmax`（保留 argmax，不进入 test、不改附件 4）。结论作为**诊断结果**保留 |
| **P2** | 多头冗余：解释图改报头平均或补 `nhead=1` 对照 | R2-5 | ✅ 解释图已统一报头平均；`nhead=1` 对照未做 |
| **P2** | 回归头 $3\tanh$ 约束对照；`Acc2` 边界口径注释 | R2-7/8 | ❌ 未做（完备性） |
| **P2** | **关键证据定位的可信度提升**：遮挡/扰动（occlusion）或 Integrated Gradients 交叉验证显著度 | R2-13（显著度集中度仍偏弱）、11.9.3(a) | ✅ **已完成（Phase C2/C3，§15/§16）**：接入 IG 并以 completeness 交叉校验（PASS）；C3v2 等预算 Top-vs-Random deletion 判定 sensitivity 中位增益为负（CI<0）、supportive 弱正，**最终定级 auxiliary_only**；帧级证据的措辞红线见 §16.3 |
| **P0** | **Text Local Evidence 缺口**：text 主导但缺可回溯的文本局部证据 | §16.4#3、§15.5 缺口 2 | ✅ **已完成（Phase T0–T3，§18/§19）**：T0 建立 `raw phrase ↔ char span ↔ token span` 严格回溯；T1 删除重编码定位候选；T2 以独立算子跨算子验证（防循环），valid→test 复现一致；T3 应用于附件 4 |
| **P0** | **附件 4 最终解释产物**（含 A/V 关键证据的原始坐标） | R1-4/R1-5/R1-7 | ✅ **已完成（Phase D/D-L，§19.9/§19.10）**：`outputs/explain_phaseD/predictions_with_explanation.csv`（20×125）+ `evidence_by_target.csv`（40 行）+ 20 张解释卡；`local_occlusion_attach4.csv` 给出 A/V 时间区间与关键帧；`primary_evidence_direction` 区分 supportive/suppressive |

**审查总判定（2026-09-26 Phase T/D/E/F 后复核）**：赛题问题 3 的**可解释性交付链已打通并经可信度整改，且文本/A-V 局部证据均已落到原始素材坐标**——三、四两级的可解释输出（模态作用程度 / 主要参考模态 / 关键证据定位）均已量化并落盘；附件 4「预测与解释结果 CSV」**最终交付版 20×125**、40 行长表、20 张解释卡、5 张解释卡图、全局与分组贡献图齐备；**R1 十四项条款已全部满足**（原"可选未用"的 R1-11 决策阈值已由 Phase F-A 审计并作出 `keep_argmax` 结论，§22）。**原三处缺口均已闭环**：① R2-6（模态贡献语义）→ Phase C1（§14）；② 关键证据定位强度 → Phase C2 数值自洽 IG + Phase C3v2 等预算删除检验（§15/§16），最终表述为**辅助定位线索**；③ Text Local Evidence → Phase T0–T3 完整闭环并落地附件 4（§18/§19）。**Phase E（Text Mask Audit + E_textmask）亦已完成**：判定该接口问题未造成实质性能损失，Final Model 维持 E0（§21）。**Phase G-A（Stage-6 性能消融）已完成**：BASE + 6 臂，方法论结论见 §23。**当前剩余仅为可选/待执行项**：E4（补文献 [3]）、P2 中的多头 `nhead=1` 对照与回归头值域约束；`ABL_GATENORM`、LOMO 臂与 **G-B 解释消融** 均为 deferred（§23.1）。

### 12.5 阶段 5 交付物清单（`explain.py`，2026-09-25 实现并实测）

**代码**：[explain.py](../problem3/experiments/baseline_cross_attn/explain.py)（**634 行**；阶段 5 实现后经 Phase A 修复 A1–A5 证据口径），CLI 与 `train.py`/`evaluate.py` 同构：

```bash
cd problem3
python experiments/baseline_cross_attn/explain.py \
    --config experiments/baseline_cross_attn/configs/default.yaml \
    [--checkpoint .../best.pt] [--split test|valid|train]
```

**产物**（`outputs/default/`）：

| 文件 | 规模 | 对应赛题要求 |
|---|---|---|
| `predictions_with_explanation.csv` | 阶段 5 版 20 行 × **28 列**；Phase A 修复版 20 行 × **33 列**（`outputs/explain_fix_v1/`） | **附件 4「预测与解释结果 CSV」**（四(二)2）；阶段 5 版列：`pred`/`cls_pred`、`w_text/w_audio/w_vision`、`main_modality`、`evidence_modality`、`ev_method`、`ev1/ev2_{start_sec,end_sec,frames,score}`、`ev_top5_mass`、`attn_top_frames/attn_top5_mass/attn_concentration`、`text_token_top3`、`raw_text`、`duration_sec`、`audio_len`、`vision_len`、`frame_step_ms`。Phase A 修复版在其上**新增** `evidence_status`、`audio_step_ms`、`vision_step_ms`、`text_token_top3_diagnostic`、`text_evidence_verified`，并把 `attn_*` 更名 **`attn_diagnostic_*`**（A1–A5） |
| `explanations/modality_contribution.csv` | 727 行 | 全测试集模态贡献（`论文 §4(3)` 数据源） |
| `figures/modality_contribution.png` | 1 张 | 全局均值±std + 按情感类别分组对比（三模态作用差异） |
| `figures/case_*.png` | 5 张 | **典型样本解释卡**（Negative/Neutral/Positive 各 1 + 附件 4 两例）：a→t / v→t 热力图 + 双模态局部片段重要性曲线 + Top 证据时段标注 |
| `logs/explain.log` | — | 可信度自检与运行记录 |

**方法链（自模型输出到可交付解释）**：前向取 $\mathbf w$ 与 $\mathbf A$ → 自检（行和、屏蔽位、集中度）→ $m^\star=\arg\max_m w_m$；对 $\hat y$ 求输入梯度得帧级显著度 $\tilde s_k$ → Top-5 帧合并为连续时段 → 由 mp4 时长映射为秒；注意力量作为备查列一并导出。

**实测要点（诚实披露项，论文须照实写）**：

1. 自检：注意力行和最大偏差 $2.384\times10^{-7}$、屏蔽位最大权重 $0.0$、门控行和偏差 $\le2\times10^{-7}$；
2. $\bar{\mathbf w}=(0.1916,0.2685,0.5400)$，主要参考模态 text/audio/vision = $78/74/575$（与第 11.9.2 节一致，亦验证了可复现性）；
3. **cross-attention 图近均匀**（$\text{Conc}=0.017$ / $0.012$），故不作为定位依据；
4. 显著度证据：附件 4 的 `ev_top5_mass` 落在 $0.030\!\sim\!0.135$（均匀基线 $0.035\!\sim\!0.043$），**定位能力弱到中等**，论文应表述为"辅助定位线索"而非强因果证据；
5. 时间映射为近似值（$\Delta=T/l_m$，逐样本 50–114 ms），帧索引精确。

**复现性**：`set_seed(42)` + `model.eval()`；解释图的导出与 `evaluate.py` 的 `pred`/`cls_pred` 完全一致（同一 `best.pt`、无 dropout），两次运行结果一致。

---

## 13. Validation 专项分析与误差归因（Phase B，2026-09-25 执行）

### 13.1 分析基础与产物清单

按整改执行方案 §3（Phase B）补齐赛题要求的验证集基础性能评价、可视化分析与错误归因。**不改模型、不重新训练**：只读加载 E0 冻结 checkpoint（`outputs/default/checkpoints/best.pt`，epoch 5），在 valid split（$n=728$）上以与 `evaluate.py` 完全一致的推理路径（fp32 / `model.eval()` / `shuffle=False` / seed 42）复算，全部产物落盘 `outputs/valid_analysis/`（由新增脚本 [`analyze_valid.py`](../problem3/experiments/baseline_cross_attn/analyze_valid.py) 生成，共 12 项：指标 JSON、逐类指标 CSV、混淆矩阵 CSV/PNG、728 行逐样本误差明细 CSV、四联误差分析图、**误差定量统计 JSON（`valid_error_statistics.json`，Phase B+：逐类回归 MAE / 预测均值 / 真值均值 / 极值收缩比，以及 $|e|$ 与 audio_len / vision_len / $|y|$ 的 Pearson + Spearman）**、Top-20 回归错误、Top-20 高置信分类错误、Neutral→Positive / Neutral→Negative 错误表、运行日志）。

**与选模记录的交叉核对**：MAE $0.591254\to0.591260$（$|\Delta|=6\times10^{-6}$）、Corr $|\Delta|=7\times10^{-6}$、Acc3/F1_macro 完全一致——选模指标可复现。微小差异**可能**来自数值计算后端/TF32 设置差异，量级 $<10^{-5}$（未做 ON/OFF 对照实验，不作因果归因），不影响复现结论。

valid 主指标与逐类表现：

| 口径 | 数值 |
|---|---:|
| MAE / Corr | $0.5913$ / $0.6520$ |
| Acc3 / F1_macro | $0.6126$ / $0.5705$ |
| Negative ($n{=}206$) | P $0.6343$ / R $0.6650$ / F1 $0.6493$ |
| **Neutral ($n{=}184$)** | **P $0.4222$ / R $0.3098$ / F1 $0.3574$** |
| Positive ($n{=}338$) | P $0.6684$ / R $0.7456$ / F1 $0.7049$ |

混淆矩阵（行 = 真值，列 = 预测）：Neutral 行为 $[40,\ 57,\ 87]$，即 184 个 Neutral 中 87 个被误判为 Positive、40 个被误判为 Negative。

本节以下三组结论的定量数字以 `valid_error_statistics.json`（脚本自动计算，6 位小数全精度）为准，并经 `valid_error_analysis.csv` / `top20_high_confidence_classification_errors.csv` 独立复算核对一致，可直接作为论文错误归因小节的数据来源。

### 13.2 结论一：Neutral 的短板在分类头，而非回归头

分类侧 Neutral 明显最弱（R $0.3098$、F1 $0.3574$，且向 Positive 非对称泄漏）。但从同一批样本按真值类别分组计算**回归** MAE：

| 真值类别 | $n$ | 回归 MAE |
|---|---:|---:|
| Negative | 206 | $0.7543$ |
| **Neutral** | 184 | $\mathbf{0.4014}$（三类最低） |
| Positive | 338 | $0.5952$ |

即 **Neutral 恰恰是回归误差最低的一类**（回归头在其上的预测均值 $+0.095$，贴近真值 $0$）。因此论文中不应笼统写"模型对 Neutral 建模能力差"，准确表述应为：

> 模型的连续情感强度回归在中性样本附近误差相对较低，但离散三分类头对 Neutral 的决策边界识别不足，表现为 Neutral recall 显著偏低（$0.3098$）以及向 Positive 的非对称泄漏（$87{:}40$）。

该结论直接说明后续 **Phase F（Neutral logit bias，仅在 valid 上搜索）是有针对性的纠偏，而非盲目调参**：问题出在分类决策边界/校准，而不在连续强度拟合。**该纠偏已于 Phase F-A 执行并给出结论**：把边界推向 Neutral 确实令 $F1_{\text{Neutral}}$ 大涨（$0.3574\to0.4633$），说明决策边界确有成分；但同一全局标量会伤害 Negative/Positive，要拿到 $\ge+0.5$pp 的宏 F1 至少要付 $1.51$pp 准确率，全网格 G1/G2 互斥 → 判定 `keep_argmax`，**保留原 argmax 决策规则**（§22.6：global scalar boundary shift is insufficient for a Pareto-acceptable improvement）。

### 13.3 结论二：序列长度基本不是误差来源；强度绝对值与"极值收缩"才是

**（1）有效帧长度与 $|e_i|$ 近似无关**（$e_i=\hat y_i-y_i$）：

| 关系 | Pearson | Spearman |
|---|---:|---:|
| $\mathrm{Corr}(\text{audio\_len},\,\lvert e\rvert)$ | $+0.0658$ | $+0.0395$ |
| $\mathrm{Corr}(\text{vision\_len},\,\lvert e\rvert)$ | $-0.0033$ | $-0.0096$ |

两者均接近零，**当前没有证据支持"序列越长/有效帧越多越容易出错"**；`valid_error_analysis.png` 的散点视觉上也支持该判断。论文中不应将序列长度列为误差来源。

**（2）真正的显著因子是情感强度绝对值**：

$$\mathrm{Corr}(\lvert y\rvert,\,\lvert e\rvert)=0.4568,\qquad \rho_{\text{Spearman}}=0.3702$$

且模型存在明显的 **regression-to-the-mean / 极值收缩（extreme-value shrinkage）**——强情绪样本的预测强度向零收缩：

| 真值类别 | 真值均值 $\bar y$ | 预测均值 $\bar{\hat y}$ | 收缩至 |
|---|---:|---:|---:|
| Negative | $-1.074$ | $-0.461$ | $\approx43\%$ |
| Neutral | $0.000$ | $+0.095$ | — |
| Positive | $+1.001$ | $+0.578$ | $\approx58\%$ |

即误差的大头来自**强情绪样本的强度预测被系统性压低**。这一现象比"存在若干大误差样本"更具数学分析价值：它是平方损失（MSE）下回归函数条件均值性质、训练标签分布集中于 $[-1,1]$ 区间以及模型容量共同作用的结果，论文可据此讨论强度加权重构损失或 $3\tanh$ 输出约束等改进方向（对应整改方案 P2 待办"回归头 $3\cdot\tanh$ 对照"）。

### 13.4 结论三：高置信错误进一步证实分类头存在决策/校准问题

Top-20 高置信分类错误（仅预测错误样本，按 $p_{\max}=\max_k \mathrm{softmax}(o)_k$ 降序，固定规则自动提取、无人工挑选）中：

- $14/20$ 的真实类别为 **Neutral**；
- 其中 9 个方向为 Neutral→Negative、5 个为 Neutral→Positive；
- 最高错误置信度达 $p_{\max}=0.9501$。

softmax 置信度在错误样本上接近 $0.95$，说明分类头输出**未经校准**：中性边界样本被以极高置信度推向某一极性。这与 13.2 的结论互相印证——Neutral 决策边界偏移 + 置信过度，共同构成 Phase F 中性偏置搜索与（可选）温度校准的直接动机。

### 13.5 对后续整改阶段的指导意义

1. **Phase F 的合法性依据**：Neutral 分类短板 + 高置信错误集中 + 向 Positive 非对称泄漏，三者共同支持"仅在 valid 上搜索 Neutral logit bias $b$、冻结后 test 只跑一次"的纠偏路线。**该路线已于 Phase F-A 执行**：把边界推向 Neutral 可令 $F1_{\text{Neutral}}$ 大涨（决策边界确有成分），但全局标量会伤害 Negative/Positive，$\Delta Acc3$ 超预注册 G2 且全网格 G1/G2 互斥 → 判定 `keep_argmax`，**未进入 test、未改动决策规则**（§22.6）；
2. **论文表述红线**：不得写"模型对 Neutral 建模能力差"；不得把序列长度列为误差来源；极值收缩应作为回归侧的主要误差来源如实讨论；
3. **可选改进记录**：强度加权损失 / $3\tanh$ 输出约束（回归侧）、温度校准（分类侧）均列为 P2 待办，本轮不实施，避免与主线整改混淆。

---

## 14. 扰动式模态归因与诊断性一致性（Phase C1，2026-09-25 执行）

### 14.1 方法学定义与实施

按整改执行方案 §4–§8 建立与 gate 解耦的模态归因体系（新增 [`attribution.py`](../problem3/experiments/baseline_cross_attn/attribution.py) 算法库 + [`run_attribution.py`](../problem3/experiments/baseline_cross_attn/run_attribution.py) 编排 CLI，独立配置 `configs/attribution_v1.yaml`——启动时逐字段断言与 `default.yaml` 的 data/model/train/explain/seed 一致，**冻结 E0 零改动**）：

- $w_m$：门控路由权重（**routing weight**），仅描述模型内部融合行为；
- $\Delta_m^{reg}=\hat y(x)-\hat y(x_{m\leftarrow \mathrm{ref}_m})$（**带符号**）；$C_m^{reg}=|\Delta_m^{reg}|/\sum_j|\Delta_j^{reg}|$（$\Sigma|\Delta|>\varepsilon$ 时严格相除，否则全 0 且 status=degenerate）；
- $c^\*=\arg\max_k o_k(x)$ 由**原始输入**确定并在扰动前向中固定；$g(x)=o_{c^\*}(x)-\max_{k\neq c^\*}o_k(x)$；$\Delta_m^{cls}=g(x)-g(x_{m\leftarrow\mathrm{ref}_m})$（signed margin drop）；
- **reference**：audio/vision 为 z-score 后零向量（$\approx$ 训练均值）；text 未标准化、零向量无均值语义，改用 **train split 的 per-position empirical mean $(50,768)$**（`text_train_mean.npy`，三 split 复用，只用 train 防泄漏）；
- 红线落实：扰动只替换特征张量、**mask 逐位原样**（禁止 all-key-masked，单测覆盖）；degenerate/tie 样本不参与 main modality、agreement、Spearman；全部计算 `eval + no_grad + fp32`。

执行顺序按修订要求：**valid（728）先行 → 数值检查通过后代码/参数冻结 → test（727）→ attach4（20）**。单元测试 12/12 通过（严格归一化、degenerate、tie、margin $c^\*$ 固定、mask 不变、端到端 $\Sigma C\approx1$）；`--compare-frozen` 回归验收 pred/logits 逐位一致（max $|\Delta|$=0），`outputs/default/` 17 文件 SHA256 零变化。三个 split 均 **degenerate 0 / tie 0 / 全部样本有效**。

> **文献依据（2026-09-26 增补）**：本节"门控权重（$w_m$）与模态贡献（$C_m$）解耦"的做法有两条文献支撑。(i) 概念上，DIME（Lyu et al., AIES 2022）指出多模态模型的解释应拆分为 **unimodal contribution** 与 **multimodal interaction** 两类量，而非压缩成单一"重要性"——这正是本报告把 $w_m$（内部路由）与 $C_m$（输入替换敏感度，§14.3 已声明其非 Shapley、非因果）分别定义、并只做**诊断性一致性**统计而非等价性断言的依据。(ii) 经验上，EMOE（Fang et al., CVPR 2025）的样本级路由同样以"评估各模态重要性"为目标，但作者需以 router 熵损失做 experts balancing 来 "address modality dominance"，说明路由权重受模态主导影响、与贡献度不可互换。完整清单与核对状态见 §17.2。

### 14.2 结果（均按 split 报告，不可跨 split 混用）

**（1）均值贡献与路由权重对比**：

| split | $\bar C^{reg}$ (t, a, v) | $\bar C^{cls}$ (t, a, v) | $\bar w$ (t, a, v) |
|---|---|---|---|
| valid ($n{=}728$) | $(0.564,\ 0.149,\ 0.287)$ | $(0.633,\ 0.124,\ 0.243)$ | $(0.192,\ 0.270,\ 0.538)$ |
| test ($n{=}727$) | $(0.579,\ 0.143,\ 0.278)$ | $(0.646,\ 0.115,\ 0.239)$ | $(0.192,\ 0.268,\ 0.540)$ |
| attach4 ($n{=}20$) | $(0.570,\ 0.160,\ 0.270)$ | $(0.700,\ 0.107,\ 0.192)$ | $(0.230,\ 0.262,\ 0.509)$ |

**（2）主模态计数**（Top-1）：test 上 routing 主模态 vision 575/727，而扰动贡献主模态 text 525/727（reg）/ 560/727（cls）；valid 同型（587 vs 522/549）。

**（3）Gate-vs-Attribution 诊断性一致性**（独立边际基线 $A_0=\sum_m p_{\text{routing}}(m)\,p_{\text{attr}}(m)$，按各 split 有效样本的边际分布计算；**类别边际高度不均衡，严禁以 1/3 充当随机基线**）：

| split | 目标 | 实际 agreement | $A_0$（独立基线） | Cohen's $\kappa$ | Spearman mean |
|---|---|---:|---:|---:|---:|
| valid | regression | $0.3420$ | $0.2735$ | $0.094$ | $-0.144$ |
| valid | classification | $0.3008$ | $0.2474$ | $0.071$ | $-0.182$ |
| test | regression | $0.3246$ | $0.2650$ | $0.081$ | $-0.123$ |
| test | classification | $0.3040$ | $0.2463$ | $0.077$ | $-0.160$ |
| attach4 | regression | $0.4500$ | $0.3200$ | $0.191$ | $+0.125$ |
| attach4 | classification | $0.4500$ | $0.3400$ | $0.167$ | $-0.050$ |

（attach4 仅 $n{=}20$，置信区间宽，只作参考。）

### 14.3 结论（论文采用表述）

> Gate routing 与 perturbation attribution 的一致性较弱：Top-1 agreement 虽高于按边际分布计算的独立基线 $A_0$，但 Cohen's $\kappa$ 仅约 $0.07\sim0.09$，同时样本内三模态 Spearman 平均值为负，说明二者的排序关系整体较弱且存在明显语义差异。

> 在本文采用的训练均值/零参考扰动定义下，模型输出对文本模态的敏感度最高；这一结果与门控路由呈现的视觉主导现象存在明显分歧。因此 gate 权重不宜解释为模态贡献度，而应仅视为模型内部路由权重。该分歧可能同时受到分支语义、特征尺度、模态冗余及跨模态交互等因素影响，**不能单独归因于尺度效应**。

**语义差异的结构性来源**：gate 融合的三个分支实际为 $z_t,\ z_{a|t},\ z_{v|t}$（audio/vision 为 text-conditioned cross-modal branch），与输入模态逐出（$x_{m\leftarrow\mathrm{ref}_m}$）本就不同构；$C_m$ 是当前选定 reference 下的 **single-modality replacement sensitivity**，不是 Shapley 值、也不是因果效应。故本节一致性统计一律标注为**诊断性一致性（diagnostic consistency）**。

### 14.4 幅度与方向的展示约定（$C$ 与 $\Delta$ 的分工）

$C_m$（归一化绝对扰动差）度量**影响幅度（effect magnitude）**，signed $\Delta_m$ 度量**作用方向（effect direction）**，二者已在 CSV 中同时保存，论文展示必须成对出现，否则读者会把"贡献大"误解为"正向支持"。方向统计（主贡献模态对应的 signed $\Delta<0$ 比例）：

| split | regression | classification |
|---|---:|---:|
| valid | $61.8\%$ | $13.3\%$ |
| test | $56.0\%$ | $12.5\%$ |
| attach4 | $45.0\%$ | $20.0\%$ |

即 test 上回归主贡献模态的强影响约 56% 表现为把连续情感值**推向负方向**；分类侧方向不对称性相反（多数 margin drop 为正）。这不是错误，而是"幅度"与"方向"必须分开陈述的直接证据。

### 14.5 表述红线（本节结论的适用边界）

1. 不得写"agreement $\approx1/3$ 即随机水平"——正确基线是独立边际基线 $A_0$（本实验 $0.25\sim0.34$）；
2. 不得写"扰动归因推翻视觉主导、真实信息贡献以文本为主"——$C_m$ 是特定 reference 下的替换敏感度，不构成"真实信息贡献"的证据；
3. 不得写"实证证明了尺度效应"——分歧成因未做分解实验（gate normalization 消融为独立待办）；
4. 均值贡献必须标注 split（valid/test/attach4 数值不同）；
5. 3 点 Spearman 仅 6 种排列，只作描述统计；κ 与 Spearman 的结论为"弱一致 + 语义差异"，不下更强判断。

---

## 15. 模态级—局部级分层可解释性：Integrated Gradients 与 Completeness 验证（Phase C2，2026-09-25 执行）

### 15.1 模态级—局部级分层可解释性模型

本文的可解释性体系按三层组织、逐层缩小归因粒度：

$$\text{Modality Perturbation}\ \rightarrow\ \text{Integrated Gradients}\ \rightarrow\ \text{Faithfulness Verification}$$

模态级（第 14 节，Mean-Replacement Perturbation）回答"哪个模态影响大"；本节进入局部级。为进一步定位主要模态内部对预测产生显著影响的时序位置，本文采用积分梯度（Integrated Gradients, IG）对输入特征进行局部归因。与单点梯度相比，**IG 沿参考输入至真实输入之间的连续路径累计梯度，可降低局部梯度饱和造成的重要性估计失真**。

**参考输入（reference）**：对已进行训练集 z-score 标准化的语音、视觉特征，以零向量作为训练均值参考；保持其他模态及有效位置掩码不变，仅令待解释模态从参考状态连续插值至真实输入：

$$X_m(\alpha)=X_m^{ref}+\alpha\,(X_m-X_m^{ref}),\qquad \alpha\in[0,1].$$

定义积分梯度：

$$IG_m=(X_m-X_m^{ref})\odot\int_0^1\frac{\partial f(X_m(\alpha))}{\partial X_m}\,d\alpha.$$

实际求积采用中点法 $\alpha_r=\dfrac{r-\frac12}{K},\ K=32$（选择依据见 15.2 的误差诊断），于是：

$$IG_m\approx(X_m-X_m^{ref})\odot\frac1K\sum_{r=1}^{K}\nabla_{X_m}f(X_m(\alpha_r)).$$

**分类目标单独定义**（不解释 softmax 概率）：

$$g(x)=o_{c^*}(x)-\max_{k\neq c^*}o_k(x),$$

$c^*$ 始终取**完整输入下的原预测类别，并在积分路径上保持固定**；回归目标取 $f=\hat y$。

**运行约束（与 C1 同一红线）**：`model.eval()` + 默认 fp32（不启用 autocast）+ `torch.autograd.grad`（不在参数上累积梯度，单测断言）；实现与 C1 的 $\Delta_m$ 严格同构（同一 reference、同一端点差），为 15.3 的交叉校验提供前提。text 未接入 IG（理由与边界见 15.5）。

> **文献依据（2026-09-26 增补）**：IG 的公理化来源为 Sundararajan et al.（ICML 2017）《Axiomatic Attribution for Deep Networks》。该文给出 Sensitivity、Implementation Invariance 与 **Completeness** 三条性质：其中 completeness 即本节 15.3 所检验的 $\sum_{k,d}IG_{m,k,d}\approx f(x)-f(x_{m\leftarrow\mathrm{ref}_m})$，也是"归因总量可与模态级扰动量交叉校验"这一设计的理论出处。需要明确其解释边界：completeness 是**数值自洽性**判据，只说明"总账算对"，不构成局部证据因果性的证明（该点已在 15.5 明示，并由 §16 的删除检验独立回答）。完整清单见 §17.2（该文本地 PDF 未就位，论文定稿前须补入后复核）。

### 15.2 求积规则的选定：基于数值积分误差诊断的方法选择（论文方法论点）

初版采用右端点 Riemann 求积（$\alpha_r=r/K$，$K=32$）时，attach4 上发现 completeness 相对误差中位 $\approx9.3\%$，且四个组合（回归/分类 × 音频/视觉）高度一致——**一致偏差指向系统性的数值离散误差，而非随机噪声或实现缺陷**。据此设计了求积规则收敛性的定点对照实验（5 样本 × {right32, mid32, right128, mid64}）：

| 求积规则 | 理论收敛阶 | completeness 相对误差范围 |
|---|---|---|
| 右端点 $K{=}32$ | $O(1/K)$（一阶） | $1.4\%\sim9.7\%$ |
| **中点 $K{=}32$** | $O(1/K^2)$（二阶） | $\mathbf{0.0\%\sim0.5\%}$ |
| 右端点 $K{=}128$ | $O(1/K)$ | $0.3\%\sim2.4\%$ |
| 中点 $K{=}64$ | $O(1/K^2)$ | $0.0\%\sim0.3\%$ |

两个观察共同验证了误差来源是求积离散化：① 右端点误差随 $K{=}32\to128$ 按一阶收敛量级缩减；② 同为 $K{=}32$，仅更换求积节点即把误差压低一个数量级以上（中点法消去了路径积分的一阶误差项）。最终采用：

$$\alpha_r=\frac{r-\tfrac12}{K},\qquad K=32\ \text{（中点 Riemann）}$$

需要强调的是，**这一修正没有改变 IG 的数学定义**（路径积分与 baseline 均不变），只是把数值求积从一阶方法换为精度更高的中点法；它与"为了让指标好看而调参"有本质区别——求积规则由误差结构与收敛阶证据决定，模型、权重、评测口径均零改动，completeness 本身始终是被检验的对象而非被优化的目标。该过程也构成论文中数值方法严谨性的一个可写点：**先诊断误差来源，再依据收敛阶证据选择离散化方案**。

### 15.3 Completeness：局部积分归因 × 模态级扰动的交叉校验

为实现模态内部的局部证据定位，本文在模态级扰动归因基础上进一步采用 Integrated Gradients。对语音与视觉模态分别构造从参考输入至真实输入的连续路径，并采用 $K=32$ 的中点求积计算路径积分。局部归因总量通过 completeness 性质与模态级扰动量进行交叉验证：

$$\sum_{k,d}IG_{m,k,d}\approx f(x)-f(x_{m\leftarrow ref_m})=\Delta_m.$$

测试集中，回归任务 audio/vision 的中位 completeness 相对误差分别为 **0.21% 和 0.41%**，分类 margin 的对应误差分别为 **0.28% 和 0.51%**，四组 P90 均低于 **2.2%**，表明所采用的数值积分能够较准确地将模态级预测变化分解到局部时间位置。

*实验口径注（备查）：completeness 相对误差定义为*

$$E_m=\frac{\Big|\sum_{k,d}IG_{m,k,d}-\Delta_m\Big|}{|\Delta_m|}$$

*$|\Delta_m|$ 极小时 $E_m$ 数值无意义，统计时以 $\max(|\Delta_m|,0.05)$ 为分母并报告 $|\Delta_m|\ge0.1$ 子集；端点差 $f(x)-f(\mathrm{ref})$ 在同一函数内现算（非引用 C1 CSV）。逐组明细：*

| split | 目标:模态 | $n$ | $\|\Delta\|\ge0.1$ 数 | median $E_m$ | p90 $E_m$ | $E_m<5\%$ 通过率 |
|---|---|---:|---:|---:|---:|---:|
| test | regression:audio | 727 | 292 | $0.21\%$ | $0.85\%$ | $100\%$ |
| test | regression:vision | 727 | 499 | $0.41\%$ | $1.42\%$ | $99.8\%$ |
| test | cls:audio | 727 | 465 | $0.28\%$ | $1.58\%$ | $97.2\%$ |
| test | cls:vision | 727 | 580 | $0.51\%$ | $2.16\%$ | $96.9\%$ |
| attach4 | 四组合并 | 80 | 49 | $0.09\%\sim0.57\%$ | $\le1.21\%$ | $100\%$ |

**两 split 四组 completeness 全部 PASS**（PASS 线：median $<5\%$ 且 p90 $<15\%$）。由此，C1（有限差分式模态扰动）与 C2（路径积分式局部归因）两条相互独立的归因路径在数值上互相印证。

### 15.4 局部重要度与"候选关键证据"（措辞红线）

在时序位置（帧）粒度上定义局部影响幅度：

$$S_{m,k}=\sum_d|IG_{m,k,d}|,\qquad
\tilde S_{m,k}=\frac{S_{m,k}}{\sum_{j\in\mathcal V_m}S_{m,j}},$$

其中 $\mathcal V_m$ 为该样本模态 $m$ 的有效帧集合（$\sum_k \tilde S_{m,k}=1$；总量低于 $10^{-10}$ 时置 `evidence_status=insufficient`，实测 0 例）。

$\tilde S_{m,k}$ 表示模态 $m$ 在第 $k$ 个有效时间位置上的局部影响幅度，由此获得**时序重要性曲线**，并选择高重要度连续区间作为**候选关键证据**。

> **措辞红线（C3v2 完成后更新）**：C2 阶段只可表述"IG 给出了局部证据候选"；该红线已由 §16 的 C3v2 等预算 Top-vs-Random deletion 检验收口——**最终定级为辅助定位线索（auxiliary）**，论文不得写"IG 证明了模型依据这些帧决策"，亦不得写"模型高度集中于少量关键帧"。

实测集中度采用**逐样本均匀基线校正**（各样本有效长度 $L_i$ 不同，禁止以固定 0.04 充当均匀基线做跨样本/跨模态比较）。定义 Top-5 lift：

$$Top5Lift_i=\frac{\sum_{k\in Top5}\tilde S_{i,k}}{\min(5,L_i)/L_i}.$$

test 集结果：$Median(Top5Lift_{reg})=1.396$、$Median(Top5Lift_{cls})=1.397$，约 $96.6\%$ 的归因行 $Top5Lift>1$。按模态拆分（回归目标）：audio 的 raw Top-5 mass 中位 $0.0523$、vision $0.0914$——**raw 差异主要由 vision 有效长度更短造成**；lift 校正后 audio $1.388$、vision $1.421$，差异大幅收窄。因此跨模态比较局部集中性必须用 lift 而非 raw mass。

论文表述（采用）：**IG 局部重要度相较均匀分布表现出稳定但有限的集中性，测试集 Top-5 importance lift 中位数约为 1.40，说明模型敏感性并非均匀分布于全部时序位置，但局部集中程度仍属于弱至中等水平**；不得写"模型高度集中于少量关键帧"——证据不支持该强度。

### 15.5 C2 状态评价、数值可信度机制与待办缺口

**C2 当前状态（论文采用表述）**：C2 已完成**局部归因算法的数值正确性验证**——completeness 证明的是"归因总账算对了"，即 IG 总量与模态级扰动差一致；它**不能**证明"归因排名靠前的那几帧真的是模型不可缺少的证据"。后者由 **C3（§16）** 的 Top-$k$ deletion 对比 Random-$k$ deletion 回答：**该检验已于 2026-09-26 完成（v2 等预算协议）**，结论是六变体全部为 `auxiliary_only`——幅度排序（sensitivity）的中位增益为负且 bootstrap 95% CI 全在 0 以下，正向排序（cls:supportive）虽转弱正（vision 的 CI 不含 0）但胜率仅 $53\%\sim55\%$，远低于 $90\%$ 的"支持性证据"线。因此"IG 所定位的高重要度区域比随机区域对模型决策影响更显著"这一命题在本模型上**不成立**，帧级证据最终定级为**辅助定位线索**。

**数值可信度机制（`ig_numeric_status`，已落盘）**：少数 classification IG 存在 completeness 异常点（强扰动 $|\Delta|\ge0.1$ 且 $E_m\ge5\%$ 记为 warning）：test 上 regression audio 0/292、regression vision 1/499、cls audio 13/465、cls vision 18/580；极值 $E^{cls}_{audio}\approx62.9\%$、$E^{cls}_{vision}\approx29.7\%$。不影响总体 PASS。处置口径：**warning 样本不得作为论文中的典型高可信解释案例；在附件 4 全量解释结果中仍应保留，但必须显式输出 `ig_numeric_status=warning`，避免将其局部 IG 证据表述为高可信证据**。

**当前待补缺口（C3 于 2026-09-26 完成后更新）**：

1. ~~**C3 Faithfulness**~~ **已完成（§16，v2 等预算协议）**：窗口严格基于有效长度 $L_{\text{eff}}$，Top 与 Random 同数量同长度，输出 `faithfulness_gain` 与 bootstrap 95% CI；六变体全部 `auxiliary_only`（sensitivity 中位增益为负、CI<0；cls:supportive 弱正但胜率 $53\%\sim55\%$）。**该未通过结论已按"辅助定位线索"口径写入 §16.3 措辞红线**；
2. **Text Local Evidence（仍未决，Phase D 前必须决策）**：C1 已显示扰动归因下"主要参考模态"大量为 text（test 525/727 reg、560/727 cls），而赛题要求给出**主要参考模态内**的局部片段重要性——若主模态为 text，则必须给出可信的文本片段证据，**不能继续以已降级为 diagnostic 的 cross-attention token Top-3 代替**。候选方案（token 级 IG/occlusion + 与 `raw_text` 的近似对齐，或明确声明文本证据以模态级贡献 + 全文呈现并说明局限）须在 Phase D 重做附件 4 CSV/解释卡之前决策。**前置已就绪（Phase T0，§18）**："原始文本 ↔ token ↔ 特征位置"映射已由 T0 审计确认（tokenizer = `bert-base-uncased`、`text[:,j,:]` = BERT 第 12 层隐状态、有效位置集合 $V_t$ 已定义），上述候选方案可直接建立在该映射之上；但 T0 只证明映射成立，**不改变文本局部证据的证据等级**（仍受 §16.3 措辞链条约束）。

其他边界：text 未接入 IG（理由见 15.1，其模态级贡献由 C1 覆盖）；$K{=}32$ 为固定第一版，16/64/128 稳定性对照列为可选（15.2 的右端点对照已表明误差随 $K$ 按收敛阶缩减）；全程冻结 E0——模型、checkpoint、预测结果零改动（`--compare-frozen` 逐位一致）。

---

## 16. Temporal Occlusion 与忠实性验证：Top-vs-Random Deletion（Phase C3 v2，2026-09-25 P0 修正后重做）

### 16.1 v1 缺陷记录与 v2 协议

**v1 P0 缺陷（审阅发现，已归档）**：v1 的窗口网格误建在 padded 张量长度 500 上而非模态有效长度——test 的 audio/vision 有效长度中位仅 ≈135/83，导致单窗实际占有效序列 18.5%/30.1%、Top 两窗删除有效帧达 37%/60%，且 Random 可抽到 padding 窗口、Top/Random 有效信息删除预算不匹配，严重偏离"5% window + 10% deletion"协议。v1 全部结果已重命名归档（`faithfulness_test_{split}_padded_length_invalid.csv`、summary 中 `deprecated: true`），**不得作为论文 faithfulness 结论**。

**v2 协议**（仅重做 C3；C1/C2 产物零改动）：

- $L_{\text{eff}}=\mathrm{mask.sum()}$，窗口**严格 ⊆ $[0,L_{\text{eff}})$**；$r=\max(1,\lfloor0.05\,L_{\text{eff}}\rfloor)$，固定 stride $=r$，尾部对齐（尾窗可能与前窗重叠，删除帧按**帧并集**如实计数）。窗口参数随样本有效长度自适应：test 有效样本的 **median window size** 为 audio $=6$（范围 $1\sim25$）、vision $=4$（范围 $1\sim22$），**median window count** $=21$——$r$ 与 $n_{\text{win}}$ 是逐样本量，不是全局固定参数；
- Top 与 Random 从**同一有效窗口集合**选相同数量（$n_{sel}=2$）、相同长度窗口，随机 $R=20$ 次（确定性种子）；`valid_len<10` 标记 `short_sequence` 并从统计排除（vision 有 61/727 条，另计 183 行留痕）；
- **三变体**（修订 5）：`regression:sensitivity`（L1 IG 排序 + $|\Delta\hat y|$）、`cls:sensitivity`（L1 + $|\Delta\text{margin}|$）、`cls:supportive`（positive signed IG 排序 + signed margin drop $g(x)-g(x_{\text{del}})$）；
- 统计输出 median/p25/p75/p90、gain>0 rate、bootstrap 95% CI（1000 次百分位法）。

> **文献依据（2026-09-26 增补）**：本节的忠实性协议不是自拟指标，而是 XAI 评价的标准做法落到时序窗口上的实现。(i) **删除式评价**：RISE（Petsiuk et al., BMVC 2018）以删除/插入（deletion / insertion）曲线衡量显著区域是否真正对应输出变化，本节 Top-vs-Random deletion 即该协议的窗口化版本；(ii) **解释需被定量评价**：Yeh et al.（NeurIPS 2019）提出以 fidelity 与 sensitivity 度量解释质量，对应本节 $\mathrm{FaithfulnessGain}$ 与随机基线 $R=20$ 的统计口径；(iii) **显著性图的 sanity check**：Adebayo et al.（NeurIPS 2018）证明仅凭热力图"视觉合理"不足以说明解释有效，解释方法必须接受模型依赖性检验——这是本报告坚持"先验证再定名（关键证据 → 辅助定位线索）"的直接依据，也说明 §16.2 的**负结果是有意义的结论而非实验失败**。完整清单与核对状态见 §17.2（三篇本地 PDF 均未就位，须补入后复核）。

### 16.2 v2 结果：sensitivity 未通过（CI 全负），supportive 方向转正但弱

test（$n_{ok}{=}727$ audio / $666$ vision，short_sequence 已排除）：

| 目标:变体:模态 | p25 | median | p75 | p90 | median 95% CI | gain>0 | 判读 |
|---|---:|---:|---:|---:|---|---:|---|
| reg:sensitivity:audio | $-0.0032$ | $-0.0005$ | $+0.0021$ | $+0.0062$ | $[-0.0008,-0.0003]$ | $42.2\%$ | auxiliary_only |
| reg:sensitivity:vision | $-0.0036$ | $-0.0005$ | $+0.0022$ | $+0.0065$ | $[-0.0008,-0.0002]$ | $42.8\%$ | auxiliary_only |
| cls:sensitivity:audio | $-0.0056$ | $-0.0009$ | $+0.0032$ | $+0.0119$ | $[-0.0014,-0.0004]$ | $43.5\%$ | auxiliary_only |
| cls:sensitivity:vision | $-0.0066$ | $-0.0010$ | $+0.0036$ | $+0.0120$ | $[-0.0014,-0.0003]$ | $43.5\%$ | auxiliary_only |
| cls:supportive:audio | $-0.0048$ | $+0.0005$ | $+0.0063$ | $+0.0159$ | $[-0.00006,+0.0010]$ | $53.0\%$ | auxiliary_only |
| cls:supportive:vision | $-0.0046$ | $+0.0008$ | $+0.0081$ | $+0.0256$ | $[+0.0002,+0.0014]$ | $54.7\%$ | auxiliary_only |

**删除预算口径**（重要）：由于 $r=\lfloor0.05L_{\text{eff}}\rfloor$ 与 $n_{sel}=\mathrm{round}(0.1\,n_{\text{win}})$ 的离散化，实际删除比例逐样本略有波动——audio $7.79\%\sim11.54\%$（中位 $9.40\%$）、vision $7.14\%\sim13.33\%$（中位 $9.42\%$），中位数接近 10% 设计目标；**且所有 Top 与 Random 对照严格匹配相同有效帧预算（逐样本 $Budget_{top}=Budget_{random}$，CSV 两列逐行相等，已程序校验）**。因此论文表述为"实际删除预算因离散窗口划分略有波动，中位有效帧删除比例约为 9.4%；所有 Top 与 Random 对照均严格匹配相同有效帧预算"，而非"固定删除 10%"。

量级：$D_{top}$ 中位 $0.007\sim0.016$、$D_{rand}$ 中位 $0.008\sim0.017$（样本级胜率 $42\%\sim48\%$）——删除任一 10% 有效窗口的输出影响本身很小，模型对局部删除稳健；与 §15.4 的弱集中度（$Top5Lift\approx1.40$）自洽。attach4（$n{\le}20$）方向同型，不单独作为结论。

### 16.3 结论与论文措辞（论文成文版，措辞链条收口）

**（1）幅度敏感度（magnitude sensitivity）。** 以 $S_{m,k}=\|IG_{m,k}\|_1$ 为窗口排序依据，在等预算删除协议下定义

$$G^{sens}=D^{abs}_{top}-\mathbb{E}[D^{abs}_{rand}].$$

测试集四组 sensitivity 的 **median gain 均略低于 0，且其中位数的 bootstrap 95% CI 均位于 0 以下**——按 L1-IG magnitude 选择的高重要度局部窗口，在当前删除协议下，其总体删除影响没有超过随机窗口，中位效应反而略低于随机；说明 IG 的高幅度时序位置并未表现出比随机局部区域更强的必要性，因此**不能将 L1-IG saliency 直接解释为强关键证据**。

*统计措辞注意*：不得写成"IG consistently worse than random"——样本级仍有约 $42\%\sim44\%$ 的样本 $G>0$；严格表述是"总体中位 FaithfulnessGain 略低于 0，且其中位数 bootstrap 95% CI 位于 0 以下"。

**（2）正向支持证据（supportive evidence）。** 以正部帧分数

$$S^{+}_{m,k}=\max\Big(\sum_d IG_{m,k,d},\ 0\Big)$$

为排序依据、以 signed margin drop 为主口径（实现按 signed 帧分排序，与 $S^+$ 的排序严格等价——clip 不改变单调序）。视觉 classification 上

$$Median(G^{support})=8.4\times10^{-4},\qquad \text{bootstrap 95% CI }[1.77\times10^{-4},\ 1.385\times10^{-3}],$$

CI 未跨越 0，提示**正向 signed attribution 保留了一定方向性解释信号**；但其效应量（$\sim10^{-3}$）与样本级胜率（约 $53\%\sim55\%$）均较低，因此仍仅作为辅助定位依据。

**（3）最终定级。**

$$\boxed{\ IG\ \text{局部归因}=\ \text{Auxiliary Localization Cue（辅助定位线索）}\ }$$

措辞链条至此完整收口：**候选关键证据（C2，completeness 只验证数值总账）→ 等预算删除检验：幅度排序中位增益为负（CI<0）、正向排序弱显著（C3v2）→ 辅助定位线索（最终表述）**。论文不得出现"IG 证明模型依据这些帧决策"或"模型高度集中于少量关键帧"。

> **文献依据（2026-09-26 增补）**：这里存在一个看似矛盾的处置——既然局部证据只到"辅助线索"级别，为何仍输出候选时段与帧→时间映射？原因在于**可追溯性本身是独立于证据强度的一项要求**：赛题要求"关键证据需可对应至原始文本片段、语音时段或视觉关键帧"；Wan 等（2026, ACL 2026, pp. 43472–43489）在联合"定位 + 解释"框架 MECES 中亦指出，仅有细粒度解释而缺少显式 source attribution 时，解释"难以核实"（"it lacks explicit source attribution, making the causes difficult to verify"，原文已核对，见 §17.5），而同时给出定位与解释可提升可追溯性。因此本报告的做法是**保留可回溯的候选区间、同时明确标注其证据等级为 auxiliary**，而非因忠实性未通过就删除定位信息。引用纪律见 §17.4。

### 16.4 对交付物的影响

1. **解释层级重心上移**：可解释性的可靠层级现为——模态级扰动贡献（C1，completeness 交叉验证 + 数值一致）＞ 帧级 IG（数值正确但定位弱）＞ attention（仅诊断）。论文的可解释性结论应以模态级为主、帧级为辅；
2. **附件 4 CSV/解释卡**：时段/关键帧定位列保留（候选+辅助口径），须携带 `evidence_status` 与本节结论的措辞约束；`ig_numeric_status=warning` 样本不得作为典型高可信解释案例（全量保留并显式标注）；
3. **Text Local Evidence 缺口更突出**：audio/vision 局部证据仅弱支持，而模态级归因显示 text 主导——若"主要参考模态"为 text，其局部片段证据方案（或明确的能力边界声明）成为 Phase D 前必须解决的问题；
4. vision 存在 **61/727 条有效长度 <10** 的样本（`short_sequence`，已从统计排除并留痕），Phase D 展示此类样本时不得对其做帧级定位声明。

### 16.5 边界说明

- 检验结论限定于本协议（5% 有效长度窗口 / 10% 删除 / 20 次随机 / mean-replacement）；sensitivity gain 的负值幅度极小（$\le10^{-3}$），表述为"未超过随机基线（略低）"而非"反向定位"；
- 单测 9/9（$r$ 基于 $L_{\text{eff}}$、窗口 ⊆ 有效段、Top/Random 预算对称同数量同长度、同种子可复现、mask 逐位不变）；
- `--compare-frozen` 回归验收 pred/logits **逐位一致**（max $|\Delta|$=0）；C1/C2 产物（`modality_contribution_*`、`ig_frame_importance_*`、`ig_completeness_summary.json`）本轮未被触碰，仅新增 `faithfulness_test_{split}.csv`（v2）并归档 v1；`outputs/default/` 17 文件 SHA256 零变化。

---

## 17. 可解释性文献依据与论文写作素材（Problem 3，2026-09-26 增补）

本节把第 11.9、14、15、16 节的实测结论接到一条完整的文献脉络上，供论文正文直接取用。**本节不修改任何代码、不产生新的实验数据**，只做"文献 ↔ 本报告结论"的对应登记与措辞规范。

### 17.1 三层引用结构与本文对应位置

论文的第一层要说明"为什么要分析模态作用差异与局部证据"，第二层要说明"为什么不能把内部权重当贡献"，第三层要说明"为什么必须做忠实性验证"。本报告的全部结论都落在这一结构内：

$$\boxed{\ \text{多模态情感解释背景}\ \rightarrow\ \text{模态级贡献解释}\ \rightarrow\ \text{局部证据与忠实性验证}\ }$$

| 层 | 文献 | 本文对应位置 | 支撑的具体论点 | 本地 PDF |
|---|---|---|---|---|
| ① 背景 | Zhang et al., 2024（*ESWA* 237:121692）| §11.9、§15 | MER 的"黑盒问题"是开放问题；解决方向为 global / local interpretation methods | ✅ 已就位（原文已核对）|
| ① 背景 | Zadeh et al., 2018（ACL, pp. 2236–2246）| §11.9.1、§14.1 | 融合权重可解释性的原始动机：DFG 以 efficacy 解释跨模态连接 | ✅ 已就位（原文已核对）|
| ① 背景 | Fang et al., 2025（EMOE, CVPR）| §11.9.1、§14.1 | 样本级模态权重/专家路由是近年主流做法；其 router 权重受"模态主导"影响、需熵正则平衡 | ✅ 已就位（原文已核对）|
| ① 背景 | Wan et al., 2026（ACL, pp. 43472–43489）| §16.3 | 缺少显式 source attribution 的解释"难以核实"；定位 + 解释联合更可追溯 | ✅ 已就位（原文已核对）|
| ② 模态级 | Lyu et al., 2022（DIME, AIES）| §11.9.1、§14.1、§14.3 | 多模态解释应区分 unimodal contribution 与 multimodal interaction，不能压成单一"重要性" | ❌ 未就位 |
| ③ 局部归因 | Sundararajan et al., 2017（IG, ICML）| §15.1、§15.3 | IG 的公理化来源；Sensitivity / Implementation Invariance / Completeness | ❌ 未就位 |
| ③ 局部归因 | Jain & Wallace, 2019（NAACL）| §11.9.3(b) | attention 权重与特征重要性无天然等价关系 | ❌ 未就位 |
| ③ 忠实性验证 | Adebayo et al., 2018（NeurIPS）| §16.1 | 显著图"视觉合理"不足以证明解释质量，须做 sanity check | ❌ 未就位 |
| ③ 忠实性验证 | Petsiuk et al., 2018（RISE, BMVC）| §16.1、§16.2 | deletion / insertion 是评价解释有效性的标准协议 | ❌ 未就位 |
| ③ 忠实性验证 | Yeh et al., 2019（NeurIPS）| §16.1 | 解释不仅要生成，还要评价 fidelity / sensitivity | ❌ 未就位 |

**核对状态说明**：✅ 的 4 篇本地 `problem3/reference/` 已有 PDF，且本次已用 `pypdf` 抽取正文逐条核对关键语句（记录见 §17.5）；❌ 的 6 篇本地无文件，本节仅按**通用文献主张**引用（方法归属明确、结论为学界共识），**论文定稿前应补入 PDF 并逐条复核**，在补入前不宜在正文中给出页码级引用。

### 17.2 本文实测结论 ← 文献支撑对照表

| 本文结论（含实测值） | 出处 | 支撑文献 | 论文中允许的表述强度 |
|---|---|---|---|
| $w_m$ 与 $C_m$ 一致性弱：test Top-1 agreement 0.3246、Cohen's $\kappa$ 0.081、样本内 3 点 Spearman 均值为负；$\bar w=(0.192,0.268,0.540)$ vs $\bar C^{reg}=(0.579,0.143,0.278)$ | §14.2–§14.3 | DIME（②）；EMOE（①） | "gate 权重不宜解释为模态贡献度，仅视为内部路由权重" |
| cross-attention 在有效帧上近乎均匀：Conc 0.012–0.036，Top-5 质量仅约均匀基线的 1.6 倍 | §11.9.3(b) | Jain & Wallace（③，方法论警示） | "不将 attention 用作关键证据，仅作诊断信息" |
| IG completeness 数值自洽：test 中位相对误差 0.21%/0.41%（回归）、0.28%/0.51%（分类），P90 < 2.2% | §15.3 | Sundararajan et al.（③） | "归因总账与模态级扰动量一致"，**不得**升级为"证明了关键帧" |
| IG 局部集中度弱至中等：Top-5 lift 中位 ≈ 1.40 | §15.4 | 本文实测（无直接文献对应；"解释需定量评价"的框架见 ③） | "敏感性并非均匀分布，但集中程度有限" |
| Top-vs-Random deletion（C3v2 等预算、$L_{\text{eff}}$ 窗口）**六变体全部 `auxiliary_only`**：sensitivity 四组中位 gain $-0.0005\sim-0.0010$ 且 bootstrap 95% CI 全在 0 以下；`cls:supportive` 两组转弱正（$+0.0005$ / $+0.0008$，vision 的 CI $[+0.0002,+0.0014]$ 不含 0）但 gain>0 比例仅 $53.0\%$ / $54.7\%$，远低于 $90\%$ 判定线 | §16.2–§16.3 | RISE + Yeh + Adebayo（③） | "IG 定位为辅助定位线索，不构成强关键证据"；负结果与弱正结果均须如实呈现，不得只报 completeness PASS |
| 仍保留候选时段 / 帧→时间映射 | §11.9.3(c)、§16.3 | Wan et al.（①）+ 赛题 | "保留可回溯候选区间并标注证据等级"，不得写"关键证据" |

### 17.3 可直接写入论文的段落（建议稿）

以下四段可直接用于论文对应小节；数字均取自本报告实测，引用锚点按 §17.1 的编号层对应。

**（1）研究动机（问题 3 小节开头）**

> 多模态情感识别通过融合文本、语音、视觉三类模态的互补信息提升情感预测性能，但深度融合过程存在黑盒问题：模型给出情感极性与强度的同时，难以说明各模态如何参与决策。Zhang 等（2024）在 MER 系统综述中把"可解释深度模型"与"全局/局部解释方法"列为该领域的开放问题，并指出其目标是理解模型"在训练过程中真正学到了何种内部表示"；CMU-MOSEI 数据集提出者亦把融合过程的可解释性作为核心贡献，以可解释的动态融合图（DFG）按时间分配模态融合权重。受此脉络启发，本文在双头（极性 + 强度）预测框架之外，显式构建"模态级贡献 → 局部归因 → 忠实性验证"三层可解释性结构，并逐层给出定量验证。

**（2）模态级：为什么门控权重不等于模态贡献**

> 需要强调的是，融合模块内部权重不能直接等同于模态贡献度。DIME（Lyu et al., 2022）指出多模态模型的解释应拆分为单模态贡献与跨模态交互，把二者压成一个"重要性"数字会掩盖其语义差异；EMOE（Fang et al., 2025）的样本级路由网络虽同样以"评估各模态重要性"为目标，却必须额外引入路由熵损失以缓解模态主导现象，说明路由权重是训练侧的分配量而非贡献量的无偏估计。本文的实测结果与上述判断一致：门控路由权重 $\bar w=(0.192,0.268,0.540)$ 与扰动式模态贡献 $\bar C^{reg}=(0.579,0.143,0.278)$ 呈现显著分歧，二者 Top-1 一致率仅 0.3246、Cohen's $\kappa\approx0.081$，样本内三模态 Spearman 均值为负。因此本文将 $w_m$ 严格命名为路由权重，模态作用程度改由扰动式 $C_m$ 度量。

**（3）局部级：IG 归因及其数值自洽性**

> 在局部粒度上，本文采用积分梯度（IG）对语音与视觉模态的时序位置进行归因。IG 由 Sundararajan 等（2017）提出，满足 Sensitivity、Implementation Invariance 与 Completeness 三条公理，其中 completeness（$\sum_k IG_k\approx f(x)-f(x')$）为归因结果提供了可检验的数值自洽判据。本文以 $K=32$ 中点求积实现路径积分，回归目标与分类目标（logit margin）分别定义；测试集上 audio/vision 的 completeness 中位相对误差为 0.21% / 0.41%（回归）与 0.28% / 0.51%（分类），P90 均低于 2.2%，表明模态级预测变化可被较准确地分解到局部时序位置。同时，本文观察到模型的跨模态注意力在有效帧上近乎均匀（逐样本归一化集中度仅 0.012–0.036，Top-5 帧质量约为均匀基线的 1.6 倍）。鉴于 Jain 与 Wallace（2019）已指出注意力权重与特征重要性之间不存在天然等价关系，本文将注意力仅作为内部交互的诊断性信息，局部证据完全由归因结果给出。

**（4）忠实性：归因数值自洽不等于归因可信**

> 归因数值自洽并不等于归因可信。Adebayo 等（2018）通过 sanity check 表明，显著图"看起来合理"不足以证明解释质量，解释方法本身必须接受模型依赖性检验；RISE（Petsiuk et al., 2018）以删除/插入衡量显著区域对输出的实际影响，Yeh 等（2019）进一步提出以 fidelity 与 sensitivity 定量评价解释。本文据此在时序方向实施 Top-vs-Random deletion 协议（C3v2）：窗口严格基于有效长度 $L_{\text{eff}}$（取 5% 有效长度为等长连续窗口、固定 stride），Top 与 Random 从同一有效窗口集合取相同数量、相同长度窗口（$R=20$，并给出 bootstrap 1000 次 95% CI）。结果显示：以 L1-IG 幅度排序的四个 sensitivity 组其**中位增益均为负**（$-0.0005\sim-0.0010$）且 bootstrap 95% CI 全部位于 0 以下，即高重要度窗口的删除效应未超过随机窗口、中位效应反而略低；以正向 signed 归因排序的 `cls:supportive` 两组转为弱正（中位 $+0.0005$ / $+0.0008$，其中视觉侧 CI $[+0.0002,+0.0014]$ 不含 0），但增益为正的样本比例仅 $53.0\%$ / $54.7\%$，远低于"支持性证据"所需的 $90\%$ 判定线，故六组全部定级为 auxiliary_only。该结果与前述弱集中度（Top-5 lift ≈ 1.40）自洽，说明模型对局部时序删除整体稳健，而 IG 定位尚不足以支撑"关键证据"级别的表述。因此本文将局部归因结果最终表述为辅助定位线索，并将可解释性结论重心放在经 completeness 交叉验证的模态级扰动贡献上；同时，考虑到关键证据需可回溯至源片段（赛题要求；Wan 等（2026）亦指出缺乏显式 source attribution 的解释"难以核实"），本文仍保留帧索引与帧→时间映射作为可追溯的候选区间，但明确标注其证据等级。

### 17.4 引用纪律（红线）

1. **文献不替代实测**。上述文献支撑的是"方法选择"与"解释可信性要求"，**不构成对本文模型的实证结论**。不得写"文献证明本模型以视觉/文本为主"——模态主导性的证据只能是 §14.2 的实测贡献。
2. **❌ 文献先补后引**。§17.1 中标 ❌ 的 6 篇在 `problem3/reference/` 中无 PDF；论文定稿前须补入并逐条复核，未复核前只作无页码的通用引用。
3. **attention 文献的使用边界**。引 Jain & Wallace（2019）只用于说明"不应默认 attention 可作解释"这一原则；本模型 attention 近均匀的结论必须同时给出 §11.9.3(b) 的实测集中度，不得以文献代替实测。
4. **负结果必须呈现**。§16.2 的删除检验未通过应在论文中如实报告，并与 Adebayo / RISE / Yeh 的"解释需验证"框架一并呈现，不得只展示 completeness PASS 而隐去忠实性未通过。
5. **措辞等级不得越级**。模态级（$C_m$，completeness 交叉验证）> 帧级（IG，数值正确但定位弱）> attention（仅诊断）。论文不得把帧级/attention 级结果表述为强关键证据。
6. **本文量纲声明**。$C_m$ 是特定 reference 下的替换敏感度，非 Shapley 值、非因果效应（§14.3）；引用 DIME 时不得据此声称本文已分离出 unimodal / multimodal 两类量——本文仅按其主张做了 $w$ 与 $C$ 的解耦。

### 17.5 本地文献核对记录（可复现）

核对方式（`pypdf 6.19.0`，conda 环境 `multimodal`）：

```python
from pypdf import PdfReader
r = PdfReader("problem3/reference/01_Zhang_2024_Multimodal_Emotion_Recognition_Review.pdf")
text = "\n".join((p.extract_text() or "") for p in r.pages)   # 之后按关键词定位语句
```

执行：`conda run -n multimodal python <脚本>`。核对结果（原文节选，均为本次抽取所得）：

| 文献 | 元数据（原文首页） | 抽取到的关键语句（节选） |
|---|---|---|
| Zhang et al., 2024 | *Expert Systems With Applications* 237 (2024) 121692；Shiqing Zhang 等（台州学院等）| "to address the black-box problem of deep learning methods, developing advanced explainable deep learning models ... deserves a depth-in study"；Open issues 表："Lightweight and **Explainable** Deep Models for MER ... Explainable: **global and local interpretation methods**（Liang et al., 2021）" |
| Zadeh et al., 2018 | ACL 2018（Long Papers），pp. 2236–2246；Amir Zadeh, Paul Pu Liang 等 | "Our second contribution is an **interpretable fusion model called Dynamic Fusion Graph (DFG)** to study the nature of cross-modal dynamics"；"DFG is easily interpretable through what is called **efficacies** in graph connections" |
| Fang et al., 2025（EMOE）| *EMOE: Modality-Specific Enhanced Dynamic Emotion Experts*；Yiyang Fang, Wenke Huang, Guancheng Wan, Kehua Su, Mang Ye（武汉大学）| "a **Router Network assesses the importance of each modality** based on input features, treating each modality channel as an expert"；"experts balancing mechanism based on **router entropy loss** to optimize the weight distribution and **address modality dominance**" |
| Wan et al., 2026 | ACL 2026（Vol. 1: Long Papers），pp. 43472–43489；Jikun Wan, Chen Gong, Guohong Fu（苏州大学）| "it **lacks explicit source attribution**, making the causes difficult to verify"；"utterance-level emotion cause extraction, which provides clear cause localization but limited explanation, or multimodal emotion cause generation, which offers fine-grained explanations but **lacks explicit traceability to source utterances**" |

> 说明：EMOE 的会议信息（CVPR）以用户提供为准——本地 PDF 首页未显式标注会议行；其余三项的出处信息均取自原文首页，可直接写入参考文献。

### 17.6 参考文献（Problem 3 可解释性，共 10 篇）

| 编号 | 文献 | 本地状态 |
|---|---|---|
| [L1] | Zadeh, A., Liang, P. P., Vanbriesen, J., Poria, S., Tong, E., Cambria, E., Chen, M., & Morency, L.-P. (2018). Multimodal Language Analysis in the Wild: CMU-MOSEI Dataset and Interpretable Dynamic Fusion Graph. *ACL 2018* (Long Papers), 2236–2246. | ✅ `CMU_MOSEI_Original_ACL2018.pdf` |
| [L2] | Zhang, S., Yang, Y., Chen, C., Zhang, X., Leng, Q., & Zhao, X. (2024). Deep learning-based multimodal emotion recognition from audio, visual, and text modalities: A systematic review of recent advancements and future prospects. *Expert Systems With Applications*, 237, 121692. | ✅ `01_Zhang_2024_...pdf` |
| [L3] | Lyu, Y., et al. (2022). DIME: Fine-grained Interpretations of Multimodal Models via Disentangled Local Explanations. *AIES 2022*. | ❌ 需补 |
| [L4] | Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks. *ICML 2017*. | ❌ 需补 |
| [L5] | Jain, S., & Wallace, B. C. (2019). Attention is not Explanation. *NAACL 2019*. | ❌ 需补 |
| [L6] | Adebayo, J., et al. (2018). Sanity Checks for Saliency Maps. *NeurIPS 2018*. | ❌ 需补 |
| [L7] | Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized Input Sampling for Explanation of Black-box Models. *BMVC 2018*. | ❌ 需补 |
| [L8] | Yeh, C.-K., et al. (2019). On the (In)fidelity and Sensitivity of Explanations. *NeurIPS 2019*. | ❌ 需补 |
| [L9] | Fang, Y., Huang, W., Wan, G., Su, K., & Ye, M. (2025). EMOE: Modality-Specific Enhanced Dynamic Emotion Experts. *CVPR 2025*. | ✅ `07_Fang_2025_EMOE.pdf` |
| [L10] | Wan, J., Gong, C., & Fu, G. (2026). Locate and Explain: Joint Multimodal Emotion Cause Extraction and Summarization in Conversation. *ACL 2026* (Vol. 1: Long Papers), 43472–43489. | ✅ `08_Wan_2026_Locate_and_Explain.pdf` |

> **篇幅受限时的最小引用集（建议保留 7 篇）**：[L1] [L2] [L3] [L4] [L5] [L6] [L7]（即 DFG / 综述 / DIME / IG / Attention-is-not-Explanation / Sanity Checks / RISE），它们已足以把 §17.1 的三层链条与 §17.2 的六条结论完整覆盖；[L8] [L9] [L10] 视篇幅取舍。

---

## 18. Phase T0：文本证据映射审计与文本特征接口复现（2026-09-26 增补）

### 18.1 本节定位与实测依据

本节回应 §15.5 待补缺口 2（Text Local Evidence）与 §16.4 第 3 条（text 主导但缺局部证据）。要给出"主要参考模态内可回溯的文本片段证据"，前提是**先把"特征位置 ↔ token ↔ 原始文本"这条链打通**。Phase T0 即为此做的**离线审计**：

- **只审计，不改 E0、不把 mask 接入模型**，`outputs/default/` 冻结产物零改动；
- 脚本：[audit_text_mapping.py](../problem3/experiments/baseline_cross_attn/audit_text_mapping.py)（`problem3/`）；
- 产物：`problem3/experiments/baseline_cross_attn/outputs/text_evidence_v1/`（`T0_mapping_audit.json`、`T0_extract_{train,valid,test}.npz`、`T0_audit.log`）。

审计回答三个问题：① `text[:,j,:]` 与 `text_bert` 的 token 位置 j 是否一一对应；② 用的是哪个 tokenizer；③ `text` 是否等于某个预训练模型在给定输入下的隐状态。

### 18.2 结论一：结构不变量（`text_bert` 三通道语义确认）

`text_bert` 形状 `(N,3,50)`、dtype `int64`；实测确认为 `[input_ids, attention_mask, token_type_ids]`：

| 不变量 | train | valid | test |
|---|---|---|---|
| `pad_id == 0` 一致 | 1.000 | 1.000 | 1.000 |
| `CLS` 位于位置 0 | 1.000 | 1.000 | 1.000 |
| `SEP` 位于最后一个有效位 | 1.000 | 1.000 | 1.000 |
| `token_type_ids` 全 0 | 1.000 | 1.000 | 1.000 |
| `attention_mask` 为连续前缀 | 1.000 | 1.000 | 1.000 |
| `raw_text` 存在 | ✅ | ✅ | ✅ |

有效长度 $L_t=\sum_j\text{mask}[j]$ 实测：train 中位 22（min 3 / max 50）、valid 中位 23.5、test 中位 23；**截断到 $L_{\max}=50$ 的样本** train 253/3395（7.45%）、valid 47/728（6.46%）、test 52/727（7.15%）。

由此确定**有效 token 位置集合**（供本节与 §11.9.3 的文本证据定位使用）：

$$\boxed{\ V_t=\{j:\text{mask}[j]=1,\ \text{token\_id}[j]\notin\{101,102,0\}\}\ }$$

即从有效前缀中再排除 `[CLS]`(101)、`[SEP]`(102)、`[PAD]`(0)，只保留真正的词/WordPiece 位置。

### 18.3 结论二：tokenizer 判定为 `bert-base-uncased`

用 `bert-base-uncased` 对 `raw_text` 重新 tokenize，与 pkl 存储的 token ids 逐位比较：

| split | 抽查条数 | exact-match 率 | 前缀匹配率 | 判定 |
|---|---|---|---|---|
| train | 200 | 1.000 | 1.000 | `bert-base-uncased` |
| valid | 200 | 1.000 | 1.000 | `bert-base-uncased` |
| test | 200 | 1.000 | 1.000 | `bert-base-uncased` |

### 18.4 结论三：`text[:,j,:]` 即 BERT 最后一层隐状态

用冻结 `bert-base-uncased` 对 `text_bert` 重新前向，抽样 64 条训练样本，在有效 token 位置上统计与 pkl `text` 的逐层平均余弦：

| 层 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | **12** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 平均余弦 | 0.2014 | 0.2742 | 0.3169 | 0.3485 | 0.3890 | 0.4283 | 0.4647 | 0.5054 | 0.5603 | 0.6288 | 0.7451 | 0.8285 | **1.0000** |

$$\boxed{\ \operatorname{CosSim}\big(\text{text}[j],\ \text{BERT}^{(12)}_j\big)=1.0000\quad(j\in V_t)\ },\qquad \text{verdict}=\texttt{feature\_pos\_matches\_bert\_hidden}$$

即：赛题 pkl 中的 `text (50×768)` 可用同一个 `bert-base-uncased` 在本地重新算出，且与存储值数值一致。这条链由此闭合：

$$\boxed{\ \text{raw text}\ \leftrightarrow\ \text{WordPiece}\ \leftrightarrow\ \text{token position}\ \leftrightarrow\ 768\text{D feature}\ }$$

### 18.5 结论四：padding 位置隐状态非零（对文本证据定位的影响）

BERT 的 attention mask 只阻止 `[PAD]` 作为有效 key/value 被使用，**不强制** `[PAD]` 位置输出为零。实测存在非零 padding 行的样本：train 3142/3395（92.5%）、valid 681/728（93.5%）、test 675/727（92.8%）；padding 行范数上界约 15.9–16.4，与有效位置范数均值（≈14.7）同量级。附件 4 的 20 条专项样本中 18 条亦存在非零 padding 行。

**对 Problem 3 的直接后果**：

1. 文本证据定位**不得以"对应 `text[j]` 是否为零"判断位置有效性**，必须用 `attention_mask`（§18.2 的 $V_t$）；
2. 与 §12.2 R2-2（文本无掩码池化是否有隐患）的关系需**更正口径**：R2-2 原判据为"`text.npy` 是否存在全零 token 行"（实测 0 行，故判 ✅ 当前不成立）；T0 表明 padding 行**本就非零**，因此"没有全零行"并不能证明没有 padding 泄漏——R2-2 的判据不充分，仅可保留"当前数据未触发崩溃"这一有限结论。E0 后端 Transformer 未再给 text 加 mask，padding 行隐状态会进入池化/注意力，属需单独审计的口径问题（**本轮不改模型**，仅登记）。

### 18.6 对问题三的用途与边界

| 用途 | 说明 |
|---|---|
| 证据可追溯 | 关键证据落回到 `text[j]` 后，可经 tokenizer 映射回 `raw_text` 的具体词/WordPiece 片段，再据 §18.2 的 $V_t$ 排除 `[CLS]/[SEP]/[PAD]`，从而支持"删除该 phrase → 重新 BERT 编码 → 重新预测"的扰动验证（Problem 3 的"可追溯"要求） |
| 为 §15.5 缺口 2 提供前置 | 明确了文本侧的"位置 ↔ 原文"映射与掩码口径，Text Local Evidence 方案（token 级 IG / occlusion + 与 `raw_text` 对齐）可直接建立在此之上 |
| **边界（不得越级）** | T0 只证明"赛题已有 `50×768` 的生成方式可复现"，**不构成任何证据强度结论**；文本局部证据的**证据等级仍受 §16.3 措辞链条约束**（候选/辅助线索级别），不得因映射关系成立而升级为"关键证据" |

### 18.7 命令与复现

```bash
cd problem3
conda activate multimodal
# 产出：experiments/baseline_cross_attn/outputs/text_evidence_v1/
#       T0_mapping_audit.json / T0_extract_{train,valid,test}.npz / T0_audit.log
python experiments/baseline_cross_attn/audit_text_mapping.py
```

> **跨问题引用**：T0 同时补强了问题一的文本分支（特征提取流程的定义与复现），角度相同、落点不同，记录见 [problem1_实验报告.md](problem1_实验报告.md) 第 2–4 节。

---

## 19. Phase T1–T3 与 Phase D：文本局部证据链与附件 4 最终解释产物（2026-09-26）

### 19.1 本节定位与产物

§18（T0）打通了"原文 ↔ WordPiece ↔ token 位置 ↔ 768D 特征"的映射链；本节在此之上完成**文本局部证据的三步闭环**（T1 选择 → T2 独立算子验证 → T3 附件 4 应用），并落地 **Phase D 附件 4 最终解释产物**。

| 阶段 | 脚本 | 产物目录 |
|---|---|---|
| T1 | [run_text_evidence.py](../problem3/experiments/baseline_cross_attn/run_text_evidence.py) | `outputs/text_evidence_v1/text_evidence_t1_{valid,test,attach4}.csv`（+ `_detail_`） |
| T2 | [run_text_cross_validation.py](../problem3/experiments/baseline_cross_attn/run_text_cross_validation.py) | `outputs/text_evidence_v1/text_evidence_t2_{valid,test,attach4}.csv`（+ `_pool_` / `_summary` / `T2_impl_verify_`） |
| D | [build_explain_report.py](../problem3/experiments/baseline_cross_attn/build_explain_report.py) | `outputs/explain_phaseD/` |

全程 E0 冻结只读（`outputs/default/` SHA256 零改动），不重训练、不新增 text mask。

### 19.2 T1 前置验收（两项只读，均 PASS）

| 验收 | 口径 | 结果 |
|---|---|---|
| ① 全量 re-tokenization | `bert-base-uncased` 重编码 `raw_text` vs pkl token ids | train 3395/3395、valid 728/728、test 727/727、附4 20/20 = **4870/4870 exact** |
| ② 全 50 位置重编码 | 含 PAD 的全部位置与 pkl `text` 比较 | **带 mask**：`max\|Δ\|=5.29e-5`、余弦 1.0；**不带 mask**：`max\|Δ\|=8.52`、PAD 位余弦 0.16 |

由此实证原始特征生成协议为 $H=\mathrm{BERT}_{base\text{-}uncased}(\text{ids},\ \text{attention\_mask})_{\text{last hidden}}$，T1 重编码严格沿用该口径。

### 19.3 T1 主方法：Word/Phrase Input Perturbation + BERT Re-encoding + Frozen E0

- **干预在 token-id 层**：删除完整 word / 连续 2–3 word phrase（`##` 与 contraction 由 **raw-text 字符 offset** 判词，`start_j=end_{j-1}` 归同词，故 `don't` / `Ocean's` 不再被误拆）；
- **BERT 全局重编码**得到完整 $50\times768$，再输入**完全不变**的 E0（不新增 text mask）；
- 输出 regression $\Delta^{signed}=\hat y-\hat y_{\setminus B}$（signed/abs）与 classification 固定原 $c^*$ 的 margin drop（signed/abs）；
- 记录 `char_start/char_end/raw_phrase`（与 `raw_text[cs:ce]` 逐行相等，100%）、`text_truncated`（严格定义为未截断 token 长度 > 50）、`truncation_boundary_partial`（词内截断的末端 unit 移出候选池）。

### 19.4 T1 结果：候选文本证据（Candidate Text Evidence）

| split | 样本 | unit 明细 | Top phrase margin drop 中位 | drop>0 | Top phrase \|Δreg\| 中位 / p90 |
|---|---:|---:|---:|---:|---:|
| valid | 728 | 39604 | 0.9802 | 98.9% | 0.4137 / 1.0419 |
| test | 727 | 39288 | 1.0425 | 99.7% | 0.4336 / 1.2512 |

**措辞边界**：Top 是按 $D^{del}$ 排序后的最大值，故"drop>0 比例≈99%"只说明*几乎每个样本都能找到一个删除后明显降低原预测 margin 的候选片段*，**不构成忠实性结论**，此阶段一律称**候选文本证据**。

### 19.5 T2 设计：Cross-Operator Evidence Validation（避免选择/评价循环）

原"Top-vs-Random deletion"存在循环：Top 由 $D^{del}$ 选出、又用 $D^{del}$ 评价。T2 改为**算子分离**：

$$\text{选择算子: }D^{del}\ (\text{删除 raw phrase}\to\text{BERT 全局重编码})\ \longrightarrow\ \text{评价算子: }D^{mean}\ (\text{C1-style train-mean hidden replacement})$$

- 匹配池为**枚举**而非随机采样：同 lexical-word 数 → exact token-budget 优先 → 否则最小 $|\Delta\text{token}|$ → 排除 Top；
- $G_i^{cross}=D^{mean}_{B^*}-\overline{D^{mean}_{\mathcal R_i}}$；经验秩尾分数 $p_i^{rank}=\dfrac{1+\#\{D_B\ge D_{B^*}\}}{K_i+1}$；秩百分位 $R_i=1-\dfrac{\#\{D_B>D_{B^*}\}}{K_i}$；
- $K\ge19$ 才可达到 5% 秩尾分辨率（$1/(K{+}1)\le0.05$）；bootstrap 1000 次、seed=42；**valid 先冻结协议，test 一次性评估**。

### 19.6 T2 结果

| split | 目标 | median $G^{cross}$ | 中位数 95% CI | $G>0$ | median $R$ |
|---|---|---:|---|---:|---:|
| valid | cls | **0.0278** | [0.0216, 0.0333] | 67.5% | 0.727 |
| valid | reg | **0.0050** | [0.0029, 0.0076] | 59.5% | 0.667 |
| test | cls | **0.0284** | [0.0233, 0.0395] | 66.4% | 0.750 |
| test | reg | **0.0043** | [0.0015, 0.0068] | 57.3% | 0.667 |

**论文结论（定稿口径）**：

> T1 基于删除重编码定位的候选文本片段，在独立的均值替换扰动算子下仍表现出稳定的总体优势。分类任务在 test 上的 median cross-operator gain 为 0.0284，bootstrap 95% CI 为 [0.0233, 0.0395]，median rank percentile 为 0.750；回归任务对应 median gain 为 0.0043，95% CI 为 [0.0015, 0.0068]，median rank percentile 为 0.667。结果表明候选文本证据具有**稳定但幅度有限**的跨扰动算子一致性。

valid→test 高度复现（median $G$：0.0278→0.0284；median $R$：0.727→0.750）说明该结果不是在 test 上偶然出现。

### 19.7 状态字段语义（两概念解耦）

| 字段 | 取值 | 含义 |
|---|---|---|
| `cross_operator_direction` | `maintained` / `reversed` / `not_applicable`(reg) | 独立算子下方向是否一致 |
| `evidence_status` | `candidate_cross_operator_positive` / `candidate_direction_reversed` / `candidate_cross_operator_magnitude`(reg) / `not_evaluable` | 候选证据的方向/幅度类型 |
| `evidence_confidence` | `rank_supported` / `weak` | 置信等级 |
| `verification_resolution` | `rank_tail_supported` / `rank_tail_not_reached` / `insufficient_matched_pool` / `no_matched_pool` | 秩尾分辨率是否足够 |

要点：① `p_rank` 是**经验秩尾分数**（empirical rank-tail score），**不是经典显著性 p 值**——Top 由相关算子选出，不满足置换检验的 exchangeability 假设；② `insufficient_matched_pool` 仅表示 $K<19$、无法达到 5% 秩尾分辨率，**不表示证据无效**（该样本仍有 $G^{cross}$ 与 $R_i$）；③ `cross_operator_direction` 与 $G$ 是**两个不同维度**——方向反转仍可能有 $G>0$（例如附4 样本 `100178$_$15` 上 $D_{top}<0$ 而 $G>0$）。

### 19.8 T3：附件 4 文本证据（20 条）

| 目标 | median $G^{cross}$ | 中位数 95% CI | $G>0$ | median $R$ | 方向（positive / reversed） | 秩尾分辨率 |
|---|---|---:|---|---:|---|---|
| cls | 0.0257 | [0.0067, 0.0838] | 75% | 0.683 | 13 / 7 | 18 条 insufficient、2 条 rank_tail_not_reached |
| reg | 0.0037 | [-0.0084, 0.0201] | 50% | 0.603 | 全为 magnitude | 同上 |

附件 4 仅 20 条、文本普遍较短，$K$ 大多 < 19，因此**绝大多数为 `insufficient_matched_pool`（分辨率不足）**；reg 的 CI 跨 0，不得声称正效应。附件 4 的文本证据因此一律以 `candidate_*` + `weak` 输出，并**如实标注方向为 `reversed` 的 7 条**（可复核，不回避）。

### 19.9 Phase D：附件 4 最终解释 CSV 与解释卡

产物目录 `outputs/explain_phaseD/`：

| 文件 | 规模 | 说明 |
|---|---|---|
| `predictions_with_explanation.csv` | 20 行 × **125 列** | 样本级宽表：预测 + routing + 贡献 + joint 汇总 + **主证据定位** + 文本证据 + A/V 局部诊断 |
| `evidence_by_target.csv` | 40 行 | 长表，含 `evidence_target`（`classification` / `regression`），两种解释不混用 |
| `cards/card_{id}.md` | 20 张 | 解释卡：预测 → **关键证据定位（按任务分开）** → 报告层主要参考模态 → 支撑性诊断 → 证据状态，**首部附名词速查** |
| `figures/case_*.png` | 5 张 | 解释卡图（attention 已标注 "Attention Diagnostic; NOT evidence"），逐图解读见 §20 |
| `phaseD_report.json` | — | 字段覆盖自检（**无空列**）+ 七份来源 SHA256 + 红线 + joint 公式 valid 校验 |

**字段设计（落实审阅意见 §1–§3、§5）**

| 类别 | 字段 | 语义 |
|---|---|---|
| 主证据（每任务） | `primary_evidence_modality_{cls,reg}` | = `main_contributing_modality_{cls,reg}`（由扰动式贡献定义，**不是** routing） |
| | `primary_evidence_type_*` | `text_phrase` / `primary_av_interval` / `not_evaluable` |
| | `primary_evidence_location_*` | 人类可读坐标：文本→`"phrase" (char a-b)`；音/视→`2.072-2.22 s (frame 28-30, keyframe 2.146 s)` |
| | `primary_frame_start/end_*`、`primary_time_start/end_sec_*`、`primary_keyframe_sec_*` | 结构化坐标（可机读） |
| | `primary_effect{,_abs,_signed}_*` | 该主证据的局部扰动效应（$C$ 类量=幅度、signed=方向） |
| | `primary_evidence_direction_*` | **效应方向（分类）**：`supportive` / `suppressive`（删除后原类 margin 上升，属**反证/抑制性**线索） / `near_zero`；回归为 `not_applicable`。阈值 $\varepsilon=10^{-3}$ 固定不调参 —— 防止负 margin drop 的最优窗口被误读为"支持性关键证据" |
| | `primary_selection_mode_*` | **窗口选择模式**：`supportive_top`（存在支持性窗口，取支持效应最强者）/ `suppressive_fallback`（**无支持性窗口**，回退取抑制作用最强者＝最强反证线索）/ `near_zero`；回归为 `magnitude_top`；文本为 `text_phrase` |
| 角色/置信（解耦） | `evidence_role_*` | 恒为 `primary_candidate`——表示"报告层选出的**主要局部证据候选**"，不表示证据强度 |
| | `evidence_confidence_*` | 证据置信：文本来自 T2 跨算子验证（`rank_supported` / `weak`）；音频/视觉恒为 `auxiliary`（该定位未通过删除式 faithfulness 检验）。**不解释为因果证据** |
| | `faithfulness_eval_status_*` | 该样本能否做局部验证：`ok` / `short_sequence` / `not_applicable` |
| A/V 局部诊断 | `av_local_evidence_modality_*`、`av_local_modality_is_primary_*` | 原 `evidence_modality` / `modality_is_primary` **改名**——它指的是"被展示的 A/V 诊断模态"，不再是"关键证据模态" |
| 报告层汇总 | `joint_contrib_{text,audio,vision}`、`main_reference_modality` | $C_m^{joint}=\tfrac12(C_m^{reg}+C_m^{cls})$，**两任务等权、公式预定义**；仅用于结果文件的单一"主要参考模态"字段，不参与预测 |
| **模态级方向（§14.4 红线）** | `delta_reg_{text,audio,vision}`、`delta_cls_{text,audio,vision}` | C1 的**带符号**模态级效应 $\Delta_m$。$C_m$=作用**幅度**、$\Delta_m$=作用**方向**，两者**必须成对出现**（否则"贡献大"易被误读为"正向支持"）。样本 02 即为典型：分类 Vision $C=0.6527$（最大）但 $\Delta=-0.8814$（**负向**），与局部 D-L 的 `suppressive` 判定一致 |

`joint` 的等权公式在 **validation** 上做一次**实现 sanity check** 并**冻结**（报告层 summary operator，**不是**训练或验证选优得到的参数；valid 上的模态占比不构成 $1/2:1/2$ 最优性的证明），随后原样应用于附件 4（不在附件 4 上调参）：valid 728 条的 `main_reference_modality` 分布为 text 544 / audio 24 / vision 160（74.7% 文本），与 §14 的文本主导结论一致。

**附件 4 摘要（20 条）**：主要路由模态 vision 14 / text 5 / audio 1；主证据模态（分类）text 16 / vision 4、（回归）text 14 / vision 4 / audio 2；`main_reference_modality` text 14 / vision 5 / audio 1。与 §14「routing 视觉主导 vs 贡献文本主导」的分歧一致，故解释卡以**贡献**模块呈现"主要参考模态"，routing 仅作内部路由说明。

**short_sequence 不再留空**（审阅意见 §3）：`faithfulness_eval_status` 分布为——分类 `{ok: 4, not_applicable: 16}`、回归 `{ok: 5, short_sequence: 1, not_applicable: 14}`。样本 ID 13/16 的 vision 有效长度 $L_v=1$，解释卡显式写明"`not_evaluable（vision valid_len=1，short_sequence）`"，并声明其 `top5_mass=1.0` 属退化值、**不解释为局部集中性**。

### 19.10 Phase D-L：音频/视觉直接局部时序定位（补赛题"关键帧/时段"要求）

**动因**：C3v2 已证明 L1-IG magnitude 排序在 A/V 上未通过删除检验，因此**不能**把"IG 最大帧"写成"视觉关键证据"。D-L 改用**与 C1/C3 同构的局部窗口参考替换**直接定义关键局部片段——排序依据即局部扰动效应本身，不依赖 IG。

| 项 | 协议（沿用 C3v2 冻结口径，不引入新参数） |
|---|---|
| 窗口 | `occlusion_windows(L_m, 0.05)`：$r=\max(1,\lfloor0.05L_m\rfloor)$，固定 stride $=r$，严格位于 $[0,L_m)$ |
| 扰动 | 窗口内特征置为该模态 reference（audio/vision z-score 后均值 = 0），其余帧与 mask 逐位不变 |
| 定位 | 关键片段 $j^*=\arg\max_j O_j$；回归 $O_j=\|\hat y-\hat y_{-B_j}\|$（另存 signed），分类固定原 $c^*$ 的 signed margin drop |
| 原素材映射 | $t_s=\dfrac{s}{L_m}T$，$t_e=\dfrac{s+r}{L_m}T$，keyframe $=\dfrac{s+r/2}{L_m}T$，$T$ 为视频时长 |
| 状态 | `localization_role` 恒为 `auxiliary_local_cue`；`eval_status ∈ {ok, short_sequence(L<10), insufficient_window}` |
| **方向语义** | `effect_direction`（仅分类有意义）：signed margin drop $>+\varepsilon$ → `supportive`（该窗口支持原预测类）；$<-\varepsilon$ → `suppressive`（**反证 / 抑制性局部线索**：删除后原类别 margin 反而上升）；$\|\cdot\|\le\varepsilon$ → `near_zero`。阈值 $\varepsilon=10^{-3}$ 为**固定报告阈值，不调参**；回归为幅度量，恒 `not_applicable` |
| **窗口选择规则（2026-09-26 修正）** | 分类：$j^*=\arg\max_j d_j$ 若 $\max_j d_j>+\varepsilon$（`supportive_top`）；否则若 $\min_j d_j<-\varepsilon$ 取 $j^*=\arg\min_j d_j$（**`suppressive_fallback`，取抑制作用最强者**）；否则取 $\arg\max_j\|d_j\|$（`near_zero`）。回归：$\arg\max_j\|\Delta_j\|$（`magnitude_top`）。**修正的 bug**：旧实现一律 `argmax signed`，在"无支持性窗口"（$\max_j d_j<0$）时会选中抑制作用**最弱**（最接近 0）的窗口，而非最强 suppressive cue |

产物：`local_occlusion_attach4.csv`（80 行 = 20 样本 × 2 模态 × 2 目标，**22 列**；**ok 76 / short_sequence 4**，时长为空者 0）+ **`local_occlusion_windows_attach4.csv`（1614 行候选窗口级明细**：`id/modality/target/window_idx/frame_start/frame_end/effect_signed/effect_abs/is_selected`，可直接独立复算 $\arg\max_j O_j$；实测 76/76 条 Top 复算**零不一致**）。

`selection_mode` 分布（80 行）：`{magnitude_top: 38, supportive_top: 33, suppressive_fallback: 5, 空(short_sequence): 4}`；`effect_direction` 分布：`{not_applicable: 38, supportive: 33, suppressive: 5, 空: 4}`。

**示例（样本 02，分类与回归主证据均为 vision）**
```
分类 → vision 2.220-2.368 s（frame 30-32，keyframe 2.294 s），signed margin drop = -0.011458
       选择模式 = suppressive_fallback（该模态**不存在**支持性窗口，故取抑制作用最强者）
       方向 = suppressive（反证/抑制性局部线索）
       ——修正前旧规则会误取“最接近 0 的窗口”（-0.004512，frame 18-20），即抑制作用最弱者
回归 → vision 2.072-2.22 s（frame 28-30，keyframe 2.146 s），模式 = magnitude_top，|Δŷ| = 0.005356
```
即：赛题要求的"关键证据 → 原始语音时段 / 视觉关键帧"这一环，由局部扰动效应直接给出坐标为落点，且**证据等级仍为辅助线索**（不因给出坐标而升级）；方向与窗口选择均已显式化——`effect_direction` 区分支持/抑制，`selection_mode` 记录是"取最强支持"还是"无支持窗口而回退取最强抑制"。附件 4 分类主证据方向分布 `{supportive: 19, suppressive: 1}`（仅样本 02），选择模式分布 `{supportive_top: 3, suppressive_fallback: 1, text_phrase: 16}`（分类）；模态级方向见 `delta_cls_*`（样本 02 分类 Vision $C=0.6527$、$\Delta=-0.8814$，与局部 suppressive 相互印证）。

### 19.11 措辞红线（Phase T/D 不得越级）

1. 不得称 $p_i^{rank}$ 为"显著性 p 值"；不得称 `rank_supported` 为"因果验证成功"；
2. 音频/视觉局部证据不得表述为"关键证据"（§16 已定级为辅助定位线索）；
3. 文本证据在 $K<19$ 时只能输出 `insufficient_matched_pool` + `weak`，**不得为凑候选池重复抽样或改动预算**；
4. attention / 文本注意力 token Top-3 一律为 diagnostic，不得作为关键证据；
5. 跨模态比较必须使用统一口径（模态级用 C1 的 $C_m$），**不得**用文本局部删除效应与音频/视觉窗口删除效应直接比较量级；
6. A/V 局部定位降级理由须写全：**L1-sensitivity IG 未通过删除检验**；**positive-signed supportive IG 仅呈弱方向性信号**（median 为正、bootstrap CI 未跨 0，但效应量 ~$10^{-3}$、样本胜率约 55%）。**不得**简写为"gain ≤ 0"；
7. **不得把 `suppressive` 方向的主证据写成"支持当前类别的关键证据"**——该窗口删除后原类别 margin 反而上升，属反证/抑制性局部线索；只有 `supportive` 才可表述为支持该预测。解释卡与论文均须以 `primary_evidence_direction_*` 与 `primary_selection_mode_*` 为准；
8. **模态级方向必须与幅度成对展示**（§14.4 红线）：任何引用 `contrib_*` 的地方均应同时给出 `delta_*`，不得出现"某模态贡献 0.65（最大）"而不说明其 $\Delta_m$ 的符号（样本 02 即为反例教材：Vision $C$ 最大但 $\Delta<0$）；
9. `faithfulness gain > 0` 只表示"在该删除协议下 Top 窗口影响高于匹配随机窗口的平均影响"，**不等于**已获得强 faithfulness——解释可信度须结合 bootstrap CI、样本级状态与跨算子结果综合判断。

### 19.12 数据使用纪律与后续阶段（Phase E/F/G）边界

赛题规定：模型在**附件 2 训练集**上学习、在 **valid** 上选择模型结构/超参数/决策阈值；**附件 3/4 为无标签专项测试，仅用于最终推理**。本项目的执行链为 $\text{train}\rightarrow \text{valid 定协议}\rightarrow \text{test}\rightarrow \text{附件 4}$，C1/T2 等关键协议均按「valid-first 冻结、test 一次性评估」执行。

**Phase D-L 后期的一次例外及其性质**：附件 4 的样本 02 暴露了 `suppressive` 窗口选择 bug，随后修正了**通用**选择规则（§19.10）。该修正是**实现语义 bug 修复**（旧规则在"无支持性窗口"时选错窗口方向），并非"为让附件 4 结果更漂亮而调参"——依据：① 规则对有/无支持性窗口的分支在 valid 语义下同样成立；② 修正后 19 条 supportive 主证据结果未变，仅涉及"无支持性窗口"的 1 条样本；③ 未使用附件 4 的任何标签（附件 4 无标签）。

**自此冻结的纪律**：

1. **不再根据附件 4 的结果修改方法**（含阈值、选择规则、字段定义）；
2. 后续 Phase E/F/G 的**判据只看 train/valid**；test 仅做冻结后的评价；附件 4 仅**重新生成最终结果**；
3. BERT 的使用边界：赛题允许开源特征提取工具与预训练模型（须说明名称/版本/参数），但禁止引入外部情感数据参与训练/微调/参数优化/阈值选择/结果统计。本项目使用 `bert-base-uncased`（transformers 4.57.3）仅用于**重构赛题已提供的 `text_bert`**、**复现预计算的 `text`**、**文本删除后的 re-encode**——三者均围绕赛题现有文本接口（$50\times768$ 预计算表示 与 `text_bert` 三路整数输入）操作，**不产生新数据、不引入外部监督信号**。

**Phase E 的定位与规模控制**（下一阶段）：赛题已提供 `text_bert` 的 attention mask，而 E0 下游未使用 text mask。Phase E 仅做**质量审计**：

- 只做 **valid audit**（判据只看 valid），**不改模型、不动 checkpoint**；
- 若 valid 表明 PAD 隐状态被当作有效文本位置的影响**极小** → 记录限制并**停止**，不为形式完整而重训；
- 若影响超过**预先冻结的判据** → 才启动独立的 $E_{\text{textmask}}$ 重训，且是否采用同样**只由 valid 决定**，不得参考附件 4。

> **执行后更正（2026-09-26，实测结果见 §21）**：Phase E 已执行完毕，上段两处措辞按实际定位更正——
> (1) $E_{\text{textmask}}$ 的 G1/G2 判据定位为**「重训触发 / 可比性闸门」**，只回答"该接口问题是否造成实质性能损失"，**不决定**官方模型去留；**E0 由"Phase E 开始前已冻结的官方模型"这一事前事实保留**，而非"重训模型的 valid/test 谁更优"；
> (2) 附件 4 口径：`evaluate.py` 会在**独立目录 `outputs/textmask/`** 中自动生成一份附件 4 无标签推理，属"运行一次 inference"，**未参与任何模型选择/阈值选择/方法修改**；E0 官方附件 4 交付物未被覆盖或修改。"附件 4 未被触碰"这一笼统表述不再使用。

### 19.13 命令与复现

```bash
cd problem3
conda activate multimodal
python experiments/baseline_cross_attn/t1_precheck.py                      # T1 前置两项验收
python experiments/baseline_cross_attn/run_text_evidence.py --splits valid,test,attach4      # T1 / T3
python experiments/baseline_cross_attn/run_text_cross_validation.py --split test            # T2（valid/attach4 同理）
python experiments/baseline_cross_attn/run_local_occlusion.py --split attach4               # D-L：A/V 局部时序定位
python experiments/baseline_cross_attn/build_explain_report.py                                # Phase D
python experiments/baseline_cross_attn/plot_primary_local_importance.py                        # 图6：主要参考模态局部重要性分布
python experiments/baseline_cross_attn/verify_baseline.py \
    --config experiments/baseline_cross_attn/configs/default.yaml --compare-frozen           # 冻结回归验收
```

---

## 20. 图表清单与逐图解读（全部图表）

本节对 Problem 3 产出的**全部有结论意义的图表**给出逐图说明：生成位置、子图布局、坐标轴含义、读法、可得结论与局限。论文引用时可直接采用每图末尾的"论文引用建议"。

### 20.1 图表总清单

| # | 文件 | 生成位置 | 类型 | 是否进入论文 |
|---|---|---|---|---|
| 图 1 | `outputs/default/figures/loss_curve.png` | [train.py](../problem3/experiments/baseline_cross_attn/train.py) 训练尾部 | 训练曲线（2 子图） | ✅ 训练过程 |
| 图 2 | `outputs/default/figures/modality_contribution.png`、`outputs/explain_fix_v1/figures/` 同名 | [explain.py](../problem3/experiments/baseline_cross_attn/explain.py) `plot_global` | 全局 routing weight（2 子图） | ✅ 但措辞须为 routing weight |
| 图 3 | `outputs/explain_phaseD/figures/case_{02,15,198112-_-12,22689-_-1,AB1PbMaW03s-_-8}.png` | [explain.py](../problem3/experiments/baseline_cross_attn/explain.py) `plot_case`（Phase A 修复 + Phase D-L 措辞修正版 `explain_fix_v2`） | 样本解释卡图（3 行） | ✅ 样本级；attention 须标注 diagnostic |
| 图 4 | `outputs/valid_analysis/valid_confusion_matrix.png` | [analyze_valid.py](../problem3/experiments/baseline_cross_attn/analyze_valid.py) | 混淆矩阵 | ✅ 分类诊断 |
| 图 5 | `outputs/valid_analysis/valid_error_analysis.png` | [analyze_valid.py](../problem3/experiments/baseline_cross_attn/analyze_valid.py) | 回归误差四联图 | ✅ 误差归因 |
| **图 6** | `outputs/explain_phaseD/figures/local_importance_{10_cls,05_cls,04_reg}.png` | [plot_primary_local_importance.py](../problem3/experiments/baseline_cross_attn/plot_primary_local_importance.py) | **主要参考模态内局部片段重要性分布（赛题 §4(3) 对位图）** | ✅ **直接对位赛题要求** |
| **图 7** | `outputs/neutral_bias/neutral_bias_curve.png` | [search_neutral_bias.py](../problem3/experiments/baseline_cross_attn/search_neutral_bias.py) | **Neutral 决策边界审计曲线（Phase F-A，valid-only）** | ✅ 诊断性；须配 §22 的 `keep_argmax` 结论 |
| **图 8** | `outputs/ablation/ablation_performance.png` | [run_ablation.py](../problem3/experiments/baseline_cross_attn/run_ablation.py) | **Stage-6 性能消融对比（Phase G-A，BASE + 6 臂）** | ✅ 模型合理性论证 |

**非结论性产物（不得引用）**：`outputs/smoke_test/figures/loss_curve.png`（1 轮冒烟测试，仅验证流水线可跑通）、`outputs/default_ovr/figures/loss_curve.png`（另一配置的独立运行，不属 E0 主线）。二者均不参与任何结论。

**论文用统一导出（2026-09-26 增补）**：上述图 1–8 已由 [export_paper_figures.py](../problem3/experiments/baseline_cross_attn/export_paper_figures.py) 以**统一 rcParams（font.size=9 等）与 300 dpi** 重新导出至 `outputs/paper_figures/`，命名规范为 `fig1_training_curve.png` … `fig8_ablation.png`（图 3 为最终版解释卡原图**复制**，图 6 为 3 张子图目录）。逐图的数据来源、figsize、是"重绘/复制"、以及**红线校验结论**记录在 `outputs/paper_figures/paper_figures_manifest.json`；脚本对 21 个被读取的冻结源文件做 sha256 前后自检（运行后全部 `unchanged=true`），**未修改任何既有 outputs 目录**。红线校验实测结果：图 2 仅出现 routing weight 语义（未出现 "modality contribution"）；图 6 三张标题均保留 `(illustrative case)`；图 7 标注 `valid-only` 与 `decision = keep_argmax`；图 8 已加 `classification bars = metrics of the MAE-best checkpoint` 脚注；无中文缺字形方框（选用 Microsoft YaHei）。

---

### 20.2 图 1：训练曲线 `loss_curve.png`

**布局**：$1\times2$，横轴均为训练轮次 epoch。

| 子图 | 曲线 | 坐标轴 | 含义 |
|---|---|---|---|
| 左 | `train` / `valid` | 纵轴 = loss（MSE + 0.3·CE 多任务损失） | 训练集与验证集损失随 epoch 变化 |
| 右 | `valid MAE` / `valid Corr` | 纵轴 = 验证集指标（MAE 越小越好、Corr 越大越好） | 用于**早停与选模**（按 valid MAE 最优保存 `best.pt`） |

**读法**：左图两条曲线若同步下降且不发散 → 无显著过拟合；右图两条曲线应在最优 epoch 附近达到各自极值（MAE 谷、Corr 峰）。E0 实际在 **epoch 5** 取得最优 valid MAE = 0.5913，故 `best.pt` 为第 5 轮权重（`outputs/default/checkpoints/best.pt`）。

**结论**：训练过程稳定、收敛正常；选模依据为验证集 MAE，**测试集未参与任何训练或选模决策**。

**局限**：单种子单次运行，未做多种子重复；曲线不能用于推断泛化间隙的统计显著性。

> **论文引用建议**：用于"训练设置与收敛性"小节，配一句"验证集 MAE 于第 5 轮达到最优并据此保存模型"。

---

### 20.3 图 2：全局 routing weight `modality_contribution.png`

**重要前提**：该图纵轴已被 Phase A 更正为 **gate routing weight $w$**（门控路由权重），**不是**模态贡献度。图名沿用历史文件名，图中标题为 "Global gate routing weight"。

**布局**：$1\times2$，横轴均为三个模态（text / audio / vision）。

| 子图 | 内容 | 坐标轴 | 含义 |
|---|---|---|---|
| 左 | 柱 = 全体样本的 $w$ 均值，误差棒 = 标准差 | 纵轴 $w\in[0,1]$ | 门控分支的全局平均分配 |
| 右 | 按情感类别（Negative / Neutral / Positive）分组的 $w$ 均值±std，三组并排 | 纵轴 $w\in[0,1]$ | 路由是否随情感类别变化 |

**读法**：左图给出"网络内部把多少权重分给哪个分支"；右图检查该分配是否与标签类别相关（若三组高度重合 → 路由与情感类别基本无关）。

**结论（含关键的尺度提醒）**：E0 的 $w$ 均值约为 $(0.192, 0.270, 0.538)$，即**视觉分支获得最大路由权重**。但 §14 的扰动式归因给出 $\bar C^{reg}=(0.564,0.149,0.287)$，**文本主导**，且两者 Top-1 一致率仅 0.34/0.30（$\kappa\approx0.07\sim0.09$）。因此本图**只能**说明"门控分支的权重分配"，**不能**据此声称"视觉是主要参考模态"。

**局限**：三个门控分支并非同构量（audio/vision 分支是 text-conditioned 跨模态分支 $z_{a|t},z_{v|t}$ 而非纯模态），且特征尺度不同，故 $w$ 与输入模态逐出敏感度不可直接比较。

> **论文引用建议**：用于说明"内部路由权重分布"，并紧接着给出与扰动式贡献的分歧结论（§14.5 措辞红线）。

---

### 20.4 图 3：样本解释卡图 `case_*.png`（共 5 张）

**布局**：$3\times1$ 竖排，顶部总标题为 `id=… pred=… cls=… main modality=… w=(t…,a…,v…)`。

| 行 | 内容 | 横轴 | 纵轴 | 颜色 | 读法 |
|---|---|---|---|---|---|
| 第 1 行 | text→audio 跨模态注意力热力图 | 时间（s）；无视频时长时退化为帧索引 | 文本 token 序号 | viridis，亮 = 注意力权重大 | 文本 token 把注意力放到音频的哪些时刻 |
| 第 2 行 | text→vision 跨模态注意力热力图 | 同上 | 文本 token 序号 | 同上 | 同上，对应视觉 |
| 第 3 行 | 局部片段重要度曲线 | 时间（s）或帧索引 | 归一化重要度（每条曲线在有效帧上求和为 1） | 橙 = audio（grad×input）、绿 = vision（grad×input）；**红色阴影 = 候选片段** | 逐时刻的梯度×输入显著度分布 |

**Phase A 的三处修正（本图相对初版的关键改进）**：

1. 热力图先按**该模态有效长度**裁剪再映射到 $[0,T]$（初版把 500 的存储上限铺满总时长，导致有效内容被压缩到时间轴前段、约 33% 尺度偏差）；
2. 热力图标题显式标注 **`[Cross-Modal Attention Diagnostic; NOT evidence]`**——注意力图**不作为关键证据**；
3. 第 3 行曲线的有效长度与步长按模态分开计算，标题标注证据模态与 `status`。

**结论**：本图用于**定性展示**单样本的三个层次——跨模态对齐（注意力的样子）、逐时刻敏感度分布（曲线的形状）、以及由显著度选出的候选片段（红影）。**不得**据此声称"模型依据红影区间的帧做决策"。

**标注措辞已修正（Phase D-L 第 6 项）**：第 3 行图例原为 `evidence segment`、原图总标题写作 `main modality`，与 §16 删除检验结论（显著度定位仅达辅助级）及"routing ≠ contribution"红线冲突。现已在代码层更正为：

- 图例 `candidate segment (auxiliary localization)`；
- 子图标题 `Saliency-based candidate segment (auxiliary localization; …; candidate modality = …)`；
- 总标题 `main routing modality=… [routing weight ≠ modality contribution]`。

修正版产物目录为 `outputs/explain_fix_v2/`，并与 `explain_fix_v1` 的 `predictions_with_explanation.csv` 逐行比对**完全一致**（20 行 × 33 列，`v1 == v2` 为 True），即本次仅改动**展示层文字**，不涉及任何数值或模型行为。附件 4 的**正式**主证据坐标以 §19.9/§19.10 的 CSV 与解释卡字段（`primary_evidence_location_*`）为准，而非本图的红影。

**局限**：显著度由 grad×input 得到、未做多模型/多种子稳定性检验；token 轴为 BERT 位置索引，需经 §18 的映射链才能回到原文词；红影区间为**辅助候选**，其正式坐标见 §19.10 的 D-L 输出。

> **论文引用建议**：作为"样本级可解释性展示"，并明文标注 attention 为诊断量、红影为候选片段。

---

### 20.5 图 4：验证集混淆矩阵 `valid_confusion_matrix.png`

**布局**：单图方形矩阵，横轴 = prediction，纵轴 = ground truth，格子内标注样本数；类别顺序固定为 Negative / Neutral / Positive（$n=728$）。

**读法**：对角线为正确分类数，非对角线为误分类方向；行列归一后可直接读出各类的召回与误分去向。

**结论**：Neutral 类召回最低（$R=0.310$），且误分呈**非对称泄漏**——Neutral→Positive 87 条、Neutral→Negative 40 条（见 §13.2）。同时 Neutral 的**回归 MAE 反而是三类中最低**（0.4015），说明短板在分类头的决策边界而非回归头。

**局限**：仅验证集（728 条，Neutral 占 25%），类分布与测试集略有差异；矩阵为单次评估结果，未含置信区间。

> **论文引用建议**：用于"分类头在 Neutral 上决策边界不足"的论断，与 §13 的逐类 P/R/F1 表并列。

---

### 20.6 图 5：验证集回归误差四联图 `valid_error_analysis.png`

**布局**：$2\times2$，总标题 "Validation regression error analysis (n=728)"。

| 位置 | 横轴 | 纵轴 | 内容 | 解读要点 |
|---|---|---|---|---|
| 左上 | 标签值 $y\in[-3,3]$ | 绝对误差 $\|e\|$ | 散点 | 用来看误差是否随情感强度变化 |
| 右上 | audio 有效帧数 | $\|e\|$ | 散点 | 检验"序列长度是否是误差来源" |
| 左下 | vision 有效帧数 | $\|e\|$ | 散点 | 同上 |
| 右下 | 真实类别 | $\|e\|$ | 箱线图 | 三类误差分布对比 |

**结论（各面板对应结论）**：

- **左上**：$\mathrm{Corr}(|y|,|e|)=0.4568$、Spearman $=0.3702$ —— **情感强度绝对值越大，回归误差越大**；并伴随"极值向中心收缩"（真实 Negative 均值 $-1.074$、预测均值仅 $-0.461$；Positive 为 $+1.001 \to +0.578$），是 MSE 条件均值性质下的典型收缩现象；
- **右上**：$\mathrm{Corr}(\text{audio\_len},|e|)=0.0658$、Spearman $=0.0395$ —— **几乎无关**；
- **左下**：$\mathrm{Corr}(\text{vision\_len},|e|)=-0.0033$、Spearman $=-0.0096$ —— **几乎无关**；
- **右下**：Neutral 的误差分布最低（对应 §13.2 的 MAE 0.4015）。

**因此**：论文**不得**把"序列长度/有效帧数"列为误差来源；真正可讨论的误差来源是"强情绪样本的强度预测收缩"。

**局限**：散点为单次评估；相关系数为线性/秩相关，未控制混杂；箱线图的离群点未做统计检验。

> **论文引用建议**：用于"误差归因"小节，明确排除"序列长度"假说，并给出极值收缩的定量证据。

---

### 20.7 图 6：主要参考模态内局部片段重要性分布（赛题 §4(3) 直接对位图，3 张）

**为什么新增这张图**：赛题论文 §4(3) 的字面要求是「**主要参考模态内局部片段重要性分布可视化**」。原 `case_*.png` 第 3 行画的是 gradient×input 显著度，而该显著度已按 §16 结论降级为 auxiliary（正式主证据以 D-L / T1 为准）。因此本图**改用最终采用的 primary evidence 方法的原始逐候选结果**作图，与赛题要求一一对应：

$$\text{main modality}\ \rightarrow\ \text{local importance distribution}\ \rightarrow\ \text{key evidence}$$

不产生新实验，仅读取现有 CSV（`text_evidence_t1_detail_attach4.csv`、`local_occlusion_windows_attach4.csv`、`local_occlusion_attach4.csv`）。

| 图 | 样本 | 目标 | 主要参考模态 | 横轴 | 纵轴 | 高亮 |
|---|---|---|---|---|---|---|
| `local_importance_10_cls.png` | 10 | classification | **text** | lexical word 位置（词区间中心） | 删除该 word/phrase 后的 signed margin drop | 最终选中 Top phrase（星标 + 短语文本 + char 区间） |
| `local_importance_05_cls.png` | 05 | classification | **vision** | 窗口中心时间（秒） | 该窗口的 signed margin drop | selected window（星标）+ **keyframe 竖虚线** |
| `local_importance_04_reg.png` | 04 | regression | **audio** | 窗口中心时间（秒） | 该窗口的 \|Δŷ\| | selected window（星标） |

**读法**：
- 图上每个点是**一个候选局部片段**（文本侧为单个 word / 2-word / 3-word phrase，用不同 marker 区分；音视侧为一个 5% 有效长度的连续窗口），纵轴是其被删除/替换后模型输出的变化；
- 星标即该样本报告层选中的 **primary local evidence candidate**，其坐标（文本 char 区间 / 音视时间区间与 keyframe）与最终 CSV 的 `primary_evidence_location_*` **完全一致**；
- 图题同时给出 `main modality`、`selection_mode` 与 `direction`，与卡片 §2 一一对应。

**结论**：图 6 使赛题「主要参考模态内局部片段重要性分布」有直接对应物，且分布本身即**最终方法**的产物（而非已降级的辅助显著度）。三条曲线也直观显示：局部效应在时间/位置上**并非均匀**（存在明显峰），这与 §15.4 的 `Top5Lift≈1.40` 的弱-中等集中度一致；但峰是否"比随机更关键"仍需 §16 的删除检验来判定，故证据等级仍为 `evidence_role=primary_candidate` + `evidence_confidence=auxiliary`（文本侧为 T2 跨算子置信）。

**局限**：仅展示 3 个典型样本（Text/Vision/Audio-main 各一），其余 17 条只在 CSV 中给出数值结果；纵轴为单窗口效应，未做多种子重复。

> **论文引用建议**：作为赛题 §4(3) 的主图，配 §19.9/§19.10 的字段定义说明"星标即报告层主证据候选，其证据置信见 `evidence_confidence_*`"。

---

### 20.8 图表与正文结论的对应表

| 结论 | 支撑图 | 支撑数据 |
|---|---|---|
| 训练收敛、按 valid MAE 选模 | 图 1 | `history.csv`、`best.pt`（epoch 5） |
| routing 视觉主导 ≠ 贡献视觉主导 | 图 2 | §14 的 $w$ vs $C_m$ 对比、agreement/$\kappa$ |
| 单样本三层解释（对齐/敏感度/候选片段） | 图 3 | `predictions_with_explanation.csv` |
| 分类短板在 Neutral 决策边界 | 图 4 | §13.2 逐类 P/R/F1、Neutral→± 计数 |
| 误差随情感强度上升、与序列长度无关 | 图 5 | §13.3 相关性与收缩比 |
| A/V 局部定位坐标为辅助级 | 图 3 第 3 行 + §19.10 | `local_occlusion_attach4.csv`、§16 删除检验 |
| **主要参考模态内局部重要性分布** | **图 6** | `text_evidence_t1_detail_attach4.csv`、`local_occlusion_windows_attach4.csv` |
| Neutral 短板非单参数边界平移可解 | **图 7** | `neutral_bias_curve.csv`、§22（G1/G2 全网格互斥） |
| 三模态互补体现在 **test 泛化** | **图 8** | `ablation_performance.csv`（`ABL_TEXT` valid 最优但 test 明显更差） |
| 动态门控收益有限、cross-attn 主服务回归 | **图 8** | `ABL_MEAN` ≈ `ABL_BASE`；`ABL_NOCROSS` 回归变差而分类略好 |

---

### 20.9 图 7：Neutral 决策边界审计曲线 `neutral_bias_curve.png`

**布局**：单坐标轴，横轴 = 中性 logit 偏置 $b\in[-2,2]$（201 点）；纵轴 = valid 指标；两条曲线分别为 $F1_{\text{macro}}$（实线）与 $Acc3$（虚线）；红色竖线标出 $b^*$，点线标出 $b=0$（原 argmax 基线）。

**读法**：$b>0$ 使模型更易判为 Neutral。两条曲线呈**同向反向**关系——$F1_{\text{macro}}$ 随 $b$ 上升，$Acc3$ 同时下降，说明宏观 F1 的提升来自"把边界推向中性"所换取的 Neutral 召回，代价是总体准确率。

**关键读数**：$b=0$ 时 $F1_{\text{macro}}=0.570517$、$Acc3=0.612637$；$b^*=+0.66$ 时 $F1_{\text{macro}}=0.587728$（$+0.017211$）、$Acc3=0.597527$（$-0.015110$）。**G2（$\Delta Acc3\ge-0.01$）未过**，且全网格不存在同时满足 G1 与 G2 的 $b$，故判定 `keep_argmax`。

**结论**：简单的 Neutral 边界平移能换到更高的宏 F1，但必须付出超过预注册容忍度的准确率代价；因此**保留原 argmax 决策规则**，该曲线作为诊断证据保留（"Neutral 弱是否可由单参数边界平移解决"——答案为否）。

**局限**：单 seed、仅 valid；$b=0$ 处的自检只证明复现了原决策，不构成对偏置机制因果的建议；不涉及 test 与附件 4。

> **论文引用建议**：用于"分类决策边界诊断"小节，务必与 §22 的 `keep_argmax` 结论同时出现，**不得**单引曲线而暗示"采用了 Neutral 偏置"。

---

### 20.10 图 8：Stage-6 性能消融对比 `ablation_performance.png`

**布局**：$1\times2$。左图纵轴 = MAE（越低越好），右图纵轴 = F1_macro（越高越好）；两图横轴均为 7 个臂（`ABL_BASE` + 6 个消融臂），每个臂用两根柱分别表示 **valid**（蓝）与 **test**（橙）。

**读法**：先看每个臂相对 `ABL_BASE` 两根柱的相对高低，再比较同一臂 valid 与 test 的柱高差（柱高差越大 = valid→test 泛化间隙越大）。

**关键读数**（详见 §23.3）：
- `ABL_AUDIO` / `ABL_VISION` 两根柱都远低于其他臂（test F1_macro 仅 0.316 / 0.263），是唯一"塌陷"的两组；
- `ABL_TEXT` 在**左图（MAE）valid 柱最低**（0.5873，比 BASE 还好），但**同一臂的 test 柱明显高于 BASE 的 test 柱**（0.6531 vs 0.6348）——图中"valid 领先、test 落后"的错位是该臂最值得注意的特征；
- `ABL_MEAN` 两根柱几乎与 `ABL_BASE` 重合；
- `ABL_NOCROSS` 的 MAE 柱略高，但**右图 test 柱最高**（F1_macro 0.6212）。

**结论**：三模态互补主要体现为 **test 泛化能力**（不是 valid 拟合）；门控相对固定平均增益有限（自适应融合机制，非核心性能创新）；跨模态注意力的**回归收益较稳定、分类收益不稳定**。

**局限（三条，引用时须一并说明）**：
1. 单 seed、单次运行，柱高差不代表统计显著性；各臂参数量不同（0.52–1.65 M），单模态臂的"差"同时含容量差异，不能全部归因为模态信息缺失。
2. **分类柱的含义**：所有臂以 **min valid MAE** 选 checkpoint，而 §23.7-C 实测 **7/7 个臂的 valid-F1 最优 epoch 与 MAE 最优 epoch 不重合**（`ABL_VISION` 的 F1 本可再高 8.81pp）。故右图的分类柱应读作"**MAE 最优 checkpoint 的分类表现**"，不是各模型的最佳分类表现。
3. **`ABL_ALIGNED` 不是纯输入对照**：其参数量比 `ABL_BASE` 少 0.1152 M（位置编码随 `audio_len`/`vision_len` 500→50 缩小），属 `aligned-input system variant`，不能据此断言"时序对齐本身无效"（§23.1）。

> **论文引用建议**：用于"消融实验"小节，配 §23.5 的结论段落；**必须**同时说明 `ABL_TEXT` 的 valid/test 错位，否则会误导出"文本单独已够用"。

---

## 21. Phase E：Text Mask Audit 与条件实验 E_textmask（2026-09-26）

### 21.1 背景：E0 未使用文本 attention mask

赛题提供的 `text_bert` 含 attention mask（通道 1，1=有效 token），但 E0 的文本分支未接入任何掩码：

- [model.py](../problem3/experiments/baseline_cross_attn/models/model.py) 中 `valid_masks["text"] = None`，文本编码器 `ModalityEncoder` 的 `src_key_padding_mask=None` → **自注意力在全部 50 个位置（含 PAD 行）上做双向注意力**；
- 文本池化 `z["text"] = H["text"].mean(dim=1)` 是对 **50 个位置**的无掩码平均。

T0 已实测：PAD 行隐状态**非零**（92.5% 样本），范数与有效行同量级。因此存在一个必须量化的问题：

> **忽略 text mask 是否 materially 影响预测？**

### 21.2 运行前冻结的判据（先写死，再运行）

**审计对象**：valid split（728 条）。不跑 test、不碰附件 4、不改模型、不动 checkpoint。

五种条件（权重全部冻结，不做任何训练）：

| 代号 | 条件 | 干预内容 | 角色 |
|---|---|---|---|
| A0 | `base` | 原样前向 | 对照 |
| A1 | `pad_zero` | 输入层把 PAD 行置 0 | **主判据** |
| A2 | `pad_mean` | 输入层把 PAD 行替换为 train 逐位置均值 | **主判据** |
| A3 | `masked_pool` | 编码器不变，仅 `z_text` 改有效位 masked mean | 诊断（隔离池化泄漏） |
| A4 | `mask_all` | 编码器加 `src_key_padding_mask=~mask` + masked pooling | **上界诊断** |

分级阈值（对 $\max(|\Delta\text{MAE}|,|\Delta\text{Corr}|)$、$\text{median}|\Delta\text{pred}|$、cls_pred 一致率三条同时判定）：

| 层级 | 指标阈值 | median \|Δpred\| | cls_pred 一致率 | 动作 |
|---|---|---|---|---|
| Tier-1 可忽略 | < 0.005 | < 0.01 | ≥ 99.0% | 记录限制并停止，不重训 |
| Tier-2 中等 | < 0.02 | < 0.05 | ≥ 95% | 记录接口限制，暂不重训 |
| Tier-3 实质 | 否则 | 否则 | 否则 | A1/A2 达 Tier-3 → 建议启动 E_textmask 独立重训 |

> **A3/A4 的纪律**：A4 等价「旧权重 + text mask」，**不得**当作 E0 的修正性能，也不得据此改写 E0 任何已报指标——它只回答"加 mask 会改变多少行为"。

### 21.3 审计结果（`outputs/text_mask_audit/text_mask_audit.json`）

| 条件 | MAE | Corr | ΔMAE | ΔCorr | median\|Δpred\| | p90\|Δpred\| | cls 一致率 | 分级 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A0 `base` | 0.5913 | 0.6520 | — | — | — | — | 100.00% | 对照 |
| A1 `pad_zero` | 0.6217 | 0.5956 | +0.0304 | −0.0564 | 0.1089 | 0.4667 | 88.05% | **Tier-3** |
| A2 `pad_mean` | 0.6174 | 0.6003 | +0.0262 | −0.0518 | 0.1242 | 0.4704 | 82.42% | **Tier-3** |
| A3 `masked_pool` | 0.5909 | 0.6517 | −0.0004 | −0.0003 | 0.0032 | 0.0188 | 99.86% | Tier-1 |
| A4 `mask_all` | 0.6300 | 0.6265 | +0.0387 | −0.0255 | 0.1509 | 0.4095 | 86.68% | Tier-3 |

A0 的 valid 指标（0.5913 / 0.6520）与 E0 checkpoint（epoch 5）逐位一致，且 valid PAD 行占比 48.8%。

### 21.4 机制解读：泄漏不在池化，在编码器自注意力

三个条件联合起来指向唯一结论：

1. **A3 `masked_pool` 是 Tier-1（median|Δpred| 仅 0.0032）** → 把 `z_text` 从"50 位置平均"改成"有效位 masked mean"几乎不改变任何东西，说明 **PAD 行自身表示被直接平均进 $z_{\text{text}}$ 这条路径贡献极小**；checkpoint 层面"补个 mask"基本无意义。
2. **A1/A2 扰动输入 PAD 行是 Tier-3** → E0 的预测确实依赖 PAD 位置上的信息，且对填充值选择稳健（0 与 train 均值都触发）。
3. 因此真正的传导路径是：**文本编码器自注意力没有 `key_padding_mask`**，PAD 行作为可被关注的 key，把信息**污染进有效行的表示**，再经由 valid 行流向预测；A3 只切断了"PAD 行自己的表示"，没切断"污染"，故无效；A4 同时封掉这条路径（编码器 mask + 池化 mask）才又变为 Tier-3，恰好印证。

> **可直接入论文的表述**：*文本 PAD 的直接池化影响有限（A3 的 median $|\Delta\hat y|$ 仅 0.0032、分类一致率 99.86%）；主要敏感性来自 PAD 表示参与文本编码器自注意力后对有效位置表示的间接影响。* 这比笼统表述"模型忘记 mask 因此有问题"更准确——A3 这一 diagnostic ablation 的价值正在于把"直接池化路径"与"间接污染路径"分离开。

### 21.5 E_textmask 条件实验：实现与 E0 无扰证明

按执行方案 §17 建立**唯一变量**实验：与 E0 除"是否接入 text mask"外逐项一致（同 seed 42、同超参、同数据）。

- **模型**：`ModelConfig` 新增 `use_text_mask`（默认 `False`）。开启时，`M_t` 被用在**恰好三处**（必须逐处写明以便复现，不能笼统称"加入 text mask"）：

  | # | 位置 | 改动 | 说明 |
  |---|---|---|---|
  | 1 | 文本自注意力 | `src_key_padding_mask = ~M_t` | PAD 行不再作为可被关注的 key |
  | 2 | 文本支路池化 | $z_{\text{text}}=\dfrac{\sum_j M_{t,j}H_{t,j}}{\sum_j M_{t,j}}$ | 取代对 50 位置（含 PAD 行）的无掩码平均 |
  | 3 | **文本 query 的跨模态支路池化** | $z_m=\operatorname*{mean}_{j:\,M_{t,j}=1} H^{t\leftarrow m}_{j}$ | cross-attention 输出 $H^{t\leftarrow m}$ 本身也是沿 **text query 维（50）** 归约的；既然 $M_t(j)=0$ 表示该 query 无效，继续保留 PAD query 参与平均即不完整，故同样改 `masked_mean` |

  默认关闭时 `valid_masks["text"]=None`，`masked_mean(h, None) ≡ h.mean(dim=1)` → **E0 前向逐位不变**。
- **数据**：[make_text_mask.py](../problem3/experiments/baseline_cross_attn/make_text_mask.py) 从 T0 已提取的 `text_bert[:,1,:]` 物化 `data/cache/{train,valid,test}/text_mask.npy`（只新增该文件，不动 text/audio/vision/meta 等既有产物）；`MOSEIDataset` 缺失时退化为全 True。
- **配置**：[configs/textmask.yaml](../problem3/experiments/baseline_cross_attn/configs/textmask.yaml)，头部写入冻结判据；**未修改 `default.yaml`**。
- **E0 无扰验证**：改动后重跑 `verify_baseline.py --compare-frozen` → `ids_order=True`、`pred` **逐位 exact**（$\max|\Delta|=0$）、`cls_logits` **逐位 exact**（$\max|\Delta|=0$）、cls_pred 一致 → **Phase A 回归 PASS**。即上述改动对 E0 是严格 no-op。

### 21.6 重训结果对比（同 seed / 同超参 / 唯一变量）

| 实验 | split | MAE | Corr | Acc3 | F1_macro | MSE | F1_weighted | Acc2 | F1_2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | valid | 0.5913 | 0.6520 | 0.6126 | 0.5705 | 0.6359 | 0.6013 | 0.7996 | 0.8395 |
| **E_textmask** | valid | **0.5888** | 0.6475 | 0.6058 | 0.5679 | 0.6346 | 0.5980 | 0.7757 | 0.8282 |
| E0 | test | 0.6348 | 0.6639 | 0.6836 | 0.6163 | 0.7594 | 0.6699 | 0.8489 | 0.8825 |
| **E_textmask** | test | 0.6343 | 0.6601 | 0.6795 | 0.6153 | 0.7629 | 0.6666 | 0.8295 | 0.8712 |

两次训练的最优 epoch 同为 **epoch 5**（选模口径一致：min valid MAE）。逐项差（E_textmask − E0）：

| split | ΔMAE | ΔCorr | ΔAcc3 | ΔF1_macro |
|---|---:|---:|---:|---:|
| valid | **−0.0024** | −0.0046 | −0.0069 | −0.0026 |
| test | −0.0005 | −0.0038 | −0.0041 | −0.0010 |

**G1/G2 判定**（见 `configs/textmask.yaml` 头部；定位为**重训触发后的「可比性闸门」**，不是自动替换闸门）：

- G1 `valid MAE(E_textmask)=0.5888 < 0.5913` → **通过**；
- G2 `valid F1_macro=0.5679 ≥ 0.5705−0.005=0.5655` → **通过**。

> **措辞更正（重要）**：这两个判据只回答"**带 text mask 的模型是否具备与 E0 可比的表现**"，即"该接口问题有没有造成实质性能损失"。它们**不是**"E_textmask 赢了就替换 E0"的模型选择闸门——**Phase E 自始即是对已冻结 E0 的事后接口审计，不是第二轮模型选择**。E0 的去留由"E0 是 Phase E 开始前已冻结的官方模型"这一事实决定。
>
> 因此 `test` 的角色是 **confirmatory evidence**（两模型表现基本一致，与"接口问题未造成实质性能损失"的诊断结论相符），**不是**"因为 test 没更好所以不换"的决策依据。本文档不采用后者这一表述。

### 21.7 结论

1. **审计层面**：E0 确实**依赖 PAD 位置上的信息**（A1/A2 = Tier-3），机制是文本编码器自注意力缺少 `key_padding_mask`，而非文本池化。
2. **重训层面**：接入 mask 后，valid MAE 略优（−0.0024，约 0.4%），但 valid 的 Corr / Acc3 / F1_macro **全部略降**；test 四项与 E0 **基本持平**（MAE −0.0005，其余略降）。单一 seed 下该量级差异**不构成实质性改进或退化**。
3. **工程结论（保留 E0 的正确理由）**：**E0 是 Phase E 开始前就已冻结的官方模型**；本阶段是对该冻结模型的一次**事后接口敏感性审计**，$E_{\text{textmask}}$ 的全部作用在于诊断"该接口选择是否造成实质性能损失"。对照重训给出的答案是"**没有**"（两模型表现基本一致）。因此 **Final Problem-3 Model = E0**，其全部冻结产物保持不变。
   > **不得**把保留理由写成"因为 test 没更好，所以不换"——那会构成"预注册 valid 规则通过后又用 test 推翻"的方法学冲突。test 在此仅是 confirmatory evidence。
   > 可直接入论文的表述：**E0 对 PAD 位置存在明显的表示依赖，但在相同训练协议下重新训练带文本 mask 的模型后，整体预测性能没有出现实质改善，因此该问题更适合作为已量化的实现接口限制，而不是会显著损害预测性能的模型缺陷。**
   **决策已确认（2026-09-26）：维持 E0；附件 4 相关解释产物链（Phase D/D-L 宽表/长表/解释卡/图 6、T2/T3 验证）不做任何重生成；`outputs/textmask/` 仅作为本条件实验的过程留档。**
4. **Attachment 4 口径（修正）**：`evaluate.py` 会同时运行 test 与附件 4，因此本轮在**独立目录 `outputs/textmask/`** 中**自动生成过**一份附件 4 无标签推理文件。准确表述是：**附件 4 的无标签结果从未用于模型选择、阈值选择、方法修改或结论优化；Phase D 已冻结的 E0 官方附件 4 交付物未被覆盖或修改。**
   > 必须区分的两件事：「对附件 4 **运行一次无标签 inference**」（不构成数据泄漏）与「用附件 4 **调参/选模**」（违反赛题纪律）。本阶段只发生前者。若将来决定改用 E_textmask，才需要**整体重生成**附件 4 的解释产物链（Phase D/D-L 宽表、长表、解释卡、图 6 等），本次未执行。
5. **局限**：单 seed 对照；valid 与 test 的差异方向不完全一致（valid MAE 略优、test 持平），故不宜据 valid MAE 的 0.4% 优势宣称 mask 有效。

### 21.8 产物与命令

```bash
# 1) 物化文本 attention mask（只新增 data/cache/{split}/text_mask.npy）
python experiments/baseline_cross_attn/make_text_mask.py

# 2) Phase E 审计（valid-only，不改模型/不动 checkpoint）
python experiments/baseline_cross_attn/audit_text_mask.py
# 产物：outputs/text_mask_audit/{text_mask_audit.json, per_sample_deltas.csv, audit.log}

# 3) E0 无扰回归验证（应 PASS，pred/logits 逐位一致）
python experiments/baseline_cross_attn/verify_baseline.py \
    --config experiments/baseline_cross_attn/configs/default.yaml --compare-frozen

# 4) E_textmask 独立重训 + 评测（产物在 outputs/textmask/，与 outputs/default/ 隔离）
python experiments/baseline_cross_attn/train.py \
    --config experiments/baseline_cross_attn/configs/textmask.yaml
python experiments/baseline_cross_attn/evaluate.py \
    --config experiments/baseline_cross_attn/configs/textmask.yaml
```

---

## 22. Phase F-A：Neutral 决策边界审计（valid-only，2026-09-26）

### 22.1 定位与冻结接口

Phase F 只审计一件事：**Neutral 分类弱，能否用"单参数决策边界平移"改善？** 方法为在分类头 logits 上加一个共享标量中性偏置（不改任何模型参数、不重训、不做概率校准）：

$$
o' = (o_{\text{neg}},\; o_{\text{neu}} + b,\; o_{\text{pos}}),\qquad
\hat c = \arg\max_c o'_c,\qquad b\in[-2.0,\,2.0]
$$

按"diagnostic-first, adoption-deferred"原则拆为 **F-A（valid-only 审计）** 与 **F-B（冻结后一次性 test confirmation）**。**本轮只执行 F-A。**

运行前冻结的接口（写入 `search_neutral_bias.py` 头部，不因结果调整）：

| 项 | 冻结值 |
|---|---|
| 搜索空间 | $b\in[-2.0,2.0]$，step $0.02$ → 201 点 |
| 主目标 | $\arg\max_b F1_{\text{macro}}^{\text{valid}}$ |
| tie-break | $\lvert F1(b)-F1_{\max}\rvert\le10^{-12}$ 视为并列 → 取 $\lvert b\rvert$ 最小 → 取 $b$ 最小 |
| boundary rule | $\lvert b^*\rvert\ge1.98$ → `boundary_hit`（不采纳、不跑 biased test、**禁止事后扩大区间**，如需则另立 F-A2 重新预注册范围） |
| G1 | $\Delta F1_{\text{macro}}\ge+0.005$（**engineering effect-size gate**，不称"显著性阈值"） |
| G2 | $\Delta Acc3\ge-0.01$ |
| G3 | $\Delta F1_{\text{Neutral}}>0$ |
| 判定 | 三者全过 → `candidate_for_adoption`；否则 → `keep_argmax`；`boundary_hit` 优先覆盖 |

### 22.2 Step 0：运行前 abort 自检（全部通过）

搜索开始前强制验证"$b=0$ 严格恢复原 E0 决策规则"，任一不符即 **ABORT**（`exit(3)`），不进入搜索：

| 自检项 | 结果 |
|---|---|
| 类别索引断言（与 `evaluate.py` 的 `CLS_NAMES` 交叉核对，确保 bias 加在正确的 logit 上） | 通过（`{0:Negative, 1:Neutral, 2:Positive}`） |
| $b=0$ 逐样本复现原 argmax | 通过 |
| $b=0$ 的 valid Acc3 / F1_macro / 逐类 F1 / **混淆矩阵**与 Phase B 基准比对 | 全部一致（max$\lvert\Delta\rvert=3.6\times10^{-7}$，混淆矩阵**逐格相等**） |
| 中性偏置单调性 sanity | 预测 Neutral 数 $b=-1\to6$、$b=+1\to353$ |

### 22.3 搜索与判定结果

| | $b$ | F1_macro | Acc3 | F1_neg | F1_neu | F1_pos |
|---|---:|---:|---:|---:|---:|---:|
| 基线（E0 argmax） | 0.00 | 0.570517 | 0.612637 | 0.649289 | 0.357367 | 0.704895 |
| F1 最优 | **+0.66** | **0.587728** | 0.597527 | 0.619423 | 0.463252 | 0.680511 |
| Δ | | **+0.017211** | **−0.015110** | −0.029866 | **+0.105885** | −0.024384 |

- $b^*=+0.66$（网格内并列 1 点，无 tie-break 介入）；`boundary_hit = False`（$\lvert0.66\rvert<1.98$）。
- **G1 = True｜G2 = False｜G3 = True** → **判定 = `keep_argmax`**。
- 改判 130 条，**全部为"→Neutral"**：`Negative→Neutral 41`、`Positive→Neutral 89`；$b^*$ 处混淆矩阵 $[[118,65,23],[28,104,52],[29,96,213]]$。
- 解读：宏 F1 的提升（+0.0172）几乎全部来自 Neutral F1（+0.1059），代价是 Negative / Positive 的 F1 与整体准确率下降——即"把边界推向中性"能救回中性类，但会把大量正/负样本误判为中性。

### 22.4 稳健性复核：G1 与 G2 在整个网格上互斥

用已冻结的 201 点曲线（非新实验）复核判定是否只是"只看 $b^*$"造成的假象：

- 要满足 $\Delta F1_{\text{macro}}\ge+0.005$，$\Delta Acc3$ 至少要付出 **−0.0151**；
- 要把 $\Delta Acc3$ 控制在 $\ge-0.01$，$\Delta F1_{\text{macro}}$ 的上限只有 **+0.003396**；
- 因此**网格内不存在任何 $b$ 能同时满足 G1 与 G2**。

故 `keep_argmax` 是该数据上**前沿关系的必然结果**，而非选择规则的产物。

> **阈值敏感性（如实记录）**：判定对 G2 敏感——若沿用初版建议的 $G2=-0.02$，$b^*=+0.66$ 会三门全过而成为 `candidate_for_adoption`。本报告采用**运行前冻结**的 $G2=-0.01$，其判定有效；事后改动阈值属 post-hoc，不采用。

### 22.5 冻结结论

> **Neutral bias 在 validation 上未达到预注册采纳条件，因此保留原始 argmax 决策规则，不进入 test confirmation，不调整 Attachment4 极性输出。**

该结论的意义在于：**它在读取任何 biased test 结果之前就已得出**——即"F-A 只跑 valid"这一纪律使"是否采纳"完全由验证集与预注册判据决定，从流程上排除了"看 test 再决定"的可能。

### 22.6 诊断价值与论文措辞

F-A 保留为**诊断结果**，不作为"失败实验"处理。它回答了一个明确的问题——*Neutral 分类弱是否可以通过简单的边界平移解决？* ——答案是否定的（**在预注册的 Accuracy–F1 联合约束下**）。可直接入论文的表述：

> **Neutral logit bias 能明显提高 Neutral F1 与宏平均 F1，但其改善伴随较大的整体准确率损失；在预注册的 Accuracy–F1 联合约束下，搜索网格内不存在同时满足两项采纳条件的偏置值。因此，单一全局 Neutral 偏置无法在保持整体准确率的同时实现可接受的综合改进。**

**两条措辞红线（前版表述已更正）**：

1. **不得**写成"宏 F1 没有改善"。事实上 $\Delta F1_{\text{macro}}=+0.0172$、$\Delta F1_{\text{Neutral}}=+0.1059$ 都是很明确的改善；导致不采纳的是 $\Delta Acc3=-0.0151$ **超出了预注册的准确率损失容忍度**，而非"没提升"。
2. **不得**据此推出"Neutral 问题一定不是决策边界问题"。数据恰恰表明**决策边界是其中一部分**——把边界推向 Neutral 后 Neutral F1 大幅上升（$0.3574\to0.4633$）；问题在于**一个全局标量**会同时伤害 Negative / Positive（F1 分别 $-0.0299$ / $-0.0244$）。更稳的结论是：

$$\boxed{\text{global scalar boundary shift is insufficient for a Pareto-acceptable improvement}}$$

保留数据：`neutral_bias_curve.csv`（201 点）、$b^*$ 与 G1/G2/G3 判定、逐类 F1、valid 混淆矩阵。

### 22.7 影响面与纪律

- **未重生成任何冻结产物**：`outputs/default/`、`outputs/explain_phaseD/`、`outputs/attribution_v1/`、`outputs/text_evidence_v1/` 全部零改动；E0 决策规则仍为 argmax，附件 4 极性输出不变。
- **未读取 test 与附件 4**：F-A 只用 valid 728；附件 4 未参与任何 bias 搜索或判断。
- 若将来 G2 阈值经重新预注册后通过而进入 **F-B**，采纳 $b^*$ 的代价**不只是改 `cls_pred`**：须按 bias-adjusted logits **完整重跑 classification explanation chain**（$\text{C1}_{\text{cls}}$、$\text{T1}_{\text{cls}}$、$\text{T2}_{\text{cls}}$、D-L$_{\text{cls}}$，分类 margin 统一改为 $g_b(x)=o'_{c^*}-\max_{k\ne c^*}o'_k$），并连带重建 Phase D 汇总（$\text{main\_contributing\_modality}_{\text{cls}}$、$C_m^{\text{joint}}=\frac12(C_m^{reg}+C_m^{cls})$ 乃至 `main_reference_modality` 均可能变化）。本次未执行。

### 22.8 产物与命令

```bash
# Phase F-A：valid-only 中性边界审计（不改模型/不动 checkpoint/不读 test）
python experiments/baseline_cross_attn/search_neutral_bias.py
# 产物：outputs/neutral_bias/{neutral_bias_curve.csv, neutral_bias_valid_changes.csv,
#                            neutral_bias_decision.json, neutral_bias_curve.png, neutral_bias.log}
```

---

## 23. Phase G-A：Stage-6 性能消融（BASE + 6 臂，2026-09-26）

### 23.1 定位、命名与冻结协议

**命名（本轮起统一）**：消融臂改用**语义 ID `ABL_*`**，不再使用数字编号——项目内原有两套 "E 编号"（「赛题复核问题 E1–E4」见 §9.3；旧「消融开关 E1–E5」见 §6.3/§9.5 与 `src/config.py` 注释），而执行方案 §20 的消融表又是第三套（E1 text-only / E2 audio-only / …），三者互相冲突。旧号映射如下（仅供检索历史文本）：

| 语义 ID | 执行方案 §20 旧号 | 报告/代码旧号 |
|---|---|---|
| `ABL_BASE` | E0 | — |
| `ABL_TEXT` | E1 | E1(`modalities`) |
| `ABL_AUDIO` | E2 | E1(`modalities`) |
| `ABL_VISION` | E3 | E1(`modalities`) |
| `ABL_MEAN` | E4 | E3(`fusion_mode`) |
| `ABL_NOCROSS` | E5 | E2(`use_cross`) |
| `ABL_ALIGNED` | E6 | E4 |
| ~~`ABL_GATENORM`~~ | E7（**未做**） | — |

**冻结协议**：每臂除**一个**变量外与 `default.yaml` 逐项相同（seed 42 / 同超参 / 同数据划分）；选模一律 **min valid MAE**；test 每臂**只跑一次**且**不用于臂间选择**；**附件 4 全程不参与**；`use_text_mask` 保持默认 False（与 Phase E 的 text-mask 实验无关）。`ABL_BASE` **不重训**，直接复用冻结 E0。

**结构后果（论文须写明）**：`ABL_TEXT` 的 `use_cross` 仍为 `True`（文本在场），但 `cross_kv=[]` → **cross-attention 分支集合为空**；`ABL_AUDIO` / `ABL_VISION` 因文本锚点缺席 → `use_cross=False`，**cross-attention 整体被禁用**。数值上都不执行任何跨模态分支，但表述不同。

**`ABL_ALIGNED` 不是"只改输入"（方法学更正）**：其实测参数量 1.5381 M 比 `ABL_BASE` 的 1.6533 M **少 0.1152 M**，差额恰为 $2\times(500-50)\times128 = 115200$ —— 即 `audio_len`/`vision_len` 由 500 改为 50 后，**可学习位置编码 `pos` 的参数规模同步缩小**。因此该臂同时改变了两件事：(1) aligned vs unaligned 的输入时序表示；(2) 位置编码参数规模。**故其正确定位是 `aligned-input system variant`（系统级对照），不能写成"只改变时序对齐方式"**。若需严格单变量对照，应另做「aligned 数据 + 位置编码最大长度仍保持 500、仅实际使用前 50 位」的控制臂；**本轮不做**（除非要把 aligned vs unaligned 提升为论文核心结论）。

**本轮范围**：仅 **G-A 性能消融**（`ABL_BASE` + 6 臂）。LOMO 臂（text+audio / text+vision / audio+vision）、`ABL_GATENORM`、以及 **G-B 解释消融**（§20.2）**全部 deferred**——C1 已系统做过扰动式 LOMO contribution，再跑 pairwise 重训的新增信息有限；且单模态臂上很多解释量本就没有同样语义。

### 23.2 Step 0：运行前自检（全部 PASS）

| 自检 | 内容 | 结果 |
|---|---|---|
| **0a harness 口径自检** | 用 `run_ablation.py` 自己的评测路径复现**冻结 E0** 的 valid + test | PASS：valid Acc3 0.612637 / F1_macro 0.570517；test Acc3 0.683631 / F1_macro 0.616336；max\|Δ\| = $3.62\times10^{-7}$ → 所有臂与 `ABL_BASE` 同一口径 |
| **0b `ABL_ALIGNED` 可比性自检** | aligned 与 unaligned 的 train/valid/test 三 split 必须 **ids 逐位置一致 + 回归标签一致 + 分类标签一致** | PASS：train 3395/3395、valid 728/728、test 727/727，三项全部 exact（否则 ABORT） |

### 23.3 结果（`outputs/ablation/ablation_performance.csv`）

| 臂 | params(M) | best epoch | valid MAE | valid Corr | valid Acc3 | valid F1_macro | valid F1_Neu | test MAE | test Corr | test Acc3 | test F1_macro | test F1_Neu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ABL_BASE` | 1.653 | 5 | 0.5913 | 0.6520 | 0.6126 | 0.5705 | 0.3574 | 0.6348 | 0.6639 | 0.6836 | 0.6163 | 0.3788 |
| `ABL_TEXT` | 0.552 | 3 | **0.5873** | 0.6481 | 0.6099 | 0.5605 | 0.3322 | 0.6531 | 0.6548 | 0.6561 | 0.5832 | 0.3083 |
| `ABL_AUDIO` | 0.521 | 1 | 0.7816 | 0.1028 | 0.4643 | 0.2733 | 0.0000 | 0.8598 | 0.2450 | 0.5186 | 0.3160 | 0.0125 |
| `ABL_VISION` | 0.516 | 1 | 0.7571 | 0.2564 | 0.4753 | 0.2781 | 0.0513 | 0.8608 | 0.2339 | 0.4911 | 0.2627 | 0.0121 |
| `ABL_MEAN` | 1.653 | 5 | 0.5944 | 0.6464 | 0.6195 | **0.5722** | 0.3618 | **0.6283** | 0.6604 | 0.6836 | 0.6118 | 0.3538 |
| `ABL_NOCROSS` | 1.521 | 4 | 0.6013 | 0.6319 | 0.5934 | 0.5613 | 0.3714 | 0.6484 | 0.6516 | 0.6740 | **0.6212** | **0.4013** |
| `ABL_ALIGNED` | 1.538 | 3 | 0.6019 | 0.6409 | 0.5975 | 0.5543 | 0.3215 | 0.6528 | 0.6500 | 0.6671 | 0.6070 | 0.3717 |

Δ vs `ABL_BASE`（回归 ΔMAE **负**为好；分类 ΔF1_macro **正**为好）：

| 臂 | Δvalid MAE | Δvalid F1_macro | Δtest MAE | Δtest F1_macro | Δtest F1_Neutral |
|---|---:|---:|---:|---:|---:|
| `ABL_TEXT` | −0.0040 | −0.0101 | +0.0183 | −0.0331 | −0.0705 |
| `ABL_AUDIO` | +0.1903 | −0.2973 | +0.2249 | −0.3004 | −0.3663 |
| `ABL_VISION` | +0.1658 | −0.2925 | +0.2260 | −0.3537 | −0.3667 |
| `ABL_MEAN` | +0.0031 | +0.0017 | −0.0065 | −0.0046 | −0.0249 |
| `ABL_NOCROSS` | +0.0100 | −0.0092 | +0.0136 | +0.0049 | +0.0225 |
| `ABL_ALIGNED` | +0.0107 | −0.0162 | +0.0180 | −0.0093 | −0.0070 |

### 23.4 逐臂解读

1. **模态不可替代性（`ABL_AUDIO` / `ABL_VISION`）**：单独用音/视几乎无预测能力——test F1_macro 仅 **0.3160 / 0.2627**（−0.30 / −0.35），Neutral F1 掉到 **0.0125 / 0.0121**（≈0），best epoch 均在第 1 轮。文本是语义主干。
2. **`ABL_TEXT` 的"valid 好、test 差"是一个重要现象**：单独用文本在 **valid MAE 上反而最优**（0.5873，比 BASE 好 0.0040），但 **test MAE 明显更差**（+0.0183）、test F1_macro 低 **3.31pp**。即：**三模态的价值主要体现在泛化（test），而非 valid 拟合**；只盯 valid MAE 会得出"文本单独已够用"的错误结论。这从侧面印证了全程「valid 选模 + test 一次性报告」这一纪律的必要性。
3. **`ABL_MEAN` ≈ `ABL_BASE`：门控的增量很小**。把动态门控换成固定平均后，valid MAE +0.0031、test MAE 反而 **−0.0065**、test F1_macro −0.0046，全部在 ±0.5pp 量级。**论文只能写"门控的增量很小"，不得写"动态门控显著提升了性能"**。定位应为：**自适应融合机制（adaptive fusion），而非核心性能创新**。这与 Phase C1「$w$ 不宜解释为模态贡献度」自洽——门控权重本就接近均匀，换成真均匀自然差别不大。
4. **`ABL_NOCROSS`：回归收益较稳定、分类收益不稳定**。去掉跨模态注意力后**回归在两个 split 上都变差**（valid MAE +0.0100、test +0.0136），说明 cross 对强度回归有比较明确的帮助；而**分类**在 test 上略好（F1_macro **+0.0049**、F1_Neutral **+0.0225**）但在 **valid 上反而更差**（F1_macro −0.0092、Acc3 −0.0192）。因此正确表述是 **"cross-attention 的回归收益比较稳定，分类收益不稳定"**，**不得**写成"cross-attention 对分类有害"（valid 上完整模型是更好的）。
5. **`ABL_ALIGNED`：系统级对照，略差于 unaligned**。对齐输入在两个 split 上均小幅落后（valid MAE +0.0107、test +0.0180、test F1 −0.0093）。但如 §23.1 所述，该臂**同时**改变了输入时序与位置编码参数规模（1.5381 M vs 1.6533 M），故只能作为 `aligned-input system variant` 的**系统级**比较；在"本项目采用的 unaligned + 零填充 mask 方案未因未硬对齐而受损"这一**工程结论**上成立，但不能据此断言"时序对齐本身无效"。
6. **参数量**：单模态臂 0.52–0.55 M，三模态臂 1.52–1.65 M；`ABL_NOCROSS` 比 BASE 少约 0.13 M（cross-attention 模块被移除）。

### 23.5 结论（可入论文的表述）

> 文本构成情感预测的主要语义支撑；音频与视觉单独预测能力较弱，但在文本条件下提供互补信息，使三模态模型在独立测试集上的回归和三分类性能均优于文本单模态。进一步消融表明，跨模态注意力的主要收益体现在情感强度回归，而动态门控相对于固定平均融合仅提供有限增益，说明本数据上多模态收益主要来自跨模态互补，而非复杂的动态权重分配本身。

**该表述的数据支撑**（全部来自 §23.3）：

- **A/V 单独弱、但对 Text 有互补价值**：`ABL_AUDIO`/`ABL_VISION` 单独 test F1_macro 仅 0.316/0.263；而完整模型相对 `ABL_TEXT`（test MAE 0.6531、F1_macro 0.5832）在 test 上为 **ΔMAE = −0.0183、ΔF1_macro = +3.31pp**。即 $P(Y\mid A)$ 弱 **不**意味着 $P(Y\mid T,A)-P(Y\mid T)$ 也弱——A/V 提供的是**条件性补充信息**。
- **门控增量有限**：`ABL_MEAN` 与 `ABL_BASE` 在两个 split 上均只差 ±0.5pp。
- **cross 的收益集中在回归**：去掉 cross 后回归两 split 均变差，分类两 split 方向不一致。

**不得出现的三类表述**：(1) "动态门控显著提升性能"；(2) "cross-attention 对分类有害"；(3) "仅按 MAE 选模已充分代表模型能力"（见 §23.8 的选模冲突诊断）。

### 23.6 纪律与影响面

- **只读校验**：`run_ablation.py` 在汇总前后对 `outputs/default/test_metrics.json`、`outputs/default/predictions.csv`、`outputs/explain_phaseD/predictions_with_explanation.csv` 做 SHA256 比对，实测**三者均未变**。
- 所有臂产物隔离在 `outputs/ablation_<arm>/`；汇总在 `outputs/ablation/`；**未产生任何附件 4 输出**；未修改 `default.yaml`。
- 训练超参未调：每臂的 `best_epoch` 为 1–5，与 E0（epoch 5）同一早停机制，无人工挑选。
- **选模口径限制（须在论文披露）**：所有臂均以 **min valid MAE** 选 checkpoint，而赛题同时评价 MAE/Corr/Acc/F1；§23.7-C 实测 **7/7 个臂的"MAE-best epoch"与"valid-F1-best epoch"不重合**，故 §23.3 的分类列应读作"MAE 最优 checkpoint 的分类表现"。本轮**不**据此改选 checkpoint（避免 post-hoc 改规则）。
- **不得**把本节的 Δ 解释为因果效应：单 seed、单次运行；结论只在"同协议对照"意义上成立。
- 本节补充的只读 sanity audit（§23.7）同样**不重训、不改 checkpoint**，仅新增 `outputs/ablation/` 下的诊断产物。

### 23.7 只读 sanity audit（不重训、不改 checkpoint）

为回答"是否模型实现坏了"，补做三项只读检查（[audit_ablation_sanity.py](../problem3/experiments/baseline_cross_attn/audit_ablation_sanity.py) → `outputs/ablation/ablation_sanity.json`）。**不重训、`best.pt` 不变（仍为 MAE-best）、不碰附件 4。**

**A. 数据管线是否异常？**（音频/视觉**有效帧**统计；因 unaligned 的填充帧在 `standardize()` 后被精确置零，非零率必须在有效帧上算）

| split | 模态 | 有效帧占比 | valid_len min/中位/max | 有效帧全零行 | 逐维方差 mean (min–max) | 填充帧 max\|v\| |
|---|---|---:|---|---:|---|---:|
| train | audio | 29.5% | 8 / 127 / 500 | **0** | 1.0000 (1.0000–1.0000) | **0.0** |
| train | vision | 18.7% | 1 / 82 / 500 | **0** | 1.0000 (1.0000–1.0000) | **0.0** |
| valid | audio | 30.8% | 12 / 138 / 500 | **0** | 1.1061 (0.583–2.137) | **0.0** |
| valid | vision | 19.7% | 1 / 90 / 500 | **0** | 0.9326 (0.813–1.149) | **0.0** |
| test | audio | 31.2% | 23 / 135 / 500 | **0** | 1.1422 (0.892–2.672) | **0.0** |
| test | vision | 19.4% | 1 / 83 / 456 | **0** | 0.9291 (0.909–0.961) | **0.0** |

**判定：正常，无管线异常。** train 逐维方差 ≈ 1.000（z-score 基于 train 有效帧，符合设计）；valid/test 略偏离 1 属正常（复用 train 统计量）；**有效帧全零行 = 0**（不存在"有效但全零"的伪帧）；**填充帧 max\|v\| 恒为 0.0**（置零正确）。vision 的 min valid_len = 1 是真实短样本，非异常。

**B. 预测是否塌向某一类？**（test，行=真值、列=预测；真值分布 Neg 28.5% / Neu 21.7% / Pos 49.8%）

| 臂 | pred Neg | pred Neu | pred Pos | Acc3 | 混淆矩阵（真值行） |
|---|---:|---:|---:|---:|---|
| `ABL_BASE` | 30.4% | 14.6% | 55.0% | 0.6836 | [[145,·,·],[·,·,·],[·,·,·]] |
| `ABL_TEXT` | 31.9% | 14.9% | 53.2% | 0.6561 | [[147,34,26],[45,41,72],[40,33,289]] |
| **`ABL_AUDIO`** | 11.4% | **0.28%** | **88.3%** | 0.5186 | [[38,1,168],[21,1,136],[24,0,338]] |
| **`ABL_VISION`** | 5.4% | **0.96%** | **93.7%** | 0.4911 | [[15,2,190],[7,1,150],[17,4,341]] |
| `ABL_MEAN` | 29.7% | 14.0% | 56.3% | 0.6836 | [[146,30,31],[39,46,73],[31,26,305]] |
| `ABL_NOCROSS` | 23.9% | **21.5%** | 54.6% | 0.6740 | [[129,47,31],[27,63,68],[18,46,298]] |
| `ABL_ALIGNED` | 33.8% | 15.3% | 50.9% | 0.6671 | [[155,24,28],[46,50,62],[45,37,280]] |

**判定：`ABL_AUDIO` / `ABL_VISION` 确实塌向 Positive**——预测 Positive 占比 88.3% / 93.7%（真值仅 49.8%），Neutral 几乎从不被预测（0.28% / 0.96%），真实 Negative 也大量被判为 Positive（168/206、190/212）。这是"弱单模态信号 + 快速过拟合"的典型表现（train Corr 持续上升而 valid 不跟随），**不是梯度断裂或输入全零**（A 项已排除）。相比之下三模态臂的预测分布接近真值分布，`ABL_NOCROSS` 的 Neutral 占比（21.5%）最贴近真值（21.7%），与它 test F1_Neutral 最高（0.4013）一致。

**C. 多任务选模冲突诊断**（`outputs/ablation/ablation_selection_conflict.csv`；**不改变任何 checkpoint**）

| 臂 | MAE-best epoch（F1） | valid-F1-best epoch（F1） | epoch 差 | F1 可提升 | 对应 MAE 代价 |
|---|---|---|---:|---:|---:|
| `ABL_BASE` | 5 (0.5705) | 10 (0.5754) | +5 | +0.49pp | +0.0248 |
| `ABL_TEXT` | 3 (0.5605) | 5 (0.5949) | +2 | **+3.44pp** | +0.0131 |
| `ABL_AUDIO` | 1 (0.2733) | 7 (0.3372) | +6 | **+6.40pp** | +0.0365 |
| `ABL_VISION` | 1 (0.2781) | 7 (0.3661) | +6 | **+8.81pp** | +0.0259 |
| `ABL_MEAN` | 5 (0.5722) | 4 (0.5743) | −1 | +0.21pp | +0.0182 |
| `ABL_NOCROSS` | 4 (0.5613) | 7 (0.5802) | +3 | +1.89pp | +0.0015 |
| `ABL_ALIGNED` | 3 (0.5543) | 7 (0.5981) | +4 | **+4.38pp** | +0.0206 |

**判定：7/7 个臂都存在选模冲突**——即"MAE 最优 epoch"与"valid-F1 最优 epoch"从不重合。因此 §23.3 表中的分类指标严格来说应读作 **"MAE 最优 checkpoint 的分类表现"**，而非"该模型能达到的最佳分类表现"。这是当前设计的真实限制：

$$\boxed{\text{multi-task training，但 single-task checkpoint selection}}$$

**本轮不据此改选 test checkpoint**（那会成为 post-hoc 改规则）。现有 G-A 仍然公平——所有臂都使用同一冻结协议。论文须披露此限制。

**综合判定**：

$$\boxed{\text{没有发现实现错误；这是数据与架构共同导致的 text-dominant 结构}}$$

具体地：文本自身已很强；A/V 单独泛化很弱（且塌向 Positive）；A/V 对 Text 有**条件性补充价值**（完整模型 test 明显优于 Text-only）；cross-attention 对回归比较有价值；gated fusion 相对 mean 的价值很有限；多任务训练后仅按 MAE 选 checkpoint，使分类潜力未被单独优化。**这不是"每个模块一删就暴跌"的故事，而是一个真实且可解释的故事**——竞赛论文不需要证明每个设计模块都显著有效。

### 23.8 产物与命令

```bash
# 逐臂训练（每臂一个冻结 config；产物 → outputs/ablation_<arm>/）
python experiments/baseline_cross_attn/train.py --config experiments/baseline_cross_attn/configs/ablation_text.yaml
#   （audio / vision / mean / nocross / aligned 同理）

# 汇总（Step0 自检 + 逐臂 valid/test + 汇总表 + 图 8；不训练、不碰附件 4）
python experiments/baseline_cross_attn/run_ablation.py
# 产物：outputs/ablation/{ablation_performance.csv, ablation_performance.json,
#                        ablation_performance.png, run_ablation.log}

# 只读 sanity audit（A 数据管线 / B 预测塌陷 / C 选模冲突；不重训、不改 checkpoint）
python experiments/baseline_cross_attn/audit_ablation_sanity.py
# 产物：outputs/ablation/{ablation_sanity.json, ablation_selection_conflict.csv, ablation_sanity.log}
```

---

## 附录 A：关键命令

```bash
cd problem3
conda activate multimodal

# 一次性预处理（所有实验共用）：生成 data/cache/{train,valid,test}/ 下的
#   text.npy / audio.npy / vision.npy（大数组，支持 mmap）+ meta.npz（ids/raw_text/lengths/labels）
python -m src.preprocess

# aligned 版本缓存（E4 消融用）：序列长度为 50，需另存目录
python -m src.preprocess --pkl data/train/aligned_50.pkl --cache-dir data/cache_aligned

# 训练（阶段 3，已完成；E0 结果见 7.5 节）
python experiments/baseline_cross_attn/train.py \
    --config experiments/baseline_cross_attn/configs/default.yaml
# 产物：outputs/default/{checkpoints/best.pt, logs/train.log, logs/history.csv, figures/loss_curve.png}

# 评测（阶段 4）：test 指标 + 附件4推理 + leaderboard
python experiments/baseline_cross_attn/evaluate.py \
    --config experiments/baseline_cross_attn/configs/default.yaml
# 产物：outputs/default/{test_metrics.json, predictions.csv}、results/leaderboard.csv

# 可解释性导出（阶段 5，2026-09-25 完成）：模态贡献 + 主要参考模态 + 关键证据定位
python experiments/baseline_cross_attn/explain.py \
    --config experiments/baseline_cross_attn/configs/default.yaml
# 产物：outputs/default/{predictions_with_explanation.csv,                      # 附件4 预测与解释（阶段5版 20×28 列）
#                      explanations/modality_contribution.csv,                # test 727 行
#                      figures/modality_contribution.png, figures/case_*.png,  # 全局/分组图 + 5 张解释卡
#                      logs/explain.log}
# 注：Phase A 修复版（33 列、attn_diagnostic_*、evidence_status）写入 outputs/explain_fix_v1/

# Phase B：valid 专项分析与误差归因（12 项产物 → outputs/valid_analysis/）
python experiments/baseline_cross_attn/analyze_valid.py \
    --config experiments/baseline_cross_attn/configs/default.yaml

# 冻结 E0 回归验收：pred/logits 逐位一致 + outputs/default/ SHA256 零变化
#   → outputs/baseline_verify/（frozen_test_reference.npz、phase_a_regression.json、sha256_*.txt）
python experiments/baseline_cross_attn/verify_baseline.py

# Phase C1/C2/C3：扰动式模态归因 + IG/completeness + temporal occlusion 与忠实性
#   → outputs/attribution_v1/（modality_contribution_{valid,test,attach4}.csv、
#     gate_vs_attribution_*.csv、ig_frame_importance_*.csv、ig_completeness_summary.json、
#     faithfulness_test_{split}.csv、faithfulness_summary.json）
python experiments/baseline_cross_attn/run_attribution.py \
    --config experiments/baseline_cross_attn/configs/attribution_v1.yaml

# Phase E：文本 attention mask 物化 + valid-only 审计 + E_textmask 对照重训（§21）
python experiments/baseline_cross_attn/make_text_mask.py
python experiments/baseline_cross_attn/audit_text_mask.py
python experiments/baseline_cross_attn/train.py --config experiments/baseline_cross_attn/configs/textmask.yaml

# Phase F-A：Neutral 决策边界审计（valid-only，不读 test）（§22）
python experiments/baseline_cross_attn/search_neutral_bias.py

# Phase G-A：Stage-6 性能消融（BASE + 6 臂）（§23）
# 先逐臂训练（ablation_{text,audio,vision,mean,nocross,aligned}.yaml），再汇总：
python experiments/baseline_cross_attn/run_ablation.py
# 只读 sanity audit（数据管线 / 预测塌陷 / 选模冲突；不重训、不改 checkpoint）（§23.7）
python experiments/baseline_cross_attn/audit_ablation_sanity.py
```

## 附录 B：核心数据规格速查

| 项目 | 值 |
|---|---|
| 样本总数 | 4850（train 3395 / valid 728 / test 727） |
| 文本特征 | (N, 50, 768) float32，定长无 mask |
| 音频特征 | (N, 500, 74) float32，零填充 + mask（**aligned 版本为 (N, 50, 74)**） |
| 视觉特征 | (N, 500, 35) float32，零填充 + mask（**aligned 版本为 (N, 50, 35)**） |
| 回归标签 | `label` ∈ [-3, 3] 连续值，原值不归一化 |
| 分类标签 | `cls_label` ∈ {0:Negative, 1:Neutral, 2:Positive} |
| 缓存位置 | `problem3/data/cache/`（unaligned）与 `data/cache_aligned/`（aligned，供 `ABL_ALIGNED` 消融，§23）；均已加入 `.gitignore`，不入库 |
| 专项测试集 | 附件 4（问题 3 用）：`data/test/{对齐版本,未对齐版本}/`，各 20 个无标签 pkl + 20 个原始 mp4；**附件 3（问题 2 用）已核实就位**：`problem2/data/test/{对齐版本,未对齐版本}/附件3_*.pkl`，各 30 条 |
| E0 主结果（test） | **赛题四项**：MAE 0.6348 / Corr 0.6639 / Acc3 0.6836 / F1_macro 0.6163；附注：MSE 0.7594 / F1_weighted 0.6699 / Acc2 0.8489 / F1_2 0.8825 |

## 附录 C：依据—文献对应表

阶段 1 各项设计决策的依据来源。**赛题原文为最高优先级依据**，MSA 文献用于佐证工程惯例。

| 设计决策 | 依据等级 | 来源 | 原文/证据 |
|---|---|---|---|
| 数据规格、样本规模、附件结构 | 赛题强制 | 赛题原文附件 2 说明与表 1、表 2 | 「包含对齐和非对齐各 4850 条样本」；表 1 给出两种版本的矩阵形状 |
| 三分类情感极性 `{Negative, Neutral, Positive}` | 赛题强制 | 赛题原文 + 第二问相关1 | 赛题：「annotation 列为情感极性的英文文字标签，取值：Negative、Neutral、Positive」；第二问相关1 表 2：「negative<0, neutral=0, and positive>0」 |
| 回归标签「0 仅属中性，不同时归入负向或正向」 | 赛题强制 | 赛题原文 | 「0仅属于中性，不同时归入负向或正向」 |
| 指标集合 MAE / Pearson（回归） | 赛题强制 | 赛题原文 + 01 综述 + 05_Zhu | 赛题：「回归任务（情感强度）采用平均绝对误差（MAE）、皮尔逊相关系数评价」 |
| 指标集合 Accuracy / F1（分类，三分类口径） | 赛题强制 | 赛题原文 + 01 综述 | 赛题：「分类任务（情感极性）采用准确率（Accuracy）、F1值评价」；01 综述给出 MSA 指标定义表（ACC / MAE / Corr 等） |
| **F1 在三分类下取 macro 平均** | 通用规范（赛题仅写「F1值」需择一） | —（由类别不平衡决定） | 中性类仅占 21.7%、逐类 F1 低至 0.3788，macro（三类等权）为 0.6163、weighted 为 0.6699、micro 恒等于 Accuracy 0.6836。选 macro 可避免少数类短板被多数类掩盖 |
| **剔除中性的 Acc2 / F1_2（附注口径）** | 文献惯例（非赛题要求） | 05_Zhu_2025 附录 B | 「The Acc-2 and F1 scores are reported in two forms, using the split marker "-/-": the first score represents negative/non-negative (including 0), and the second score represents negative/positive.」 |
| 使用 unaligned 特征、不做硬对齐 | 文献惯例 + 赛题允许 | 第二问相关2 + 赛题原文 | 「All experiments are conducted under the unaligned dataset setting.」；赛题：「选手可自行选择使用，但须在训练、验证和专项测试中保持同一版本」 |
| 零填充 + mask 处理无效帧 | 文献惯例 | 第二问相关2 | 「missing values in the visual and audio modalities are replaced with zeros」 |
| 动态门控融合（模态贡献度可解释） | 文献惯例 | MOSEI 原论文（CMU_MOSEI_Original_ACL2018） | 其核心贡献即「Interpretable Dynamic Fusion Graph」：按时间动态分配模态融合权重并可解释——方案 §2.3 门控融合与模态贡献度输出的直接思想来源 |
| 仅用 train 统计量做 z-score、仅统计有效帧 | 通用规范 | —（防信息泄漏的标准实践） | 无需引用 |
| `float64 → float32`、缓存机制、目录结构、依赖声明、忽略规则 | 通用工程规范 | — | 无需引用（阶段 0 全部属此类） |

> 说明：`problem3/reference/` 中 `01_Zhang_2024_...`、`05_Zhu_2025_...` 等文献的正文可检索性依赖 `pypdf`；部分 PDF 使用 CID 字体，标准库无法解析。
>
> **注（2026-09-26）**：本表覆盖的是阶段 1 的工程决策依据；**问题 3 可解释性方法论的文献依据另见 §17**（三层引用结构、本文结论 ↔ 文献对照表、可直接写入论文的段落建议、引用纪律、本地文献核对记录与 10 篇参考文献清单）。

## 附录 D：文档版本记录

| 版本 | 日期 | 变更内容 | 覆盖阶段 |
|---|---|---|---|
| v1.0 | 2026-09-24 | 首次编写：记录阶段 0、阶段 1 的实施内容与验证结论，登记 2 项遗留问题与 2 项接口偏差 | 阶段 0 / 阶段 1 |
| v1.1 | 2026-09-24 | 纳入赛题原文作为最高优先级依据：新增 1.4 节「赛题依据」、附录 C「依据—文献对应表」；新增 6.3 节记录 4 项赛题复核问题（E1 指标口径、E2 aligned 形状、E3 附件 3 缺失、E4 文献集不一致）；2.2 节补充 `pypdf`；修正 1.1 节指标口径表述 | 阶段 0 / 阶段 1 |
| v1.2 | 2026-09-24 | 新增阶段 2（27 项形状单测全过、参数量 1.65M、消融开关实测）与阶段 3（训练代码逐条核对、冒烟验证发现数据加载性能缺陷 P1）两章；遗留问题章节升为第 8 节并新增 D3/P1/P2；结论与附录同步更新 | 阶段 0–3 |
| v1.3 | 2026-09-24 | P1 修复并复验：`dataset.py` 一次性读入缓存数组成员并预生成 mask；`num_workers` 4→0（config.py 与 default.yaml 同步）；`train.py` 补 `.detach()` 修复梯度张量转 numpy 报错；复验结果 9 秒/epoch、loss 下降、valid MAE 0.6174、产物全部落盘；阶段 3 状态更新为完成 | 阶段 0–3 |
| v1.4 | 2026-09-24 | 新增 7.5 节「E0 正式训练结果与分析」：质量核对（早停/checkpoint/loss 形态一致性）、主结果（valid MAE 0.5913 / Corr 0.652 / Acc3 0.611）、收敛与过拟合分析、与 05_Zhu 文献量级对比（注明不可直接对标）、后续优先级建议；同步更新文档信息、结论摘要与第 9 节 | 阶段 0–3 + E0 |
| v1.5 | 2026-09-24 | 新增第 8 节「阶段 4：评测」：`evaluate.py` 实现要点、E0 test 结果（MAE 0.6348 / Corr 0.6639 / Acc3 0.6836，valid–test 对比表）、附件 4 预测（20 条、极性分布、双头分歧说明）、验证清单；遗留问题顺延为第 9 节、结论为第 10 节并同步更新交叉引用；附录 A 补评测命令 | 阶段 0–4 |
| v1.6 | 2026-09-25 | **E1 指标口径按赛题对齐并落地**：`metrics.py` 主口径改为三分类 `Acc3` + `F1_macro`，`Acc2` / `F1_2` 降为文献对照附注；`train.py` 日志与 `evaluate.py` leaderboard 列结构同步；修正 1.1 节指标描述、1.2/1.3 节范围与摘要（补阶段 4）、7.5 与 8.2 节主结果表、9.3 节 E1 标记已解决；新增 9.4 节 P3（选模 bf16 / 评测 fp32 口径不一致，已修并重训对齐）、P4（`loss_curve.png` 陈旧，已重生成）、P5（leaderboard 去重因 seed 类型比较失效，已修）；附录 B 补 E0 主结果 | 阶段 0–4 |
| v1.7 | 2026-09-25 | **指标严格对位赛题四项并区分主/附注**：1.1 节改为「分类 Accuracy+F1 / 回归 MAE+Pearson」四项对位表，明确 F1 取 **macro** 为主（`F1_weighted` 附注，`micro-F1` 恒等于 Accuracy 故不单列）与选择理由；`metrics.py` 新增 `F1_weighted` 并按主指标优先重排输出键序；`evaluate.py` leaderboard 列序调整为赛题四项在前、附注在后；重训 + 重跑评测使全部产物一致；8.2 节新增**逐类 F1 与混淆矩阵**（Neutral F1 仅 0.3788，为 macro 与 weighted 差异来源）；7.5/8.2 节主结果表拆为主指标与附注两表；9.3 节 E1、第 10 节结论、附录 B/C、文档信息表同步 | 阶段 0–4 |
| v1.8 | 2026-09-25 | **数据管线整改：D2 / E2 / P6 / P7 / P8 全部落地**。① D2 解决：实测证明 `label.xlsx` 的 `text` 与 pkl 的 `raw_text` 逐条 100% 相同（抽样 699 条零差异）、与三 split ids 100% 对齐，故原「阻塞阶段 5」定性过重；`meta.npz` 补写 `raw_text`，`MOSEIDataset.raw_texts` 接通。② E2 解决并**更正成因**：真实障碍是 `KeyError: 'audio_lengths'`（aligned 版本不含 length 字段），非原记录的「断言失败」；新增 `get_lengths()` 兼容、断言改动态校验、`meta.npz` 加 `seq_lens`、`dataset.py` 去硬编码，aligned 缓存已实际生成并验证。③ P6（`AUDIO_LEN` 未定义致 NameError）、P7（docstring 声称存 `raw_text` 但未实现）、P8（`num_workers` 注释过期）修复。④ 5.4 节缓存产物表改为分目录结构并补 raw_text/seq_lens 校验行；7.3 节 P1 修复描述更新为最终 `.npy` mmap 方案；附录 A/B、9.2/9.3/9.4/9.5 节、第 10 节结论、文档信息表同步。**全部重建后重跑评测，赛题四项指标完全不变** | 阶段 0–4 |
| v1.9 | 2026-09-25 | **新增两章 + 问题3专项三轮审查（仅针对问题3）**。① 新增**第 11 节「模型数学底层逻辑」**：符号与总体映射、预处理算子（含"为何必须掩码统计"的数学后果）、pre-LN 编码器与自注意力、跨模态注意力（post-LN 残差、注意力图定义、为何解释放在 cross 层）、masked_mean 池化与门控 softmax、双头与联合目标函数、AdamW/裁剪/BF16/早停、四项指标与 micro-F1 恒等证明、**可解释性输出的数学刻画**（模态贡献、主要参考模态、帧级重要度与帧→时间映射、证据集中度、决策阈值、文本侧 token 对齐口径风险）、复杂度与显存、公式↔代码逐条对照。② 新增**第 12 节「赛题问题3符合性三轮审查」**：第一轮 14 项条款逐条符合性（R1-1…R1-14）、第二轮 13 项数学校验（R2-1…R2-13）、第三轮提交物与论文 §4(1)–(5) 覆盖度（R3-1…R3-4）与处置优先级表。③ 实测新增证据（`best.pt` epoch 5，eval 模式）：门控行和 1.000000、注意力行和 1.000000、屏蔽位 0.0、注意力图形状 (4,4,50,500)、全 test 集 $\bar{\mathbf w}=(0.1916,0.2685,0.5400)$、主要模态计数 text 78 / audio 74 / vision 575、按类分组贡献、平均行熵 4.8018 nats（集中度 0.227）、**注意力头间标准差仅 7.1e-4（多头近同质，新缺陷 R2-5）**、`text.npy` 无全零 token 行。④ 新发现 R2-6（模态贡献度尺度不可比，判为 P0）并给出 LOMO 交叉验证方案；⑤ 修正 §1.4 赛题原文路径（当时判定"原引用路径不存在"，**该判断已于 v1.11 更正：路径其实有效**，详见 v1.11）；文档信息表、1.2 节范围与 1.3 节结论摘要同步（新增第 8/9 条） | 问题3 专项（第 11/12 节） |
| v1.10 | 2026-09-25 | **L1/L2 收尾**：① L2 修复——`train.py` 新增 `--epochs` / `--batch-size` / `--lr` 命令行覆盖，带覆盖时产物目录自动加 `_ovr` 后缀（防冒烟跑覆盖正式 checkpoint），实测 `--epochs 1` 冒烟 7.1 秒/epoch、产物隔离正确；② L1 决议接受现状（train.py 内联计时已满足需求）；③ 回归验证：数据管线整改（v1.8）后以当前 `MOSEIDataset`（mmap 版）重跑 `evaluate.py`，赛题四项主指标与 v1.7 记录**逐位一致**（MAE 0.6348 / Corr 0.6639 / Acc3 0.6836 / F1_macro 0.6163），leaderboard 保持 1 行无重复；④ 9.1 节 L1/L2 行更新 | 阶段 0–4 |
| v1.11 | 2026-09-25 | **事实复核与双文档同步（承接 v1.9/v1.10）**。① **更正两项误判**（根因：`problem3/reference/`、`problem2/data/`、`problem3/data/` 均在 `.gitignore` 中，常规目录列举不可见）：**E3**——附件 3 实际已就位，位于 `problem2/data/test/{对齐版本,未对齐版本}/附件3_*.pkl`，两版各 30 条，"未就位"判定撤销、问题 2 提交流程风险解除；**R3-1**——赛题原文引用路径本来就是对的，实测另发现根目录存在 MD5 完全一致的重复副本，性质由"缺陷"降级为"冗余"。② 第 10 节结论第 9 条风险清单按**问题 3 优先**重排（P0：`explain.py`、R2-6；P1：帧→时间映射、valid 可视化与归因、解释卡），并写入"核验数据就位须直查文件系统"的方法论教训；1.3 节摘要第 7 条、7.2 节命令行参数行、12.3(1) 附件 3 行同步。③ **`problem3/方案设计.md` 同步至 v1.2**：§1.4 环境回填实测版本与 `num_workers=0`、§2.2 补 `average_attn_weights`/post-LN/多头同质、**§2.3 新增两条 `w` 语义约束**、§2.5 产物路径与附件 4 解释 CSV、§3 目录树补全、§4.3 `num_workers` 4→0、**§5 删除两处被实测推翻的预期**、§6 缓存放 `.npy` 与头平均、§7 阶段 5 扩为 8 条硬约束并新增阶段 5+ 与 2 条可信度风险；方案文档另新增 §8 审查摘要与 §9 版本记录 | 问题3 专项（第 11/12 节）+ 方案同步 |
| v1.12 | 2026-09-25 | **实现阶段 5（`explain.py`）并产出附件 4 预测与解释 CSV**。① 代码：新增 [explain.py](../problem3/experiments/baseline_cross_attn/explain.py)（≈430 行，CLI 同构 `--config/--checkpoint/--split`），实现模态贡献、主要参考模态、关键证据定位、可信度自检与全部产物落盘；`probe_duration_sec()` 以纯 Python 解析 mp4 的 `moov/mvhd` 获取时长（无新依赖）。② 产物：`predictions_with_explanation.csv`（20×28 列，附件 4）、`explanations/modality_contribution.csv`（727 行）、`figures/modality_contribution.png`、`figures/case_*.png`（5 张）、`logs/explain.log`。③ **关键实测发现（更正此前判据）**：cross-attention 在有效帧上**近乎均匀**——**原 R2-13 用 $\log500$ 作集中度分母得到 $0.227$ 属口径失真**，正确分母应为逐样本有效帧数 $\log l_m$，更正后 $\text{Conc}=0.0360$（test）/ $0.017$（附件4 a→t）/ $0.012$（v→t），Top-5 帧质量仅为均匀基线的约 1.6 倍，且 token 聚合 mean→max 无改善（$0.0048$）；**故 attention 不作定位依据**，改以输入×梯度显著度为主证据（其集中度亦仅弱到中等，已如实披露）。④ 文档：新增 §12.5 阶段 5 交付物清单；11.9.3 重写（主证据=显著度、备查=注意力、分母口径更正）；11.9.5 实测表更新（新增注意力集中度"未通过"、显著度集中度、时间映射覆盖 20/20、CSV 列齐备）；R1-2/3/4/5/7/8/9 判为满足、R2-13 改判未通过并说明绕过方案、12.3/12.4、9.5 阶段 5 行、1.2/1.3、第 10 节第 9 条、文档信息表、附录 A（explain 命令）、11.11（explain 三行）全部同步；`problem3/方案设计.md` 同步至 v1.3 | 阶段 5 + 问题3 专项 |
| v1.13 | 2026-09-26 | **可解释性文献依据成章 + §13–§16 版本登记补录（仅文档改动，`problem3/` 代码与产物零改动）**。① **补录版本登记**：Phase B（第 13 节，valid 专项分析与误差归因）、C1（第 14 节，扰动式模态归因与 gate 一致性诊断）、C2（第 15 节，IG + completeness，含求积规则误差诊断与中点法选择）、C3（第 16 节，Top-vs-Random deletion，IG 定位降级为辅助线索）四章均于 2026-09-25 执行并成文，此前未写入本表，本次统一补录。② **新增第 17 节「可解释性文献依据与论文写作素材」**：建立三层引用结构（多模态情感解释背景 → 模态级贡献解释 → 局部证据与忠实性验证）；给出 10 篇文献的引用锚点表（§17.1）、本文 6 条实测结论 ↔ 文献支撑对照表（§17.2）、4 段可直接写入论文的段落建议（§17.3）、6 条引用纪律（§17.4）、本地文献核对记录（§17.5）与参考文献清单（§17.6）。③ **本地文献原文核对**：用 `pypdf 6.19.0`（conda `multimodal`）对本地就位的 4 篇抽取正文逐条核对——Zhang 2024（*ESWA* 237:121692，"global and local interpretation methods" 列为 Open issue）、Zadeh 2018（ACL pp. 2236–2246，DFG "easily interpretable through ... efficacies"）、Fang 2025（EMOE，router network "assesses the importance of each modality" 且需 router entropy loss "address modality dominance"）、Wan 2026（ACL pp. 43472–43489，缺 source attribution 则 "difficult to verify"）；另 6 篇（DIME / IG / Jain & Wallace / Adebayo / RISE / Yeh）本地 PDF 未就位，已标注"须补入后复核"并限定为无页码通用引用。④ **第 11.9、11.9.1、11.9.3(b)、14.1、15.1、16.1、16.3 插入「文献依据」锚点**，把 DFG 的动机、DIME 的 unimodal/multimodal 区分、EMOE 的路由主导证据、IG 三公理与 completeness 的解释边界、attention 降级的方法论出处、deletion 评价协议（RISE / Yeh / Adebayo）与"保留候选区间"的可追溯性依据（Wan 2026 + 赛题）逐条落到具体段落。⑤ 同步文档信息表「覆盖阶段 / 编写日期」、§1.2 范围说明、附录 C 交叉引用 | 问题3 专项（第 11.9/13/14/15/16/17 节）|
| v1.14 | 2026-09-26 | **状态同步 + 第 16 节 C3v2 改版登记（仅文档改动）**。① **登记第 16 节改版**：C3 由 v1 协议（窗口误建在 padded 长度 500 上，单窗实占有效序列 18.5%~30.1%、Random 可抽到 padding 窗口）修正为 **v2 等预算协议**（窗口 ⊆ $[0,L_{\mathrm{eff}})$、Top/Random 同数量同长度、bootstrap 95% CI、排除 `short_sequence`），v1 产物重命名归档 `*_padded_length_invalid.*` 并标 `deprecated`；该改版于当日 02:14 落盘，本次补登记。② **按 Phase A–C3 实测结论同步全文状态**（核验方式：`outputs/` 产物清单 + CSV 表头实测 + 各 summary JSON + 文件 mtime + `git log` 时间线，三轮交叉核对）——§1.3#9、§9.3 引言（E2–E4 待处置 → 仅 E4）、§9.5（阶段 5 列改双口径 + 新增「阶段 5+ 可解释性整改」行）、§10#9、§11.1（$\mathcal E$ 术语更正）、§11.9.2（主要参考模态改 attribution 口径）、§11.9.3(a)（主证据升级 IG）、§11.9.4（"阶段 5 可选增强项"→Phase F 未执行）、§11.9.5（28/33 列双口径 + IG lift 指针）、§12.1（R1-3/4/5 证据补充；R1-10 改已满足；结论 11/14→**13/14**）、§12.2（R2-6 改判"已处置"、R2-13 补后续处置、第二轮结论）、§12.3（附件 4 双口径；覆盖度 (5) 改"已齐"；R3-3）、§12.4（P0 R2-6 与 P1 valid 行改已闭环、P2 occlusion/IG 行改已完成、总判定重写）、§12.5（`explain.py` ≈430→**634 行**、产物表双口径）、§15.4/§15.5（"C3 待补缺口"改已完成并写入 v2 结论）、§17.2/§17.3(4)（删除检验数字改为 C3v2 口径）、附录 A（补 `analyze_valid.py` / `verify_baseline.py` / `run_attribution.py` 命令）。③ 核验中确认**仍然正确、未作改动**者：§13 全部数字（valid 指标/逐类/混淆矩阵/相关系数）、§14 全部数字（agreement/$\kappa$/Spearman/均值贡献/主模态计数）、§15 全部数字（completeness/警告数/Top5Lift）、E0 四项主指标、Phase A 逐位一致（$\max\|\Delta\|=0$） | 问题3 专项（第 1/9/10/11/12/15/16/17 节 + 附录 A/D）|
| v1.15 | 2026-09-26 | **Phase T1–T3 与 Phase D/D-L 成章 + 全文状态同步（承接 v1.14）**。① **新增第 19 节「文本局部证据链 T1–T3 与附件 4 最终解释产物」**：T1 前置两项只读验收（全量 re-tokenization 4870/4870 精确、全 50 位置重编码`max\|Δ\|`=5.29e-5）、T1 word/phrase 删除重编码方法、T2 防循环的跨算子验证设计（选择=deletion、评价=mean-replacement，枚举匹配池、经验秩尾分数、$K\ge19$ 分辨率）、valid→test 复现结果、状态字段四元语义（direction / status / confidence / resolution）、T3 附件 4 应用、Phase D 附件 4 最终产物（20×115 宽表 + 40 行长表 + 20 张解释卡，**列数在 v1.16/v1.17 两次扩充**）、**Phase D-L 音频/视觉直接局部时序定位**（窗口参考替换 argmax → 秒 / keyframe，80 行，ok 76 / short 4）。② **新增第 20 节「图表清单与逐图解读」**：全部 5 张有结论意义的图（训练曲线 / 全局 routing weight / 样本解释卡图 / valid 混淆矩阵 / valid 误差四联图）逐图给出布局、坐标轴、读法、结论、局限与论文引用建议，并明确排除 2 项非结论性产物（smoke_test、default_ovr）。③ **修正被新实验推翻的旧事实**：§11.9.3(d) 由"文本 token 无法严格还原原始片段、故以音/视为主证据"更正为"T0/T1 已建立 `raw phrase ↔ char span ↔ token span` 严格回溯"，并保留历史处置记录；§9.2 D2 的"帧→绝对时间换算待解决"标记为已由 Phase D-L 解决。④ **全文状态同步**：文档信息（覆盖阶段补 §19/§20、阶段状态改为 Phase D 完成）、§1.3（新增第 10 条文本证据链闭环）、§9.5（阶段 5 列补 `explain_fix_v2`、新增「阶段 5++ 文本证据链与附件 4 最终产物」行）、§10#9（风险清单重排 + 新增第 3 条方法论教训"数值实现正确 ≠ 证据强度"）、§11.9.5（列齐备行改 115 列，v1.16 再更新为 125 列）、§12.1（R1-4 改三选一→三者齐备并给出证据分级；R1-5 改最终交付列数（v1.16/v1.17 两次扩充）；R1-7 改 20 张解释卡；第一轮结论改 Phase T/D 口径）、§12.3（附件 4 行、覆盖度 (2)(3)、R3-3 全部改最终版）、§12.4（新增 2 条 P0 已完成行、总判定重写并删除"Phase D 待办"）。⑤ **Phase D-L 第 2 项接口修正**：新增 `primary_evidence_direction_{cls,reg}`（supportive / suppressive / near_zero，阈值 $\varepsilon=10^{-3}$ 固定不调参），避免负 margin drop 的最优窗口被误读为"支持性关键证据"；附件 4 实测 cls 方向 `{supportive:19, suppressive:1}`（样本 02 即 suppressive：删除该 Vision 窗口后原预测类 margin 反而上升）、reg 全为 `not_applicable`。⑥ **Phase D 展示层措辞修正**：`explain.py` 图例 `evidence segment`→`candidate segment (auxiliary localization)`、总标题补 `main routing modality` 与 `[routing weight ≠ modality contribution]`，重导出至 `explain_fix_v2/` 并与 v1 的 CSV 逐行比对一致（仅展示层差异）。⑦ **joint 公式措辞更正**：由"在 valid 上校验 joint 公式"改为"在 valid 上做**实现 sanity check** 并**冻结预定义等权聚合公式**"（报告层 summary operator，valid 上的模态占比不构成 1/2:1/2 最优性证明） | 问题3 专项（第 1/9/10/11.9/12/19/20 节 + 附录 D）|
| v1.16 | 2026-09-26 | **Phase D-L 选择规则修正 + 模态级方向字段补齐（审阅第 3 轮反馈）**。① **修正分类 D-L 的窗口选择 bug**：旧实现一律 `argmax signed`，在"该模态不存在支持性窗口"（$\max_j d_j<0$）时会选中抑制作用**最弱**（最接近 0）的窗口；新规则分三段——存在 $d_j>+\varepsilon$ 取最大者（`supportive_top`）、否则存在 $d_j<-\varepsilon$ 取**最负者**（`suppressive_fallback`，最强反证线索）、全近 0 取 $\arg\max\|d_j\|$（`near_zero`）；回归为 `magnitude_top`；新增 `selection_mode` 字段。实测影响：样本 02 分类窗口由 frame 18-20（$-0.004512$，最弱抑制）更正为 frame 30-32（$-0.011458$，最强抑制）；80 行中 `{magnitude_top:38, supportive_top:33, suppressive_fallback:5, short:4}`，分类主证据中 3 条走 `supportive_top`、1 条走 `suppressive_fallback`。② **补齐 C1 模态级 signed 方向**：宽表新增 `delta_reg_{text,audio,vision}` / `delta_cls_{text,audio,vision}`（列数 115→**123**），长表新增 `delta_{text,audio,vision}`，解释卡 Contribution 区改为 "$C_m$ + $\Delta_m$" 成对展示——**满足 §14.4「幅度与方向必须成对出现」红线**；样本 02 分类 Vision $C=0.6527$（最大）而 $\Delta=-0.8814$（负向），与局部 suppressive 判定相互印证。③ **新增候选窗口级明细** `local_occlusion_windows_attach4.csv`（1614 行）供独立复算 $\arg\max_j O_j$；实测 76/76 条 Top 复算零不一致。④ **解释卡名词速查修正**：`faithfulness gain > 0 才说明定位有效` → "gain>0 仅表示 Top 窗口影响高于匹配随机窗口平均，不等于已获强 faithfulness，须结合 CI/样本状态/跨算子综合判断"。⑤ 同步 §19.9/§19.10/§19.11（新增红线 8/9）、文档信息与 §1.3/§9.5/§11.9.5/§12.1/§12.3/§12.4 的列数（115→123） | 问题3 专项（第 1/9/10/11.9/12/19 节 + 附录 D）|
| v1.17 | 2026-09-26 | **补齐赛题 §4(3) 直接对位图 + 角色/置信解耦 + 数据纪律成文（审阅第 4 轮反馈）**。① **新增图 6「主要参考模态内局部片段重要性分布」**（[plot_primary_local_importance.py](../problem3/experiments/baseline_cross_attn/plot_primary_local_importance.py)，3 张 PNG）：改用**最终 primary evidence 方法**的原始逐候选结果作图（文本侧 x=lexical word 位置、y=删除效应、星标高亮 Top phrase；音视侧 x=窗口中心时间、y=局部扰动效应、星标高亮 selected window、Vision 标 keyframe），与赛题「main modality → 局部重要性分布 → 关键证据」一一对应，取代/补充此前已降级为 auxiliary 的 gradient×input 图；新增 §20.7 逐图解读与 §20.1 清单行。② **角色与置信解耦**：`localization_role_*` → `evidence_role_*`（恒 `primary_candidate`）+ `evidence_confidence_*`（文本取 T2 跨算子置信 / 音视恒 `auxiliary`），避免"既是主证据又是辅助线索"的口径冲突；宽表列数 123→**125**、长表 41→**42**；实测 `evidence_role` 全为 `primary_candidate`、`evidence_confidence` = cls `{weak:16, auxiliary:4}` / reg `{weak:14, auxiliary:6}`。③ **新增 §19.12「数据使用纪律与后续阶段边界」**：记录 train→valid→test→附件 4 的执行链、Phase D-L 选择规则修正属"实现语义 bug 修复"而非附件 4 调参的三条依据、**自此冻结"不再根据附件 4 修改方法"**、BERT 使用边界（仅围绕赛题已有文本接口，不引入外部监督），以及 **Phase E 只做 valid audit、按预冻结判据决定是否启动 $E_{\text{textmask}}$ 重训**的规模控制。④ 修正 §19.10 样本 02 时间坐标笔误（1.2-1.28 s → **2.220-2.368 s / keyframe 2.294 s**）。⑤ 同步 §19.9 字段表（新增角色/置信与选择模式行）、§19.13 命令、文档信息与 §1.3/§9.5/§11.9.5/§12.1/§12.3/§12.4 的列数（123→125） | 问题3 专项（第 1/9/10/11.9/12/19/20 节 + 附录 D）|
| v1.18 | 2026-09-26 | **Phase E 执行并成章 + 图 6 标题排版修正（承 Phase D FINAL PASS）**。① **图 6 排版**：`plot_primary_local_importance.py` 三张图标题改两行（`Local importance in main modality (illustrative case)` + `ID/target/modality`），`mode=` / `direction=` 移入图内右上角 textbox，消除右侧截断；图注口径统一为「illustrative case（典型案例）」，不宣称代表总体统计规律。② **新增第 21 节「Phase E：Text Mask Audit 与条件实验 E_textmask」**：21.1 背景（E0 文本分支 `valid_masks["text"]=None`、编码器无 `key_padding_mask`、`z_text` 对 50 位置含 PAD 无掩码平均）、21.2 **运行前冻结判据**（5 条件 A0–A4 + Tier-1/2/3 阈值 + A3/A4「不得当作 E0 修正性能」纪律）、21.3 审计结果（valid 728：A1 `pad_zero` Tier-3 ΔMAE +0.0304 / ΔCorr −0.0564 / 一致率 88.05%，A2 `pad_mean` Tier-3 ΔMAE +0.0262 / 一致率 82.42%，A3 `masked_pool` **Tier-1** median\|Δpred\|=0.0032，A4 `mask_all` Tier-3）、21.4 **机制解读**（泄漏不在池化而在编码器自注意力：A3 只切断「PAD 自身表示」无效、A1/A2 扰动输入有效 → 传导路径是 PAD 作为可关注 key 污染有效行表示）、21.5 E_textmask 实现与 **E0 无扰证明**、21.6 重训对比、21.7 结论、21.8 命令。③ **实现**：`ModelConfig` 新增 `use_text_mask`（默认 `False`）；开启时 `M_t` 用在**恰好三处**——(1) 文本自注意力 `src_key_padding_mask=~M_t`；(2) 文本支路 masked pooling $z_{\text{text}}=\sum_j M_{tj}H_{tj}/\sum_j M_{tj}$；(3) **文本 query 的跨模态支路 masked pooling**（$H^{t\leftarrow m}$ 沿 text query 维归约，PAD query 不应继续参与平均）；默认关闭时 `masked_mean(h,None) ≡ h.mean(dim=1)` → E0 no-op；新增 `make_text_mask.py` 从 T0 已提取的 `text_bert[:,1,:]` 物化 `data/cache/{split}/text_mask.npy`（只新增该文件）；`MOSEIDataset` / `load_unlabeled_sample` 补 `text_mask`；`train.py` / `evaluate.py` 透传并加「开了 mask 但缺 mask 文件即报错」的静默退化防护；新增 `configs/textmask.yaml`（头部冻结判据，**未修改 `default.yaml`**）。④ **实测结论**：`verify_baseline.py --compare-frozen` → pred/cls_logits **逐位 exact（max\|Δ\|=0）**、Phase A 回归 PASS（改动对 E0 严格 no-op）；E_textmask 重训（同 seed 42 / 同超参 / 唯一变量，best 亦为 epoch 5）valid MAE **0.5888**（E0 0.5913，−0.0024）但 Corr/Acc3/F1_macro 略降、test 四项基本持平（MAE −0.0005，其余略降）→ 阶段定位：**对已冻结 E0 的事后接口审计（非第二轮模型选择）**，G1/G2 为「可比性闸门」，结论 = 该接口问题**未造成实质性能损失** → **Final Model 维持 E0**（由"E0 是 Phase E 开始前已冻结的官方模型"这一事实决定，**非**"test 没更好所以不换"；test 仅作 confirmatory evidence），其全部冻结产物不变。⑤ **Attachment 4 口径修正**：`evaluate.py` 会同时运行 test 与附件 4，本轮在独立目录 `outputs/textmask/` 中**自动生成过**一份附件 4 无标签推理；准确表述为"**附件 4 无标签结果从未用于模型选择、阈值选择、方法修改或结论优化；Phase D 冻结的 E0 官方附件 4 交付物未被覆盖或修改**"——须区分「对附件 4 运行一次无标签 inference」（不构成泄漏）与「用附件 4 调参/选模」（违反纪律），本阶段只发生前者。⑥ **G1/G2 命名更正（审阅第 5 轮反馈）**：早期措辞「替换闸门」→「重训触发 / 可比性闸门」；**数值判据、执行顺序与实测结果均未改动**（`configs/textmask.yaml` 头部已补命名澄清）。⑦ 同步文档信息（覆盖阶段 + 第 21 节、阶段状态改写、编写日期）、§1.3#11、§9.5 Phase E 行、附录 D 本节 | 问题3 专项（第 1/9/10/11.9/12/19/20/21 节 + 附录 D）|
| v1.19 | 2026-09-26 | **Phase F-A 执行并成章（Neutral 决策边界审计）+ 三处 Phase E 口径修正（审阅第 5/6 轮反馈）**。① **新增第 22 节「Phase F-A：Neutral 决策边界审计」**：22.1 定位与**运行前冻结接口**（$b\in[-2,2]$ step 0.02 共 201 点；目标 max valid $F1_{macro}$；tie-break `max F1 → min|b| → min b`，并列判据 $10^{-12}$；boundary rule $|b^*|\ge1.98$；G1 $\Delta F1_{macro}\ge+0.005$（**engineering effect-size gate**）、G2 $\Delta Acc3\ge-0.01$、G3 $\Delta F1_{Neu}>0$；三者全过方为 `candidate_for_adoption`）；22.2 **Step 0 abort 自检**（类别索引与 `evaluate.py` 交叉核对、$b=0$ 逐样本复现原 argmax、Acc3/F1_macro/逐类 F1/**混淆矩阵**与 Phase B 基准比对，不符即 `exit(3)`；另加中性单调性 sanity）；22.3 结果（$b^*=+0.66$：valid $F1_{macro}$ 0.570517→0.587728（$+0.017211$）、$F1_{Neu}$ 0.357367→0.463252（$+0.105885$）、但 $Acc3$ 0.612637→0.597527（$-0.015110$）→ G1/G3 过、**G2 未过 → `keep_argmax`**；`boundary_hit=False`；改判 130 条全为"→Neutral"：Neg→Neu 41、Pos→Neu 89）；22.4 **稳健性复核**（用已冻结曲线证明**全网格 G1 与 G2 互斥**：$\Delta F1\ge+0.005$ 至少要付 $\Delta Acc3\le-0.0151$；$\Delta Acc3\ge-0.01$ 时 $\Delta F1$ 上限仅 $+0.003396$）；22.5 **冻结结论**（*"Neutral bias 在 validation 上未达到预注册采纳条件，因此保留原始 argmax 决策规则，不进入 test confirmation，不调整 Attachment4 极性输出"* —— 该结论在任何 biased test 结果被读取之前得出）；22.6 诊断价值与论文措辞（限定"提示/表明"，不外推特征机制）；22.7 影响面（若进入 F-B 须完整重跑 classification explanation chain 而非只改 `cls_pred`，并重建 Phase D 汇总）；22.8 命令。② **Phase E 三处口径修正**：(a) G1/G2 由"替换闸门"更正为**「重训触发 / 可比性闸门」**（不决定官方模型去留；E0 由事前冻结保留），`configs/textmask.yaml` 头部加命名澄清、§19.12 加"执行后更正"块；(b) 删除"附件 4 未触碰"笼统表述，改为**"附件 4 无标签结果从未用于模型选择/阈值选择/方法修改/结论优化；Phase D 冻结的 E0 官方附件 4 交付物未被覆盖或修改"**，并区分"运行一次无标签 inference"与"用附件 4 调参"；(c) §21.5 把 E_textmask 的 mask 语义**逐处列明为恰好三处**（文本自注意力 KPM / 文本支路 masked pooling / **文本 query 的跨模态支路 masked pooling**）；§21.4 补 A3 的 diagnostic 定位与可入论文表述。③ 同步文档信息（覆盖阶段 + 第 22 节、阶段状态、编写日期）、§1.3#12、§9.5 Phase F-A 行、附录 D 本节。④ **纪律**：Phase F-A 只用 valid（728），**未读取 test 与附件 4**；`outputs/default/`、`outputs/explain_phaseD/`、`outputs/attribution_v1/`、`outputs/text_evidence_v1/` 零改动 | 问题3 专项（第 1/9/10/11.9/12/19/20/21/22 节 + 附录 D）|
| v1.20 | 2026-09-26 | **Phase G-A 执行并成章（Stage-6 性能消融，BASE + 6 臂）+ 两处措辞更正（审阅第 6 轮反馈）**。① **新增第 23 节「Phase G-A：Stage-6 性能消融」**：23.1 **命名统一**——消融臂改用语义 ID `ABL_*`，并给出与「执行方案 §20 旧号」「报告/代码旧号」的**三方映射表**，彻底消除项目内三套 "E 编号"（赛题复核问题 E1–E4 / 旧消融开关 E1–E5 / 执行方案 E1–E7）的冲突；同时写明**结构后果**：`ABL_TEXT` 的 `use_cross=True` 但 `cross_kv=[]` → cross-attention 分支集合为空，`ABL_AUDIO`/`ABL_VISION` 因缺文本锚点 → `use_cross=False`。23.2 **Step 0 双自检**（0a harness 口径复现冻结 E0，max\|Δ\|=3.62e-07；0b aligned↔unaligned 三 split 的 **ids+回归标签+分类标签逐位置 exact**，任一不符即 ABORT）。23.3 结果表（valid+test 各 5 项指标 + Δ）。23.4 逐臂解读。23.5 可入论文的结论段落。23.6 纪律（汇总前后对 3 个冻结产物做 SHA256，实测未变）。23.7 命令。② **核心结论**：音/视单模态塌陷（test F1_macro 0.316/0.263、Neutral F1≈0）；**`ABL_TEXT` 在 valid MAE 上反而最优（0.5873 < 0.5913）但 test 明显更差（0.6531 vs 0.6348）、test F1_macro 低 3.31pp → 三模态价值主要体现在 test 泛化而非 valid 拟合**；`ABL_MEAN` ≈ `ABL_BASE`（门控收益有限，与 C1「$w$ 不宜作贡献度」自洽）；`ABL_NOCROSS` 回归变差（test MAE +0.0136）而**分类略好**（test F1_macro +0.0049、F1_Neutral +0.0225）→ cross-attention 主要服务强度回归；`ABL_ALIGNED` 略差于 unaligned。③ **新增图 8**（`outputs/ablation/ablation_performance.png`）并写入 §20.1 清单、§20.8 结论对应表与**新增 §20.10 逐图解读**（含"`ABL_TEXT` valid 领先 / test 落后的错位必须同时说明"的引用红线）。④ **两处措辞更正**：(a) §22.6 论文措辞——**不得**写成"宏 F1 没改善"（$\Delta F1_{macro}=+0.0172$、$\Delta F1_{Neutral}=+0.1059$ 均为明确改善），改为"**全局标量偏置能提高 Neutral 与宏 F1，但伴随超出预注册容忍度的准确率损失，网格内不存在同时满足两项采纳条件的偏置**"＝`global scalar boundary shift is insufficient for a Pareto-acceptable improvement`；并明确**不得**推出"Neutral 问题一定不是决策边界问题"（数据表明决策边界确有成分），连带更新 §1.3#12、§11.9.4、§13.2、§13.5；(b) `configs/textmask.yaml` 注释——"若 G1/G2 不通过"**不得**推断 E0 的 no-mask 接口造成性能损失，改为"记录 masked variant 未通过可比性闸门"。⑤ **范围控制**：LOMO 臂、`ABL_GATENORM`、**G-B 解释消融**全部 deferred。⑥ 新增 `configs/ablation_{text,audio,vision,mean,nocross,aligned}.yaml`（每臂含冻结协议头部）与 `run_ablation.py`。⑦ 同步文档信息（覆盖阶段 + 第 23 节、阶段状态、编写日期）、§1.3#13、§9.5（阶段 6 行改已完成）、§12.4 总判定 | 问题3 专项（第 1/9/10/11.9/12/19/20/21/22/23 节 + 附录 D）|
| v1.21 | 2026-09-26 | **Phase G-A 收口：只读 sanity audit 成章 + 四处口径/措辞校正（审阅第 7 轮反馈）**。① **新增 §23.7「只读 sanity audit」**（[audit_ablation_sanity.py](../problem3/experiments/baseline_cross_attn/audit_ablation_sanity.py) → `ablation_sanity.json` + `ablation_selection_conflict.csv`；**不重训、`best.pt` 不变、不碰附件 4**）。(A) 数据管线正常：音频/视觉**有效帧**非零率 1.0、有效帧全零行 0、填充帧 `max\|v\|` 恒为 **0.0**、train 逐维方差≈**1.000**（z-score 基于 train 有效帧）→ 排除"输入全零/梯度断裂"类实现问题。(B) 预测塌陷确认：`ABL_AUDIO`/`ABL_VISION` 的 test 预测 **88.3% / 93.7% 为 Positive**（真值 49.8%），Neutral 仅 **0.28% / 0.96%** → 弱单模态信号 + 快速过拟合（train Corr 上升而 valid 不跟随），**非实现错误**。(C) **选模冲突诊断：7/7 个臂的「MAE-best epoch」与「valid-F1-best epoch」均不重合**（`ABL_VISION` 的 valid F1 本可再高 **8.81pp**、`ABL_AUDIO` +6.40pp），揭示 `multi-task training + single-task checkpoint selection` 的真实设计限制；本轮**不据此改选 checkpoint**（避免 post-hoc 改规则），论文须披露。综合判定：**未发现实现错误，这是数据与架构共同导致的 text-dominant 结构**。② **`ABL_ALIGNED` 方法学更正**：参数量 1.5381 M 比 `ABL_BASE` 少 **0.1152 M** $=2\times(500-50)\times128$（可学习位置编码随 `audio_len`/`vision_len` 500→50 缩小），故其**同时**改变输入时序与位置编码参数规模 → 正确定位为 **`aligned-input system variant`（系统级对照）**，不能写成"只改变时序对齐方式"，也不能据此断言"时序对齐本身无效"；严格单变量控制臂（aligned 数据 + 位置编码仍保留 500）**本轮不做**（§23.1、§20.10）。③ **措辞校正三处**：(a) gated fusion → 定位为**自适应融合机制，而非核心性能创新**，论文**不得**写"动态门控显著提升性能"（§23.4#3）；(b) `ABL_NOCROSS` → 改为 **"cross-attention 的回归收益比较稳定、分类收益不稳定"**（test 略好但 valid 略差），**不得**写"cross-attention 对分类有害"（§23.4#4）；(c) §23.5 结论段落按本轮定稿改写，并列出**不得出现的三类表述**。④ 同步 §1.3#13（补 A/B/C 结论与系统级对照口径）、§9.5 Phase G-A 行、§20.10 图 8 引用红线（新增两条局限：分类柱=MAE-best checkpoint 的分类表现、`ABL_ALIGNED` 非纯输入对照）、§23.6 增补"选模口径限制须披露"、§23.8 命令、附录 D 本节 | 问题3 专项（第 1/9/10/11.9/12/19/20/21/22/23 节 + 附录 D）|
| v1.22 | 2026-09-26 | **文档范围一致性修正（审阅第 8 轮反馈；纯文档、无实验改动）**。报告的 §1.2 仍保留早期范围表述——"本报告记录**阶段 0 至阶段 4**……"与"**阶段 6（消融）不在本报告范围内**"——在 §23 已成文后已与后文直接矛盾。① §1.2 首段改为"**初版覆盖阶段 0–5**（§4–§8 记录阶段 0–4，阶段 5 见 §12.5），后续已增补 Phase A–G 的专项整改、可解释性验证与消融实验；当前完整范围见"文档信息"表与第 13–23 节"，并**删除"阶段 6（消融）不在本报告范围内"**，改写为"阶段 6 消融已于 2026-09-26 完成并纳入本报告（§23，Phase G-A）"。② §1.2 的"可解释性整改与论文素材"段补一句**第 18–23 节的范围指认**（T0 / T1–T3+D-L / E / F-A / G-A 及只读 sanity audit），并声明**第 21–23 节均为对照/审计性质、不改变 E0 官方模型与冻结产物**。③ §7 收尾建议第 3 条由"**执行消融（阶段 6）**：E1–E5……尽快形成完整 leaderboard"改为**已完成**（Phase G-A，§23）并标注 LOMO 臂 / gate-norm / G-B 为 deferred。④ §1.3#7 遗留问题由"原未完成项仅剩阶段 6 消融与可选阶段"改为"**阶段 6 消融已完成（§23），原可选阶段亦已完成 Phase F-A 与 Phase E**"。⑤ 全表复核后确认无其它过期范围表述（`不在本报告范围` 等关键词已清零） | 问题3 专项（第 1/7/9/19/20/21/22/23 节 + 附录 D）|
| v1.23 | 2026-09-26 | **论文最终收口四项（审阅第 9 轮指令；纯文档 + 图表导出，无新实验、无模型改动）**。① **论文图表统一导出**：新增 [export_paper_figures.py](../problem3/experiments/baseline_cross_attn/export_paper_figures.py)，把图 1–8 以统一 rcParams（`font.size=9` / `axes.titlesize=10` / `legend.fontsize=8`）与 **300 dpi** 重新导出至新建目录 `outputs/paper_figures/`（命名 `fig1_training_curve.png` … `fig8_ablation.png`；图 3 为最终版解释卡**原图复制**、图 6 为 3 张子图）；逐图溯源与红线校验写入 `paper_figures_manifest.json`。**红线实测全过**：图 2 仅 routing weight 语义（无 "modality contribution"）、图 6 保留 `(illustrative case)`、图 7 标 `valid-only` + `keep_argmax`、图 8 加 `classification bars = metrics of the MAE-best checkpoint` 脚注、无中文缺字形（Microsoft YaHei）；脚本内置 21 个冻结源 sha256 前后自检（全部 `unchanged`），**零写入既有 outputs**，且两次运行结果字节一致（幂等）。§20.1 补"论文用统一导出"段。② **新增 [docs/problem3_论文正文素材.md](../docs/problem3_论文正文素材.md)**：按论文小节组织的**可直接粘贴**正文素材（摘要要点 / 问题分析 / 数据与预处理 / 模型方法 / 训练设置 / 指标口径 / 主结果 / 误差归因 / 消融 / 可解释性 / 局限性），每节附"溯源"指针与图表引用位置，并给出提交前**三条措辞红线**与图表引用位置总表（含"引用时必须同时说明"列）。③ **新增 [docs/problem3_提交物清单与风险.md](../docs/problem3_提交物清单与风险.md)**：对照赛题「附件提交要求」逐项核对（全部齐备）；**体积实测**——建议提交包 **11.73 MB**（限额 50 MB），而 `problem3/experiments/` 单目录即 **80.0 MB**（含 `outputs/`），根目录审阅 ZIP **22.40 MB**，二者**均不得**计入附件（风险 R-1/R-2）；身份信息扫描：附件 4 CSV / 40 行长表 / 20 张解释卡 / 论文素材稿 **0 命中**（R-3 仅实验报告含第三方机构名）；另列 R-4 决策口径、R-5 文献 [3]、R-6 额外文献文件、R-7 材料标注共 7 项风险与 4 项待人工确认。④ **§9.3 E4 处置口径明确**：论文参考文献表**按赛题原文完整列出 [1]–[10]**（引文完整性不依赖本地是否有 PDF，[3] 条目照抄）；本地仅缺核对用 PDF，补入前**不作页码级引用**；**不从非授权渠道下载**；4 个额外文件不得与赛题编号混编。⑤ 同步文档信息（编写日期）、§20.1、附录 D 本节 | 问题3 专项（第 9/20/23 节 + 附录 D）+ 论文收口 |
