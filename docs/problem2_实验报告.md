# 问题二：模态局部缺失条件下的鲁棒情感预测 —— 方案设计与实验报告

## 文档信息

| 项目 | 内容 |
|---|---|
| 报告名称 | 问题二：模态局部缺失条件下的鲁棒情感预测 —— 方案设计与实验报告 |
| 当前版本 | v1.7（2026-09-26） |
| 覆盖阶段 | **设计阶段**：问题定义、模型设计、数据管线、训练方案、实验计划、文献依据与论文素材 |
| **执行状态** | ✅ **问题二实验已全部结束**：阶段 0（文本接口，ROUTE_A，§3.5）、阶段 1（数据与 mask，自检 50/50 PASS）、阶段 2（MVP 模型与训练，自检 23/23 PASS）；**F0v2 主模型**（`p_lomo=0`，best epoch 6/14，411.8 s，1.98 M 参数，§8.6.1）、**主消融 F1/F2**（§8.6.2）、**补充消融 F3/F4**（§8.6.3）、**规律实验**（缺失率/时长、模态类型、位置，§8.6.4–§8.6.6）、**附件 3 专项推理**（§8.6.9）均已完成。最终结论与局限见 §8.7。 |
| 已核实的数据事实 | 附件 2 规格、静态掩码统计（`static_shared_mask_records.csv` 4850 行）、附件 3 两版各 30 条、`aligned_50.pkl` 与掩码副本文件大小（§3 均为本次或方案文档记录实测）；阶段 0 文本接口一致性与零结构审计（§3.5、§3.6）；逐模态支持长度与静态 benchmark v2（§3.3、附录 B） |
| 上游依据 | `problem2/introduction2.md`、`problem2/随机掩码后的数据集/问题2提交材料说明.md`、赛题原文 `problem3/reference/00_赛题原文_2026研赛E题.docx` |
| 配套文档 | [`problem2/方案设计.md`](../problem2/方案设计.md)（v2.6，同源设计的精简版，§14 为最终执行状态与结果）；问题三侧对照：[`docs/problem3_实验报告.md`](problem3_实验报告.md) |
| 本地文献 | 全部位于 `problem3/reference/`；`problem2/reference/` 为空目录（§11、§12） |

---

## 1. 实验概述

### 1.1 任务定义

在**模态局部连续区间缺失**条件下完成多模态情感预测，指标口径与赛题、问题三完全一致：

| 任务 | 输出 | 评价指标（赛题主口径） |
|---|---|---|
| 回归（情感强度） | `regression_prediction` ∈ [-3, 3] | **MAE ↓**、**Pearson Corr ↑** |
| 分类（情感极性） | `classification_prediction` ∈ {Negative, Neutral, Positive} | **Accuracy(Acc3) ↑**、**F1_macro ↑** |
| 专项推理 | 附件 3 全量（30 条无标签） | 输出 `id, classification_prediction, regression_prediction` |

复用语料与代码：指标实现直接引用问题三的 `problem3/src/metrics.py`（口径逐位一致，含附注 MSE / F1_weighted / Acc2 / F1_2）；问题二目录自包含训练与评测脚本，**不修改 problem3 任何文件**。

### 1.2 本报告范围与当前进度状态

**本报告覆盖**：问题定义与符号体系、MR-Net 模型设计、数据管线与预处理红线、训练与选模方案、实验与消融计划（含受控析因缺失实验）、文献机制与本文改造、引用纪律与参考文献、本地文献核对记录。

**本报告覆盖范围**：阶段 0/0.5（文本接口与数据审计）、阶段 1（数据与 mask 协议）、阶段 2（MVP 模型与训练）、F0v2 主模型、主/补充消融、受控扰动规律实验与附件 3 专项推理；**唯一未覆盖项**：F0-a/F0-b/F0-c 三个开关的"开 vs 关"对照未单独执行（主模型已默认关闭，见 §8.1），以及 F7–F9 按需升级项（§8.4，首版不做）。

当前工程状态（本次实测的目录事实）：

| 目录/文件 | 状态 |
|---|---|
| `problem2/data/train/{aligned,unaligned}_50.pkl` | ✅ 就位（aligned 993,842,861 B ≈ 948 MB；unaligned 2,897,003,035 B） |
| `problem2/data/test/{对齐版本,未对齐版本}/附件3_*.pkl` | ✅ 就位，两版各 30 条 |
| `problem2/随机掩码后的数据集/aligned_50_static_shared_mask.pkl` | ✅ 就位（993,843,149 B） |
| `problem2/随机掩码后的数据集/static_shared_mask_records.csv` | ✅ 就位（4851 行 = 表头 + 4850 条记录） |
| `problem2/src/verify_text_interface.py` | ✅ 已创建并跑通（阶段 0，§3.5） |
| `problem2/outputs/phase0/` | ✅ 已产出（json + csv + summary + structure_audit.txt） |
| `problem2/src/{models/,train.py,evaluate.py,predict_attachment3.py,mask_sweep.py,audit_data.py,checks_stage2.py}`、`problem2/configs/` | ✅ 已创建并跑通（阶段 1–2；自检 50/50 与 23/23 PASS） |
| `problem2/outputs/{f0,f0_static,f0_online}/`、`results/{leaderboard.csv,problem2_attachment3_predictions.csv}` | ✅ 已产出（F0 首批实测，§3.8、§8.6） |

### 1.3 结论摘要（方案结论 + F0v2 最终实测）

1. **任务性质**：赛题要求模型在"一个或多个模态中部分连续时间区间不可用"的条件下仍能预测，并分析缺失模态**类型**、**位置**、**时长**对性能的影响。因此缺失必须是**显式建模对象**，且缺失分析必须是**控制变量的实验**而非分组统计。
2. **模型主线**：在问题三 baseline 主干（单模态 Transformer 编码 → cross-attention → 门控融合 → 双头）上做**时间位置级**改造，形成

   > **识别缺失 → 用其它模态补偿 → 保持高层语义稳定 → 再自适应融合**

   五件套：缺失感知编码（可用性嵌入 + all-missing 分支）、mask-aware cross-attention（+ learned fusion query 兜底）、跨模态特征恢复、clean–masked 表示一致性、可用性感知动态融合（+ 硬屏蔽）。
3. **三项 P0 数值/接口红线**（优先级高于任何模块增益）：附件 3 文本接口必须先验证（§3.4）；**"先检测缺失 → 再标准化 → 再置零"**的顺序必须写死为唯一入口（§6.1）；整模态缺失必须有 all-missing 分支与融合硬屏蔽，否则既可能 NaN 也可能让"物理上不存在的信息"进入融合（§5.2、§5.5）。
4. **$u_m$ 的口径修正**：v1.0 的 $u_m=\text{avail.mean()}$ 会把"句子短"误判为"缺失严重"。本报告改为逐模态双掩码（基础有效掩码 $b_{m,t}$ + 当前可用掩码 $a_{m,t}$），$u_m$ 除以该模态自身支持长度 $L_m$，并单列长度比 $r_L$（§4.3、§5.5）。
5. **训练分布修正**：静态 shared-mask 副本降级为**固定 benchmark**；训练主分布改为**在线动态掩码**（组合/比例/位置每 epoch 重采样，共享区间与独立区间混合），理由见 §6.2。
6. **缺失规律分析的修正**：`records.csv` 分桶只能作**描述性统计**；"缺失类型 × 缺失率 × 缺失位置"的规律必须以**受控析因实验**（同一样本重复测量）回答（§8.3）。
7. **模型升级节流**：数据仅 4850 条，VAE/蒸馏/困难桶加权（F7–F9）**不进首版**，仅在 F0–F6 显示明确缺口时按序引入。
8. **文献纪律与一处更正**：机制出处与正式参考文献分两层。EMT-DLFR、TF-Mamba **本地已就位**（`problem3/reference/第二问相关1.pdf`、`第二问相关2.pdf`，命名不含题名，此前按文件名误判为"未就位"，现予更正）。HyperEF 的机制表述**恢复为"模态级显式二值缺失掩码 + 掩码嵌入"**：上一版据关键词检索 `"mask embedding"` 命中 0 而否认该机制，属**检索方法错误**（原文措辞为 "embedded mask" / `embeding(M_i)`），该否认已撤销（§12.2、§12.3）。
9. **阶段 0 已通过（2026-09-26）**：`text_bert` 可用本地 bert-base-uncased 逐位置精确复现（id/attention_mask/token_type_ids 一致率均 1.0000），(50,768) text 特征的最优复现配方为 **最后一层 hidden state + 传入 attention_mask**（cos 中位 1.00000、相对 L2 1.7e-06），**判定路线 A**；同时审计出两条必须修正的建模口径（文本 padding 行非零使"跨模态非零并集"定义 $b_t$ 失效；零检测在音频位置 0 等处的假缺失），见 §3.5、§3.6。
10. **审计结论（2026-09-26）**：F0 的 masked 评测曾误用在线增广 q（含 p_LOMO 整段置零，产生 12 次三模态全空），已修复为默认使用冻结 benchmark 真值 q；28 条 vision 全零是原始数据事实；受控 r 扫描证明模型确实"看到"了 mask 且指标随 r 单调恶化。详见 §3.7–§3.9。
11. **最终结论（2026-09-26）**：全部实验已完成。完成模型（F0v2）在 clean/masked × valid/test 上给出稳定结果（§8.6.1）；静态缺失验证集上 F0v2 综合分最高，F1 与 F2 的差异无法单独归因于增强（§8.6.2、§8.7）；受控扰动下**缺失程度增加会削弱性能**、**文本缺失影响最大**、**前部缺失最差**（§8.6.4–§8.6.6）。局限：单 seed、指标波动约 ±0.01、F2 在 MAE/Corr 上优于 F0v2，已如实呈现（§8.7）。

### 1.4 赛题依据（问题二相关条款）

| 赛题要求 | 本文落点 |
|---|---|
| 局部连续缺失下完成情感预测（分类 + 回归） | §5 模型、§7 训练 |
| 分析缺失**模态类型**对性能的影响 | §8.2（缺失率轴）、§8.3（$M$ 因素） |
| 分析缺失**位置**（前/中/后）的影响 | §8.3（$P$ 因素，受控） |
| 分析缺失**时长/比例**的影响 | §8.2、§8.3（$R$ 因素） |
| 消融：无缺失增强 / 仅随机置零 / 完整鲁棒模型 | §8.1（F1/F2/F0，F2 仅为近似对照） |
| 分类阈值或类别映射只能在验证集上确定 | §7.3 |
| 附件 3 全量预测 CSV（id / 极性 / 强度） | §6.5 |
| 训练、验证、专项测试使用同一版本（aligned）与同一输入接口 | §3.4、§6.5 |

### 1.5 MVP 范围冻结（2026-09-26）

本文不再追求"模块尽可能先进"，而是以"**逻辑闭环、实现可靠、实验覆盖完整、论文讲得清楚**"为准绳冻结首版范围：

| 层级 | 内容 | 处理原则 |
|---|---|---|
| **必须实现** | ROUTE_A 文本接口（§3.5）、$b/a/q$ 掩码（§4.1）、连续区间在线动态 masking（§6.2）、缺失感知编码（§5.2）、all-missing 防护（§5.2）、mask-aware cross-attention（§5.3）、可用性感知融合（§5.5）、分类+回归双头（§5.6） | 构成问题二完整主线，**不再删减** |
| **保留但轻量** | 缺失特征 reconstruction（§5.4） | **一个简单 MLP decoder**；不做 diffusion / VAE |
| **降为消融（不构成主模型强依赖）** | clean–masked 表示一致性 $\mathcal L_{\text{con}}$（§5.7）、learned fusion query（§5.3）、回归–分类一致性（§5.6） | 开了若提升则纳入最终模型；不提升就删掉，**论文中如实写成消融结论**（这本身有价值） |
| **不进入首版** | MMD、知识蒸馏、MAR 困难桶加权、VAE uncertainty、复杂 MoE、flow（原 F7–F9） | F0–F6 完成后若故事已完整，**可以不做** |
| **统计简化** | 同一样本受控扰动 + $\Delta$MAE/$\Delta$Acc + bootstrap 95% CI（§8.3） | MixedLM 降为可选增强，**不阻塞** |
| **论文重点** | "怎么识别缺失 → 怎么避免错误使用 → 怎么利用剩余模态 → 不同缺失条件有什么影响" | 优先级高于减少/增加任何模块 |

**首版链路（唯一主线）**：

$$X_m\rightarrow \text{Missing-Aware Encoder}\rightarrow \text{Masked Cross Attention}\rightarrow \text{Availability-Aware Fusion}\rightarrow \{\text{Regression},\text{Classification}\}$$

训练期额外挂一个轻量 $\mathcal L_{\text{rec}}$（§5.7）。

**首版必过的检查（阻塞 baseline）**：T-1（预处理顺序）、T-6（人工 mask 边界）、T-8（逐模态 b/a/q 关系）、T-3（all-missing 不 NaN）、T-4（不可用模态权重严格为 0）、T-9（训练回归不 clamp）、T-11（text availability 来自 attention_mask）。

**执行顺序（压缩版）**：阶段 1 数据与 mask → 简单 MR-Net → F0 跑通 → F1/F2/F3/F4 消融 → F5 缺失率曲线 → F6 受控缺失规律 → 附件 3 预测 → 写论文。

**协议修正（2026-09-26）**（用户裁定；与 §6.2、§8.1–§8.5、§13 R-21 同步）：

1. **$p_{\text{LOMO}}$ 从正式主协议移除/降级**：题面强调"**部分连续时间段不可用**"，**不是整模态消失**，故在线增广的 $p_{\text{LOMO}}$（整模态缺失）默认改为 $p_{\text{LOMO}}=0$ 并从主协议中移出，明确降级为**额外的 robustness stress test**（单独实验，不进主表，见 §8.4 Stress 行）。**但 `all-missing` 分支仍必须保留**，两条理由：① **原始数据本身存在天然全零模态**——实测 clean valid 15 条、clean test 28 条 vision 整模态全零，全库共 153 条 $L_{\text{vision}}=0$；② 它是**数值安全措施**——防止 attention 全掩码产生 NaN，并防止不可用模态在融合中获得权重（§5.2、§5.5）。
2. **$L_{\min}$ 的决策依据受限**：$L_{\min}\in\{1,2,3\}$ 只允许用**附件 2 的 train/valid** 决定；**附件 3 的任何统计**（零游程、类别分布、强度分布、`n_all_missing` 等）**不得反向决定** $L_{\min}$、mask 强度、模型结构或超参数——附件 3 只用于最终专项推理（§6.2）。
3. **实验纪律**：模型结构、超参数、决策规则与所有选模/阈值**只由 valid 决定**；**test 不再参与任何模型设计决策**，**F1 的决策依据只看 masked valid**（不看 masked test）（§7.3、§8.1）。
4. **F5/F6 同时报告"缺失时长"**：题面要求分析"缺失时长"，而 aligned_50 无逐帧时间戳，故口径定为 `缺失时长 → 连续缺失的对齐位置数 L_miss`、归一化比例 `r = L_miss / L_m`；本文分析的三轴对应关系为 **缺失类型（$M$）—缺失位置（$P$）—缺失时长（$L_{\text{miss}}$ / $r$）**（§8.2、§8.3.2、§8.5）。

---

## 2. 实验环境

### 2.1 硬件平台

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop，8 GB 显存 |
| 显存预算 | 问题三 baseline 实测模型规模 1.65M 参数、序列 500 时无压力；问题二序列长度 50、模型规模相近，路线 B 的冻结 BERT 额外约 1 GB 激活，仍在预算内 |

### 2.2 软件环境（沿用问题三实测环境）

| 项目 | 值 |
|---|---|
| 环境管理 | conda 环境 `multimodal`（`D:\Anaconda3\envs\multimodal`） |
| Python | 3.10.21 |
| PyTorch | 2.5.1 + cu121 |
| 数值/科学 | numpy、scipy（Bootstrap 与 Wilcoxon 检验用） |
| PDF 核对 | pypdf 6.19.0（§12） |

> 说明：以上为问题三阶段 0/1 已实测记录的环境；问题二执行前应用同一环境复跑一次 `python -c "import torch; ..."` 冒烟并登记版本号，避免跨阶段环境漂移。

### 2.3 环境复现

```bash
cd problem2
conda activate multimodal
python -c "import torch, numpy; print(torch.__version__, torch.cuda.is_available(), numpy.__version__)"
```

---

## 3. 数据说明

### 3.1 数据集规模

| 划分 | 样本数 | 来源 |
|---|---:|---|
| train | 3395 | `problem2/data/train/aligned_50.pkl` |
| valid | 728 | 同上 |
| test | 727 | 同上 |
| **合计** | **4850** | 与赛题"对齐/非对齐各 4850 条"一致 |
| 附件 3（专项） | **本文选用 aligned 专项集：30 条** | 赛题同时提供 aligned / unaligned 两套版本，**各 30 条、共 60 个文件**（`problem2/data/test/{对齐版本,未对齐版本}/附件3_*.pkl`，本次实测确认）；训练、验证与专项推理保持同一版本（aligned） |

### 3.2 特征张量规格与缺失表示

| 模态 | 形状 | dtype | 说明 |
|---|---|---|---|
| text | (N, 50, 768) | float32 | 模型实际使用的文本特征；**无 mask 字段**；**padding 位置非零**（最后一层 hidden state 在 [PAD] 位置仍被计算，随上下文变化，见 §3.5/§3.6） |
| audio | (N, 50, 74) | float64 | aligned 版本；尾部存在零填充 |
| vision | (N, 50, 35) | float64 | aligned 版本；尾部存在零填充 |
| `text_bert` | (N, 3, 50) | int64 | **[input_ids, attention_mask, token_type_ids]**（bert-base WordPiece，101 开头）；是附件 3 唯一的文本接口（§3.4） |

关键事实：**附件 2 不含 lengths 字段**，因此"基础有效长度"必须自行推断（§4.3）；aligned 序列仍可能有尾部零填充，故**缺失区间与 padding 在数值上都表现为 0**——两者语义不同（"本来有、现在没了" vs "本来就没有"），必须用双掩码区分（§4.1）。

### 3.3 静态掩码数据集实测统计（已有）

`problem2/随机掩码后的数据集/aligned_50_static_shared_mask.pkl`（seed=42）的构造：缺失模态数 $K\in\{1,2,3\}$ 等概率、缺失率 $r\sim U(0.10,0.50)$、被选模态**共享同一连续区间**。`static_shared_mask_records.csv` 实测 **4851 行（表头 + 4850 条）**，列如下：

```text
split, sample_index, id, valid_len, missing_modalities, num_missing_modalities,
start, end_exclusive, end_inclusive, missing_len, missing_rate, start_ratio, end_ratio, position_category
```

统计（记录于 `问题2提交材料说明.md` §2.2）：

| 划分 | 样本数 | 缺失 1 / 2 / 3 模态 | 平均缺失率 | 前 / 中 / 后位置 |
|---|---:|---:|---:|---:|
| train | 3395 | 1123 / 1165 / 1107 | 29.90% | 891 / 1581 / 923 |
| valid | 728 | 248 / 246 / 234 | 29.82% | 185 / 347 / 196 |
| test | 727 | 248 / 240 / 239 | 29.26% | 191 / 331 / 205 |
| 合计 | 4850 | — | 29.79%（范围 7.14%–50.00%） | 1267 / 2259 / 1324 |

train 的模态组合计数：文本 396、语音 377、视觉 350、文本+语音 460、文本+视觉 370、语音+视觉 335、文本+视觉+语音 1107。缺失模态数分布不再严格 1:1:1，因为存在 153 条 L_vision=0 的样本（视觉支持为空时不参与抽取，故 K=3 时实际只置零 2 个模态）。**中部区间数量偏多是随机连续区间的几何结果**（可覆盖序列中心的起点更多），这正是"直接比较前/中/后组间指标会产生混杂"的直接证据，见 §8.3。

> **v1 → v2 说明（2026-09-26）**：v1 掩码副本的区间是在 `[0,50)` 上抽取的（生成时用"三模态非零并集"作 valid_len，但文本 padding 行非零 ⇒ 该并集恒为 50），全量 4850 条实测：**区间末端超出 L̂ 3303/4850 = 68.1%，区间与 [0,L̂) 无交集 1702/4850 = 35.1%，掩码为 no-op 563/4850 = 11.6%**（no-op = 区间内被选模态在 clean 视图中本来就全零）。**已按逐模态 support 口径重生成并冻结 v2**（旧版保留为 `*_v1_validlen50.*`），v2 三项对应值为 **0 / 0 / 20 条（0.41%）**（20 条 = 12 条位置 0 单帧伪影零帧 + 8 条仅选 vision 的中段内部零游程，均落在真实支撑内部）；v2 的 `missing_rate` 以 `L_shared = min{L_m : m∈S}` 为分母，下界 7.14% 来自 `max(1, round(r·L_shared))` 的 1 帧保底。数据来源：`problem2/outputs/phase1/static_benchmark_stats.txt`。

> **已闭环（2026-09-26，见 §3.7–§3.8、§13 R-21）**：masked 视图的掩码来源审计已完成——根因是评测误用**在线增广的 $q$**（而非本静态 benchmark 的 `records.csv` 真值 `q`），现已修复为默认 `--mask-source static`；`test/masked` 的 12 次"三模态全缺失"与 vision 整模态缺失 41/52 的成因已查清（其中 28 条 vision 整块全零属**原始数据事实**）。本节的静态 benchmark 统计（v2）不受该问题影响。

### 3.4 附件 3 接口与推理口径（P0）

附件 3 的 schema 为 `{'test': {text_bert(1,3,50), audio(1,50,74), vision(1,50,35)}}`：

- **无** 768 维 text 特征、**无** raw_text、**无**标签；audio/vision 存在成片零区间（官方缺失 + 尾部填充叠加；v1.0 记录的实测零帧比例约 30%–88%，本次未复算）；
- 因此文本接口必须二选一，且**必须先验证**：

| 路线 | 做法 | 代价/前置 |
|---|---|---|
| **A（首选）** | 训练用 (50,768) 特征；附件 3 推理时用本地 bert-base-uncased 对 `text_bert` 的 input_ids 重算 (50,768) | **前置阻塞实验（阶段 0）**：用 `text_bert` 重建附件 2 的 text 特征，逐位置计算余弦相似度 / 相对误差 / 逐维最大偏差；一致（≈1）才可走 A |
| **B（保底）** | 文本分支直接吃 token ids，内置**冻结**的 bert-base-uncased 作前端（训练/推理接口天然一致） | 每 batch 多一次 50-token BERT 前向（冻结 + bf16，≈1 GB 激活）；文本分支不可微调；文本的 $b_{m,t}$ 可直接取 `attention_mask` |

> 阶段 0（§3.5）已实测判定：**路线 A 成立**（id 与 attention_mask 一致率 1.0000，特征复现 cos 中位 1.00000），路线 B 保留为备选。

**红线**：不得凭"模型名字/BERT 版本相同"推断接口一致；路线 A/B 一旦确定，训练、验证、附件 3 必须使用同一接口。

### 3.5 阶段 0 实测：文本接口一致性（2026-09-26 已完成）

**目的**：确定附件 3 的文本输入路线（A：用 `text_bert` 的 input_ids 重算 (50,768) 特征；B：文本分支直接吃 input_ids + 冻结 BERT），**禁止凭模型名字推断接口一致**。

**协议**：抽样 train 200 条（seed=42），(1) 用本地 `bert-base-uncased`（`local_files_only=True`）按 `max_length=50, padding='max_length', truncation=True` 重新编码 `raw_text`，与存储的 `text_bert` 逐位置比对；(2) 用存储的 input_ids 前向，遍历 **13 个 hidden state（embeddings + 12 层）× 带/不带 attention_mask 共 26 种组合**，与存储的 (50,768) 特征逐位置计算余弦相似度与相对 L2 误差。

**结果**

| 检查项 | 实测 |
|---|---|
| tokenizer 逐位置 id 一致率 | **1.0000** |
| attention_mask 一致率 | **1.0000** |
| token_type_ids 一致率 | **1.0000** |
| 最优配方 | `variant=masked`（传入 attention_mask）、`hidden_index=12`（最后一层） |
| 该配方 cos（有效位置中位 / p1） | **1.00000 / 1.00000** |
| 该配方 cos（padding 位置中位） | 1.0000 |
| 该配方相对 L2 误差 | 1.724e-06 |
| 次优组合 | `unmasked, hidden=12`：cos 中位 0.88813、p1 0.68727、pad 中位 0.1671；`masked, hidden=11`：0.85100 |

**判定：路线 A 成立**。附件 3 推理时对 `text_bert` 的 input_ids 按上述配方重算 (50,768) 即可与训练特征同源；路线 B 保留为备选（若后续更换文本特征来源）。

**产物**：`problem2/outputs/phase0/phase0_text_interface.json`（全部 26 组统计与判定）、`phase0_text_interface.csv`（逐样本明细）、`phase0_summary.md`。脚本：`problem2/src/verify_text_interface.py`。

### 3.6 阶段 0 实测：零结构审计与两条建模修正

**审计范围**：train 抽样 400 条（seed=0）与附件 3 全部 30 个文件；产物 `problem2/outputs/phase0/structure_audit.txt`。

**实测零结构**

| 对象 | 实测 |
|---|---|
| train 音频 | **位置 0 为零的样本 400/400**；内部零游程 400 条，长度分布 `{1: 400}`（每样本恰 1 帧，全在位置 0）；最长内部游程中位=p90=最大=1 |
| train 视觉 | 位置 0 为零 381/400；内部零游程 410 条，分布 `{1: 381, 2: 6, 3-5: 9, 6-10: 7, >10: 7}`；最长内部游程 ≥3 的样本 22/400 |
| train 文本 | L_text 中位 22（p5=8、p95=50、max=50）；**padding 行非零**（pad 行范数均值 10.7，样内 pad 行两两余弦均值 0.66；跨样本首个 pad 行逐维最大差 1.27） |
| 附件 3（60 条模态级记录） | L_text 中位 22（8–50）；模态有效长度中位 20（7–48）；有效区间内零帧数中位 4（1–14）；内部零游程数中位 3.5（1–9）；最长内部游程长度中位 2、最大 4；有效区间零占比中位 22%（8%–52%）；全长零占比中位 73%（32%–88%）；30/30 文件在 audio、vision 上均有内部零帧 |

**修正一（P0）：$b_t$ 不能用"三模态非零并集"定义。** 存储的 text 特征 50 行全非零（padding 位置的最后一层 hidden state 仍被计算且随上下文变化），因此"跨模态非零并集"在**每条样本上都恒等于 50 行全 True**，$b_t$ 退化为常数、完全失去区分 padding 的能力。正确口径见 §4.1 的最终定义：**逐模态** $b_{m,t}=\mathbf 1[t<L_m]$（在 clean 视图上计算），$a_{m,t}=b_{m,t}(1-q_{m,t})$；**文本的 $L_{\text{text}}$ 必须来自 `attention_mask`**。

**修正二（P1）：零检测会产生假缺失。** 音频位置 0 在 400/400 样本上全零、视觉位置 0 在 381/400 上全零，另有 22/400 样本存在 ≥3 帧的内部零游程——这些并非赛题定义的"连续区间缺失"，而是特征提取/对齐伪影。处置：**附件 3 推理期以游程阈值 $L_{\min}=2$ 过滤单帧结构性零值（主口径）**，$L_{\min}\in\{1,2,3\}$ 仅作敏感性分析（§6.2）；训练/验证期改用已知真值 $q$（$a=b(1-q)$），完全不依赖零检测（§4.1）。

> 论文写法提示：§4.1 的可辨识性声明与本节的两条修正应写在一起——**"能否从全零观测反推缺失"本身是不确定的**，这既是数据限制，也是本文选择显式声明而非回避的理由。

### 3.7 阶段 0.5：数据与评测审计（2026-09-26）

**产物**：`problem2/src/audit_data.py` → `problem2/outputs/phase1/data_audit.txt`（75 行；覆盖全量 4850 条与 valid/test 评测集）。

**根因（已证实，非推测）**：F0 的 masked 评测实际使用**在线增广 q**，而非冻结 benchmark 的 `records.csv` 真值 q。证据链：`evaluate.py` 的 `build_eval_dataset()`（改动前 `evaluate.py:139`、`evaluate.py:189-193`）构造 `MissingDataset(mask_prob=1.0)` + `set_epoch(EVAL_MASK_EPOCH)`；在线协议 `masks.py:361` 的 `p_lomo=0.05` 分支命中后置 `r=1.0, start=0, length=L_hat`（`masks.py:386-396`），即 q 覆盖整段 `[0,L_hat)`，`K=3` 时三模态被同时整段置零 → `a` 全空。

**12 的来源**：实测 `#{is_lomo ∧ K=3}` = valid 12 / test 12，与"三模态 `a` 全空"样本集合**逐样本相等**（命中同一组下标），与 `outputs/f0/*.json` 记录的 12 完全一致。**冻结协议（q ⊆ b、r ≤ 0.5、区间 ⊆ [0,L_shared)）下不可能出现三模态全空**——`static` 口径实测 0/0/0。

**vision 整模态缺失 41/52 的分解**：`clean` 视图的 `n_all_missing_vision` 是**原始数据事实**（原始 pkl 中 vision 整块全零：train 110 / valid 15 / test 28 = 153 条，与 `L_vision=0` 计数逐划分一致）；`online` masked 的 41/52 = LOMO 命中 vision（25）∪ `L_vision=0`（15/28）− 交集（0/1）+ 区间恰好覆盖支撑（1/0）。原始三模态**同时**整块全零 = 0/0/0。

**数据健康**：N = 3395 / 728 / 727；split 内重复 0、跨 split 重叠 0；NaN / Inf 均 0；三分类计数 train 967/758/1670、valid 206/184/338、test 207/158/362；回归 min/med/max = −3/0/+3；分类–回归符号冲突 0。

**benchmark v2 一致性（全 0 违规）**：`q ⊄ b` = 0；区间外被改动元素 = 0；区间内非零元素 = 0；`Σb(1-q)` min/med ≈ 2–3 / 18（恒 > 0）；三模态全空 = 0/0/0；`L_vision=0` = 110/15/28；`L_hat ≡ L_text` = 4850/4850。

**扰动强度（全量）**：requested 缺失率中位 **0.2963**、实际帧删除率中位 `R_frame` **0.2857**、能量删除率中位 `R_energy` **0.2048**（energy/frame = 0.7168 < 1 ⇒ 掩码偏命中低能量帧；另有 20 条 no-op 掩码）。

**确定性**：同一 F0 checkpoint（epoch 6）× 同一 mask-source 连跑两次，全精度 float64 预测矩阵**逐位相等**（max|Δ| = 0.0）、`predictions.csv` 与 metrics JSON **逐字节相等** → PASS。

**修复**：`evaluate.py` 新增 `--mask-source {static,online}`（**默认 static**）；新增 `StaticBenchmarkDatasetWithClean`（`dataset.py`）；日志记录掩码来源、`q_md5` 与 `pred_md5`，metrics JSON 记录 `mask_source` 与 `q_md5`。

**待人工裁定项（记录，不阻塞）**：(a) masked 评测官方口径取 static（冻结 benchmark、无三模态全空）还是 online（保留 p_LOMO 极端样本）；(b) 28 条 `L_vision=0` 样本的 vision 分支永远走 `e_null`，是否在 vision 侧报告有效样本数或在消融中单独列出；(c) static 的 `R_frame`/`R_energy` 明显低于 online，跨口径比较指标时应同时给出两套 masked 数字。

### 3.8 F0 的 mask 来源修复与 static/online 对照

用**同一个 F0 checkpoint**（epoch 6，未重训）分别以两种 mask 来源评测。

**test（N=727）**

| mask 来源 | q_md5 | MAE | Corr | Acc3 | F1_macro | n_all_missing t/a/v | 三模态全缺失 |
|---|---|---|---|---|---|---|---|
| **static**（新默认） | `469a4a6f` | **0.650938** | **0.662560** | **0.657497** | 0.595006 | 0/0/28 | **0** |
| online（旧） | `de59316e` | 0.654880 | 0.647841 | 0.654746 | 0.595553 | 22/23/52 | 12 |

**valid（N=728）**

| mask 来源 | MAE | Corr | Acc3 | F1_macro | $S_{val}$ | n_all_missing t/a/v | 三模态全缺失 |
|---|---|---|---|---|---|---|---|
| static | 0.603463 | 0.631752 | 0.619505 | 0.588593 | 0.730849 | 0/0/15 | 0 |
| online | 0.603856 | 0.627135 | 0.626374 | 0.595146 | 0.733611 | 22/23/41 | 12 |

**clean 视图两侧完全相同**（与 mask_source 无关）：test `0.639341 / 0.673861 / 0.667125 / 0.603759`；valid `0.596581 / 0.642512 / 0.629121 / 0.595210`。

**产物**：`outputs/f0_static/`、`outputs/f0_online/`；`results/leaderboard.csv` 新增 `f0_static`/`f0_online` 行且**未覆盖** `f0` 行。

**结论**：旧 online 口径被 12 条三模态全空 + LOMO 极端样本略拖低（Corr −0.0147、Acc3 −0.0028、MAE +0.0039），**四项排序方向不变**；主口径定为 **static**（与"主协议 $p_{\text{LOMO}}=0$"一致）。

### 3.9 受控缺失强度扫描：模型是否真的"看到"了 mask（2026-09-26）

**协议**（`problem2/src/mask_sweep.py`，产物 `outputs/f0/mask_sweep.{csv,json}`）：用**同一个 F0 checkpoint**（不重训）在 valid 上做受控扰动，$r\in\{0,0.1,0.3,0.5\}$，**三模态共享同一连续区间**且区间 ⊆ `[0, L_shared)`（`L_shared = min(L_text, L_audio, L_vision)`，中位 22、min 0），每模态至少保留 50%，无整模态擦除。`L_miss` 中位 = 0 / 2 / 7 / 11。

**主表（position = middle）**

| r | R_frame | R_energy | MAE | Corr | Acc3 | F1_macro | Δpred中位 | Δpred均值 | frac(Δ<1e-3) | Δlogit中位 | w_text | w_audio | w_vision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000000 | 0.000000 | 0.5966 | 0.6425 | 0.6291 | 0.5952 | 0.00000 | 0.00000 | 1.0000 | 0.00000 | 0.6981 | 0.1152 | 0.1867 |
| 0.1 | 0.097989 | 0.092982 | 0.5957 | 0.6394 | 0.6209 | 0.5893 | 0.03072 | 0.04815 | 0.0357 | 0.06731 | 0.6963 | 0.1167 | 0.1871 |
| 0.3 | 0.289845 | 0.278724 | 0.5957 | 0.6308 | 0.6181 | 0.5839 | 0.06958 | 0.10500 | 0.0302 | 0.15124 | 0.6934 | 0.1180 | 0.1885 |
| 0.5 | 0.481255 | 0.460535 | 0.6061 | 0.6225 | 0.6058 | 0.5758 | 0.10712 | 0.16969 | 0.0247 | 0.23189 | 0.6874 | 0.1201 | 0.1925 |

**位置效应（r=0.5）**：front MAE 0.6264 / Corr 0.5934 / Acc3 0.6044 / F1 0.5627；back MAE 0.6218 / Corr 0.6027 / Acc3 0.5879 / F1 0.5527。同 $r$ 下 **front 最差 > back > middle 最好**。

**Δ_pred 全分位（middle，r=0.5）**：min 0 / p10 0.0142 / median 0.1071 / mean 0.1697 / p90 0.3958 / max 1.7572。

**掩码生效证据**：`n_changed = 5277 / 15609 / 25917` 与 `Σ3·L_miss` **逐位相等**；`n(a=0)` 增量恰为 `n_changed`；`a=0 ⇒ X=0`、`a ∩ q = ∅` 在 12 个组合上恒为 True；`safeguard = 0`、三模态全缺失 = 0。

**MAE 非单调的诊断**：经配对诊断证实落在噪声内（middle 的 mean Δerr −0.000895 / −0.000893 / +0.009505，配对 t = −0.31 / −0.17 / +1.11）。

**确定性**：12 个组合各连算两次，四项指标**逐位相等**、预测/权重最大绝对差 0.0。

**判定**：属于"指标随 r 单调恶化"这一类（Corr/Acc3/F1 在三个位置均严格单调恶化；back 的 MAE 也严格单调），并**明确排除**"模型没看到 mask"——Δ_pred 中位 0.107、97.5% 样本输出移动 >1e-3、路由权重单调漂移（w_text 0.698→0.687），且输入确实被改（`n_changed == Σ3·L_miss`）。这是**同一 checkpoint 的受控扰动**，可直接用于回答题面"缺失时长/位置影响规律"（作为 F6 的前置验证）。

---

## 4. 问题定义与符号约定

### 4.1 逐模态掩码：$b_{m,t}$ / $q_{m,t}$ / $a_{m,t}$（v1.4 按 MVP 裁定升级为逐模态）

**逐模态基础有效掩码（模态自身的真实支持区间）**：在 **clean 视图**上按各模态原生信号定长度

$$L_{\text{text}}=\sum_t\text{attention\_mask}(t),\qquad L_m=\text{(模态 }m\text{ 最后一个非零位置)}+1\quad(m\in\{a,v\})$$

$$b_{m,t}=\mathbf 1\big[t<L_m\big]\qquad(m\in\{t,a,v\})$$

**逐模态可用掩码（训练/验证期：用已知真值，不做零检测）**：

$$a_{m,t}=b_{m,t}\cdot\big(1-q_{m,t}\big)\qquad(\text{$q$ 为在线增广生成的缺失标记，完全已知})$$

**附件 3 推理期（官方缺失位置未知：零游程推断）**：

$$\hat q_{m,t}=\mathbf 1\big[\text{连续零游程长度}\ge L_{\min}\big],\qquad a_{m,t}=b_{m,t}\cdot\big(1-\hat q_{m,t}\big)\qquad(\text{主口径 } L_{\min}=2)$$

其中 `L_hat = max(L_text, L_audio, L_vision)` **仅作分析量**（长度比 `r_L = L_hat/T` 与报告统计），不再参与可用性定义。

**为什么用逐模态 $b_{m,t}$ 而不是跨模态并集 $b_t$**：① 存储的 text 特征 padding 行**非零**（§3.6），"三模态非零并集"在每条样本上恒为全 True，$b_t$ 会退化为常数；② 更关键的是**训练/推理对称性**——audio/vision 的尾部 padding 在 clean 视图上 raw=0，经 z-score 后是 $-\mu/\sigma$ 的**非零值**；若把它标为"可用"，模型会把 z-scored padding 当成有效音轨内容学习，而附件 3 推理侧零游程必然把同一段判为缺失。用 $b_{m,t}$ 后两侧一致：**模态自身支持区间之外一律不可用**（实测代价很小：64 样本仅少丢 audio 54 帧 + vision 77 帧，因为本数据集 `L_text ≥ L_audio` 占绝大多数）。

**文本**：$L_{\text{text}}$ 取自 `attention_mask`（其 padding 行非零，零检测不可用）；被在线掩码时该位置 $q$ 命中、$a=b(1-q)$ 仍然正确。

**可辨识性声明（论文须写）**：附件 2 训练期的 $b_{m,t}$ 由 clean 视图精确获得；附件 3 只能由观测输入估计 $b_{m,t}$。当某模态在真实序列尾部发生官方缺失时，它会与该模态的尾部 padding 在**观测上不可辨识**（identifiability 限制）；阶段 0 的零结构审计还表明零检测本身会产生假缺失（§3.6），故推理期以 $L_{\min}=2$ 过滤单帧结构性零值。这是无标签专项数据与特征伪影共同造成的信息限制，不能通过建模消除，本文显式声明并做敏感性分析。

| 情形（逐模态） | 数值表现 | 语义 | 建模含义 |
|---|---|---|---|
| $a_{m,t}=1$ | 非零 | 可观测 | 正常信息源（三态嵌入取 $e_{\text{valid}}$） |
| $b_{m,t}=1,\ a_{m,t}=0$ | 零 | **真实缺失**（含"该模态提前结束"与"被擦除"两种来源，本口径不区分） | 需由其它模态/上下文补偿（取 $e_{\text{missing}}$） |
| $b_{m,t}=0$ | 零 | **模态支持区间之外（padding）** | 无信息，且**不应**被当作"情感更弱"的证据（取 $e_{\text{pad}}$） |

> 说明：$b_{m,t}=1,a_{m,t}=0$ 合并了"该模态在该位置本来就没有观测（如音轨先结束）"与"被擦除"两种来源；它们在模型行为上含义一致（不可用）。附件 3 中两者进一步不可辨识（见上）。

### 4.2 局部缺失扰动算子与不变性假设

记训练期人工局部缺失扰动为 $\mathcal M$（参数：模态组合 $S$、缺失率 $r$、位置模式 $p$、区间构造模式），$\widetilde X_m=\mathcal M(X_m;S,r,p)$。本文的**局部缺失不变性假设**为

$$Y(X)\approx Y(\mathcal M(X)),\qquad z(X)\approx z(\mathcal M(X))$$

前者是"预测不应因局部缺失系统性漂移"，后者直接生成 §5.7 的表示一致性损失。

### 4.3 有效长度估计、相对可用率与长度比

$$L_{\text{text}}=\sum_t \text{attention\_mask}(t),\qquad L_{m}^{\text{last}}=\text{last nonzero}+1$$

$$\hat L=\max\{L_{\text{text}},\ L_{\text{audio-last}},\ L_{\text{vision-last}}\}$$

$$u_m=\frac{\sum_t a_{m,t}}{L_m+\varepsilon}\quad(\text{相对该模态自身支持区间的可用率}),\qquad r_L=\frac{\hat L}{50}\quad(\text{长度比})$$

- $u_m$ 的语义 = "**该模态自身内容中仍有 $u_m$ 比例可用**"，缺失率 $=1-u_m$；$\hat L$ 仅用于 $r_L$ 与报告统计；
- $r_L$ 单独承载"句子长短"；
- **门控必须同时看到二者**，否则 15 个有效位置的正常样本会被误算成 $u_m=0.3$（等价于告诉门控"该模态缺了 70%"），把长度效应伪装成缺失效应。
- 该定义是**针对本题数据格式的适配**（无 lengths 字段、三模态对齐 50），不套用外部文献，论文中按"针对数据结构定义"表述。

（$\hat L$ 的定义与 $b_{m,t}$ 的构造见 §4.1；此处复用同一口径。）

---

## 5. 模型设计：Missing-Robust Multimodal Net（MR-Net）

### 5.1 总览

```text
text  (B,50,768) ─┐                                       ┌─ 可用性嵌入 e_valid / e_missing (+ e_null)
audio (B,50,74) ──┼─ ① 缺失感知 ModalityEncoder ───────────┤   self-attn 屏蔽缺失位置的 KV
vision(B,50,35) ──┘   （all-missing → null embedding）     └─ Ht / Ha / Hv (B,50,d)
        │
        ▼ ② Mask-aware Cross Attention：文本引导（主）+ learned fusion query（兜底）
        ▼ ③ 跨模态特征恢复：H̃_m = H_m + CrossAttn(H_m, H_¬m, H_¬m) → 重建头（仅训练）
        ▼ ④ 可用性感知动态融合：
             z_m  = masked_mean(H_m, a_m)
             s    = f([z_t;z_a;z_v; u_t;u_a;u_v; r_L])
             s'_m = s_m (g_m=1) / −∞ (g_m=0),  g_m = 1[Σ_t a_{m,t} > 0]
             w = softmax(s'),  z = Σ_m w_m z_m
        ▼
   回归头 (B,)  +  分类头 (B,3)
        └─ 训练附加：① masked 特征重建 ② clean–masked 表示一致性 ③ 回归–分类一致性
```

一句话概括设计链：**识别缺失 → 用其它模态补偿 → 保持高层语义稳定 → 再自适应融合**。

> **论文用稿**：本条主线的完整数学推导（公式、性质与其代码落点的逐项对照表）见
> [`docs/problem2_模型建立_数学推导.md`](problem2_模型建立_数学推导.md)（以最终 F0v2 代码为准；
> 其中 $\lambda_{\mathrm{con}}=0$、$\lambda_{\mathrm{pc}}=0$，故主目标函数不含一致性与极性一致项）。

### 5.2 缺失感知编码器（含 all-missing 分支，P0）

- 输入投影后加**逐模态三状态可用性嵌入**：

$$h_m=W x_m+\text{pos}+a_m\cdot e_{\text{valid}}+(b_m-a_m)\cdot e_{\text{missing}}+(1-b_m)\cdot e_{\text{pad}},\qquad m\in\{t,a,v\}$$

  三项分别对应**有效 / 缺失 / padding**（$b_m,a_m$ 均为逐模态量，见 §4.1）；$e_{\text{pad}}$ 可直接取 0（不增参数），也可设为可学习向量；
- **为什么必须三态**：若只用 $(1-a_m)e_{\text{missing}}$，模态支持区间之外的位置（$a=0$）会拿到"缺失"嵌入，等于把 §4.1 的三态在编码器里又合回去；
- self-attention 中 `key_padding_mask = ~a_m`（缺失帧不被他人 attend）；缺失位置的 query 输出**保留**，供重建分支使用；
- **all-missing 分支（P0 必须实现）**：若 $\sum_t a_{m,t}=0$，**不得**把整条 `key_padding_mask` 置 True——部分 attention 实现在全掩码时 softmax 输入全为 $-\infty$，输出 NaN。处理：
  1. 该模态**跳过** self-attention，token 表示直接取可学习的 `null embedding` $e_{\text{null}}^{(m)}$；
  2. pooled 表示 $z_m=e_{\text{null}}^{(m)}$，并在 §5.5 被硬屏蔽；
  3. 训练与推理均统计 `n_all_missing[m]`，论文报告该情形频次。
- 编码器结构与问题三 `ModalityEncoder` 相同（d=128、4 头、2 层、pre-LN），复制后改造。

（$b_{m,t}$ 的构造见 §4.1：$b_{m,t}=\mathbf 1[t<L_m]$，逐模态；阶段 0 实测表明不能用"三模态非零并集"，因为文本 padding 行非零。）

### 5.3 Mask-aware Cross Attention（含无锚点兜底，P1）

- **主路径**（同问题三）：$Q=H_t,\ KV=H_a/H_v$，`key_padding_mask=~a`；aligned 数据三模态同为 50 长，词↔帧软对齐成立；
- **兜底路径**：引入可学习融合查询 $q_f\in\mathbb R^d$，对三个**可用**模态分别做 attention：$c_m=\mathrm{Attn}(q_f,H_m,H_m)$，与主路径输出合并后进门控。文本大面积缺失时主干仍保有查询能力；
- **原创边界**：learned fusion query 是本文针对"文本模态亦可能局部缺失"所作结构适配，**不声称**来自 TF-Mamba（后者仅作"文本主导融合"的思想背景）。

### 5.4 跨模态特征恢复（重建，P1）

**MVP 口径**：解码器只需一个**简单 MLP（或 1 层轻量 Transformer）**，不引入 diffusion / VAE / flow（§1.5）。

不直接用单模态编码 $H_m$ 重建，而是先在跨模态增强表示上重建，使其它模态真正参与"补洞"：

$$\tilde H_m=H_m+\mathrm{CrossAttn}\big(Q=H_m,\ K=[H_j]_{j\neq m},\ V=[H_j]_{j\neq m}\big),\qquad \hat X_m=D_m(\tilde H_m)$$

$$\mathcal L_{\text{rec}}=\sum_{m\in\{t,a,v\}}\frac{\sum_t q_{m,t}\,\mathrm{SmoothL1}\big(\hat x_{m,t},\,x^{\text{clean}}_{m,t}\big)}{\sum_t q_{m,t}+\varepsilon}$$

- $q_{m,t}=1$ 表示**训练阶段人工遮蔽**的位置（掩码来自在线增广，不依赖 `records.csv`）；
- 若某模态的全部配对模态都不可用，令 $\tilde H_m=H_m$（残差项为空）并计数；
- 附件 3 推理时该分支不参与（无 clean 目标可用）。

### 5.5 可用性感知动态融合（含硬屏蔽，P0/P1）

$$\mathbf g=[z_t;z_a;z_v;u_t;u_a;u_v;r_L],\qquad \mathbf s=f(\mathbf g)$$

$$g_m=\mathbf 1\Big[\textstyle\sum_t a_{m,t}>0\Big],\quad s'_m=\begin{cases}s_m,&g_m=1\\-\infty,&g_m=0\end{cases},\quad w_m=\frac{\exp(s'_m)}{\sum_j\exp(s'_j)},\quad z=\sum_m w_mz_m$$

- $z_m=\text{masked\_mean}(H_m,a_m)$：缺失帧不参与池化（不稀释表示）；
- **硬屏蔽**的意义：不是"希望网络学会降低缺失模态权重"，而是**物理上不存在的信息被禁止参与融合**；
- **三模态全缺失 safeguard**：若 $\sum_m g_m=0$，跳过融合直接输出全局先验（训练集标签均值 + 可学习偏置）并计数，保证任何情况下不出现 NaN 或除零；
- **可解释性口径（红线）**：$w$ 只作**路由权重**；模态作用程度由**扰动式贡献** $C_m$ 度量（与问题三口径一致），$w$ 不得称"贡献度"。

### 5.6 双头与回归–分类一致性（P2）

分类头输出 3 类 logits。由官方标签约定（$<0$ 负、$=0$ 中性、$>0$ 正）构造**软极性**：

$$p^-=\sigma\big(-k(\hat y+\tau)\big),\qquad p^+=\sigma\big(k(\hat y-\tau)\big),\qquad p^0=\max\big(0,\ 1-p^--p^+\big)$$

$$\mathcal L_{\text{pc}}=\mathrm{KL}\big(\mathbf p^{\text{soft}}\ \|\ \mathrm{softmax}(\text{logits})\big),\qquad k,\tau\ \text{仅在 valid 上选}$$

**无论是否启用该损失**，评估必须报告回归–分类**一致率**：

$$\text{Agreement}=\frac1N\sum_i\mathbf 1\big[\operatorname{sign}(\hat y_i)=\operatorname{argmax}\text{极性}_i\big]$$

（$\hat y=0$ 的判定规则在 valid 上确定后冻结。）该指标直接回答"是否会出现 $\hat y=+1.2$ 却预测 Negative"这类自相矛盾。

**回归输出策略（训练与评价分离）**：训练阶段输出保持 raw，$\hat y_{\text{train}}=r$ 直接计算回归损失——**不得**在 forward 内 `clamp`（越界样本梯度为 0，模型难以自行拉回）；若要求输出天然有界可改用 $\hat y=3\tanh(r)$（平滑、梯度处处非零）；评价与提交阶段取 $\hat y_{\text{eval}}=\mathrm{clip}(r,-3,3)$。§7.2 的 $S_{val}$ 使用 **evaluation-clipped** 预测。

**一致性损失的默认设定（首版）**：$\lambda_p=\mathbf 0$，即回归–分类一致性损失**仅作消融项、不默认开启**；Agreement rate **无条件报告**；F0-c 单独在 valid 上扫 $\lambda_p\in\{0.01,0.05,0.1\}$，只有**同时**改善分类、回归与 agreement 才纳入最终模型。理由：官方 Neutral 定义为连续标签**恰好为 0**，而软极性引入了 $\tau$ 的"软中性区间"，作为正则项可以测试，但**不得**声称与官方分类定义完全一致。该模块（同 fusion query、$\mathcal L_{\text{con}}$）在 MVP 中**只作为消融开关**：F0-a/F0-b/F0-c（§8.1）若显示提升则纳入最终模型，否则删去并如实写成消融结论。

### 5.7 目标函数（含表示一致性）

$$\mathcal L=\mathcal L_{\text{reg}}+\lambda_c\mathcal L_{\text{CE}}+\lambda_r\mathcal L_{\text{rec}}+\lambda_s\mathcal L_{\text{con}}+\lambda_p\mathcal L_{\text{pc}}$$

$$\mathcal L_{\text{con}}=1-\cos\big(z^{\text{miss}},\operatorname{sg}(z^{\text{clean}})\big)$$

默认 $\lambda_c=0.3$、$\lambda_r=0.2$、$\lambda_s=\mathbf 0$、$\lambda_p=\mathbf 0$（一致性损失仅作消融项，见 §5.6）；全部为消融项（§8.1）；干净样本不计算 $\mathcal L_{\text{rec}}$。

MVP 主线为 $\mathcal L_{\text{reg}}+\lambda_c\mathcal L_{\text{CE}}+\lambda_r\mathcal L_{\text{rec}}$（$\lambda_r$ 由消融确定）；$\mathcal L_{\text{con}}$、$\mathcal L_{\text{pc}}$ 为开关项，默认权重 0。

> **成本声明（论文须如实写）**：$\mathcal L_{\text{con}}$ **不增加推理参数与推理时延**（推理只用 masked 视图），
> 但**训练阶段额外增加一次 clean 视图前向计算**。它**不是"零成本"**，只是"零推理成本"。

### 5.8 实现红线清单与首版必过项（阶段 1–2）

**首版必过（阻塞 baseline）**：T-1（预处理顺序）、T-6（人工 mask 边界）、T-8（b/a/q 关系）、T-3（all-missing 不 NaN）、T-4（不可用模态权重严格为 0）、T-9（训练回归不 clamp）、T-11（text availability 来自 attention_mask）。其余（T-2/T-5/T-7/T-10）随实现补齐即可，不必先搭豪华测试框架。

| 编号 | 红线 | 检验方式 |
|---|---|---|
| T-1 | 预处理顺序：**先检测 → 再标准化 → 再置零** | 构造"缺失帧经 z-score 后非零"的样本，断言出口处缺失位置恰为 0、$a$ 与 $b$ 与输入一致 |
| T-2 | $u_m$ 分母为 $\hat L$ 而非 50 | 构造 $\hat L=15$、无缺失的样本，断言 $u_m=1.0$ |
| T-3 | all-missing 分支不产生 NaN | 构造整模态缺失样本，断言输出有限、$z_m=e_{\text{null}}$、$w_m=0$ |
| T-4 | 硬屏蔽后权重和为 1 且不可用模态恰为 0 | 断言 $\sum_m w_m=1$、$g_m=0\Rightarrow w_m=0$ |
| T-5 | 三模态全缺失 safeguard | 断言输出等于全局先验且无异常 |
| T-6 | 掩码边界 | $s\in[0,\hat L-L]$、$e=s+L\le\hat L$、共享/独立两种模式的区间关系正确 |
| T-7 | 评价路径裁剪（训练不 clip） | 断言评价输出 $\hat y_{\text{eval}}\in[-3,3]$、$S_{val}$ 各项落在 $[0,1]$，且训练路径输出可越界（与 T-9 一致） |
| T-8 | 逐模态 $b_{m,t}$ 取自 clean 视图（非 masked 输入、非跨模态并集） | 构造"音频尾部 padding 且被在线掩码"的样本，断言 $L_{\text{audio}}$ 取自 clean、$b_{\text{audio}}$ 在其支持区间外为 0、$a=b(1-q)$ |
| T-9 | 回归输出训练期不 clamp | 断言 forward 输出可越界、越界样本梯度非零；评价路径才做 clip |
| T-10 | 早停对 NaN 的鲁棒性 | 构造近常数输出致 Corr=NaN，断言 $S_{val}$ 有限（Corr 按 0 计）且日志标记 `corr_nan=True` |
| T-11 | 文本可用性来自 attention_mask（非零检测） | 构造"文本 50 token 全满"样本，断言 $b_{\text{text}}=1[t<L_{\text{text}}]$、$a_{\text{text}}=b_{\text{text}}(1-q)$，不因 padding 行非零而恒为 True |

---

## 6. 数据管线

### 6.1 预处理顺序（P0 红线，唯一入口函数）

```text
raw feature
  ↓ (1) 在 clean 视图上算逐模态支持长度 L_text/L_audio/L_vision（文本用 attention_mask）
        → b_{m,t} = 1[t < L_m]；L_hat = max(...) 仅作分析量（r_L）
  ↓ (1b) 训练/验证：a = b & ~q（q 已知真值）；附件 3：q̂ = 1[零游程 ≥ L_min=2]，a = b & ~q̂
  ↓ (2) 用 train split 的「未掩码有效帧」估计 μ_m, σ_m（逐模态逐维）
  ↓ (3) 仅对 a_{m,t}=1 的位置做 z-score
  ↓ (4) 将 a_{m,t}=0 与 b_{m,t}=0 的位置强制置 0
  ↓ (5) 训练视图：把在线增广生成的 q=1 位置置 0 → masked_x；a = b & ~q（不重新零检测）
        （附件 3 推理：q̂ = 1[连续零游程 ≥ L_min]，主口径 L_min=2；a = b̂ & ~q̂）
```

**为什么必须这样固定**：若先 z-score 再零检测，缺失位置变为 $-\mu_m/\sigma_m\neq0$，零检测会把**全部缺失帧判为有效**，整个缺失感知设计瞬间退化为缺失无感。该逻辑必须实现为**唯一函数**（建议 `dataset.normalize_with_avail`），训练 / valid / test / 附件 3 **共用同一入口**，禁止复制粘贴。统计量只由 clean train 的有效帧估计（不使用 masked 数据，避免污染）；text 不标准化（与问题三同规范）。

### 6.2 在线动态掩码增广（训练主分布，P1）

每个 epoch 对每个训练样本在线重采样（不落盘）：

| 维度 | 采样规则 | 模拟的现实情形 |
|---|---|---|
| 模态组合 | $K\sim U\{1,2,3\}$，再从 $\binom{3}{K}$ 均匀抽 $S$；$p_{\text{LOMO}}=0$（**主协议不含整模态缺失**；整模态缺失作为**单独 robustness stress test**，见 §8.4） | 单/多通道失效（主协议只模拟"部分连续时间段不可用"） |
| 缺失率 | $r\sim U(0.10,0.50)$，$L=\min\{50,\max(1,\mathrm{round}(r\hat L))\}$，$s\in[0,\hat L-L]$ | 赛题给定的 10%–50% |
| 位置 | $p\in\{\text{front},\text{middle},\text{back},\text{random}\}$ 等概率（前部 $s=0$；后部 $e=\hat L$；中部对准 $\hat L/2$） | 前/中/后段采集中断 |
| 区间构造 | 以 $p_{sh}=0.5$ 令缺失模态**共享区间**，否则**各自独立采样区间** | 同一时段整体中断 vs 不同通道在不同时间失效 |

**推理期缺失推断口径（主口径 + 敏感性）**：附件 3 用"连续零游程长度 ≥ $L_{\min}$"判缺失，**主口径 $L_{\min}=2$**（依据：阶段 0 实测音频位置 0 在 400/400 样本上全零、视觉位置 0 在 381/400 上全零，单帧零值属特征/对齐伪影，$L_{\min}=2$ 正好过滤）；$L_{\min}\in\{1,2,3\}$ 作为**小型敏感性分析**在 valid / 固定 benchmark 上比较，不为此再设计复杂缺失检测器。**训练/验证期不受该口径影响**（用已知真值 $q$，见 §4.1）。

**$L_{\min}\in\{1,2,3\}$ 的取值只依据附件 2 的 train/valid 决定；附件 3 的统计不得反向影响该取值、mask 强度、模型结构或超参数**（附件 3 只用于最终专项推理，§1.5、§7.3）。

**依据**：官方仅规定"一个或多个模态中存在特征值全部为零的随机连续序列区间"，**并未要求多个模态必须在同一区间消失**。若训练只用静态 shared mask，模型容易学到"这个固定模板"而非鲁棒性。

### 6.3 静态掩码副本的定位（P1）

`aligned_50_static_shared_mask.pkl` + `static_shared_mask_records.csv` **保留，但降级为固定 benchmark**：所有候选模型在同一套静态掩码上评测，保证跨实验可比与可复现；它**不再**作为训练增广的主来源。`records.csv` 仅用于事后**描述性统计**（§8.3.4）与数据自检。

### 6.4 干净/掩码混合训练

- Dataset 返回 `(masked_x, clean_x, a, b, label)`（$b$ 取自 clean 视图；$a=b\,\&\,\sim q$ 由训练期已知的在线掩码 $q$ 给出，不做零检测；二者都在标准化前确定）；
- 每 batch 约 50% 干净 + 50% 在线掩码样本（与 P-RMF 的 50% 混合比例一致）；干净样本 $a\equiv b$，$\mathcal L_{\text{rec}}$ 不计算，$\mathcal L_{\text{con}}$ 的 clean/masked 视图退化为同一输入（可跳过或计 0）；
- **masked valid** 主选模（§7.2），**clean valid** 平行报告；**masked test** 仅最终评估一次。

### 6.5 附件 3 推理管线

- 逐样本读 pkl：audio/vision 走 §6.1 统一入口（train 统计量标准化有效帧 → 置零）；text 按 §3.4 路线 A/B；
- $\hat L$ 按 §4.3 估计（文本项取 `attention_mask` 长度）；
- 输出 `problem2_attachment3_predictions.csv`：`id, classification_prediction, regression_prediction`，强度裁到 [-3,3]，极性取分类头 argmax；
- **不得**对附件 3 再施加脚本掩码；打印 `n_all_missing[m]`、`n_all_modalities_missing`、预测类别分布与强度分布。

---

## 7. 训练与选模

### 7.1 超参数（与问题三对齐）

| 项目 | 值 |
|---|---|
| 优化器 | AdamW（lr 1e-4、weight decay 1e-4） |
| batch / epochs | 32 / 50 |
| 梯度裁剪 | 5.0 |
| 精度 | bf16 AMP |
| seed | 42 |
| 缺失率课程（可选） | 前 10 epoch 只用 $r\le30\%$ 的掩码样本，之后放开 |

### 7.2 联合早停准则（P1，四项归一化并含 Corr）

回归输出裁剪至 $[-3,3]$ 后，四项指标归一化到"越大越好"的同一尺度：

$$\boxed{\ S_{val}=\frac14\Bigg[\Big(1-\frac{\mathrm{MAE}}{6}\Big)+\frac{\mathrm{Corr}+1}{2}+\mathrm{Acc}_3+F1_{\mathrm{macro}}\Bigg]\ }$$

| 项 | 取值范围 | 归一化后 |
|---|---|---|
| $1-\mathrm{MAE}/6$ | MAE ∈ [0,6]（$|y|\le3$） | [0,1] |
| $(\mathrm{Corr}+1)/2$ | Corr ∈ [-1,1] | [0,1] |
| $\mathrm{Acc}_3$ | [0,1] | [0,1] |
| $F1_{\mathrm{macro}}$ | [0,1] | [0,1] |

- 选模与早停以 $S_{val}^{\text{masked}}$ 为主，同时记录 $S_{val}^{\text{clean}}$（若采用二者均值，须在方案中**固定后不再改**）；
- patience 8（按 $S_{val}$ 不再上升），`history.csv` 落盘 MAE/Corr/Acc3/F1_macro 四个分量，供论文作图；
- **理由**：赛题同时评价分类与回归，仅用 MAE 选模可能出现"MAE 最优但 Acc/F1 次优"的错配。
- **预测口径**：$S_{val}$ 使用 **evaluation-clipped** 的预测（回归输出 clip 到 $[-3,3]$，§5.6），保证四项均落在 $[0,1]$；
- **NaN 鲁棒性**：早期 epoch 输出近似常数时 Pearson Corr 可能为 NaN。约定 $\mathrm{Corr}_{\text{nan}}=0$ **仅用于早停分数**，并在 `history.csv` 与日志中保留 `corr_nan=True` 标记，避免一次 NaN 把 checkpoint 选择器送走。

### 7.3 阈值与决策规则纪律

分类阈值、类别映射、$\tau/k$（§5.6）、主选模指标口径，**一律只在 valid 上确定并冻结**，随后一次性用于 test 与附件 3；test 与附件 3 不得反向参与任何调参。

---

## 8. 实验计划

> 本节为**计划表**：所有指标列在问题二训练/评测执行后回填。禁止以占位值或问题三的数字充当问题二结果。
> 问题三 baseline（E0，test：MAE 0.6348 / Corr 0.6639 / Acc3 0.6836 / F1_macro 0.6163）与问题二**不可直接对标**：
> E0 使用 **unaligned（长度 500）** 输入，问题二使用 **aligned_50**，输入版本不同，只能作为**量级参照**。

### 8.1 主实验与消融（F0–F4）

| 编号 | 实验 | 目的 |
|---|---|---|
| F0 | 完整 MR-Net（§5.2–§5.7 五件套） | 主结果（clean/masked × valid/test 四组指标）；**F0v2 已完成**（$p_{\text{LOMO}}=0$，§8.6.1）；旧 F0（$p_{\text{LOMO}}=0.05$）的 static/online 对照见 §3.8 |
| F1 | 无缺失增强（只训练 clean，直接评 masked） | 量化"不做缺失处理"的退化幅度（赛题要求的消融项）；判定依据为 **masked valid**（§1.5 协议修正）；✅ 已完成（§8.6.2） |
| F2 | 随机连续置零 + 普通动态门控，保留掩码池化、重建和全缺失保护 | 对比 F0v2 的四个结构开关组合。严格的仅置零基线和固定等权融合尚未单独评测 |
| F3 | 去重建（$\lambda_r=0$） | 重建模块消融；✅ 已完成（§8.6.3） |
| F4 | 去 cross-attention | 与问题三 E2 呼应；✅ 已完成（§8.6.3） |
| F0-a | 去表示一致性（$\lambda_s=0$） | 增量消融：$\mathcal L_{\text{con}}$ 的独立贡献；⚠️ **未单独执行**——主模型已默认 $\lambda_{\text{con}}=0$（见下方说明） |
| F0-b | 去 fusion query 兜底 | **文本缺失条件下**的增量消融（须分层报告：text 可用 / text 缺失）；⚠️ **未单独执行**——主模型 `use_fusion_query=false` |
| F0-c | 去回归–分类一致性（$\lambda_p=0$） | 增量消融 + 一致率变化；⚠️ **未单独执行**——主模型已默认 $\lambda_{\text{pc}}=0$ |

> **执行状态（2026-09-26）**：F0v2（主模型）、F1、F2、F3、F4 已完成（§8.6.1–§8.6.3）。**F0-a/F0-b/F0-c 不是"去模块"型消融**：v1.3 MVP 已把三项开关默认关闭（F0v2 的训练配置 `lambda_con=0.0`、`lambda_pc=0.0`，模型配置 `use_fusion_query=false`），因此它们的"开 vs 关"对照在本轮**未单独执行**，如实记为未覆盖项（§8.7 局限）。

> 三个开关的判定规则：在固定 benchmark（§6.3）与 clean/masked valid 上比较四项指标，**提升则纳入最终模型，不提升则删去并在论文中如实报告为消融结论**——不做"为了论文好看而保留"的模块。

> 消融纪律：**一次只改一个机制**；每个变体必须与 F0 使用同一 seed、同一静态 benchmark 掩码、同一早停准则。

> **决策纪律（2026-09-26）**：模型结构、超参数、决策规则与所有选模/阈值只在 valid 上确定；**test 与附件 3 不参与任何模型设计决策**（**F1 的决策依据为 masked valid**，不看 masked test）；附件 3 仅用于最终专项推理（§1.5、§7.3）。

### 8.2 缺失率轴（F5）

在**固定 benchmark 掩码**上按 10% / 20% / 30% / 40% / 50% 分档评测（每档单独生成掩码、seed 固定），报告四项指标折线；主表同时给出 5 档均值（参考 P-RMF 的"多缺失率报告"惯例）。

**已执行结果（F0v2，2026-09-26）**：受控缺失率扫描（$r\in\{0,0.1,0.3,0.5\}$）见 **§8.6.4**，折线图见 §8.6.7。

**缺失时长的报告口径（2026-09-26）**：题面要求分析"缺失时长"，而 aligned_50 **无逐帧时间戳**，故本文把**缺失时长**映射为**连续缺失的对齐位置数** $L_{\text{miss}}$，并以归一化比例 $r=L_{\text{miss}}/L_m$ 表示缺失率（$L_m$ 为该模态支持长度，§4.1）。**F5 与 F6 均须在报告缺失率的同时报告对应的 $L_{\text{miss}}$**；本文分析的三轴对应关系为 **缺失类型（$M$）—缺失位置（$P$）—缺失时长（$L_{\text{miss}}$ / $r$）**（§8.3.2、§8.5）。

### 8.3 受控析因缺失实验（F6，P2 升级）

#### 8.3.1 为什么不能只做分组统计

`records.csv` 按前/中/后分组比较时，三组**不是同一批样本**，且同时存在**样本难度、缺失率、模态组合**三重混杂：

- 中部组样本数显著偏多（1641/2330/872），其缺失区间平均更长或更短无法先验保证；
- 各组模态组合分布不同；
- 不同样本本身的情感强度、歧义度不同。

因此"后段缺失 MAE 更高"**不能**推断"后段更重要"。规律分析必须以**同一样本重复测量**的方式完成。

#### 8.3.2 协议

固定 clean test（727 条），对**每一条样本**构造 $M\times R\times P$ 全部条件并重复推理，样本自身难度被完全控制：

| 因素 | 水平 | 说明 |
|---|---|---|
| $M$（模态组合） | 7 种：$t,a,v,ta,tv,av,tav$ | 单模态 3 + 双模态 3 + 三模态 1 |
| $R$（缺失率） | 10% / 20% / 30% / 40% / 50% | 每档独立区间长度；缺失率 $R$（等价于缺失时长 $L_{\text{miss}}=r\cdot L_m$ 的归一化比例；aligned_50 无逐帧时间戳，故以连续缺失的对齐位置数 $L_{\text{miss}}$ 作为时长的度量） |
| $P$（位置） | front / middle / back（可加 random 作附录档） | 位置按 $\hat L$ 归一化定义 |

共 $7\times5\times3=105$ 条件/样本，727 样本 ≈ 7.6 万次推理（批量推理在 RTX 4060 上为分钟级）。

**缺失时长口径（同 §8.2）**：上表 $R$ 档位对应的缺失时长即**连续缺失的对齐位置数** $L_{\text{miss}}=r\cdot L_m$；$M$–$P$–$L_{\text{miss}}$ 即题面要求分析的**缺失类型 / 缺失位置 / 缺失时长**三轴，结果表须在 $\Delta$MAE 等指标旁同时给出 $L_{\text{miss}}$（§8.5）。

#### 8.3.3 退化量与析因模型

$$\Delta\mathrm{MAE}_{i,m,r,p}=\big|y_i-\hat y_{i,m,r,p}\big|-\big|y_i-\hat y_i^{\text{clean}}\big|$$

**可逐样本分解的量**只有 $\Delta\mathrm{MAE}$ 与**正确性差**：

$$\Delta c_i=\mathbf 1\big[\hat y^{\text{miss}}_i=y_i\big]-\mathbf 1\big[\hat y^{\text{clean}}_i=y_i\big]$$

**不可逐样本分解的量**：F1（Precision / Recall / F1 均依赖样本集合的 TP/FP/FN）与 Corr。二者按条件在 727 条样本上**总体计算**后取差（$\Delta F1_{m,r,p}=F1_{m,r,p}-F1_{\text{clean}}$、$\Delta\mathrm{Corr}_{m,r,p}=\mathrm{Corr}_{m,r,p}-\mathrm{Corr}_{\text{clean}}$），并以**样本 bootstrap 重采样**给出 95% CI。

**重复测量带来的非独立性**：727 样本 × 105 条件 ≈ 7.6 万观测，但每条原始样本被重复测量 105 次，普通 OLS 的独立性假设不成立。主模型采用**线性混合效应模型**（样本随机截距）：

$$\Delta\mathrm{MAE}_{i,m,r,p}=\beta_0+\beta_MM+\beta_RR+\beta_PP+\beta_{MR}MR+\beta_{MP}MP+\beta_{RP}RP+u_i+\varepsilon_{i,m,r,p},\qquad u_i\sim\mathcal N(0,\sigma_u^2)$$

其中 $u_i$ 为样本随机截距、$\varepsilon$ 为条件内残差。实现上若不便引入混合效应模型，退路是普通回归 + **按样本聚类的稳健标准误**（cluster-robust SE by sample），并作为敏感性分析并列报告。

> 环境提示：当前 `multimodal` 环境**未安装 `statsmodels`**（MixedLM 需先安装）；cluster-robust SE 可用 numpy 手工实现、无需新依赖。

（对照口径：若改用普通最小二乘，必须报告**按样本聚类的稳健标准误**并将结果作为敏感性分析并列，不得作为主结论依据。）

| 系数 | 回答的问题 |
|---|---|
| $\beta_R$ | 缺失率每 +10%，误差平均增加多少 |
| $\beta_M$ | 哪种缺失模态组合最敏感 |
| $\beta_P$ | 前/中/后是否存在显著位置效应 |
| $\beta_{MR},\beta_{MP},\beta_{RP}$ | 是否存在**交互效应**（如 audio+vision 同时缺失是否非线性叠加；中部+高缺失率是否更危险） |

**统计口径**：逐样本可分解量（$\Delta$MAE、$\Delta c_i$）用 Wilcoxon signed-rank 检验（vs clean 基准）；F1/Corr 按条件总体计算并用样本 bootstrap 95% CI；效应系数用混合效应模型（或聚类稳健标准误）；多重比较用 Holm 校正。产物：`factorial_delta.csv`（逐样本逐条件）、`factorial_effects.json`（系数 / CI / p 值）、主效应图、交互作用图。

**MVP 执行口径（简化）**：首要回答三个问题——① 缺哪个模态影响最大（$M$ 主效应）；② 缺得越长是否越差（$R$ 主效应）；③ 前/中/后哪个位置影响明显（$P$ 主效应）。产物 = **三张主效应图 + bootstrap 95% CI**（同一样本受控扰动，§8.3.2）。析因回归与 MixedLM（§8.3.3）作为**可选增强**，时间允许再做，**不作为问题二的阻塞项**；交互效应若时间不足可只报描述性结果。

**已执行结果（F0v2，2026-09-26）**：本轮以**受控扰动**协议执行了简化版：单模态类型效应（$M$）与位置效应（$P$）见 **§8.6.5 / §8.6.6**，缺失率（$R$）见 §8.6.4；完整 $M\times R\times P$ 析因回归与 MixedLM 作为可选增强未执行（§8.3.3 的"MVP 执行口径"）。

#### 8.3.4 两类分析的论文定位

> **`records.csv` 分桶统计** = 官方随机缺失分布下的**描述性统计**（descriptive analysis）；
> **F6 析因实验** = 控制样本不变条件下的**受控扰动分析**（controlled perturbation analysis）。
> 两者并列报告，规律性结论以 F6 为准。

### 8.4 按需升级（F7–F9，不进首版）

**首版不做**（F0–F6 若已讲完整故事，则**可以不做**）；仅在 F0/F6 暴露明确缺口时再考虑：

| 编号 | 实验 | 触发条件 |
|---|---|---|
| F7 | 融合机制替换/并列：softmax 门控+可用率（主）/ AUMDF 式 DWAM 逐元素门控 / P-RMF 式 VAE 不确定性权重 / $\mathcal L_{\text{con}}$ 换 MMD（AlignMamba 式） | F0 门控在长区间缺失下明显退化 |
| F8 | 干净教师 + 缺失学生余弦蒸馏（AUMDF SRD 式，无温度） | F0 的 masked 指标明显落后 clean |
| F9 | 困难桶加权（CMAD MAR 改造：按缺失区间长度/模态组合分桶加权） | 长区间缺失样本误差显著高于短区间 |
| Stress | 整模态缺失 stress test（开启 $p_{\text{LOMO}}>0$ 的单独训练/评测，不进主表） | 检验 all-missing 分支与天然全零模态的鲁棒性 |

**整模态缺失 stress test（主协议之外的单独实验，2026-09-26 新增）**：主协议已把 $p_{\text{LOMO}}$ 设为 0（§6.2），故整模态缺失**不在主训练分布内**（题面要求为"部分连续时间段不可用"）。本行实验沿用原描述——**开启 $p_{\text{LOMO}}>0$，以 $p_{\text{LOMO}}$ 生成整模态缺失极端样本（$r=1$）**，单独训练/评测，用于检验 all-missing 分支与**天然全零模态**（实测 clean valid 15 条、clean test 28 条 vision 整模态全零，全库共 153 条 $L_{\text{vision}}=0$）的鲁棒性；其产物**不进主表**，仅作 robustness 附录。

> 数据量仅 4850 条，模块越多越容易"机制豪华但验证集不涨"。**先把数据协议与掩码逻辑做对**，收益通常比换 backbone 稳定。

### 8.5 可视化与错误归因（赛题 §4.4 清单）

四项指标–缺失率（及其对应缺失时长 $L_{\text{miss}}$）折线图、模态组合热力图/分组柱状图、位置影响图（F6 主效应图） + 缺失时长（$L_{\text{miss}}$）影响图、交互作用图、混淆矩阵、强度散点图、典型错误案例表（按文本歧义 / 语音噪声 / 视觉弱表情 / 长区间缺失 / 标签边界归类）；路由权重 $w$ 与扰动式 $C_m$ 在 clean/masked 下的对比（缺失时路由如何迁移），并按问题三口径标注证据等级。**所有图表必须标明数据集/样本数/seed/误差条或重复次数。**

### 8.6 最终结果（F0v2 主模型 + 消融 + 规律实验）

> **口径声明**：以下全部指标为 `aligned_50`、`seed=42`、`mask_source=static`（冻结 benchmark v2 真值 `q`）、$p_{\text{LOMO}}=0$、$L_{\min}=2$；**模型选择与所有阈值只在 valid 上决定，test 仅作最终结果展示**（§1.5、§7.3、§8.1）。
> **退化口径（Gap，正数=退化、越小越好）**：`Gap_MAE = MAE_masked − MAE_clean`、`Gap_Corr = Corr_clean − Corr_masked`、`Gap_Acc = Acc_clean − Acc_masked`、`Gap_F1 = F1_clean − F1_masked`；$S_{val}=\frac14\big[(1-\mathrm{MAE}/6)+\frac{\mathrm{Corr}+1}{2}+\mathrm{Acc}_3+F1_{\mathrm{macro}}\big]$。

#### 8.6.1 F0v2 正式主结果

| 场景 | MAE ↓ | Corr ↑ | Acc3 ↑ | F1_macro ↑ | $S_{val}$ ↑ | Agreement ↑ |
|---|---:|---:|---:|---:|---:|---:|
| valid / clean | 0.6015 | 0.6328 | 0.6113 | 0.5789 | 0.726581 | 0.7788 |
| valid / masked（static，q_md5=`99f9fcef`） | 0.610864 | 0.621292 | 0.6250 | 0.592564 | 0.7316 | 0.7747 |
| test / clean | 0.645594 | 0.668035 | 0.664374 | 0.604384 | 0.748794 | 0.8363 |
| test / masked（static，q_md5=`469a4a6f`） | 0.657176 | 0.657214 | 0.653370 | 0.595083 | 0.741883 | 0.8294 |

表注：F0v2 = 冻结主模型（`outputs/f0v2/checkpoints/best.pt`，md5 `d8c5581ac4329746037a78d7cb1ab8f3`，best epoch 6/14，训练 411.8 s，1.98 M 参数，`p_lomo=0`）；数据集 `aligned_50`（valid 728 / test 727），seed=42，mask_source=static。
**valid 侧 Gap**：`Gap_MAE +0.0094 / Gap_Corr +0.0115 / Gap_Acc −0.0137 / Gap_F1 −0.0137`——MAE 与 Corr 有轻微退化，Acc3 与 F1 的 Gap 为负（masked 略优于 clean），后者落在单 seed 波动范围内（§8.7）。

#### 8.6.2 主消融：F1 / F2 / F0v2（valid）

**valid 四指标**

| 实验 | clean MAE | clean Corr | clean Acc3 | clean F1 | masked MAE | masked Corr | masked Acc3 | masked F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1（仅 clean 训练，mask_prob=0） | 0.6099 | 0.6416 | 0.6277 | 0.5895 | 0.6243 | 0.6213 | 0.6126 | 0.5765 |
| F2（随机连续置零 + 普通动态门控，保留掩码池化和重建） | 0.5864 | 0.6644 | 0.6291 | 0.5681 | 0.6023 | 0.6366 | 0.6236 | 0.5648 |
| **F0v2（完整模型）** | 0.6015 | 0.6328 | 0.6113 | 0.5789 | **0.610864** | 0.621292 | 0.6250 | **0.592564** |

**$S_{val}$ 与 Gap（Gap 越小越好）**

| 实验 | $S_{val}$(clean) | $S_{val}$(masked) | Gap_MAE | Gap_Corr | Gap_Acc | Gap_F1 |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 0.73410 | 0.72392 | +0.0144 | +0.0203 | +0.0151 | +0.0131 |
| F2 | 0.73292 | 0.72659 | +0.0158 | +0.0278 | +0.0055 | +0.0033 |
| **F0v2** | 0.726581 | **0.7316** | **+0.0094** | **+0.0115** | **−0.0137** | **−0.0137** |

**结论**：F1 与 F2 同时改变训练增强、有效重建监督和模型结构，无法单独归因。静态缺失验证集上，F2 的 MAE 和 Corr 最好，F0v2 的 Acc3、Macro-F1 和综合分最高（F1/F2/F0v2 三组对比）。这些结果来自单次训练。

> **归档说明**　原交付包中的“无动态门控”是历史误称。F2 关闭缺失嵌入、注意力键屏蔽、门控的可用性输入及硬屏蔽，仍由 MLP 与 softmax 逐样本计算权重。比较增强可参考 F1 与 F3，比较重建可参考 F3 与 F0v2。训练早停用固定在线掩码，本节汇报静态掩码。所有原始权重、表格和数值均保留。

#### 8.6.3 补充消融：F3（去重建）/ F4（去 cross-attention）

| 实验 | 划分/视图 | MAE ↓ | Corr ↑ | Acc3 ↑ | F1_macro ↑ |
|---|---|---:|---:|---:|---:|
| F3（$\lambda_{\text{rec}}=0$） | valid / masked | 0.6093 | 0.6276 | 0.6154 | 0.5734 |
| F3 | test / masked | 0.6586 | 0.6564 | 0.6479 | 0.5793 |
| F3 | valid / clean | 0.6009 | 0.6393 | 0.6140 | 0.5695 |
| F3 | test / clean | 0.6492 | 0.6666 | 0.6671 | 0.5987 |
| F4（`use_cross=false`） | valid / masked | 0.6242 | 0.6184 | 0.6168 | 0.5876 |
| F4 | test / masked | 0.6523 | 0.6619 | 0.6465 | 0.5889 |
| F4 | valid / clean | 0.6136 | 0.6312 | 0.6099 | 0.5783 |
| F4 | test / clean | 0.6442 | 0.6705 | 0.6616 | 0.5967 |

> **注意**：F3/F4 相对 F0v2 的变化均处于**单 seed 约 ±0.01 的波动范围内**，仅作辅助观察，**不作显著性结论**。

#### 8.6.4 缺失率 / 缺失时长规律（F0v2 checkpoint，valid n=728，controlled perturbation）

协议：同一 checkpoint、三模态共享同一连续区间、`middle` 位置；`L_shared` 中位 22，**15 条 `L_shared=0` 的样本恒不可掩码**。题面的"缺失时长"在 `aligned_50` 条件下以**连续缺失的对齐位置数** $L_{\text{miss}}$ 表示，$r=L_{\text{miss}}/L_{\text{shared}}$。

| r | $L_{\text{miss}}$ 中位 | MAE ↓ | Corr ↑ | Acc3 ↑ | F1_macro ↑ |
|---|---:|---:|---:|---:|---:|
| 0.0 | 0 | 0.6015 | 0.6328 | 0.6113 | 0.5789 |
| 0.1 | 2 | 0.6005 | 0.6306 | 0.6140 | 0.5842 |
| 0.3 | 7 | 0.6006 | 0.6209 | 0.6099 | 0.5788 |
| 0.5 | 11 | 0.6113 | 0.6116 | 0.5962 | 0.5650 |

**结论**：总体上缺失程度增加会削弱模型性能；Corr 随 r 增加持续下降，小缺失率下 MAE/Acc/F1 存在轻微波动，r=0.5 时退化最明显。

#### 8.6.5 缺失模态类型规律（r=0.3，`middle`，单模态缺失）

| 缺失模态 | MAE ↓ | Corr ↑ | Acc3 ↑ | F1_macro ↑ | Δpred 中位 |
|---|---:|---:|---:|---:|---:|
| text | 0.6035 | 0.6192 | 0.6099 | 0.5771 | 0.0547 |
| audio | 0.6014 | 0.6343 | 0.6071 | 0.5739 | 0.0244 |
| vision | 0.5987 | 0.6335 | 0.6168 | 0.5817 | 0.0197 |

**结论**：文本缺失对回归性能和预测输出扰动影响最大；视觉模态缺失总体影响较弱；分类 F1 在不同模态之间差异较小，因此不作绝对排序。

#### 8.6.6 缺失位置规律（r=0.3，三模态全遮）

| 位置 | MAE ↓ | Corr ↑ | Acc3 ↑ | F1_macro ↑ |
|---|---:|---:|---:|---:|
| front | 0.6229 | 0.6088 | 0.5920 | 0.5526 |
| middle | 0.6006 | 0.6209 | 0.6099 | 0.5788 |
| back | 0.6130 | 0.6193 | 0.6154 | 0.5786 |

**结论**：前部缺失在四项指标上均表现最差，是最稳定的位置效应；middle 与 back 差异较小且不同指标下排序不完全一致。

#### 8.6.7 正式图（问题二最终版）

三张图的统一标注为**数据集 = valid、n = 728、checkpoint = F0v2、controlled perturbation**：

| 图 | 路径 |
|---|---|
| 缺失率–指标折线（对应 §8.6.4） | `problem2/outputs/final_problem2/figures/fig_rate_vs_metrics.png` |
| 模态类型效应（对应 §8.6.5） | `problem2/outputs/final_problem2/figures/fig_modality_type.png` |
| 位置效应（对应 §8.6.6） | `problem2/outputs/final_problem2/figures/fig_position.png` |

#### 8.6.8 典型错误案例（节选，来源 `problem2/outputs/f0v2/error_cases.md`）

| # | id | 真实（强度 / 极性） | 预测（强度 / 极性） | \|误差\| | 归因类别 | 一句解释 |
|---|---|---|---|---|---|---|
| 1 | `91844$_$5` | +3.000 / 正 | −1.489 / 负 | 4.489 | 语音噪声/韵律误导（推测） | 文本明确正面且路由权重 w_text=0.83 仍主导，该段音频能量为候选中最高、开头带填充音，故更可能是高能量韵律段与极端标签共同作用（无逐帧音频标注，证据间接）。 |
| 2 | `198112$_$9` | +2.333 / 正 | −0.995 / 负 | 3.328 | 文本歧义（褒贬混排） | 同一句先褒后贬，负面词密集出现在后半句；同时视觉支撑 L_v=25 < L_t=37。 |
| 3 | `135623$_$8` | −1.333 / 负 | +1.431 / 正 | 2.765 | 文本歧义（隐含负面/委婉） | "could have done a much better job" 以委婉形式表达负面，字面词偏正，属隐含否定失效。 |
| 4 | `198112$_$8` | +2.000 / 正 | −0.327 / 负 | 2.327 | 视觉弱表情（+ 短文本/结巴） | 文本仅 9 词且带结巴、视觉幅度 vM=0.429 远低于全测试集 p10=0.934、音频能量也偏低，三模态证据同时变弱时方向判反。 |
| 5 | `91844$_$7` | +0.667 / 正（边界） | −1.651 / 负 | 2.317 | 标签边界（弱标签 + 极短文本） | 文本仅一句短句（转折词开头 + 重复结巴），弱正标签被放大成较强相反极性。 |

**两条对照案例（clean 较准、missing 后误差变大；valid，$r=0.3$ / `middle` / 三模态全遮）**

| id | 真实（强度 / 极性） | clean 参照预测（\|误差\|） | r=0.3 全遮预测（\|误差\|） | Δerr | $L_{\text{shared}}$（缺失 7 帧占比） |
|---|---|---|---|---:|---|
| `2S00zYaVrtc$_$10` | −2.667 / 负 | −1.037（1.630） | −0.124（2.543） | +0.913 | 19（37%） |
| `rf0yDSeVEUA$_$0` | +2.333 / 正 | +1.787（0.546） | +1.060（1.274） | +0.728 | 27（26%） |

> 说明：两条对照样本的 Δpred 与 Δerr 逐位相同（同一极性方向），是"连续缺失抹掉极性证据 → 强度向 0 收缩"的直接表现；其归因分别为"负面强度集中在中段被 `middle` 区间抹掉"与"正面推广语的中段被遮蔽"。

#### 8.6.9 附件 3 最终预测摘要（F0v2；预测分布，非指标）

| 项目 | 值 |
|---|---|
| 预测行数 / 唯一 id 数 | 30 行 / 30 个唯一 id |
| 回归强度范围 | ∈ [−1.1386, 1.4711]（均值 0.2954）⊂ [-3,3] |
| 类别分布 | Negative 3 / Neutral 12 / Positive 15 |
| `n_all_missing[m]` / `n_all_modalities_missing` | text/audio/vision = 0/0/0；三模态全缺失 = 0 |
| checkpoint / 口径 | `problem2/outputs/f0v2/checkpoints/best.pt`（md5 `d8c5581ac4329746037a78d7cb1ab8f3`）；ROUTE_A、`aligned_50`、$L_{\min}=2$ |
| 提交 CSV | `problem2/outputs/final_problem2/problem2_attachment3_predictions.csv` |

> 附件 3 **无标签**，故只报预测分布，**不报 Accuracy / F1 / MAE / Corr**（§1.5、§6.5、§7.3）。

### 8.7 最终结论与局限

1. **主结果**：完成模型 F0v2 在 `aligned_50`、static benchmark、$p_{\text{LOMO}}=0$ 口径下，valid 与 test 的 clean/masked 四组指标见 §8.6.1；缺失退化幅度（Gap）在 MAE/Corr 上为轻微正值、在 Acc3/F1 上为轻微负值，均在单 seed 波动范围内。
2. **消融结论**：F1 与 F2 同时改变训练增强、有效重建监督和模型结构，无法单独归因。静态缺失验证集上，F2 的 MAE 和 Corr 最好，F0v2 的 Acc3、Macro-F1 和综合分最高（F1/F2/F0v2 三组对比）。这些结果来自单次训练。
3. **缺失程度**：总体上缺失程度增加会削弱模型性能；Corr 随 r 增加持续下降，小缺失率下 MAE/Acc/F1 存在轻微波动，r=0.5 时退化最明显（题面的"缺失时长"在 `aligned_50` 条件下以连续缺失位置数 $L_{\text{miss}}$ 表示，$r=L_{\text{miss}}/L_{\text{shared}}$）。
4. **模态类型**：文本缺失对回归性能和预测输出扰动影响最大；视觉模态缺失总体影响较弱；分类 F1 在不同模态之间差异较小，因此不作绝对排序。
5. **缺失位置**：前部缺失在四项指标上均表现最差，是最稳定的位置效应；middle 与 back 差异较小且不同指标下排序不完全一致。
6. **附件 3**：30 条专项数据已完成预测（分布见 §8.6.9），无标签故不报告任何指标。
7. **局限（如实声明）**：① **单 seed**（42），F3/F4 等补充消融的变化处于约 ±0.01 波动范围内，不构成显著性结论；② **F2 在 MAE/Corr 上优于 F0v2**，完整模型并非在所有单项指标上占优，已如实呈现；③ 规律实验为**单 checkpoint 的受控扰动**（简化版 F6），完整 $M\times R\times P$ 析因回归/MixedLM 未执行；④ **F0-a/F0-b/F0-c 三个开关未单独消融**（主模型已默认关闭，§8.1）；⑤ 附件 3 无标签，只能报告预测分布；⑥ `L_vision=0` 的样本（train 110 / valid 15 / test 28，共 153 条）视觉分支恒走 `e_null`，其影响未单独量化（§3.7 待裁定项 b）。

---

## 9. 文献机制与本文改造（论文正文可用稿）

### 9.1 两层引用结构

| 层 | 载体 | 纪律 |
|---|---|---|
| **第一层：正文中的机制出处** | 本报告 §9.2 每段机制句末的 `[n]` | 只声明"该机制在文献中存在"，不得表述为"文献证明本文结论" |
| **第二层：正式参考文献表** | §11（含本地 PDF 核对状态） | 标 ❌ 的文献**先补 PDF、逐条复核后**才允许页码级引用；否则只作无页码通用引用 |

> 编号说明：v1.0 的行内编号曾与文末清单错位，本报告已**统一为 §11 的编号**（例如"EMT-DLFR 的 HLFR"归到 [1]，不再出现指向 AlignMamba 的编号）。

### 9.2 机制与改造（六个部分）

**（0）问题设定**：赛题规定缺失表现为**一个或多个模态中部分连续时间区间不可用**，并要求分析缺失模态类型、位置、时长对预测性能的影响。因此本文的改造目标不是"处理整模态缺失"，而是**时间位置级的缺失感知与补偿**。

**（1）动态连续缺失增强。** EMT-DLFR [1] 通过对完整多模态序列随机施加特征掩码构造 incomplete view，并以完整/缺失数据联合训练；AUMDF [3] 在学生网络训练阶段设计模态随机缺失策略，以增强对不确定模态场景的适应；CMAD [2] 通过在 student 侧随机舍弃不同模态组合模拟缺失条件。与上述主要面向整模态缺失或随机帧擦除的方法不同，本文把随机扰动细化到**时间区间级**：训练阶段在线随机生成缺失模态组合、缺失比例与连续缺失位置，并混合"共享区间"与"独立区间"两种模式（§6.2），避免模型过拟合任一固定缺失模板。

**（2）显式缺失感知。** AUMDF [3] 在主干中显式处理缺失位置（多模态掩码 Transformer），并以噪声补偿向量替换低质特征；HyperEF [7] 为每个 utterance 的每个模态显式定义二值缺失掩码 $M_i=\{M^t_i,M^v_i,M^a_i\}$（原文：1 means available modality and 0 means missing modality），在构造超图节点时保留缺失节点的位置并将其值置零，再把对应的掩码嵌入加回节点表示（原文：introduce the corresponding embedded mask to all nodes，$v_i=v_i+\mathrm{embeding}(M_i)$），使 Masked Hypergraph Attention（MHGAT）能够区分可用与缺失模态；随后以 MHGAT 条件信息指导扩散模型在潜空间恢复缺失模态特征，并约束恢复结果与可用模态的语义一致性。本文将这一**模态级**缺失状态编码细化为**时间位置级**可用性编码 $a_{m,t}$，并进一步区分**真实缺失**与**padding**（§4.1）。

**（3）跨模态特征恢复。** EMT-DLFR [1] 的低层特征恢复（Low-Level Feature Restoration, LLFR）利用可用的**模态内与跨模态线索**恢复被遮蔽的局部特征；P-RMF [4] 亦设置数据重建模块，通过可用信息恢复缺失的细粒度语义；HyperEF [7] 则以条件扩散在潜空间恢复缺失模态特征。因此本文不直接由单模态编码 $H_m$ 重建缺失区域，而是先构造跨模态增强表示

$$\tilde H_m=H_m+\mathrm{CrossAttn}(H_m,H_{\neg m},H_{\neg m}),\qquad \hat X_m=D_m(\tilde H_m)$$

并**仅在人工遮蔽位置**计算

$$\mathcal L_{\text{rec}}=\sum_m\frac{\sum_t q_{m,t}\,\mathrm{SmoothL1}(\hat x_{m,t},x^{\text{clean}}_{m,t})}{\sum_t q_{m,t}+\varepsilon}$$

使编码器学到"某段语音缺失，但对应位置文本语义积极、视觉在微笑，则该位置的潜在情感信息应更可能为正"。

**（4）完整—缺失表示一致性。** EMT-DLFR [1] 把同一样本的完整序列与不完整序列视为两个观测视图，并以高层特征恢复（High-Level Feature Restoration, HLFR）拉近二者的高层表示，指出低层重建与高层表示恢复互补；CMAD [2] 指出缺失模态会造成完整 teacher 与缺失 student 之间的表示不一致并加以对齐；CmIR [10] 从因果推断角度以**不变性约束、互信息约束与重建约束**共同学习鲁棒的模态表示。据此本文建立局部缺失不变性假设 $Y(X)=Y(\mathcal M(X))$、$z(X)\approx z(\mathcal M(X))$，并采用余弦一致性损失

$$\mathcal L_{\text{con}}=1-\cos\big(z^{\text{miss}},\operatorname{sg}(z^{\text{clean}})\big)$$

$\operatorname{sg}$ 为 stop-gradient。该模块只在训练阶段启用，**不增加推理参数与推理时延，但训练阶段需额外一次完整视图前向**。

**（5）可用性感知动态融合。** AUMDF [3] 通过动态权重调整使模型在模态缺失或不可靠时优先利用更有效的信息；EMOE [5] 指出不同样本的模态重要度天然存在差异，并以路由网络学习样本级模态重要性分布（**其自身不处理缺失模态**，仅思想可借鉴）；P-RMF [4] 从模态不确定性角度利用动态权重进行鲁棒融合。因此本文设计可用性感知门控

$$\mathbf s=f([z_t;z_a;z_v;u_t;u_a;u_v;r_L])$$

并对完全不可用模态执行硬约束

$$s'_m=\begin{cases}s_m,&g_m=1,\\-\infty,&g_m=0,\end{cases}\qquad w_m=\frac{\exp(s'_m)}{\sum_j\exp(s'_j)},\qquad z=\sum_mw_mz_m$$

与"依靠网络自己学会降低缺失模态权重"不同，**物理上不存在的信息被禁止参与融合**。

**（6）文本主导与无锚点兜底。** TF-Mamba [6] 针对缺失模态情感分析设计文本感知增强与文本引导查询，利用文本中相对密集的情感语义辅助音频、视觉建模，故本文正常情况下仍保留 text-guided cross-modal interaction；但本题文本本身亦可能局部缺失，本文额外引入 learned fusion query 对剩余可用模态进行模态无关聚合，作为文本信息不足时的 fallback path。

### 9.3 模块 ← 文献 对照表

| 本文模块 | 主引用 | 辅助引用 |
|---|---|---|
| 在线动态连续掩码（§6.2） | EMT-DLFR [1] | AUMDF [3]、CMAD [2] |
| 缺失感知编码器 / 可用性嵌入（§5.2） | AUMDF [3] | HyperEF [7] |
| 跨模态特征恢复（§5.4） | EMT-DLFR [1] | P-RMF [4]、HyperEF [7] |
| clean–masked 表示一致性（§5.7） | EMT-DLFR [1] | CMAD [2]、CmIR [10] |
| 可用性感知动态融合（§5.5） | AUMDF [3] | EMOE [5]、P-RMF [4] |
| text-guided cross attention（§5.3 主路径） | TF-Mamba [6] | CMU-MOSEI/DFG [8] |
| learned fusion query 兜底（§5.3） | **本文改进** | EMOE [5] / HyperEF [7] 仅作思想背景 |
| 相对可用率 $u_m$ + 长度比 $r_L$（§4.3） | **本文针对数据结构定义** | 不必硬引 |
| all-missing 硬屏蔽与 safeguard（§5.2/§5.5） | **本文数值稳定性设计** | 不必硬引 |
| $M\times R\times P$ 析因缺失实验（§8.3） | **本文实验设计** | 赛题要求直接作为依据 |

**创新关系一句话（可写入摘要/引言）**：

> 已有研究告诉我们"随机缺失训练、重建、表示一致性、动态融合有效"；本文真正做的是把这些机制**适配到"连续局部时间段缺失"**，并解决由此派生的三个赛题特有问题——**padding 与真实缺失的混淆、显式可用率建模、文本锚点失效**，同时把"缺失规律分析"从分组统计升级为**受控析因实验**。

### 9.4 可直接写入论文的段落（建议稿）

**（1）问题与建模动机（问题二小节开头）**

> 赛题要求模型在一个或多个模态中部分连续时间区间不可用的条件下完成情感预测，并要求分析缺失模态类型、缺失位置与缺失时长对性能的影响。与整模态缺失设定不同，局部连续缺失会同时造成"信息缺失"与"信息错位"：模型既不能把缺失区间的零值当作真实特征，也不能把尾部零填充误判为缺失。因此本文在问题三 baseline 主干上做时间位置级改造，显式区分逐模态基础有效掩码 $b_{m,t}$ 与当前可用掩码 $a_{m,t}$，并以相对可用率 $u_m$ 与长度比 $r_L$ 共同刻画模态可靠性与句子长度，避免把"句子短"混淆为"缺失严重"。

**（2）缺失感知与跨模态补偿机制**

> 本文的建模链为"识别缺失 → 用其它模态补偿 → 保持高层语义稳定 → 再自适应融合"。识别侧，可用性嵌入与注意力屏蔽使缺失位置不作为信息源；补偿侧，重建分支不解码单模态表示，而是先以其它模态构造跨模态增强表示 $\tilde H_m$，再重建被遮蔽区间的特征；稳定侧，以余弦一致性约束 masked 视图与 clean 视图的高层情感表示接近（stop-gradient），该模块不增加推理参数与时延、仅增加训练期一次完整视图前向；融合侧，门控同时接收模态向量、相对可用率与长度比，并对完全不可用模态执行 $-\infty$ 硬屏蔽，使物理上不存在的信息被禁止参与融合。

**（3）缺失规律分析（受控扰动，而非分组统计）**

> 直接按缺失位置分组比较存在样本难度、缺失率与模态组合的三重混杂。本文在完整测试集上实施受控析因实验：对每一条样本构造"模态组合 × 缺失率 × 缺失位置"的全部条件并重复推理，以同一样本相对干净输入的**退化量** $\Delta\mathrm{MAE}$ 为响应变量，建立含交互项的析因模型，从而定量分离模态类型、缺失时长与位置的主效应与交互效应；官方随机缺失记录 `records.csv` 的分桶结果仅作为描述性统计并列报告。

---

## 10. 引用纪律（红线）

1. **文献不替代实测**。文献支撑的是"方法选择"与"解释可信性要求"，**不构成对本文模型性能的实证结论**；任何性能/主导性结论只能来自本报告实测（当前问题二**尚无实测**，故不得产出此类结论）。
2. **文献命名偏差（易误判）**。[1] EMT-DLFR 与 [6] TF-Mamba **已在本地**，但以功能命名存放（`problem3/reference/第二问相关1.pdf`、`第二问相关2.pdf`）。核验文献就位必须**打开 PDF 抽取首页/标题**，不能只看文件名——本次两处误判均源于此。建议统一复制/重命名到 `problem2/reference/`，使问题二目录自包含。
3. **机制归属不得扩大**。EMT-DLFR 的扰动是"随机特征掩码"、P-RMF 是"模态内随机帧擦除"、CMAD/AUMDF 是"整模态缺失/随机模态丢弃"、EMOE **不处理缺失**——不得把它们的设定直接表述为本文的"连续区间缺失设定"；差异必须在正文显式写出。
4. **引文更正记录（两次核对后的最终结论）**。HyperEF [7] **确实**使用了显式二值缺失掩码与掩码嵌入：原文定义 $M_i=\{M^t_i,M^v_i,M^a_i\}$，并写明 "1 means available modality and 0 means missing modality"；节点构造时 "we preserve the hyperedge relation and positions of missing nodes, only setting their values to zero. Then we introduce the corresponding embedded mask to all nodes: $v_i = v_i + \mathrm{embeding}(M_i)$"。此前"原文未出现 mask embedding / availability"的判断**已撤销**：关键词 `"mask embedding"` 命中 0 是因为原文措辞为 **"embedded mask" / `embeding(M_i)`**。引用 HyperEF 时**必须**保留"模态级二值掩码 + 掩码嵌入"表述，但**不得**说成时间位置级掩码（原文是 utterance 级模态可用性）；本文的贡献是把这一编码细化到时间位置级。
5. **不越级声称**。$u_m$/$r_L$ 定义、all-missing 硬屏蔽与 safeguard、learned fusion query、析因实验均表述为"针对本题设定所作适配"，不写"首次提出某类通用机制"。
6. **阈值纪律**。所有权重、阈值、超参只在 valid 上确定；test 与附件 3 不得反向参与调参。

---

## 11. 参考文献

> 本地状态以 `problem3/reference/` 实测为准；标 `(v)` 者本次已用 pypdf 抽取原文核对（节选见 §12）。

| 编号 | 文献 | 本地状态 | 本文用途 |
|---|---|---|---|
| [1] | Sun L, Lian Z, Liu B, Tao J. Efficient Multimodal Transformer with Dual-Level Feature Restoration for Robust Multimodal Sentiment Analysis. arXiv:2208.07589, 2023（EMT-DLFR） | ✅ 本地就位：`problem3/reference/第二问相关1.pdf` (v) | 随机特征掩码、LLFR、完整/缺失双视图、HLFR |
| [2] | Zhuang Y, Liu M, Bai W, et al. CMAD: Correlation-Aware and Modalities-Aware Distillation for Multimodal Sentiment Analysis with Missing Modalities. ICCV 2025. | ✅ `04_Zhuang_2025_CMAD.pdf` (v) | 缺失 teacher–student 表示不一致、CAFD、按组合困难度加权（MAR） |
| [3] | 王楠, 王淇, 欧阳丹彤. 基于知识蒸馏与动态调整机制的多模态情感分析模型（AUMDF）. 计算机学报, 2025, 48(8). DOI: 10.11897/SP.J.1016.2025.01923 | ✅ `10_基于知识蒸馏与动态调整机制….pdf` (v) | 模态随机缺失策略、动态权重调整、多模态掩码 Transformer、SRD 蒸馏 |
| [4] | Zhu A, Hu M, Wang X, et al. Proxy-Driven Robust Multimodal Sentiment Analysis with Incomplete Data（P-RMF）. ACL 2025: 22123–22138 | ✅ `05_Zhu_2025_Proxy_Driven_Robust_MSA.pdf` (v) | 高斯代理/不确定性、动态跨模态注入、数据重建、多缺失率报告惯例 |
| [5] | Fang Y, Huang W, Wan G, Su K, Ye M. EMOE: Modality-Specific Enhanced Dynamic Emotion Experts. CVPR 2025. | ✅ `07_Fang_2025_EMOE.pdf` (v) | 样本级模态重要度、router 熵正则（**不自带缺失设定**） |
| [6] | Li X, Cheng X, Miao D, Zhang X, Li Z. TF-Mamba: Text-enhanced Fusion Mamba with Missing Modalities for Robust Multimodal Sentiment Analysis. Findings of EMNLP 2025: 11252–11267. | ✅ 本地就位：`problem3/reference/第二问相关2.pdf` (v) | 文本主导的缺失模态融合（TME / TC-Mamba / TQ-Mamba）、text-guided query |
| [7] | Qiu X, Fang Y, Zhou Q, et al. Beyond Missing Modalities: Hypergraph Guided Diffusion for Uncertainty-Aware Multimodal Emotion Recognition（HyperEF）. CVPR 2026. | ✅ `02_Qiu_2026_Hypergraph_Conditioned_Diffusion.pdf` (v) | 缺失模态屏蔽 + 潜空间条件扩散恢复 + 恢复/可用模态语义一致性 |
| [8] | Zadeh A, Liang P P, Vanbriesen J, et al. Multimodal Language Analysis in the Wild: CMU-MOSEI Dataset and Interpretable Dynamic Fusion Graph. ACL 2018: 2236–2246. | ✅ `CMU_MOSEI_Original_ACL2018.pdf` | 数据集来源、intra-/cross-modal dynamics、动态融合依据 |
| [9] | Li Y, Xing Y, Lan X, et al. AlignMamba: Enhancing Multimodal Mamba with Local and Global Cross-modal Alignment. CVPR 2025. | ✅ `Li_AlignMamba_…_CVPR_2025_paper.pdf` (v) | 局部跨模态对齐 + MMD 全局分布对齐（$\mathcal L_{\text{con}}$ 备选变体） |
| [10] | Mai S, Han S. Learning Invariant Modality Representation for Robust Multimodal Learning from a Causal Inference Perspective（CmIR）. ACL 2026 (Vol.1): 45698–45721. | ✅ `06_Mai_2026_Causal_Invariant_Modality_Representation.pdf` (v) | 不变性/互信息/重建三约束；"扰动下情感不变"的理论解释 |

**篇幅受限时的最小引用集（建议保留 7 篇）**：[1] [2] [3] [4] [5] [7] [10]——已足以覆盖 §9.3 全部机制的出处与本文改造的对照；[6] [8] [9] 视篇幅取舍（[8] 为数据集出处，若正文引用 MOSEI 惯例则建议保留）。

---

## 12. 本地文献核对记录（可复现）

### 12.1 核对方式

```python
from pypdf import PdfReader
r = PdfReader("problem3/reference/02_Qiu_2026_Hypergraph_Conditioned_Diffusion.pdf")
text = "\n".join((p.extract_text() or "") for p in r.pages)   # 再按关键词定位语句
```

执行环境：`D:\Anaconda3\envs\multimodal\python.exe`，pypdf 6.19.0（2026-09-26 执行）。
注意：PDF 含 CID 字体时抽取结果可能出现替换字符（U+FFFD），此类文献的结论需人工复核。

### 12.2 核对结果（原文节选）

| 文献 | 抽取到的关键语句（节选） | 与本文引用的关系 |
|---|---|---|
| HyperEF [7]（*Beyond Missing Modalities…*，作者 Xihang Qiu, Yuhao Fang, Qing Zhou, Bin Zhai, Jialong Hong, Wanpeng Zhang, Yao Lu, Ye Zhang, Chun Li；深圳北理莫斯科大学 / 北京理工大学） | "…we define a corresponding mask for each modality of every utterance: $M=\{M_1,\dots,M_N\}$…where **1 means available modality and 0 means missing modality**"；"When constructing node $v_i$, we preserve the hyperedge relation and positions of missing nodes, only setting their values to zero. Then we introduce the corresponding **embedded mask** to all nodes: $v_i=v_i+\mathrm{embeding}(M_i)$"；"we propose **Masked Hypergraph Attention (MHGAT)** conditioned diffusion model to **recover latent features of missing modalities in the latent space**" | ✅ 支撑"模态级显式二值缺失掩码 + 掩码嵌入 + MHGAT 条件扩散潜空间恢复 + 恢复/可用模态语义一致性"。**更正说明**：上一版曾据关键词 `mask embedding`、`availability` 命中 0 否认该机制，现撤销——原文措辞为 "embedded mask" 与 "1 means available modality and 0 means missing modality" |
| CMAD [2] | "…$D^{w,g}_i=\mathcal L_{\text{TASK}}(y^w_i,y_i)$… A higher value of $D^{t,g}_i$ indicates a **harder sample**, as it is more difficult to predict even with all modalities. The difficulty of each modality combination, **after eliminating the sample difficulty**, is computed by comparing…"（p. 4629） | ✅ 支撑"按缺失组合的相对困难度加权"（MAR），并**佐证 §8.3 控制样本难度的必要性**（原文明确"eliminating the sample difficulty"） |
| AUMDF [3] | "…设计了一种**模态随机缺失策略**，以增强模型对不确定模态场景的适应能力。此外，引入了**动态权重调整模块**和**多模态掩码 Transformer**…设计了**对比样本蒸馏**和**基于相似性的表示蒸馏**机制…"；文中综述："Sun 等人[40] 提出一种**双层特征重建**机制，通过低级特征重建隐式引导模型从不完整数据中学习语义信息" | ✅ 支撑"随机缺失训练、动态权重、掩码主干、表示蒸馏"；同时是 EMT-DLFR（= Sun 等 [40]）"面向随机特征缺失的重建"这一机制归属的旁证（该文已本地就位，见 §12.3） |
| P-RMF [4] | "…we combine the quantified modality **intrinsic uncertainty** to learn stable multimodal joint representation (i.e., **proxy modality**), which is further enhanced through **multi-layer dynamic cross-modal injection** to increase its diversity."；文中将既有方法分为 "**reconstruction-based methods**（Lian et al., 2023 …）" | ✅ 支撑"不确定性动态融合 + 重建类方法" |
| CmIR [10] | "…preserving sufficient information from the raw inputs via **invariance constraint, mutual information constraint, and reconstruction constraint**."（ACL 2026 Vol.1, pp. 45698–45721） | ✅ 支撑 §9.2(4) 的"不变性 + 重建"联合约束表述 |
| AlignMamba [9] | "…we propose a **global cross-modal alignment loss based on Maximum Mean Discrepancy to implicitly enforce the consistency between different modal distributions**."（CVPR 2025；Yan Li, Yifei Xing, Xiangyuan Lan, Xin Li, Haifeng Chen, Dongmei Jiang） | ✅ 支撑 $\mathcal L_{\text{con}}$ 的 MMD 备选变体（F7） |
| EMT-DLFR [1]（`第二问相关1.pdf`，首页确认标题与 Licai Sun, Zheng Lian, Bin Liu, Jianhua Tao 四位作者） | "…DLFR follows TFR-Net and tries to reconstruct the missing parts by exploiting available intra- and inter-modal clues using multiple stacked layers in EMT, i.e, the **Low-Level Feature Restoration (LLFR)**…"；"…it innovatively regards complete and incomplete data as two different views of one sample, and utilize siamese representation learning to explicitly attract high-level representations of incomplete and complete views in the latent space, i.e., **High-Level Feature Restoration (HLFR)**… Nevertheless, they are complementary to each other." | ✅ 支撑 §9.2(1)(3)(4)：随机特征缺失、LLFR、完整/缺失双视图、HLFR，以及"低层重建与高层表示恢复互补" |
| TF-Mamba [6]（`第二问相关2.pdf`，首页：Findings of the ACL: EMNLP 2025, pages 11252–11267） | "TF-Mamba features three core text-dominant components: **Text-aware Modality Enhancement (TME)**, **Text-based Context Mamba (TC-Mamba)**, and **Text-guided Query Mamba (TQ-Mamba)**…TQ-Mamba queries text-guided multimodal information and learns joint representations for sentiment prediction" | ✅ 支撑 §9.2(6)：文本主导的缺失模态融合与 text-guided query |

### 12.3 文献命名偏差与误判更正（教训）

| 文献 | 状态 | 说明 |
|---|---|---|
| [1] EMT-DLFR、[6] TF-Mamba | ✅ **本地就位** | 两篇文献以**功能命名**存放于 `problem3/reference/`：`第二问相关1.pdf` = EMT-DLFR（*Efficient Multimodal Transformer with Dual-Level Feature Restoration…*）、`第二问相关2.pdf` = TF-Mamba（*TF-Mamba: Text-enhanced Fusion Mamba with Missing Modalities…*）。此前按文件名判定"未就位"是**误判**：文件名不含题名，检索文件名无法命中；打开 PDF 抽取首页后，标题、作者、页码与原拟引用完全一致 |

**方法论教训**：核验文献就位必须**打开 PDF 抽取首页/标题**，不能只看文件名，也不能用单一关键词的检索命中数推断"原文没有某机制"（本次两处误判均源于此）；这与问题三"核验数据就位须直查文件系统"属同类教训。

**整理建议**：把这两份 PDF 以规范文件名复制/重命名到 `problem2/reference/`（如 `01_Sun_2023_EMT-DLFR.pdf`、`06_Li_2025_TF-Mamba.pdf`），或在 `problem2/reference/README.md` 中登记"文件原名 ↔ 文献"映射，使问题二目录自包含。

---

## 13. 风险与待验证项

| 编号 | 风险 | 等级 | 应对 |
|---|---|---|---|
| R-1 | 附件 3 无 768 维 text 特征 | **P0** | 阶段 0 先做 `text_bert → text` 重建一致性实验，决定路线 A/B（§3.4） |
| R-2 | 预处理顺序颠倒导致缺失感知失效 | **P0** | §6.1 唯一入口函数 + 单测 T-1 |
| R-3 | 整模态缺失导致 attention NaN 或门控越权 | **P0** | §5.2 all-missing 分支 + §5.5 硬屏蔽 + 单测 T-3/T-4 |
| R-4 | $u_m$ 被 padding 污染 | **P1** | §4.3 双掩码 + $r_L$ 分离长度信息 + 单测 T-2 |
| R-5 | 静态 mask 训练学到"掩码生成器" | **P1** | §6.2 在线动态掩码为主分布；静态副本仅 benchmark |
| R-6 | 模块过多、4850 条数据下过拟合 | 中 | 首版只上五件套；F7–F9 按需；每加一个模块必须单模块消融 |
| R-7 | 文档路径偏差：`introduction2.md` 指向不存在的 `problem2/prepare_data.py` | 低 | 实际路径 `problem2/随机掩码后的数据集/prepare_data.py`；提交流程统一 |
| R-8 | 附件 3 缺失模式与自建分布不一致 | 中 | 在线增广覆盖共享/独立两种区间模式（主协议 $p_{\text{LOMO}}=0$），整模态缺失由单独 stress test 覆盖（§8.4）；F6 报告各组合敏感性 |
| R-9 | 附件 3 仅 30 条且无标签 | 固有 | 以 masked test 指标为代理证据，论文显式说明 |
| R-10 | 问题二结果与问题三 E0 被误作直接对标 | 中 | E0 用 unaligned（500），问题二用 aligned_50；**只作量级参照**，结论表须标注输入版本 |
| R-11 | 附件 3 的逐模态支持区间估计 $b_{m,t}^{\text{obs}}$ 与尾部 padding 不可辨识 | 中 | 在论文中显式声明该 identifiability 限制（§4.1）；报告中标注受影响样本占比（推理时统计） |
| R-12 | F6 重复测量（每样本 105 次）违反 OLS 独立性假设 | 中 | 主模型用样本随机截距的线性混合效应模型；退路为按样本聚类稳健标准误（§8.3.3） |
| R-13 | 训练期对回归输出硬 clamp 导致越界样本梯度为 0 | 中 | 训练保持 raw（或 $3\tanh$），仅在评价/提交时 clip（§5.6） |
| R-14 | 回归–分类一致性损失的"软中性区间"与官方 Neutral 定义不完全一致 | 低 | 首版 $\lambda_p=0$（仅消融）；Agreement 无条件报告；仅在 valid 证明有效后纳入（§5.6） |
| R-15 | 环境缺件：`multimodal` 未装 `transformers`、`statsmodels` | 低（已缓解） | 阶段 0 已在 `scholarflow`（transformers 4.48.3）完成；F6 前安装 `statsmodels` 或改用 numpy 实现的聚类稳健标准误 |
| R-16 | 文本 padding 行非零导致 $b_t$ 若用"跨模态非零并集"即恒为常数 | **P0（已处置）** | 改用**逐模态** $b_{m,t}=\mathbf 1[t<L_m]$（clean 视图）+ $a=b(1-q)$；文本长度取 attention_mask（§4.1、单测 T-8/T-11） |
| R-17 | 零检测的假缺失（音频/视觉位置 0 等） | 中（已量化） | 训练/验证期用已知真值 $q$（不零检测）；附件 3 推理期以连续零游程 ≥ $L_{\min}=2$ 判缺失，$\{1,2,3\}$ 仅作敏感性分析（§4.1、§6.2） |
| R-18 | `scholarflow` 环境 numpy BLAS `dot` 路径硬崩溃（exit=127、无 traceback） | 中（已规避） | 脚本所有范数改为显式规约；见附录 A 环境说明 |
| R-19 | 训练期误用零检测代替已知真值 $q$，把自然零值当缺失 | **P0（已定性处置）** | 训练/验证期一律 $a=b(1-q)$；零游程推断仅用于附件 3 且主口径 $L_{\min}=2$（§4.1、§6.2） |
| R-20 | v1 静态 benchmark 的区间抽取基准失真（valid_len 恒为 50） | 中（已处置） | 已按逐模态 support 重生成 v2 并冻结，旧版保留为 `*_v1_validlen50.*`（§3.3） |
| R-21 | F0 的 masked 评测掩码来源未确认（在线增广 q vs 冻结 benchmark records 真值 q）；test/masked 出现 12 次"三模态全缺失"、vision 整模态缺失 41/52 | **P0（已闭环）** | 根因=评测误用在线增广 q（含 p_LOMO 整段置零）→ 已修复为默认 static；12 次三模态全空与 vision 41/52 的成因已查清（§3.7、§3.8） |

---

## 附录 A：关键命令（阶段 0 已完成；阶段 1 起为计划）

```bash
cd problem2
conda activate multimodal

# 阶段 0（已完成，ROUTE_A）：附件3 文本接口一致性 + 零结构审计
#   环境用 scholarflow（transformers 4.48.3 / torch 2.5.1+cu124），模型与 tokenizer 走本机 HF 缓存
PYTHONIOENCODING=utf-8 /d/Anaconda3/envs/scholarflow/python.exe -u -m src.verify_text_interface \
    --n 200 --seed 42 --device cpu
# 产物：outputs/phase0/{phase0_text_interface.json, phase0_text_interface.csv, phase0_summary.md}
#      outputs/phase0/structure_audit.txt（零结构审计）
# ⚠ 环境陷阱：scholarflow 的 numpy 1.26.4 在 BLAS dot 路径（np.linalg.norm(整阵)、x @ y）会硬崩溃
#   （无 traceback、exit=127）；np.linalg.norm(x, axis=-1) 属规约路径、正常。脚本已全部改用显式规约。

# 阶段 1：双份缓存（干净 + 静态 benchmark 掩码）
python -m src.prepare_cache --input data/train/aligned_50.pkl \
    --masked 随机掩码后的数据集/aligned_50_static_shared_mask.pkl

# 阶段 1 单测（红线 T-1…T-11，见 §5.8）
python -m pytest tests/ -q

# 阶段 3：训练 F0（在线动态掩码 + 联合早停）
python -m src.train --config configs/default.yaml
# 产物：outputs/f0/{checkpoints/best.pt, logs/{train.log,history.csv}, figures/loss_curve.png}

# F0v2 重训（主协议 p_LOMO=0，正式参照）
python -m src.train --config configs/default.yaml --run-name f0v2     # 配置 p_lomo=0

# 阶段 4：评测（clean/masked × valid/test 四组）+ 附件3 推理 + leaderboard
python -m src.evaluate --config configs/default.yaml --mask-source static   # 默认；冻结 benchmark 真值 q
python -m src.evaluate --config configs/default.yaml --mask-source online   # 旧口径，仅作对照
python -m src.predict_attachment3 --config configs/default.yaml
# 产物：outputs/{f0,f0_static,f0_online}/{valid_metrics.json,test_metrics.json,predictions.csv}、
#       results/{leaderboard.csv, problem2_attachment3_predictions.csv}

# 审计与受控 r 扫描（不重训，同一 checkpoint）
python -m src.audit_data                       # → outputs/phase1/data_audit.txt
python -m src.mask_sweep --checkpoint outputs/f0/checkpoints/best.pt   # → outputs/f0/mask_sweep.{csv,json}

# 阶段 5：受控析因缺失实验（F6）
python -m src.factorial_eval --config configs/default.yaml
# 产物：outputs/f6/{factorial_delta.csv, factorial_effects.json, figures/effect_*.png}
```

---

## 附录 B：核心数据规格速查

| 项目 | 值 |
|---|---|
| 样本总数 | 4850（train 3395 / valid 728 / test 727） |
| 文本特征 | (N, 50, 768) float32，**无 mask 字段** |
| 语音特征 | (N, 50, 74) float64（aligned；未对齐版本为 (N, 500, 74) float32 零填充 + mask） |
| 视觉特征 | (N, 50, 35) float64（aligned；未对齐版本为 (N, 500, 35)） |
| `text_bert` | (N, 3, 50) int64 = [input_ids, attention_mask, token_type_ids] |
| 回归标签 | `regression_labels` ∈ [-3, 3]，不归一化 |
| 分类标签 | `classification_labels` / annotation ∈ {Negative, Neutral, Positive} |
| 文件大小 | `aligned_50.pkl` 993,842,861 B；掩码副本 993,843,149 B（**均超 50 MB，不入提交附件**） |
| 静态掩码记录 | `static_shared_mask_records.csv` 4851 行（表头 + 4850 条） |
| 专项测试集 | 附件 3：`problem2/data/test/{对齐版本,未对齐版本}/附件3_*.pkl`，两版各 30 条 |
| 缓存计划 | `problem2/data/cache/{clean,masked}/{train,valid,test}/`（.npy + meta.npz，格式同问题三） |
| 问题三 E0 参照（**不可直接对标**） | test：MAE 0.6348 / Corr 0.6639 / Acc3 0.6836 / F1_macro 0.6163（输入为 unaligned 500） |
| 阶段 0 文本接口结论 | **ROUTE_A**：tokenizer id/mask/token_type_ids 一致率均 1.0000；特征配方 = 最后一层 hidden state + attention_mask，cos 中位 1.00000、相对 L2 1.724e-06（抽样 200，seed=42） |
| 阶段 0 零结构（附件 3，60 条模态级记录） | 模态有效长度中位 20、有效区间零占比中位 22%（8%–52%）、全长零占比中位 73%（32%–88%）；最长内部零游程中位 2、最大 4 |
| 逐模态支持长度与 benchmark v2（实测） | L_shared（共享区间基准）min/中位/max = 2 / **21（train）、22（全量）** / 50（中位数口径按划分分别统计）；L_hat ≡ L_text 共 4850/4850；v2 平均缺失率 29.79%（范围 7.14%–50.00%）；v1 保留为 *_v1_validlen50.*（其 35.1% 区间与 [0,L̂) 无交集） |

---

## 附录 C：依据—文献对应表

| 设计决策 | 依据等级 | 来源 | 证据/说明 |
|---|---|---|---|
| 缺失表现为"一个或多个模态的部分连续时间区间不可用" | **赛题强制** | 赛题原文（问题二部分） | 决定本文采用**区间级**而非帧级/整模态级缺失建模 |
| 需分析缺失模态类型、位置、时长的影响 | **赛题强制** | 赛题原文 | 直接对应 §8.2/§8.3 三因素实验设计 |
| 分类阈值/类别映射只在验证集确定 | **赛题强制** | `问题2提交材料说明.md` §4.1-5 | §7.3 |
| 消融须含"无缺失增强 / 仅随机置零 / 完整鲁棒模型" | **赛题强制** | `问题2提交材料说明.md` §4.3 | 对应 F1 / F2 / F0，F2 仅为近似对照，详见 §8.6.2 |
| 指标 MAE / Pearson / Accuracy / F1（macro） | **赛题强制** | 赛题原文 + 问题三口径 | 复用 `problem3/src/metrics.py` |
| masked valid 选模、masked test 仅最终评估、附件 3 不再掩码 | **赛题要求** | `问题2提交材料说明.md` §2.3 | §6.4/§6.5/§7.3 |
| 缺失位置显式建模（可用性掩码 + 掩码注意力） | 文献惯例 | AUMDF [3]、HyperEF [7] | §9.2(2)（HyperEF 为模态级二值掩码 + 掩码嵌入，本文细化到时间位置级） |
| 随机缺失增强 / 干净–缺失混合训练 | 文献惯例 | EMT-DLFR [1]、AUMDF [3]、CMAD [2]、P-RMF [4] | §9.2(1)、§6.2 |
| 缺失特征重建（跨模态线索） | 文献惯例 | EMT-DLFR [1] LLFR、P-RMF [4]、HyperEF [7] | §9.2(3) |
| 高层表示一致性（完整 vs 缺失视图） | 文献惯例 | EMT-DLFR [1] HLFR、CMAD [2]、CmIR [10] | §9.2(4) |
| 动态权重融合（路由权重可解释） | 文献惯例 | CMU-MOSEI/DFG [8]、AUMDF [3]、EMOE [5] | §9.2(5)；**$w$ 只作路由权重**（问题三已实证 $w$ 与 $C_m$ 弱一致） |
| 文本主导的跨模态交互 | 文献惯例 | TF-Mamba [6]（本地就位）、DFG [8] | §9.2(6) |
| 在线动态掩码取代静态固定掩码 | **本文适配** | 赛题设定 + 上述文献 | 官方未要求多模态共享同一区间 |
| $u_m$ 除以真实有效长度 + 长度比 $r_L$ | **本文适配** | 本题数据格式（无 lengths 字段） | §4.3；不套用文献 |
| 训练期 $b_{m,t}$ 取自 clean 视图 / 附件 3 用 $b_{m,t}^{\text{obs}}$ | **本文适配** | 本题数据格式（在线增广含三模态共享缺失） | §4.1；含不可辨识性声明 |
| 回归输出训练期不 clamp、评价期 clip | **本文工程决定** | 梯度可达性 | §5.6 |
| F6 用混合效应模型 / 聚类稳健标准误 | **本文统计设计** | 重复测量设计 | §8.3.3；CMAD [2] 的"消除样本难度"思路作旁证 |
| all-missing 硬屏蔽与全局先验 safeguard | **本文工程/数值设计** | — | §5.2/§5.5 |
| 四项归一化联合早停分数 $S_{val}$ | **本文设计** | 赛题双任务评价要求 | §7.2；含 Corr，回归裁剪至 [-3,3] |
| $M\times R\times P$ 受控析因实验 | **本文实验设计** | 赛题"分析类型/位置/时长影响" | §8.3；CMAD [2] 的"消除样本难度"思路可作方法旁证 |
| 仅统计 train 有效帧做 z-score、缺失/padding 置零 | 通用规范 | — | §6.1（防泄漏与防"缺失被标准化成非零"） |
| 模型/工程细节（缓存、目录、seed、AMP） | 通用工程规范 | 问题三基建 | 无需引用 |

---

## 附录 D：文档版本记录

| 版本 | 日期 | 变更内容 |
|---|---|---|
| v1.0 | 2026-09-26 | **首次编写**（设计阶段，无实测结果）。基于对 v1.0 方案设计的评审（P0/P1/P2 共 11 项）成文：① 建立文档信息与执行状态声明（明确"问题二尚未执行"）与 §1.3 方案结论摘要；② §3 汇总已核实数据事实（文件大小、4850 行记录、附件 3 两版各 30 条、静态掩码统计）并记录 `introduction2.md` 路径偏差；③ §4 给出双掩码、扰动算子与不变性假设、$\hat L$/$u_m$/$r_L$ 定义（修正 v1.0 的 `avail.mean()` 分母问题）；④ §5 给出五件套模型设计（all-missing 分支、fusion query 兜底、跨模态重建、硬屏蔽 + safeguard、回归–分类一致性、clean–masked 表示一致性含成本声明）与 §5.8 实现红线单测清单；⑤ §6 写死"先检测 → 再标准化 → 再置零"唯一入口，训练主分布改为在线动态掩码、静态副本降级为 benchmark；⑥ §7.2 给出含 Corr 的四项归一化联合早停分数；⑦ §8 给出 F0–F9 实验计划，其中 F6 升级为 $M\times R\times P$ 受控析因实验（含退化量定义、析因模型、统计口径与"描述性 vs 受控"定位）；⑧ §9 建立两层引用结构并给出"文献机制与本文改造"六段成文稿、模块←文献对照表、创新关系一句话、三段可直接写入论文的建议稿；⑨ §10 六条引用纪律（含 HyperEF 表述更正的红线）；⑩ §11 十篇参考文献（标注本地 PDF 状态与最小引用集）；⑪ §12 本地文献核对记录（pypdf 抽取原文节选，含 HyperEF `mask embedding`/`availability` 命中 0 的更正依据）；⑫ §13 编号化风险表；附录 A–D。配套同步：`problem2/方案设计.md` 升至 v2.0 |
| v1.1 | 2026-09-26 | **按第二轮核查意见修订**。① **撤销并更正 HyperEF 引文判断**：原文确有"模态级二值缺失掩码 + 掩码嵌入"（`embedded mask` / `v_i=v_i+embeding(M_i)`，1=available / 0=missing），上一版据关键词 `mask embedding` 命中 0 而否认该机制属检索方法错误；§9.2(2)、§10-4、§12.2、附录 C 同步更正。② **P0 建模口径**：训练期基础有效掩码改为取自 clean 视图 $b_t^{\text{clean}}$，附件 3 只能取估计量 $\hat b_t=\mathbf 1[t<\hat L]$，并新增**可辨识性声明**（§4.1）；可用性嵌入改为三状态 $e_{\text{valid}}/e_{\text{missing}}/e_{\text{pad}}$（§5.2）；回归输出训练期不 clamp、评价期 clip（§5.6），早停对 Corr=NaN 按 0 计并记日志（§7.2）。③ **F6 统计口径**：明确仅 $\Delta$MAE 与正确性差可逐样本分解，F1/Corr 按条件总体计算 + 样本 bootstrap CI；重复测量改用线性混合效应模型（样本随机截距）或聚类稳健标准误（§8.3.3）。④ **一致性损失**默认改为 $\lambda_p=0$（仅消融），Agreement 无条件报告（§5.6）。⑤ 附件 3 表述改为"本文选用 aligned 专项集 30 条；赛题另提供 unaligned 版 30 条，共 60 个文件"（§3.1）。⑥ **[1] EMT-DLFR、[6] TF-Mamba 更改为本地就位**（`第二问相关1/2.pdf`，已抽文核对），§12.3 改写为命名偏差与误判更正记录。⑦ §5.8 新增 T-8/T-9/T-10；§13 新增 R-11…R-15（含 `transformers`/`statsmodels` 缺件的阶段 0 阻塞项）。⑧ 修订遗留一致性收口：§10-2、§12.2、附录 C 的"未就位"表述与新结论对齐，T-7 与 T-9 口径统一，§8.3.3 删去重复的 OLS 公式（保留混合效应模型 + 聚类稳健标准误的对照说明）。 |
| v1.2 | 2026-09-26 | **写入阶段 0 实测结果并据其修正建模口径（仅文档 + 新增 `src/verify_text_interface.py` 与其产物）**。① 新增 §3.5（文本接口一致性：tokenizer 三项一致率均 1.0000；26 种组合中 `masked + 最后一层` cos 中位 1.00000、相对 L2 1.724e-06；**判定 ROUTE_A**）与 §3.6（零结构审计：音频位置 0 零 400/400、视觉 381/400 且 22/400 样本有 ≥3 帧内部游程、文本 padding 行非零）；② **§4.1 第二次修订**：$b_t$ 改为 $b_t=\mathbf 1[t<\hat L]$（原"跨模态非零并集"因文本 padding 非零而恒为常数，属 P0 缺陷），文本可用性改由 `attention_mask` 给出，并保留可辨识性声明、补充"该模态提前结束 vs 被擦除"合并说明；③ §3.2/§3.4/§5.2/§6.1 同步；④ §5.8 新增 T-11；⑤ §13 更新 R-15 并新增 R-16（文本 pad 致 $b_t$ 退化，已处置）、R-17（零检测假缺失，已量化）、R-18（scholarflow numpy BLAS 崩溃，已规避）；⑥ §1.2 进度表、§1.3 摘要第 9 条、附录 A/B 同步。本版**仍无任何问题二模型指标**。 |
| v1.3 | 2026-09-26 | **按 MVP 冻结（仅文档改动）**。新增 §1.5「MVP 范围冻结」：必须实现 / 保留但轻量（reconstruction = 简单 MLP decoder）/ 降为消融（$\mathcal L_{\text{con}}$、fusion query、回归–分类一致性）/ 不做（MMD、蒸馏、MAR、VAE、MoE、flow）/ 统计简化（MixedLM 不阻塞）/ 压缩执行顺序；**§4.1 口径变更**：训练/验证期可用性改用已知真值 $a=b(1-q)$，不再零检测；零游程推断（$\hat q$、$L_{\min}$）仅用于附件 3 且**主口径升为 $L_{\min}=2$**，$\{1,2,3\}$ 降为小型敏感性分析（§3.6、§6.1、§6.2 同步）；§5.4/§5.6/§5.7 明确三项开关地位；§5.8 标注首版必过项；§8.1 三开关判定规则、§8.3 F6 简化为三主效应 + bootstrap CI、§8.4 F7–F9 标为首版不做；§13 新增 R-19。本版仍**无任何问题二模型指标**。 |
| v1.4 | 2026-09-26 | **按 MVP 裁定把全局 $b_t$ 升级为逐模态 $b_{m,t}$（仅文档改动）**：§4.1 整节重写（$b_{m,t}=\mathbf 1[t<L_m]$、$a_{m,t}=b_{m,t}(1-q_{m,t})$、附件 3 用 $\hat q$ 且 $L_{\min}=2$；$L_{\text{hat}}$ 降级为分析量），并写明"逐模态 vs 跨模态并集"的两条理由（文本 padding 非零使并集退化为常数；训练/推理对称性，避免把 z-scored padding 当有效内容）；§5.2 三状态嵌入改为逐模态、§5.8 T-8/T-11 描述同步、§6.1 流程图、§1.5 必过项、§3.6 修正一收尾；§3.3 追加 v1→v2 benchmark 说明（数字待回填）；§13 更新 R-16、新增 R-20；§3.2/附录 B/文档信息同步。本版仍**无任何问题二模型指标**。⑧ 回填 benchmark v2 实测（§3.3 表格与 v1→v2 说明的数字改为全量实测值）、§4.3 的 $u_m$ 分母改为逐模态 $L_m$（与方案设计 §2.3 一致）、全文 $b_t$ 残留符号统一为 $b_{m,t}$、附录 B 补逐模态支持长度行。 |
| v1.5 | 2026-09-26 | **按 2026-09-26 用户裁定修订（仅文档改动）**。① **$p_{\text{LOMO}}$ 从正式主协议移除/降级**：题面强调"部分连续时间段不可用"而非整模态消失，故在线增广默认改为 $p_{\text{LOMO}}=0$、整模态缺失降级为**单独 robustness stress test**（§6.2、§8.4 Stress 行）；同时明确 **all-missing 分支仍必须保留**的两条理由——原始数据本身存在天然全零模态（实测 clean valid 15 条、clean test 28 条 vision 整模态全零，全库 153 条 $L_{\text{vision}}=0$）与数值安全（防 attention 全掩码 NaN、防不可用模态获得权重）（§1.5、§5.2、§5.5）。② **$L_{\min}$ 决策依据受限**：$L_{\min}\in\{1,2,3\}$ 只依据附件 2 的 train/valid 决定，附件 3 的任何统计（零游程、类别分布、强度分布、`n_all_missing` 等）不得反向决定该取值、mask 强度、模型结构或超参数（§6.2）。③ **实验纪律**：模型结构/超参数/决策规则与所有选模阈值只由 valid 决定，**test 不参与任何模型设计决策**，**F1 的决策依据只看 masked valid**（§1.5、§8.1）。④ **F5/F6 同时报告"缺失时长"**：口径定为 `缺失时长 → 连续缺失的对齐位置数 L_miss`、$r=L_{\text{miss}}/L_m$，三轴对应关系写为"缺失类型（$M$）—缺失位置（$P$）—缺失时长（$L_{\text{miss}}$ / $r$）"（§8.2、§8.3.2、§8.5）。⑤ **F0 状态标 provisional**：masked 视图的掩码来源正在审计（在线增广 $q$ vs 冻结 benchmark `records.csv` 真值 $q$），并核查 `test/masked` 出现的 12 次"三模态全缺失"与 vision 整模态缺失 41/52；§13 新增 R-21，§3.3、§8.1 与文档信息表同步标注。⑥ 小修：附录 B 的 `L_shared` 中位数改为"train 21 / 全量 22"并注明统计口径。 |

| v1.6 | 2026-09-26 | **写入阶段 0.5 审计与受控 r 扫描实测（仅文档改动 + 新增 `src/audit_data.py`、`src/mask_sweep.py` 与其产物）**。① **新增 §3.7**（数据与评测审计）：查明 F0 masked 评测误用在线增广 q 的根因（`evaluate.py` 改动前 `:139`、`:189-193`；`masks.py:361` 的 `p_lomo=0.05` 分支 → `masks.py:386-396` 整段置零）、12 次三模态全空的来源（`#{is_lomo∧K=3}` 与全空集合逐样本相等）、vision 41/52 的分解与 28 条 vision 全零的数据事实（110/15/28）、benchmark v2 一致性全 0 违规、扰动强度中位 0.2963/0.2857/0.2048、确定性逐位相等 PASS、修复方案与三项待裁定项；② **新增 §3.8**（static/online 对照）：同一 checkpoint 两套 masked 实测 + clean 两侧一致 + 结论（Corr −0.0147、Acc3 −0.0028、MAE +0.0039，排序方向不变；主口径定为 static）；③ **新增 §3.9**（受控 r 扫描）：主表、位置效应、Δpred 分位、掩码生效证据、配对诊断、判定与位置效应，明确可用于回答题面"缺失时长/位置影响规律"；④ 文档信息执行状态改为"阶段 0–2 已完成 + F0 已跑通"、§1.2 进度表、§1.3 摘要第 10 条与 §8.1/§8.6 回填 F0 static 四组数值、§13 R-21 改述为已闭环、附录 A 补命令与 F0v2 重训命令。本版仅 F0 一批实测，**F0v2 与 F1–F6 数值仍待回填**。 |
| v1.7 | 2026-09-26 | **问题二收尾回填（仅文档改动）**。① 新增 **§8.6 最终结果**：F0v2 正式主结果（clean/masked × valid/test + $S_{val}$ + Agreement，含 checkpoint md5 与 1.98 M 参数）、主消融 F1/F2/F0v2（clean/masked 四指标 + $S_{val}$ + 四项 Gap）、补充消融 F3/F4、缺失率/时长规律、模态类型规律、位置规律、三张正式图引用（`outputs/final_problem2/figures/`）、5 条错误案例（含 2 条"clean 较准、missing 后误差变大"对照）、附件 3 最终预测摘要；② 新增 **§8.7 最终结论与局限**（四条指定结论 + 附件 3 + 单 seed/±0.01/F2 优于 F0v2 等局限）；③ **退化口径统一为 Gap（正数=退化，越小越好）**：`Gap_MAE=MAE_masked−MAE_clean`、`Gap_Corr=Corr_clean−Corr_masked`、`Gap_Acc=Acc_clean−Acc_masked`、`Gap_F1=F1_clean−F1_masked`；④ §8.1 标注 F0v2/F1/F2/F3/F4 已完成、F0-a/F0-b/F0-c 未单独执行（主模型已默认关闭三项开关）；⑤ §8.2/§8.3 指向 §8.6.4–§8.6.6；⑥ §1.3 新增第 11 条并更新覆盖范围、文档信息表执行状态改为"实验已全部结束"；⑦ 全文占位项归零回填，仅保留 F7–F9 与三个开关的未执行说明。 |
