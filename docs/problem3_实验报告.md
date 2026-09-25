# 问题三：基于跨模态注意力的可解释多模态情感预测模型 —— 实验报告

> 本报告对应工程代码目录 `problem3/`，设计依据为 [`problem3/方案设计.md`](../problem3/方案设计.md)。

## 文档信息

| 项目 | 内容 |
|---|---|
| 报告名称 | 问题三实验报告 |
| 覆盖阶段 | 阶段 0（基础设施）、阶段 1（公共代码）、阶段 2（Baseline 模型）、阶段 3（训练 + E0）、阶段 4（评测）、**阶段 5（可解释性导出）**；第 11 节（模型数学底层逻辑）、第 12 节（赛题问题3符合性三轮审查） |
| 阶段状态 | 阶段 0–5 已完成；**E0 主结果（test，赛题四项）：MAE 0.6348 / Corr 0.6639 / Accuracy 0.6836 / F1_macro 0.6163**；**附件 4「预测与解释结果 CSV」已产出**；阶段 6（消融）未执行 |
| 依据优先级 | 赛题原文（仓库根目录 `复杂场景下多模态情感识别的数学建模与算法设计.docx`）＞ `problem3/方案设计.md` ＞ reference 文献 |
| 缓存格式 | 分目录 `.npy`（真 mmap）+ `meta.npz`（含 `raw_text` / `seq_lens`）；unaligned 与 aligned 两套 |
| 实验环境 | conda `multimodal` / Python 3.10.21 / RTX 4060 Laptop 8GB |
| 编写日期 | 2026-09-24 |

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

本次实验按照方案第 7 节的分阶段计划推进。本报告记录**阶段 0 至阶段 4** 的实施内容与验证结论：

- 阶段 0：目录架构与基础设施 —— 搭建代码骨架、声明依赖、配置忽略规则；
- 阶段 1：公共代码 —— 实现 `src/` 下配置、数据、预处理、指标、工具五个模块，并生成标准化数据缓存；
- 阶段 2：Baseline 模型 —— 实现 `experiments/baseline_cross_attn/models/` 五个模块并通过形状单测；
- 阶段 3：训练 —— 实现 `train.py` 完整训练循环，修复数据加载性能缺陷后完成 E0 正式训练；
- 阶段 4：评测 —— 实现 `evaluate.py`，产出 test 指标、附件 4 预测与 leaderboard。

阶段 6（消融）不在本报告范围内；**阶段 5 已于 2026-09-25 完成并纳入本报告（§12.5）**。

**第 11 节与第 12 节的范围说明（2026-09-25 新增）**：应赛题「问题3 相关内容 (1) 建模原理、网络结构、目标函数、训练方案与关键参数」之要求，第 11 节将现有实现对号入座地还原为完整数学推导（含可解释性输出的数学定义与实测性质核验）；第 12 节按赛题原文对**问题 3 专项**做三轮符合性审查（条款逐条 / 数学校验 / 提交物覆盖度），并给出处置优先级与阶段 5 交付物清单（§12.5）。**第 11/12 节本身不修改 `problem3/` 代码；阶段 5 的代码实现（[explain.py](../problem3/experiments/baseline_cross_attn/explain.py)）记录于 §12.5。**

### 1.3 结论摘要

1. 阶段 0–4 的**全部功能性目标均已达成并通过实测验证**（阶段 2 共 27 项形状/数值断言全部通过）；
2. 预处理缓存已成功生成，三个 split 的样本数、张量形状、数据类型、标签范围、id 对齐关系**全部符合方案要求，无 NaN**；
3. 标准化统计量严格取自 train split 的有效帧，实测标准化后有效帧均值 `-0.0000`、标准差 `1.0000`，无信息泄漏；
4. **E0 正式训练完成**：13 epoch 早停（epoch 5 最优），valid MAE 0.5913；曾发现数据加载性能缺陷 P1（npz 重复读取致 20 分钟跑不完 1 个 epoch），修复后 9 秒/epoch；
5. **E0 test 主结果（赛题四项）**：**MAE 0.6348 / Corr 0.6639 / Accuracy 0.6836 / F1_macro 0.6163**，另有附注指标 MSE / F1_weighted / Acc2 / F1_2；
6. **指标已严格对位赛题（E1 已解决）**：分类用 Accuracy + F1（macro 为主、weighted 附注），回归用 MAE + Pearson 相关系数；`MSE` 与剔除中性的 `Acc2` / `F1_2` 降为附注指标；
7. 遗留问题：**原未完成项仅剩"阶段 6 消融"**——L1 决议接受现状、L2 已修复、**阶段 5 已完成**；接口偏差 D1/D2/D3 已记录认知；赛题复核问题 **E1/E2/E3 均已解决或核销，仅 E4（缺文献 [3]）待处置**；新发现问题 P1/P3/P4/P5/P6/P7/P8 已修复（P2 为使用注意事项）。详见第 9 节；
8. **模型数学底层逻辑已成文（第 11 节）**：把现有实现完整还原为「预处理算子 → 单模态编码 → 跨模态注意力 → 门控融合 → 双头与目标函数 → 优化与指标 → 可解释性输出」的数学推导，并逐条给出代码落点与关键参数，回应赛题「建模原理、网络结构、目标函数、训练方案与关键参数」要求；
9. **赛题问题3专项三轮审查完成（第 12 节）**：14 项条款（R1）、13 项数学校验（R2）、提交物覆盖度（R3-1…R3-5）逐条判定。**阶段 5（`explain.py`）已落地，可解释性交付链打通**——附件 4「预测与解释结果 CSV」（20×28 列）、模态贡献 CSV（727 行）、5 张解释卡、全局与分组贡献图齐备，11/14 项条款判为满足（详见 12.5 节）。**仍待处置**：R2-6（模态贡献度尺度不可比，P0 未闭环，不得直接宣称"视觉主导"）、关键证据定位信号偏弱（注意力近均匀已绕过，显著度集中度亦不高，须如实披露）、valid 侧可视化与错误归因未做；另更正了审查自身的口径错误（集中度分母应为 $\log l_m$ 而非 $\log 500$，见 R2-13/R3-5）。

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
| `data/cache_aligned/` | 839.2 MB | aligned 版本缓存（供 E4 消融，见 9.3 节 E2） |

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
| `fusion.py` | 39 | `masked_mean 池化 + softmax(MLP(concat)) 门控 + Linear+LayerNorm`；`mode="mean"` 为 E3 消融 | §2.3 |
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
3. **执行消融（阶段 6）**：E1–E5 各配置按 80 秒/次量级的耗时全部可跑，尽快形成完整 leaderboard；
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
| D2 | ~~缓存未保存 `raw_text`~~ **已解决** | 赛题问题 3 要求「关键证据需可对应至原始文本片段」。核查发现两点：① 缓存原确实未保存 `raw_text`（早期 npz 仅存 `ids / text / audio / vision / lengths / labels / cls_labels`）；② 但该字段**随时可得**——`label.xlsx` 的 `text` 列与 pkl 的 `raw_text` 实测**逐条 100% 相同**（抽样 699 条、零差异），且与三个 split 的 ids **100% 对齐**。因此原「阻塞阶段 5」的定性过重，实为普通待办。现已在缓存改造中落地：`meta.npz` 新增 `raw_text` 字段，`MOSEIDataset.raw_texts` 可直接按索引取用。**遗留**：语音时段 / 视觉关键帧的**绝对时间**换算仍需帧率映射（当前只有帧索引与有效长度），属阶段 5 设计范畴 |
| D3 | 训练产物目录为 `outputs/<配置名>/` 而非方案阶段 3 文字的 `outputs/checkpoints/` | 与方案 §3「消融实验产物按 `outputs/<config_name>/` 区分」一致，属合理偏差；`evaluate.py` 读取 checkpoint 时须按 `outputs/<配置名>/checkpoints/best.pt` 寻址 |

### 9.3 赛题复核发现的问题

以赛题原文（`00_赛题原文_2026研赛E题.docx`）为准逐条复核后共发现 4 项。其中 **E1 已解决**，E2–E4 待处置。

| 编号 | 问题 | 证据 | 影响与建议 |
|---|---|---|---|
| E1 | ~~**指标口径与赛题不符**~~ **已解决** | 赛题全文检索：`二分类` 命中 **0 次**、`三分类` 命中 1 次（附件 2 字段表「文字极性、**三分类标签**、连续情感强度」）、`极性` 命中 5 次且均定义为 `Negative / Neutral / Positive` 三值；并明确「0 仅属于中性，不同时归入负向或正向」。赛题要求「分类任务（情感极性）采用准确率（Accuracy）、F1值评价」 | **已修复**：`metrics.py` 以**赛题四项为主口径**——分类 `Acc3` + `F1_macro`（`F1_weighted` 作附注；`micro-F1` 恒等于 Accuracy 故不单列），回归 `MAE` + `Corr`；`MSE` 与剔除中性的 `Acc2` / `F1_2` 降为文献对照附注。`train.py` 日志、`evaluate.py` 的 leaderboard 列序（赛题主指标在前）、报告 1.1 / 7.5 / 8.2 节均已同步 |
| E2 | ~~**aligned 版本形状与实现不兼容**~~ **已解决** | 赛题表 1：`aligned_50.pkl` 语音/视觉为 **(N, 50, 74) / (N, 50, 35)**，unaligned 为 (N, 500, 74) / (N, 500, 35)；实测 `data/test/对齐版本/*.pkl` 0.19 MB、`未对齐版本/*.pkl` 0.56 MB，比例与 50/500 吻合。**进一步实测更正了原记录**：真实障碍不是「断言失败」，而是 `KeyError: 'audio_lengths'` —— aligned 版本三模态已对齐到统一 50 长度，**根本不含 length 字段**（其字段仅 `raw_text / audio / vision / id / text_bert / text / classification_labels / regression_labels`），代码在 `masked_stats(tr["audio"], tr["audio_lengths"])` 处即报错，走不到断言 | **已修复**：`preprocess.py` 新增 `get_lengths()`（字段缺失时用序列全长填充，aligned 下全部位置有效、mask 全 True）、断言改为按 `FEATURE_DIMS` 动态校验、`meta.npz` 新增 `seq_lens`；`dataset.py` 的 mask 长度与 `load_unlabeled_sample` 均改为按缓存/实际序列长取值，不再硬编码 500。**验证**：`python -m src.preprocess --pkl data/train/aligned_50.pkl --cache-dir data/cache_aligned` 成功生成（序列长度正确识别为 50/50/50），两套缓存均可被 dataset 正常读取（aligned 的 mask 全 50 有效）。**遗留**：E4 消融时还需在配置中将 `audio_len` / `vision_len` 设为 50 以匹配位置编码长度 |
| E3 | ~~**附件 3（模态局部缺失专项测试集）未就位**~~ **已核销（2026-09-25）** | 赛题提供 4 个附件。实测：附件 1 在 `problem1/data/`（37 个 video_id 目录，与赛题描述一致）；附件 2 在 `problem3/data/train/`（aligned / unaligned 两版）；附件 4 在 `problem3/data/test/{对齐版本,未对齐版本}/`（各 20 个 pkl + `videos/` 20 个 mp4）。**原记录"全仓库未找到附件 3"有误**——附件 3 实际位于 `problem2/data/test/{对齐版本,未对齐版本}/附件3_*.pkl`，两版**各 30 条**（未对齐 494 KB/条、对齐 50 KB/条） | 原判定的"问题 2 无法完成最终推理与提交"风险**解除**；后续问题 2 实现时按该路径接入即可。**教训**：`problem2/data/`、`problem3/data/`、`problem3/reference/` 均在 `.gitignore` 中，常规目录列举不可见，核验附件就位情况须用文件系统直查而非忽略规则过滤后的列表 |
| E4 | **reference 文献集与赛题清单不一致** | 赛题尾部列出参考文献 [1]–[10]，与 `problem3/reference/` 编号一一对应，但：**缺 [3]（Yang Z, Li M. *Factorize, Reconstruct, Enhance*, CVPR 2026）**；另多出 4 篇不在赛题清单（`CMU_MOSEI_Original_ACL2018.pdf`、`Li_AlignMamba_CVPR2025.pdf`、`第二问相关1.pdf`、`第二问相关2.pdf`） | 补齐文献 [3]；「第二问相关1/2」两篇实际内容是 MSA 论文，与文件名不符，建议改名归类 |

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
| 阶段 5 | `explain.py` | ✅ **已完成（2026-09-25）**：模态贡献/主要参考模态/关键证据定位（输入×梯度显著度 + 帧→时间映射，从附件 4 mp4 解析时长）全部落地，产出附件 4「预测与解释结果 CSV」（20×28 列）、模态贡献 CSV（727 行）、全局与分组贡献图、5 张解释卡；**D2 已解决**（`MOSEIDataset.raw_texts` 提供原始转写）。详见 §12.5 |
| 阶段 6 | 消融 E1–E5 | 模型开关已实测可用（E1/E2/E3/E5）；**E4 的数据侧前置已通**（aligned 缓存已生成并验证，仅需在配置中把 `audio_len`/`vision_len` 设为 50）；训练 + 评测管线均已就绪（约 80 秒/次训练 + 2 秒/次评测），指标口径已按赛题对齐可直接进表 |
| 指标接线 | `evaluate.py` 调用 `src.metrics.py` | **完成**（train.py 与 evaluate.py 均已接线 `compute_all`，口径统一为 fp32） |

---

## 10. 结论

1. **阶段 0 完成**：工程骨架、依赖声明、忽略规则全部到位，骨架可正常导入，无遗留问题；
2. **阶段 1 完成**：`src/` 五个模块实现完毕，预处理缓存成功生成并通过全部规格校验；数据规模（3395/728/727）、张量形状、数据类型、标签范围、id 对齐、零填充语义、标准化统计口径均与方案设计一致；缓存已改为**分目录 `.npy`（真 mmap）+ `meta.npz`**，并含 `raw_text` 与 `seq_lens`，同时提供 aligned 版本；
3. **阶段 2 完成**：五个模型模块与方案 §2 结构逐条对应，27 项形状/数值断言全部通过，参数量 1.65 M 与方案预估吻合，四个消融开关（E1/E2/E3/E5）实测可用；
4. **阶段 3 完成（含 P1 修复）**：训练循环 13 项要求全部实现；冒烟测试曾发现数据加载性能缺陷 P1（npz 重复读取致 20 分钟跑不完 1 个 epoch），最终以「缓存改分目录 `.npy`（真 mmap）+ 惰性 mmap + detach」修复后复验全部通过——**9 秒/epoch、loss 正常下降、valid MAE 0.6174 已落入方案合格线 0.6–0.9、checkpoint 与产物全部落盘**；
5. **E0 正式训练完成**：13 epoch 早停（epoch 5 最优），**valid MAE 0.5913 / Corr 0.6521 / Acc3 0.6126 / F1_macro 0.5705**，优于方案合格线下沿；train/valid 出现过拟合形态但被早停正确控制，详见 7.5 节；
6. **阶段 4 评测完成**：test 727 条正式产出**赛题四项**主指标 **MAE 0.6348 / Corr 0.6639 / Accuracy 0.6836 / F1_macro 0.6163**（论文主表数字），另有逐类 F1 与混淆矩阵分析；附件 4 推理 20 条全部落盘，`leaderboard.csv` 已有 E0 行，详见第 8 节；
7. **技术可信度**：标准化仅使用 train 有效帧（实测 mean=-0.0000、std=1.0000），从根本上排除了 valid/test 信息泄漏，为后续指标的可信性提供了保障；
8. **赛题符合性（含指标口径）**：数据规格、样本规模、唯一数据来源、忽略规则均与赛题一致；**评价指标已严格对位赛题四项**——分类用 Accuracy（0.6836）与 F1（macro 0.6163，weighted 0.6699 作附注），回归用 MAE（0.6348）与 Pearson 相关系数（0.6639）；`MSE` 与 `Acc2` / `F1_2` 为非赛题附注指标；
9. **风险提示（2026-09-25 阶段 5 后更新，按优先级）**：**问题 3 侧**——P0：R2-6 模态贡献度尺度不可比（直接影响"模态作用程度/主要参考模态"的结论可信度，须补尺度归一化对照与 LOMO 交叉验证后方可写入论文）；P1：关键证据定位信号偏弱（注意力近均匀已绕过、显著度集中度亦不高，须如实披露并以遮挡实验补强）、valid 侧可视化与错误归因未做；P2：决策阈值未搜索、多头冗余对照、回归头值域约束。**其他**——E4（reference 缺文献 [3]）待补齐、阶段 6 消融（E1–E5）未执行。**已闭环**：阶段 5（`explain.py`，见 12.5 节）、L1/L2、E1/E2/E3、D2 与 P1/P3/P4/P5/P6/P7/P8（E3 附件 3 经复查实际在位），P2 为使用注意事项。**两条教训**：① `data/`、`reference/` 等目录均在 `.gitignore` 中，核验数据就位必须直查文件系统；② **归一化指标的分母必须与被归一化的支撑集一致**（集中度曾误用 $\log500$ 致 $0.227$ 的虚高，正确值 $0.012\!\sim\!0.036$）。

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

其中 $\hat y\in\mathbb R$ 为情感强度、$\mathbf o\in\mathbb R^3$ 为极性 logits、$\mathcal E$ 为可解释性结果（模态作用程度 $w$、跨模态注意力图 $\mathbf A$、主要参考模态 $m^\star$、关键证据定位 $\mathcal C$）。该映射按算子复合分解为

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

**选模准则与赛题的对应**：赛题要求「在验证集上选择模型结构、超参数与决策阈值」。本工程以 valid MAE 完成"结构 + 超参数"的选择（MAE 本身即赛题回归主指标），但**尚未使用"决策阈值"这一自由度**（见 11.9.4 与 12.1 节 R1-11）。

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

#### 11.9.1 模态作用程度

$$
\mathbf w^{(i)}=\big(w^{(i)}_{\mathrm t},w^{(i)}_{\mathrm a},w^{(i)}_{\mathrm v}\big)\in\Delta^{2},\qquad \sum_m w^{(i)}_m=1
$$

即 11.5 节门控输出。全测试集统计量（$\bar{\mathbf w}$、$\mathrm{std}$、按类别分组）与主要模态计数构成"全局/分组模态重要性"分析的数据基础。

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

#### 11.9.3 关键证据定位

**（a）主证据：输入×梯度显著度（`gradient_x_input`）。** 对第 $i$ 个样本、模态 $m$ 的第 $k$ 帧，定义

$$
s^{(i,m)}_k=\left\|\frac{\partial \hat y^{(i)}}{\partial \mathbf x^{(i,m)}_k}\odot \mathbf x^{(i,m)}_k\right\|_1,\qquad
\tilde s^{(i,m)}_k=\frac{s^{(i,m)}_k}{\sum_{k'<l_m}s^{(i,m)}_{k'}}\cdot\mathbb 1\big[k<l_m\big]
$$

即对回归输出 $\hat y$ 求输入梯度后逐帧取 L1 归集并归一化，得**帧上的良定义概率分布**（$\sum_k\tilde s_k=1$）。填充帧输入为 0、padding 位置梯度被 mask 屏蔽，故 $\tilde s$ 自然落在有效帧上。取 Top-$r$（$r=5$）帧并合并相邻帧即得关键证据时段。

> 方法披露：预测头与主干为分段线性/平滑激活，$\hat y$ 对输入的局部敏感度是标准显著度口径；已知局限是**梯度饱和**（ReLU/GELU 负区间梯度为 0 会使部分帧显著度被低估），故建议以遮挡/扰动（occlusion）或 LOMO 作为交叉验证（见 12.4 节 P2）。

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

**（c）帧索引 → 绝对时间（关键证据对应"语音时段 / 视觉关键帧"的唯一桥梁）。**

$$
t_k=\frac{k}{l_m}\cdot T,\qquad k=0,\dots,l_m-1
$$

其中 $T$ 为样本视频时长、$l_m$ 为该模态有效帧数（有效帧占前 $l_m$ 帧，填充在后）。连续证据区间由相邻高重要帧合并得到：$\mathcal C^{\mathrm a}=\bigcup_{k\in\text{Top-}r}\ [t_k,t_{k+1}]$。

**已实现（阶段 5）**：$T$ 由 `explain.py` 的 `probe_duration_sec()` 直接从附件 4 配套 mp4 的 `moov/mvhd` 盒解析（纯 Python，无第三方依赖）；实测 20 条全部解析成功，$T\in[3.700,\,24.134]$ 秒。

> ⚠️ **该映射是近似值，须在论文中声明**：它假设"有效帧在整段视频上均匀分布"。实测附件 4 的 $T/l_m$ **逐样本不同**（语音 50.3–114.1 ms、视觉 66.7–150.7 ms），说明特征并非恒帧率提取（或存在段级截断），故 $\hat t_k$ 只有"量级正确"的可靠性，而**帧索引是精确的**。CSV 同时输出 `duration_sec` / `frame_step_ms` / `ev*_frames`，便于按其他约定重算。

**（d）文本侧证据的已知口径风险（已按路线 2 处置）。** `text` 是 $50\times768$ 的**预计算 BERT 类特征**，附件 2/4 均**不含 tokenizer 输出、更无 word↔subword 对齐信息**，因此"第 $j$ 个文本 token"**无法严格还原为原始英文片段**。三条可选路线：

1. **近似对齐**：用同一 BERT 词表对 `raw_text` 重新分词，取前 50 个 subword 作为位置近似（须在论文中声明为近似）；
2. **以音频/视觉为主证据**（**已采用**）：赛题表述为"关键证据**需可对应至**原始文本片段、**语音时段或视觉关键帧**"——三选一即满足要求。音频/视觉具备帧→时间映射，故以之为主证据；
3. 若走路线 1，需注意 768 维特征的分词器版本必须与特征生成方一致，否则对齐会失真（当前无法核验）。

**实现**：当主要参考模态为文本（$m^\star=\text{text}$，实测占 78/727）时，证据模态回退到 a→t / v→t 中集中度更高者；文本侧仅输出 `raw_text` 全文与 `text_token_top3`（该 token 落在高重要帧上的注意力质量 Top-3 位置索引）。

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

**当前实现**等价于 $\mathbf b=\mathbf 0$（即 $\tau_-=\tau_+=0$ 的 logits argmax 版本）。实测 Neutral 类 $F1$ 仅 $0.3788$，说明该自由度确有利用价值，属阶段 5 可选增强项。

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
| 显著度集中度（`gradient_x_input`） | —— | 附件4 Top-5 质量 $0.030\sim0.135$（均匀基线 $0.035\!\sim\!0.043$） | 优于注意力但**仍偏弱**，须如实披露 |
| **多头多样性** | 各头应有差异 | 头间标准差均值 $7.1\times10^{-4}$ | **未通过**（多头近同质，见 R2-5） |
| 附件 4 时间映射覆盖 | 每条可定位 | $20/20$ 条解析出视频时长并给出时段 | 通过 |
| `predictions_with_explanation.csv` 列齐备 | 赛题解释要素 | 28 列（含 `w_*`、`main_modality`、`ev*`、`attn_*`、`raw_text` 等） | 通过 |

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
| R1-3 | 输出**主要参考模态** | ✅ **已满足**：$m^\star=\arg\max_m w_m$ 已实现并落盘（`main_modality` 列，附件 4 用中文标签；test 集计数 text 78 / audio 74 / vision 575） | ✅ 满足 |
| R1-4 | **关键证据定位**，且「可对应至原始文本片段、语音时段或视觉关键帧」 | ✅ **已满足（音频时段 + 视觉关键帧）**：证据时段 = 输入×梯度显著度 Top-5 帧合并，时间 $t_k=kT/l_m$ 由附件 4 配套 mp4 解析时长得到，实测 **20/20** 条可定位。**同时实测发现 cross-attention 图近均匀、不可用作定位依据**（见 11.9.3(b)、R2-13）；文本侧因附件无 tokenizer 对齐，按赛题"三选一"口径以音/视为主证据，文本给出 `raw_text` + token 索引 | ✅ 满足 |
| R1-5 | 对**附件 4** 完成推理，提交「预测**与解释**结果 CSV」 | ✅ **已满足**：`outputs/default/predictions_with_explanation.csv` 20 行 × 28 列，含预测（`pred`/`cls_pred`）、模态作用程度、主要参考模态、证据模态、Top-2 证据时段（秒 + 帧索引 + 分数）、注意力备查量、`raw_text` | ✅ 满足 |
| R1-6 | 论文 §4(1)：**建模原理、网络结构、目标函数、训练方案与关键参数** | 网络结构与关键参数在 §6/§7 齐备；**目标函数与建模原理此前仅有一行文字，缺数学推导** | ⚠️ 本轮补齐（第 11 节） |
| R1-7 | 论文 §4(2)：**典型样本解释卡**（预测结果、三模态作用程度、主要参考模态、关键证据定位） | ✅ **已满足**：`figures/case_*.png` 共 5 张（正/负/中性各 1 例 + 附件 4 两例），每张含 a→t / v→t 注意力热力图、双模态局部片段重要性曲线、Top 证据时段阴影，标题栏给出预测值、极性、主要参考模态与三元 $\mathbf w$ | ✅ 满足 |
| R1-8 | 论文 §4(3)：**局部片段重要性分布可视化** + **三模态作用差异对比分析** | ✅ **已满足**：`figures/modality_contribution.png`（全局均值±std + 按情感类别分组对比）；局部片段重要性见各解释卡第 3 面板 | ✅ 满足 |
| R1-9 | 论文 §4(4)：附件 4 **全量预测与解释结果汇总** | ✅ **已满足**：预测 20/20 + 解释 20/20（同一 CSV 内） | ✅ 满足 |
| R1-10 | 论文 §4(5)：**验证集**上的基础性能评价、可视化分析、**错误归因结论** | valid 四项主指标有（§7.5）；可视化仅 train/valid loss 与 MAE 曲线；错误归因（中性类被正向吸收、Neutral $F1=0.3788$）目前基于 **test**，valid 侧未做 | ⚠️ 部分满足 |
| R1-11 | 「在**验证集**上选择模型结构、超参数与**决策阈值**」 | 结构/超参已按 valid MAE 选取；**决策阈值自由度未使用** | ⚠️ 允许项未用 |
| R1-12 | 唯一数据来源为赛题 CMU-MOSEI 系列数据 | 数据管线仅读取赛题附件 2/4，无外部数据、无预训练微调 | ✅ 满足 |
| R1-13 | 训练/验证/专项测试**保持同一特征版本与输入接口** | 全链路 unaligned（50/500/500），附件 4 取 `未对齐版本/`；aligned 缓存仅作 E4 对照 | ✅ 满足 |
| R1-14 | 附件 ≤50 MB、无身份信息 | 模型 6.3 MB + CSV 为 KB 级；文件名与内容无单位/姓名/队号 | ✅ 满足 |

**第一轮结论（2026-09-25 阶段 5 落地后复核）**：**14 项条款中 11 项已满足**（R1-1～5、R1-7～9、R1-12～14），R1-6 已由第 11 节补齐；**剩余 3 项为"部分/可选"**——R1-10（valid 侧可视化与错误归因未做，属 P1）、R1-11（决策阈值未使用，属可选 P2）、R1-14（体积合规，已通过）。原判定为"整体短板"的可解释性交付侧（R1-2/3/4/5/7/8/9）**已全部关闭**。

### 12.2 第二轮：数学与实现正确性核验

| 编号 | 核验项 | 结论与实测证据 |
|---|---|---|
| R2-1 | 掩码在 encoder → cross-attn → 池化三处是否贯通 | ✅ 通过。实测 $\mathbf A$ 行和 $=1.000000$、屏蔽位最大权重 $=0.0$；`masked_mean` 分母含 $\max(\cdot,1)$ 防零除 |
| R2-2 | 文本无掩码池化是否有隐患 | ✅ 当前不成立。实测 `text.npy` 全零 token 行数：test $0/727$、train 前 800 条 $0$。**接口未做防御**，换数据需复查 |
| R2-3 | 编码器 pre-LN 与跨模态层 post-LN 风格不统一 | ⚠️ 属实（[encoders.py](../problem3/experiments/baseline_cross_attn/models/encoders.py#L18-L22) vs [cross_attention.py](../problem3/experiments/baseline_cross_attn/models/cross_attention.py#L34)）。$N_{cross}=1$ 时影响可忽略，记录不整改 |
| R2-4 | 注意力图规模与显存是否安全 | ✅ 通过。(B,4,50,500) fp32 仅 12.8 MB；自注意力层严格 `need_weights=False` 走 SDPA |
| R2-5 | 「保留多头以便分析」是否有实际收益 | ❌ **未通过**。实测头间标准差均值 $7.1\times10^{-4}$，4 个头近乎同质（冗余）。**处置**：解释图统一报"头平均" $\bar{\mathbf A}$，论文不宣称"不同头捕捉不同证据"，或补 `nhead=1` 对照 |
| R2-6 | 模态贡献度 $\mathbf w$ 的语义是否可靠 | ❌ **未通过（最高风险）**。实测 $\bar{\mathbf w}=(0.1916,0.2685,0.5400)$、79.1% 样本主要模态为 vision，与 MSA "文本主导"常识相悖；机制上 $\mathbf z_{\mathrm a},\mathbf z_{\mathrm v}$ 来自 cross-attn 输出（post-LN）、$\mathbf z_{\mathrm t}$ 来自 encoder 输出均值，尺度不同且门控输入未归一化。**处置**：① 补"$\mathbf z_m$ 先 L2 归一化再门控"的对照实验；② 补 LOMO 归因交叉验证；③ 在结论落地前不得宣称视觉主导 |
| R2-7 | 回归输出越界风险 | ⚠️ 无界线性头。实测附件 4 预测 $[-2.0853,1.3889]$ 未越界；已在 11.6(5) 声明，可选 $3\tanh$ 约束 |
| R2-8 | 附注指标 `Acc2` 的边界处理 | ⚠️ `pred>=0` 判为正，使 $\hat y=0$ 归入正向；属附注口径，影响可忽略，记录不整改 |
| R2-9 | 标准化是否有信息泄漏 | ✅ 通过。统计量仅取 train 有效帧，标准化后 train 有效帧 $\mu\approx0$、$\sigma\approx1$；`audio_mean` 首维 $175.49$ 符合真实量纲 |
| R2-10 | 选模与评测口径是否一致 | ✅ 通过。P3 已修：bf16 仅用于训练，valid 与 test 均 fp32 |
| R2-11 | 选模准则是否贴合赛题 | ✅ 通过。以 valid MAE（赛题回归主指标）为唯一早停/选模准则 |
| R2-12 | 可复现性 | ✅ 通过。四种子 + `cudnn.deterministic`；同一环境两次 E0 指标一致。TF32/BF16 跨机型不保证逐位一致，已在 §2.2 与方案 §6 声明 |
| R2-13 | 证据集中度是否支持"定位"声称 | ❌ **未通过（本轮更正）**。原判据"平均行熵 $4.8018$ vs $\log 500=6.2146$ → 集中度 $0.227$"**口径失真**：分母应取该样本有效帧数 $\log l_m$（有效帧约 100–200，远小于 500）。更正后：全 test 集 $\text{Conc}=0.0360$；附件 4 a→t $0.0173$、v→t $0.0118$，Top-5 帧质量仅为均匀基线的约 1.6 倍，且 token 聚合 mean→max 无改善（$0.0048$）。**结论：cross-attention 图不携带可用的局部定位信息**，阶段 5 已改用输入×梯度显著度作为主证据，注意力仅作备查导出 |

**第二轮结论（2026-09-25 复核）**：数学实现的主干（掩码贯通、标准化无泄漏、口径一致、可复现）**全部正确**；共 **3 项实质缺陷**——R2-5（多头冗余）、R2-6（模态贡献语义不可靠，P0 未闭环）、**R2-13（注意力无定位能力，本轮更正并已绕过）**，另有 3 项记录级偏差（R2-3/7/8）。

### 12.3 第三轮：提交物与论文条款覆盖度核验

**（1）附件提交物清单核对**（赛题「（二）附件提交要求」）

| 应提交物 | 现状 | 缺口 |
|---|---|---|
| 问题 3 核心代码 | ✅ `problem3/{src,experiments,configs}` | 无 |
| 说明文档 | ✅ `docs/problem3_实验报告.md`、`problem3/方案设计.md` | 无（阶段 5 已实现并回写文档） |
| 模型参数文件 | ✅ `outputs/default/checkpoints/best.pt`（6.3 MB，含 config 快照） | 无 |
| 配置文件 | ✅ `configs/default.yaml` | 无 |
| 运行环境说明 | ✅ `environment.yml`、`requirements.txt`、§2 版本表 | 无 |
| **附件 4「预测与解释结果 CSV」** | ✅ **已产出**：`outputs/default/predictions_with_explanation.csv`（20 行 × 28 列） | 无（`predictions.csv` 四列版保留为纯预测口径） |
| 附件 3 结果（问题 2 范畴） | 不在本次范围 | **附件 3 已核实就位**：`problem2/data/test/{对齐版本,未对齐版本}/附件3_*.pkl` 各 30 条（原记录"未就位"已核销，见 9.3 节 E3） |

**（2）论文正文 §4(1)–(5) 覆盖度**

| 条款 | 覆盖情况 |
|---|---|
| (1) 建模原理/网络结构/目标函数/训练方案/关键参数 | ✅ **已齐**：原理与目标函数见第 11 节；结构见 §6.2；训练方案见 §7.2 与 11.7；关键参数速查见 11.11 |
| (2) 典型样本解释卡 | ✅ **已产出**：`figures/case_*.png` 5 张（3 例有标签 + 2 例附件 4） |
| (3) 局部片段重要性分布可视化 + 三模态作用差异对比 | ✅ **已产出**：`figures/modality_contribution.png`（全局 + 按类分组）+ 各解释卡第 3 面板（双模态重要性曲线与证据时段） |
| (4) 附件 4 全量预测与解释汇总 | ✅ 预测 20/20 + 解释 20/20 |
| (5) **验证集**上的基础性能评价、可视化与错误归因 | ⚠️ **仍未完整**：valid 四项指标齐（§7.5）；缺 valid 混淆矩阵/逐类 F1 与可视化；错误归因目前基于 test（属 P1 待办） |

**（3）文档一致性核验**

| 编号 | 问题 | 证据 | 处置 |
|---|---|---|---|
| R3-1 | 赛题原文**存在两份字节一致的副本**（冗余，非缺陷） | `problem3/reference/00_赛题原文_2026研赛E题.docx` 与根目录 `复杂场景下多模态情感识别的数学建模与算法设计.docx` 的 MD5 均为 `BDB4A52E0CB67227F8BE2E12DDF5870C`、大小均 1,004,454 B。**审查过程备注**：首轮曾因 `problem3/reference/` 被 `.gitignore` 排除、常规目录列举不可见而误判为"路径不存在"，复查哈希后更正——**原引用路径本来就是对的** | 已在 §1.4 更正说明；建议保留 `problem3/reference/` 一份，根目录副本择机删除 |
| R3-2 | 方案 §2.3 预判的"Neutral 更依赖文本"与实测相反 | 实测 Neutral $\bar w_{\mathrm t}=0.1766$（三类中最低）、$\bar w_{\mathrm v}=0.5548$（最高） | 记录；在 R2-6 解决前不作为结论 |
| R3-3 | ~~`predictions.csv` 无解释列~~ **已解决** | `predictions_with_explanation.csv` 已产出（20 × 28 列） | 关闭 |
| R3-4 | 附件 4 视频已用于时间映射 | `probe_duration_sec()` 解析 20 个 mp4 的 `moov/mvhd`，$T\in[3.700,24.134]$ 秒 | 关闭（P1 完成） |
| R3-5 | **审查过程自身的口径错误（新增）** | 原 R2-13 用 $\log 500$ 作集中度分母，得到虚高的 $0.227$ 并判"具备定位能力"；阶段 5 实测更正为逐样本 $\log l_m$，得 $0.012\!\sim\!0.036$ | 已在 11.9.3(b)、11.9.5、R2-13 更正；方法论文档化：**归一化指标的分母必须与被归一化的支撑集一致** |

### 12.4 三轮审查汇总与处置优先级

| 优先级 | 事项 | 依据 | 状态（2026-09-25 阶段 5 后） |
|---|---|---|---|
| **P0** | 实现 `explain.py`：导出模态贡献、主要参考模态、帧级证据与时间区间；输出**附件 4 预测与解释 CSV** | R1-2/3/4/5/7/8/9、R3-3 | ✅ **已完成**（本报告 §12.5） |
| **P0** | 处置 R2-6：$\mathbf z_m$ 尺度归一化对照 + LOMO 归因交叉验证 | R2-6（可解释性可信度） | ❌ **未闭环**（唯一剩余 P0） |
| **P1** | 帧索引→绝对时间映射（从 mp4 读时长） | R1-4、R3-4 | ✅ 已完成 |
| **P1** | 典型样本解释卡与局部片段重要性可视化 | R1-7/8 | ✅ 已完成（5 张） |
| **P1** | valid 集可视化与错误归因（混淆矩阵、逐类 F1、按类分布） | R1-10 | ❌ 未做 |
| **P2** | 决策阈值在 valid 上搜索（Neutral $F1$ 仅 $0.3788$） | R1-11、11.9.4 | ❌ 未做（可选） |
| **P2** | 多头冗余：解释图改报头平均或补 `nhead=1` 对照 | R2-5 | ✅ 解释图已统一报头平均；`nhead=1` 对照未做 |
| **P2** | 回归头 $3\tanh$ 约束对照；`Acc2` 边界口径注释 | R2-7/8 | ❌ 未做（完备性） |
| **P2** | **关键证据定位的可信度提升**：遮挡/扰动（occlusion）或 Integrated Gradients 交叉验证显著度 | R2-13（显著度集中度仍偏弱）、11.9.3(a) | ❌ 新增待办 |

**审查总判定（阶段 5 后复核）**：赛题问题 3 的**可解释性交付链已打通**——三、四两级的可解释输出（模态作用程度 / 主要参考模态 / 关键证据定位）均已量化并落盘，附件 4「预测与解释结果 CSV」、5 张解释卡、全局与分组贡献图齐备，14 项条款中 11 项判为满足；**剩余风险集中在两处**：① R2-6（模态贡献度语义未闭环，P0）；② 关键证据定位信号强度偏弱（注意力近均匀已绕过，但显著度集中度本身也不高，需在论文中如实披露，并以遮挡实验补强）。

### 12.5 阶段 5 交付物清单（`explain.py`，2026-09-25 实现并实测）

**代码**：[explain.py](../problem3/experiments/baseline_cross_attn/explain.py)（≈430 行），CLI 与 `train.py`/`evaluate.py` 同构：

```bash
cd problem3
python experiments/baseline_cross_attn/explain.py \
    --config experiments/baseline_cross_attn/configs/default.yaml \
    [--checkpoint .../best.pt] [--split test|valid|train]
```

**产物**（`outputs/default/`）：

| 文件 | 规模 | 对应赛题要求 |
|---|---|---|
| `predictions_with_explanation.csv` | 20 行 × **28 列** | **附件 4「预测与解释结果 CSV」**（四(二)2）；含 `pred`/`cls_pred`、`w_text/w_audio/w_vision`、`main_modality`、`evidence_modality`、`ev_method`、`ev1/ev2_{start_sec,end_sec,frames,score}`、`ev_top5_mass`、`attn_top_frames/attn_top5_mass/attn_concentration`、`text_token_top3`、`raw_text`、`duration_sec`、`audio_len`、`vision_len`、`frame_step_ms` |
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
# 产物：outputs/default/{predictions_with_explanation.csv,                      # 附件4 预测与解释（20×28）
#                      explanations/modality_contribution.csv,                # test 727 行
#                      figures/modality_contribution.png, figures/case_*.png,  # 全局/分组图 + 5 张解释卡
#                      logs/explain.log}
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
| 缓存位置 | `problem3/data/cache/`（unaligned）与 `data/cache_aligned/`（aligned，供 E4）；均已加入 `.gitignore`，不入库 |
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
