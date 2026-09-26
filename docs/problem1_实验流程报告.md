# 问题一：多模态情感特征提取与时序对齐 —— 实验报告

> 本报告对应工程目录 `problem1/`，设计依据优先级：赛题原文 ＞ 本报告 ＞ 参考工程实测。
> **本报告为 2026-09-26 新建**，当前仅**文本模态分支**具备实证依据（来源见第 2 节）；音频 / 视觉分支与时序对齐规则尚在设计阶段，未产生实测结论。

## 文档信息

| 项目 | 内容 |
|---|---|
| 报告名称 | 问题一实验报告 |
| 覆盖范围 | **文本模态特征提取的接口逆向验证与复现（Phase T0）**；音频/视觉分支、跨模态时序对齐、原始视频处理流程待实现 |
| 依据优先级 | 赛题原文 ＞ 本报告 ＞ 参考工程实测（`problem3/` 的 T0 审计） |
| 素材来源 | `problem1/label-100.xlsx`；附件 1 原始视频（`problem1/data/`）；赛题已提供的训练特征 `problem3/data/train/unaligned_50.pkl` |
| 实证脚本 | [audit_text_mapping.py](../problem3/experiments/baseline_cross_attn/audit_text_mapping.py)（Phase T0，只审计、不改模型） |
| 实证产物 | [T0_mapping_audit.json](../problem3/experiments/baseline_cross_attn/outputs/text_evidence_v1/T0_mapping_audit.json)、`T0_extract_{train,valid,test}.npz`、`T0_audit.log` |
| 实验环境 | conda `multimodal` / Python 3.10.21 / RTX 4060 Laptop 8GB（沿用 `environment.yml`） |
| 编写日期 | 2026-09-26 |
| 状态 | **新建**；本报告是「文本特征提取流程」的可复现依据，**不等于问题一整体完成**（边界见第 5 节） |

---

## 1. 实验概述

### 1.1 任务定义

赛题问题一要求**从附件 1 的原始视频出发**，自主完成文本、语音、视觉三模态的特征提取与时序对齐，并说明：

- 原始样本处理流程；
- 各模态情感特征的定义与提取方法；
- 跨模态时序对齐规则；
- 特征提取工具、关键参数；
- 序列位置、有效长度、填充规则；
- 方法可复现性（含处理日志与复现实验说明）。

### 1.2 本报告范围与当前进度状态

| 分支 | 内容 | 状态 |
|---|---|---|
| 文本 | 特征提取接口（tokenizer / 定长 / 编码器 / 输出） | ✅ **已有实证依据**（Phase T0 逆向验证 + 接口复现，第 2–4 节） |
| 语音 | 音频特征定义、帧率与有效长度 | ⬜ 未实现 |
| 视觉 | 视觉特征定义、帧率与有效长度 | ⬜ 未实现 |
| 对齐 | 跨模态时序对齐规则、位置/长度/填充记录 | ⬜ 未实现 |

**本报告的实证部分来自「逆向」而不是「正向」**：赛题附件 2 已提供训练样本的 `text (50×768)` 特征与 `text_bert` 中间产物，T0 用它们反推并复现了文本特征的计算链；这与问题一「自己从附件 1 原始视频正向生成特征」是**同一套接口的两个方向**（详见第 4、5 节）。

### 1.3 结论摘要

1. 赛题 pkl 中每个样本同时含 `raw_text`、`text_bert (3,50)`、`text (50,768)`；结构审计显示 `text_bert` 即 `[input_ids, attention_mask, token_type_ids]`，`pad_id=0`、`CLS` 恒在位置 0、`SEP` 恒在最后一个有效位、`token_type_ids` 全 0、`attention_mask` 恒为连续前缀（各项一致率均为 1.000）；
2. **tokenizer 判定为 `bert-base-uncased`**：三个 split 各抽查 200 条 `raw_text` 重新 tokenize，token ids 与 pkl 存储值 **exact-match 率 1.000**；
3. **`text[:,j,:]` 判定为 BERT 最后一层隐状态**：对 64 条训练样本用冻结 `bert-base-uncased` 重新前向，在有效 token 位置上逐层平均余弦从第 0 层 0.2014 单调升至 **第 12 层 1.0000**（`best_layer=12`），判定 `feature_pos_matches_bert_hidden`；
4. 由此得到可复现的文本特征计算链（第 2.4 节）。这既为问题一文本分支提供了**标杆接口**，也为问题三的「原始文本 ↔ token ↔ 特征位置」回溯链提供了实证基础；
5. **重要发现**：pkl 中 padding 位置对应的 BERT 隐状态**并非零向量**（train 3142/3395、valid 681/728、test 675/727 样本存在非零 padding 行，padding 行范数上界约 16）。因此**不能靠"是否为零"区分真实 token 与 padding**，下游必须依赖 `attention_mask`；
6. 边界：T0 只完成了文本分支的**接口反推与复现**，问题一的语音/视觉分支、对齐规则、从附件 1 原始视频出发的正向流程均未完成，**不得表述为"问题一已完成"**。

### 1.4 赛题依据

本报告依据 2026 年中国研究生数学建模竞赛 E 题《复杂场景下多模态情感预测的数学建模与算法设计》问题一部分，核心条款：

| 赛题条款 | 具体要求 | 对本报告的约束 |
|---|---|---|
| 三模态特征提取 | 基于原始视频建立文本、语音、视觉三模态特征提取模型 | 文本分支须给出显式的特征定义与提取方法 |
| 时序对齐 | 明确跨模态时序对齐规则 | 须定义序列位置与有效长度口径 |
| 有效长度与填充 | 说明序列位置、有效长度、填充规则及其与原始素材的对应记录 | **必须同时保存长度/掩码**，不能只存特征矩阵 |
| 可复现性 | 提供特征提取工具、关键参数、处理日志与复现实验说明 | 须给出工具（模型/版本）与可复现实验（第 4.3 节） |

---

## 2. 文本模态特征提取：Phase T0 逆向验证与接口复现

### 2.1 问题来源与目标

在 T0 之前，我们只掌握赛题 pkl 的字段形状：

```text
text       (N, 50, 768)
text_bert  (N, 3, 50)
raw_text   N
```

但**不知道** 50 个位置与原始句子的 token 是否严格对应，也不知道这 768 维来自哪一层、哪个模型。T0 的目标是回答三个问题：

1. `text[:,j,:]` 与 `text_bert` 的 token 位置 j 是否一一对应？
2. 用的是哪个 tokenizer？
3. `text` 是否等于某个预训练模型在给定输入下的隐状态？

### 2.2 实证素材与审计方法

- 素材：`problem3/data/train/unaligned_50.pkl`（约 2.9 GB，含 `train/valid/test` 三 split）；
- 方法：结构审计（不重算）→ 全量 `raw_text` 重 tokenize 比对 → 抽样重前向逐层比对；
- 约束：**只审计，不改 E0 模型、不把 mask 接入模型**，属纯离线验证；
- 脚本：[audit_text_mapping.py](../problem3/experiments/baseline_cross_attn/audit_text_mapping.py)。

### 2.3 结构审计结论（实测）

`text_bert` 形状 `(N,3,50)`、dtype `int64`，三通道语义经实测确认为 `[input_ids, attention_mask, token_type_ids]`：

| 不变量 | train | valid | test | 判定 |
|---|---|---|---|---|
| `pad_id == 0` 一致 | 1.000 | 1.000 | 1.000 | ✅ |
| `CLS` 位于位置 0 | 1.000 | 1.000 | 1.000 | ✅ |
| `SEP` 位于最后一个有效位 | 1.000 | 1.000 | 1.000 | ✅ |
| `token_type_ids` 全 0 | 1.000 | 1.000 | 1.000 | ✅ |
| `attention_mask` 为连续前缀 | 1.000 | 1.000 | 1.000 | ✅ |
| `raw_text` 存在 | ✅ | ✅ | ✅ | ✅ |

有效长度 $L_t=\sum_j \text{attention\_mask}[j]$ 的实测统计：

| split | 样本数 | $L_t$ 最小 | 中位 | P90 | 最大 | 截断到 50 的样本数 | 占比 |
|---|---|---|---|---|---|---|---|
| train | 3395 | 3 | 22 | 45 | 50 | 253 | 7.45% |
| valid | 728 | 3 | 23.5 | 45 | 50 | 47 | 6.46% |
| test | 727 | 4 | 23 | 45 | 50 | 52 | 7.15% |

> 即：**存在长度达到 $L_{\max}=50$ 的被截断样本，约占各 split 的 6.5%–7.5%**，说明上游确以 50 为硬性最大长度并做 truncate。`raw_text` 词数中位数为 17。

**有效 token 位置集合**（供下游与问题三解释使用）：

$$V_t=\{j:\text{mask}[j]=1,\ \text{token\_id}[j]\notin\{101,102,0\}\}$$

即从有效前缀中再排除 `[CLS]`(101)、`[SEP]`(102) 与 `[PAD]`(0)，只保留真正的词/WordPiece 位置。

### 2.4 还原出的计算链

$$\text{raw text}\ \rightarrow\ \text{bert-base-uncased tokenizer}\ \rightarrow\ (I_t,M_t,S_t)\ \rightarrow\ \text{BERT}\ \rightarrow\ X_t\in\mathbb R^{50\times768}$$

其中 $I_t$ 为 token ids、$M_t$ 为 attention mask、$S_t$ 为 segment ids，全部定长 $L_{\max}=50$（不足补 `[PAD]`、超出截断）。

### 2.5 `50×768` 的含义

以一句话为例：

```text
[CLS] this movie is absolutely amazing . [SEP] [PAD] [PAD] ...
```

定长化到 $L_{\max}=50$ 后得到 $I_t,M_t,S_t$；送入 BERT 取最后一层（第 12 层）隐状态：

$$H=\begin{bmatrix}h_1\\ \vdots\\ h_{50}\end{bmatrix},\quad h_j\in\mathbb R^{768}\ \Longrightarrow\ H\in\mathbb R^{50\times768}$$

该 $H$ 即 pkl 中的 `text` 字段：

$$\boxed{\ \text{text}[j,:]=\text{BERT 最后一层第 }j\text{ 个 token 的 768 维表示}\ }$$

### 2.6 独立验证（实测）

**(a) tokenizer 验证**——用 `bert-base-uncased` 对 `raw_text` 重新 tokenize，与 pkl 的 token ids 逐位比较：

| split | 抽查条数 | exact-match 率 | 前缀匹配率 | tokenizer 判定 |
|---|---|---|---|---|
| train | 200 | 1.000 | 1.000 | `bert-base-uncased` |
| valid | 200 | 1.000 | 1.000 | `bert-base-uncased` |
| test | 200 | 1.000 | 1.000 | `bert-base-uncased` |

**(b) 特征层验证**——用冻结 `bert-base-uncased` 对 `text_bert` 重新前向，抽样 64 条训练样本，在有效 token 位置上统计与 pkl `text` 的逐层平均余弦：

| 层 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | **12** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 平均余弦 | 0.2014 | 0.2742 | 0.3169 | 0.3485 | 0.3890 | 0.4283 | 0.4647 | 0.5054 | 0.5603 | 0.6288 | 0.7451 | 0.8285 | **1.0000** |

$$\boxed{\ \operatorname{CosSim}\big(\text{text}[j],\ \text{BERT}^{(12)}_j\big)=1.0000\quad(j\in V_t)\ }$$

判定：`feature_pos_matches_bert_hidden`。这意味着抽样有效位置上**重算结果与赛题特征达到数值一致**。

### 2.7 重要发现：padding 位置的隐状态非零

BERT 的 attention mask 只阻止 `[PAD]` 作为有效 key/value 被其他 token 使用，**并不强制** `[PAD]` 位置的输出为零。实测：

| split | 存在非零 padding 行的样本数 | 占比 | 有效位置范数均值 | padding 行范数上界 |
|---|---|---|---|---|
| train | 3142 / 3395 | 92.5% | 14.71 | 16.37 |
| valid | 681 / 728 | 93.5% | 14.68 | 15.88 |
| test | 675 / 727 | 92.8% | 14.69 | 16.22 |

附件 4 的 20 条专项样本中，18 条亦存在非零 padding 行（有效长度 13–50）。

**结论与约束**：

1. **不能以"向量是否为零"判断位置有效性**，必须依赖 `attention_mask`（或问题一自己保存的长度字段）；
2. 下游若对 text 序列未加 mask（参考工程 E0 后端即为未加 mask 的情形），padding 行的非零隐状态会进入池化/注意力，属**需单独审计的口径问题**；
3. 因此问题一自主生成文本特征时，**必须同时输出掩码/长度**（见 3.2 节）。

---

## 3. 问题一文本分支的设计规范（依据 T0）

赛题已提供的 `text (50×768)` 已被 T0 还原为上述接口。问题一处理附件 1 时，应尽量生成**与之一致**的特征：

$$X_t^{(\text{ours})}\in\mathbb R^{50\times768}$$

### 3.1 提取流程（五步）

从视频得到转录文本 $s$（raw transcript）后：

1. **规范化**：采用 `bert-base-uncased` tokenizer 做 WordPiece 分词（小写化、去音标符号）；
2. **特殊符号**：构造 $[\mathrm{CLS}],w_1,\dots,w_n,[\mathrm{SEP}]$；
3. **定长化**：设 $L_t^{\max}=50$，不足补 `[PAD]`、超出截断（对照 T0 实测 6.5%–7.5% 截断样本）；
4. **构造输入**：$I_t=(i_1,\dots,i_{50})$、$M_t=(m_1,\dots,m_{50})$、$S_t$（segment ids，单句恒 0）；
5. **编码**：$H_t=\operatorname{BERT}(I_t,M_t,S_t)$，取最后一层 $H_t^{(12)}\in\mathbb R^{50\times768}$，定义

$$\boxed{\ X_t=H_t^{(12)}\ }$$

**关键参数**：工具 = `bert-base-uncased`（HuggingFace `transformers`）；$L_t^{\max}=50$；输出层 = 最后一层（layer 12）；`pad_id=0`；冻结（不参与下游训练）。

### 3.2 建议的输出字段（满足"时序组织可核验"）

赛题要求"有效长度、填充规则及其与原始素材的对应记录"，故文本特征文件至少应同时保存：

```text
text            # (50, 768)  float32  BERT 最后一层隐状态
text_token_ids  # (50,)      int64    含 [CLS]/[SEP]/[PAD]
text_mask       # (50,)      int64    attention_mask
text_length     # 标量       int       L_t = sum(mask)
raw_text        # 字符串              原始转录
```

只保存 `text` 会使下游无法区分真实 token 位置与 padding 位置（第 2.7 节）。

### 3.3 可复现性验证协议（可直接写入论文）

对赛题已有样本，比较其提供的 $X_t^{provided}$ 与按 `raw_text → bert-base-uncased` 重算的 $X_t^{reproduced}$：

$$\operatorname{CosSim}\big(X_t^{provided}[j],\ X_t^{reproduced}[j]\big),\quad j\in V_t$$

T0 已在抽样有效位置上取得 **1.0000**（第 2.6 节），可作为问题一的**文本特征提取接口复现实验**；比只写"采用 BERT 提取文本特征"更扎实。

---

## 4. 与问题三的接口关系

T0 对两个问题各用一次、**角度不同**：

| 用途 | 侧重点 | 对应章节 |
|---|---|---|
| 问题一 | **特征定义与复现**：确定并验证文本特征提取流程 | 本报告第 2–3 节 |
| 问题三 | **证据映射与可追溯**：建立"原始文本 ↔ token ↔ 特征位置"回溯链，支撑关键证据落回原文片段 | [problem3_实验报告.md](problem3_实验报告.md) §18 |

问题一与问题三可形成完整链：

$$\text{原始视频}\ \xrightarrow{\text{Problem 1}}\ (X_t,X_a,X_v)\ \xrightarrow{\text{Problem 3}}\ \text{情感预测 + 解释}$$

其中文本分支的输入输出接口（$50\times768$）与问题三后端模型已使用的接口一致，可直接对接。

---

## 5. 边界说明（红线）

1. **T0 ≠ 完整的问题一**。T0 完成的是"对赛题**已有** pkl 文本特征进行逆向验证与复现"；问题一要求的是"从**附件 1 原始视频**出发自主完成三模态特征提取与时序对齐"。两者方向相反；
2. **T0 帮助的是"文本分支怎样设计、怎样验证"**，即提供一个**标杆接口**，不代表语音/视觉分支与对齐规则已完成；
3. 本报告第 2 节的全部实测数字来自 `problem3/` 的 T0 审计产物，可复现；第 3 节为**依据 T0 制定的设计规范**，尚未在附件 1 上执行，属设计结论而非实测结论；
4. 论文中不得写"问题一已完成文本/三模态特征提取"，正确表述为"文本分支的接口已由 T0 逆向验证并复现，正向流程按同一接口实现"。

---

## 6. 待办

| 编号 | 待办 | 说明 |
|---|---|---|
| B1 | 附件 1 原始视频 → 转录文本 → 按 3.1 节生成 $X_t$ | 与赛题接口对齐，含 token ids / mask / length / raw_text 落盘 |
| B2 | 音频分支特征定义与帧率/有效长度记录 | 未实现 |
| B3 | 视觉分支特征定义与帧率/有效长度记录 | 未实现 |
| B4 | 跨模态时序对齐规则（位置、有效长度、填充） | 未实现 |
| B5 | 全流程处理日志与复现说明 | 赛题明确要求 |

---

## 附录 A：关键命令

```bash
# Phase T0 文本证据映射审计（只审计，不改模型）
#   产出：problem3/experiments/baseline_cross_attn/outputs/text_evidence_v1/
#         T0_mapping_audit.json / T0_extract_{train,valid,test}.npz / T0_audit.log
cd problem3
conda activate multimodal
python experiments/baseline_cross_attn/audit_text_mapping.py
```

## 附录 B：实测数据速查（T0）

| 项目 | 值 |
|---|---|
| 实证脚本 | `problem3/experiments/baseline_cross_attn/audit_text_mapping.py` |
| 实证产物 | `problem3/experiments/baseline_cross_attn/outputs/text_evidence_v1/T0_mapping_audit.json` |
| 样本规模 | train 3395 / valid 728 / test 727 |
| `text_bert` | `(N,3,50)` int64 = `[input_ids, attention_mask, token_type_ids]` |
| 有效长度定制 | $L_t^{\max}=50$；中位 22–23.5；截断样本占比 6.46%–7.45% |
| tokenizer 判定 | `bert-base-uncased`（exact-match 1.000，各 split 抽查 200 条） |
| 特征层判定 | 最后一层（layer 12），抽样 64 条有效位置平均余弦 1.0000 |
| padding 现象 | padding 行非零占比 92.5%–93.5%，范数上界约 16 |
| 有效位置集合 | $V_t=\{j:\text{mask}[j]=1,\ \text{token\_id}[j]\notin\{101,102,0\}\}$ |
