# Problem 3 可解释性可信度整改执行方案（Agent 版）

> 项目：2026 年中国研究生数学建模竞赛 E 题——复杂场景下多模态情感预测的数学建模与算法设计  
> 范围：Problem 3「可解释性情感预测建模与验证」  
> 执行原则：**冻结当前 E0 baseline，先修解释层与验证层，再做 attribution，最后才考虑需要重新训练的模型改动。**  
> 核心目标：在不破坏现有稳定预测链路的前提下，把当前“有解释输出”升级为“解释定义明确、可复核、经过忠实性验证”。

---

## 0. 总体约束

本轮整改必须遵守以下原则：

1. **禁止覆盖 `outputs/default/`。**
2. **禁止覆盖当前 E0 checkpoint。**
3. **禁止在同一个实验中同时修改两个以上模型机制。**
4. **禁止直接把 gate weight 称为 modality contribution。**
5. **禁止直接把 attention weight 称为关键证据。**
6. **禁止通过“将整模态 mask 全部置 False”的方式做 LOMO。**
7. **禁止将新 text mask 直接应用到旧 checkpoint。**
8. **禁止根据 test 结果回头调整 validation 阈值或超参数。**
9. **禁止在未做 fidelity / perturbation 验证前，把 saliency 描述为因果证据。**
10. **禁止删除 Neutral 样本、修改标签或改变赛题定义。**
11. 所有模型结构、训练规则、阈值、超参数选择都必须在 validation 上完成。
12. 每个阶段必须单独验收，失败则停止，不得继续叠加修改。

---

# 1. 冻结 E0 Baseline

## 1.1 当前基准

当前 E0 baseline 固定为：

| 指标 | E0 |
|---|---:|
| MAE | 0.6348 |
| Pearson Corr | 0.6639 |
| Accuracy | 0.6836 |
| Macro-F1 | 0.6163 |
| Best Epoch | 5 |

当前正式输出目录：

```text
outputs/default/
```

从本阶段开始，将其定义为：

> **E0 Frozen Baseline**

任何后续脚本、训练、解释、测试都禁止直接覆盖该目录。

---

## 1.2 新目录规范

建议新增：

```text
outputs/
├── default/                  # 原 E0，冻结
├── explain_fix_v1/           # Phase A：解释代码修复
├── valid_analysis/           # Phase B：验证集分析
├── attribution_v1/           # Phase C：LOMO / IG / Occlusion
├── threshold_v1/             # Phase F：Neutral bias
├── textmask_v1/              # 条件性实验，只有 Audit 证明必要才创建
└── gate_norm_ablation/       # 可选消融，不进入主线
```

---

## 1.3 建立 Baseline Manifest

新增：

```text
outputs/default/baseline_manifest.json
```

至少保存：

```json
{
  "checkpoint": "outputs/default/checkpoints/best.pt",
  "best_epoch": 5,
  "MAE": 0.6348,
  "Corr": 0.6639,
  "Accuracy": 0.6836,
  "F1_macro": 0.6163
}
```

建议同时记录：

- checkpoint 文件大小
- checkpoint SHA256
- `predictions.csv` SHA256
- `test_metrics.json` SHA256
- Git commit hash（若仓库启用 git）
- Python / PyTorch / CUDA 版本
- seed

---

## 1.4 Baseline 验收

重新运行当前 `evaluate.py`。

必须验证：

```text
MAE      = 0.6348
Corr     = 0.6639
Accuracy = 0.6836
F1_macro = 0.6163
```

如果不一致：

> **STOP：先排查环境或代码版本，禁止进入后续阶段。**

---

# 2. Phase A：纯解释层 Bug 修复

## 目标

**不改模型、不重新训练、不改变任何 prediction/logits。**

只修正 `explain.py` 中的实现错误和语义错误。

---

## A1. 修复 `frame_step_ms`

检查当前是否存在：

```python
frame_step_ms = duration_sec / audio_len * 1000
```

被 audio / vision 共用的情况。

必须改为：

```python
if evidence_modality == "audio":
    frame_step_ms = duration_sec / audio_len * 1000
elif evidence_modality == "vision":
    frame_step_ms = duration_sec / vision_len * 1000
```

更推荐在输出中拆成：

```text
audio_step_ms
vision_step_ms
```

避免单一字段的语义歧义。

---

## A2. 修复 Attention Heatmap 时间轴

禁止将完整 500 长度直接映射到视频总时长：

```python
imshow(attn_full_500, extent=[0, duration_sec, ...])
```

必须先裁剪有效序列：

```python
attn_valid = attn[..., :valid_len]
imshow(attn_valid, extent=[0, duration_sec, ...])
```

原则：

\[
L_{\max}=500
\]

只是存储上限，

\[
l_m
\]

才是实际有效支撑集。

---

## A3. 增加 Evidence-Insufficient 机制

当前如果显著度全接近 0，不允许仍然强制通过 `argsort` 输出 Top-k。

定义：

\[
S=\sum_k s_k
\]

若：

\[
S<\varepsilon
\]

则输出：

```text
evidence_status = "insufficient"
evidence_frames = ""
evidence_score = 0
```

建议配置：

```yaml
explain:
  saliency_eps: 1.0e-10
```

---

## A4. Attention 不得再决定 Evidence Modality

如果当前存在类似：

```python
evidence_modality = (
    "audio"
    if attn_audio_concentration > attn_vision_concentration
    else "vision"
)
```

必须删除。

原因：

当前实验已确认 cross-attention 在有效帧上近似均匀，不能作为局部定位的可靠依据。

Attention 后续只允许作为：

```text
attn_diagnostic_*
```

输出。

禁止由 Attention 决定：

```text
main modality
evidence modality
key frames
```

---

## A5. 降级 `text_token_top3`

若其来源仍是 cross-attention，则：

- 不允许作为“关键词证据”
- 保留原列仅用于兼容
- 建议新增：

```text
text_token_top3_diagnostic
text_evidence_verified = false
```

文档统一表述：

> cross-modal association diagnostic

而不是：

> 关键文本证据

---

## Phase A 验收

对 test 全 727 条样本比较修改前后：

\[
\hat y_i^{before}=\hat y_i^{after}
\]

\[
logits_i^{before}=logits_i^{after}
\]

优先：

```python
np.array_equal(...)
```

若序列化造成微小差异，至少：

```python
np.allclose(..., atol=1e-7, rtol=0)
```

同时要求四项主指标完全不变。

若有变化：

> **Phase A FAIL，立即回滚。**

---

# 3. Phase B：补齐 Validation 专项分析

## 目标

补齐赛题要求的：

- 验证集基础性能评价
- 可视化分析
- 错误归因

不改模型、不重新训练。

---

## B1. 新建脚本

建议：

```text
experiments/baseline_cross_attn/analyze_valid.py
```

不要继续把所有逻辑塞进 `evaluate.py`。

---

## B2. 输出 Validation 主指标

输出：

```text
MAE
Corr
Accuracy
F1_macro
```

同时输出：

```text
Precision per class
Recall per class
F1 per class
Support per class
```

保存：

```text
outputs/valid_analysis/valid_metrics.json
outputs/valid_analysis/valid_class_metrics.csv
```

类别顺序固定为：

```text
Negative
Neutral
Positive
```

不得依赖 sklearn 默认排序。

---

## B3. Validation 混淆矩阵

输出：

```text
valid_confusion_matrix.csv
valid_confusion_matrix.png
```

明确：

```text
row    = ground truth
column = prediction
```

---

## B4. 回归误差分析

定义：

\[
e_i=|\hat y_i-y_i|
\]

输出：

```text
outputs/valid_analysis/valid_error_analysis.csv
```

至少包含：

```text
id
label
pred
abs_error
true_class
pred_class
raw_text
audio_len
vision_len
```

绘图：

1. `abs_error vs label`
2. `abs_error vs audio_len`
3. `abs_error vs vision_len`
4. 按 Negative / Neutral / Positive 分组的 error boxplot

---

## B5. 自动提取典型错误

固定规则生成：

```text
top20_regression_errors.csv
top20_high_confidence_classification_errors.csv
neutral_to_positive_errors.csv
neutral_to_negative_errors.csv
```

分类置信度：

\[
p_{\max}=\max_k softmax(o)_k
\]

高置信错误：

> 仅在预测错误样本中，按 \(p_{\max}\) 降序取前 20。

禁止人工挑选“好看”的样本代替系统分析。

---

# 4. Phase C：重新定义可解释性体系

## 核心原则

从本阶段开始，严格区分：

\[
\boxed{w_m=\text{Routing Weight}}
\]

和

\[
\boxed{C_m=\text{Perturbation-based Contribution}}
\]

当前 gate 权重只能叫：

> Routing Weight / 门控权重 / 路由权重

不能再直接叫：

> Modality Contribution / 模态贡献度

---

# 5. Phase C1：安全版 Modality Perturbation / LOMO

## C1.1 新建模块

建议新建：

```text
experiments/baseline_cross_attn/attribution.py
```

至少实现：

```python
modality_perturbation(...)
normalize_contribution(...)
classification_target(...)
integrated_gradients(...)
temporal_occlusion(...)
```

让 `explain.py` 只负责：

- 调用
- 汇总
- CSV
- 图片
- 日志

---

## C1.2 禁止 All-Key-Masked LOMO

禁止：

```python
audio[:] = 0
audio_mask[:] = False
```

原因：

MultiheadAttention 在全部 key 被 mask 时可能产生：

\[
softmax(-\infty,\dots,-\infty)
\]

从而出现 NaN。

---

## C1.3 安全版 Mean-Replacement Perturbation

audio / vision 当前已做 z-score，因此：

\[
X_m'=0
\]

近似表示训练均值。

做法：

```python
x_perturbed = x.clone()
x_perturbed[modality] = 0
mask保持原样
```

注意：

> 该方法应命名为  
> **Mean-Replacement Modality Perturbation**  
> 而不是“真实模态缺失”。

---

## C1.4 回归贡献

完整输入：

\[
f(x)=\hat y
\]

对模态 \(m\)：

\[
\Delta_m^{reg}
=
\hat y(x)
-
\hat y(x_{m\leftarrow0})
\]

保存：

```text
delta_reg_text
delta_reg_audio
delta_reg_vision
```

同时保存：

```text
abs_delta_reg_text
abs_delta_reg_audio
abs_delta_reg_vision
```

归一化：

\[
C_m^{reg}
=
\frac{|\Delta_m^{reg}|}
{\sum_j|\Delta_j^{reg}|+\varepsilon}
\]

应满足：

\[
\sum_m C_m^{reg}\approx1
\]

---

# 6. 分类贡献必须单独解释

不能继续拿回归 `pred` 的 gradient 去说明 classification。

定义原预测类别：

\[
c^*=\arg\max_k o_k
\]

分类解释目标采用 logit margin：

\[
g(x)
=
o_{c^*}(x)
-
\max_{k\neq c^*}o_k(x)
\]

再定义：

\[
\Delta_m^{cls}
=
g(x)-g(x_{m\leftarrow0})
\]

保存：

```text
delta_cls_text
delta_cls_audio
delta_cls_vision
```

归一化：

\[
C_m^{cls}
=
\frac{|\Delta_m^{cls}|}
{\sum_j|\Delta_j^{cls}|+\varepsilon}
\]

保存：

```text
contrib_cls_text
contrib_cls_audio
contrib_cls_vision
```

---

# 7. 重新定义“主要参考模态”

以后保留两个概念。

## 7.1 路由主模态

\[
m_{gate}
=
\arg\max_mw_m
\]

输出：

```text
main_routing_modality
```

---

## 7.2 归因主模态

回归：

\[
m_{attr}^{reg}
=
\arg\max_m C_m^{reg}
\]

分类：

\[
m_{attr}^{cls}
=
\arg\max_m C_m^{cls}
\]

输出：

```text
main_contributing_modality_reg
main_contributing_modality_cls
```

赛题中的“主要参考模态”优先采用 attribution-based 结果。

---

# 8. Gate vs Attribution 一致性实验

在 valid + test 上计算。

## 8.1 Top-1 Agreement

\[
A=
\frac1N
\sum_i
\mathbf1[
\arg\max w_i
=
\arg\max C_i
]
\]

分别计算：

```text
gate_vs_reg_contribution_top1
gate_vs_cls_contribution_top1
```

---

## 8.2 Rank Correlation

每个样本 3 个模态：

\[
\rho_i
=
Spearman(w_i,C_i)
\]

输出：

```text
mean_spearman
median_spearman
std_spearman
```

保存：

```text
outputs/attribution_v1/gate_vs_attribution.csv
outputs/attribution_v1/gate_vs_attribution_summary.json
```

解释原则：

- 一致性低：gate 只能叫 routing weight
- 一致性高：只能表述“存在经验一致性”
- 不得写“gate 被证明就是贡献度”

---

# 9. Phase C2：Integrated Gradients（IG）

等 C1 稳定后再做。

第一版优先支持：

```text
audio
vision
```

文本暂不强行接入，除非完成 text baseline 合理性验证。

---

## C2.1 运行约束

必须：

```python
model.eval()
autocast(enabled=False)
```

全程 FP32。

优先使用：

```python
torch.autograd.grad(...)
```

避免反复 `backward()` 导致梯度累计。

---

## C2.2 IG 回归目标

\[
f(x)=\hat y
\]

Baseline：

\[
x'=0
\]

离散近似：

\[
IG(x)
\approx
(x-x')
\frac1K
\sum_{r=1}^{K}
\nabla_x
f\left(
x'+\frac rK(x-x')
\right)
\]

配置：

```yaml
integrated_gradients:
  steps: 32
```

第一版固定 32。

后续如有时间，可比较：

```text
16 / 32 / 64
```

检查稳定性。

---

## C2.3 IG 分类目标

仍然使用：

\[
g(x)
=
o_{c^*}(x)
-
\max_{j\neq c^*}o_j(x)
\]

不要直接解释 softmax probability。

---

## C2.4 帧级重要度

第 \(k\) 帧：

\[
S_k=\|IG_k\|_1
\]

只在有效帧内归一化：

\[
\tilde S_k
=
\frac{S_k}
{\sum_{j\in\mathcal V}S_j+\epsilon}
\]

如果总量低于 `saliency_eps`：

```text
evidence_status = insufficient
```

否则才允许计算：

```text
Top-k
Top-5 mass
evidence interval
```

---

# 10. Phase C3：Temporal Occlusion 与 Faithfulness

## C3.1 固定窗口

配置：

```yaml
occlusion:
  window_ratio: 0.05
```

对长度 \(L\)：

\[
r
=
\max(1,\lfloor0.05L\rfloor)
\]

不同模态、不同样本之间使用同一比例。

---

## C3.2 Occlusion Score

第 \(k\) 个窗口：

\[
O_k
=
|f(x)-f(x_{\setminus[k,k+r]})|
\]

分别支持：

```text
regression target
classification margin target
```

---

# 11. 核心 Faithfulness Test

不能只画 saliency。

必须比较：

## 11.1 Top-k Deletion

遮挡解释方法认为最重要的 \(k\%\) 时段：

\[
D_{top}
=
|f(x)-f(x_{\setminus top})|
\]

---

## 11.2 Random-k Deletion

随机遮挡相同长度：

\[
D_{rand}
\]

随机至少：

```text
20 次
```

计算：

\[
E[D_{rand}]
\]

定义：

\[
FaithfulnessGain
=
D_{top}
-
E[D_{rand}]
\]

如果：

\[
FaithfulnessGain\le0
\]

则：

> 该 saliency 不允许在论文中表述为强关键证据。

只能写：

> 辅助定位线索。

---

# 12. Phase D：重做附件 4 解释 CSV

保留现有列以兼容。

新增以下字段：

```text
routing_w_text
routing_w_audio
routing_w_vision
main_routing_modality

contrib_reg_text
contrib_reg_audio
contrib_reg_vision
main_contributing_modality_reg

contrib_cls_text
contrib_cls_audio
contrib_cls_vision
main_contributing_modality_cls

evidence_target
evidence_method
evidence_status

ig_top5_mass
occlusion_drop
random_drop_mean
faithfulness_gain

audio_step_ms
vision_step_ms
```

其中：

```text
evidence_target
```

必须明确：

```text
regression
```

或：

```text
classification
```

避免两种解释混在一起。

---

# 13. 解释卡重构建议

典型样本解释卡应明确分区：

1. 预测结果  
   - regression intensity
   - classification polarity
2. Routing Weight
3. Perturbation-based Modality Contribution
4. Main Contributing Modality
5. IG / Gradient Local Importance
6. Occlusion Verification
7. Faithfulness Gain
8. 若 `evidence_status=insufficient`，明确显示“证据不足”

Attention heatmap 可保留，但标题明确：

> Cross-Modal Attention Diagnostic

不能标：

> Key Evidence

---

# 14. Phase E：Text Mask Audit

## 强制规则

第一轮只做审计。

> **禁止修改模型。**

---

## E1. 新建脚本

```text
scripts/audit_text_mask.py
```

读取原始 pkl：

```python
text_bert[:, 1, :]
```

得到：

\[
M_t
\]

---

## E2. 统计每个 split

输出：

```text
N
min_text_len
max_text_len
mean_text_len
median_text_len
num_len_lt_50
ratio_len_lt_50
```

其中：

\[
L_t^{(i)}
=
\sum_j M_{t,ij}
\]

---

## E3. 检查 padding 位置的 text feature

定义：

\[
n_{ij}
=
\|X_{ij}^{text}\|_2
\]

分别统计：

\[
n_{ij}\mid M_{ij}=1
\]

和：

\[
n_{ij}\mid M_{ij}=0
\]

输出 quantile：

```text
0%
25%
50%
75%
100%
```

如果：

```text
attention_mask == 0
```

位置的 text feature norm 明显非零，

则当前“通过全零 feature 判断文本是否 padding”的逻辑无效。

---

# 15. Aligned Mask Audit

对 aligned 数据，仅检查，不修改。

当：

\[
M_t(j)=0
\]

时统计：

\[
\|X_a(j)\|_2
\]

和：

\[
\|X_v(j)\|_2
\]

计算：

```text
text padding ↔ audio zero coincidence
text padding ↔ vision zero coincidence
```

禁止先验假设：

\[
M_a=M_v=M_t
\]

只有数据明确支持后才允许采用。

---

# 16. Text Mask 决策门

完成 Audit 后停止，并输出：

```text
outputs/data_audit/text_mask_audit.json
outputs/data_audit/text_mask_audit.md
```

## 情况 A

如果绝大多数：

\[
L_t=50
\]

或者没有实际 padding：

> 关闭 text-mask 风险，不改 E0。

---

## 情况 B

如果大量：

\[
L_t<50
\]

且 padding feature 非零：

> 建立独立实验 `E_textmask`。

不得复用旧 checkpoint。

---

# 17. 条件性实验：E_textmask

仅在 Audit 支持的情况下执行。

新增：

```text
configs/textmask.yaml
```

不要修改：

```text
default.yaml
```

Dataset 输出：

```text
text_mask
audio_mask
vision_mask
```

Text Encoder：

```python
src_key_padding_mask=~text_mask
```

Text Pooling：

\[
z_t
=
\frac{
\sum_jM_{tj}H_{tj}
}{
\max(\sum_jM_{tj},1)
}
\]

然后完整执行：

```text
train
valid
test
explain
```

对比：

| 实验 | MAE | Corr | Acc | F1 | Neutral F1 |
|---|---:|---:|---:|---:|---:|
| E0 |  |  |  |  |  |
| E_textmask |  |  |  |  |  |

---

# 18. Phase F：Neutral Bias Validation Search

这一阶段不重新训练。

目标：

> 改善 Neutral 类表现，同时严格禁止 test leakage。

---

## F1. 方法

只对分类 logits 添加 Neutral bias：

\[
o'
=
(o_{neg},o_{neu}+b,o_{pos})
\]

搜索：

\[
b^*
=
\arg\max_b
F1_{macro}^{valid}
\]

配置必须预先写死：

```yaml
threshold_search:
  neutral_bias_min: -2.0
  neutral_bias_max: 2.0
  neutral_bias_step: 0.02
```

---

## F2. 严格流程

1. 只跑 validation
2. 得到 `best_neutral_bias`
3. 冻结该值
4. test 只执行一次
5. 不允许根据 test 结果重新调 `b`

输出：

| 规则 | valid Acc | valid F1 | test Acc | test F1 |
|---|---:|---:|---:|---:|
| Original argmax |  |  |  |  |
| + Neutral bias |  |  |  |  |

---

# 19. 暂时不要修改 Checkpoint Selection

E0 保持：

\[
\min MAE_{valid}
\]

作为 checkpoint selection。

只新增诊断图：

```text
epoch_vs_MAE.png
epoch_vs_Corr.png
epoch_vs_Accuracy.png
epoch_vs_F1.png
```

回答：

> Epoch 5 是否存在“MAE 最优但分类性能显著劣化”？

如果不存在，则维持当前选模策略。

---

# 20. Phase G：Stage 6 消融

等前面全部稳定以后执行。

建议至少完成：

| 编号 | 实验 |
|---|---|
| E0 | 原 baseline |
| E1 | text only |
| E2 | audio only |
| E3 | vision only |
| E4 | mean fusion |
| E5 | no cross-attention |
| E6 | aligned input |
| E7 | gate normalization（可选） |

---

## 20.1 性能消融

报告：

```text
MAE
Corr
Accuracy
F1_macro
Neutral F1
```

---

## 20.2 解释消融

单独做一张表：

```text
Gate routing
LOMO contribution
IG attribution
Occlusion faithfulness
```

比较：

```text
Top modality
Gate-vs-LOMO agreement
Spearman
Faithfulness gain
Evidence concentration
```

不要把“预测性能消融”和“解释可信度消融”混成一张表。

---

# 21. Gate Normalization 仅作可选实验

如果做：

\[
z_m
\leftarrow
\frac{z_m}
{\|z_m\|_2+\epsilon}
\]

必须：

- 新建独立 config
- 重新训练
- 不覆盖 E0
- 不使用旧 checkpoint

即使 gate normalization 后权重分布更“正常”，也不能直接把 \(w_m\) 重新称为严格贡献度。

原因：

当前 branch 本身仍是近似：

```text
text
text-conditioned audio
text-conditioned vision
```

而不是三个完全独立的纯模态表示。

正式定义保持：

\[
w_m=\text{routing weight}
\]

\[
C_m=\text{perturbation-based contribution}
\]

---

# 22. 自动回归测试

建议新增：

```text
tests/
├── test_data_integrity.py
├── test_model_forward.py
├── test_explanation.py
└── test_regression_baseline.py
```

---

## 22.1 数据完整性

必须验证：

```text
train = 3395
valid = 728
test  = 727
```

并检查：

```text
NaN = 0
Inf = 0
duplicate_id = 0
```

---

## 22.2 模型输出

固定 batch：

```text
pred       : (B,)
cls_logits : (B,3)
gate       : (B,3)
```

并验证：

\[
\sum_mw_m=1
\]

---

## 22.3 Attention

验证：

\[
A_{masked}=0
\]

以及有效 attention 行和约为：

\[
1
\]

---

## 22.4 Attribution

有效时：

\[
\sum_mC_m\approx1
\]

显著度有效时：

\[
\sum_kS_k\approx1
\]

否则必须：

```text
evidence_status = insufficient
```

---

## 22.5 Baseline Regression Test

任何声明“不改变模型”的 commit：

```text
MAE
Corr
Accuracy
F1_macro
predictions
logits
```

必须保持与 E0 一致。

---

# 23. 每阶段统一交付格式

Agent 每完成一个阶段必须提交：

```text
[Phase]
Phase C1 - Modality Perturbation Attribution

[Files Changed]
- attribution.py
- explain.py
- ...

[What Changed]
- ...

[What Did NOT Change]
- model architecture
- checkpoint
- training config
- ...

[Regression Test]
MAE:
Corr:
Accuracy:
F1_macro:

[New Outputs]
- ...

[Known Risks]
- ...

[Pass/Fail]
PASS / FAIL
```

禁止只回复：

> “已完成。”

---

# 24. 最终数学定义建议

完成上述整改后，Problem 3 应形成四层解释结构。

---

## 24.1 预测层

\[
X_t,X_a,X_v
\rightarrow
H_t,H_a,H_v
\rightarrow
CrossAttention
\rightarrow
z_{fuse}
\rightarrow
(\hat y,\hat c)
\]

---

## 24.2 模型内部融合行为

\[
w=(w_t,w_a,w_v)
\]

定义为：

> **Routing Weight（路由权重）**

---

## 24.3 模态作用程度

\[
C_m
=
\frac{
|f(x)-f(x_{m\leftarrow0})|
}{
\sum_j|f(x)-f(x_{j\leftarrow0})|+\epsilon
}
\]

定义为：

> **Perturbation-based Modality Contribution（扰动式模态贡献）**

---

## 24.4 局部证据

使用：

\[
IG_k
\]

或保留 Gradient×Input 作为 baseline。

然后通过：

\[
Occlusion
\]

验证局部证据的 Faithfulness。

最终形成：

\[
\boxed{
模型内部行为
+
模态级干预归因
+
局部梯度归因
+
扰动忠实性验证
}
\]

---

# 25. 推荐实际执行顺序

严格按以下顺序：

1. 冻结 E0 + Baseline Manifest
2. Phase A：修 `explain.py` 实现 bug
3. E0 全量 Regression Test
4. Phase B：补 Validation 分析
5. Phase C1：Mean-Replacement Modality Perturbation
6. Gate vs Attribution Consistency
7. Phase C2：Integrated Gradients
8. Phase C3：Occlusion + Top-vs-Random Faithfulness
9. 重做附件 4 CSV + Explanation Cards
10. Phase E：Text Mask Audit
11. **仅当 Audit 证明必要时** → E_textmask 重新训练
12. Phase F：Neutral Bias Validation Search
13. Phase G：Stage 6 消融
14. 最后更新：
    - `problem3_实验报告.md`
    - `方案设计.md`
    - 论文正文
    - 附件说明
    - 实验表格

当前主线优先完成 **1–9**。

---

# 26. Agent 总任务描述（可直接复制）

请对 `problem3/` 执行一次“冻结 baseline 前提下的可解释性可信度整改”。

禁止覆盖 `outputs/default/`，禁止首先修改模型结构。先记录 E0 baseline：

```text
MAE=0.6348
Corr=0.6639
Accuracy=0.6836
F1_macro=0.6163
best_epoch=5
```

并建立自动回归测试。

第一阶段仅修复 explain 层：

1. 修正 audio/vision 时间步长；
2. 修正 attention heatmap 有效长度映射；
3. 增加零显著度 `evidence_status=insufficient`；
4. 取消 cross-attention concentration 对 evidence modality 的决策作用；
5. 将 attention 和基于 attention 的 text-token 结果降级为 diagnostic。

完成后必须证明全量 E0 prediction / logits 与修改前一致，四项指标完全不变。

然后新增 validation 专项分析，输出四项主指标、逐类 precision/recall/F1、混淆矩阵、回归绝对误差分布以及 Neutral→Positive、Neutral→Negative、高置信错误等错误归因结果，不修改训练。

随后将“模态作用程度”与 gate 权重解耦。新增独立 `attribution.py`，实现 Mean-Replacement Modality Perturbation：对某模态输入置 0，但保持原 mask 不变，禁止 all-key-masked。分别针对 regression output 和 classification logit margin 计算 signed/absolute modality perturbation，并归一化得到三模态 contribution。保留原 gate，但改称 routing weight；赛题“主要参考模态”优先使用 attribution contribution argmax。统计 gate 与 attribution 的 top-1 agreement 和 Spearman rank consistency。

随后实现 audio/vision Integrated Gradients：

- `model.eval()`
- FP32
- 32 integration steps
- 回归目标 = `pred`
- 分类目标 = predicted-logit margin
- 只在有效帧内归一化
- 总显著度不足时输出 `insufficient`

然后实现固定 5% 有效长度窗口的 temporal occlusion，并执行：

```text
Top-k deletion
vs
Random-k deletion
```

随机 baseline 至少 20 次，输出：

```text
occlusion_drop
random_drop_mean
faithfulness_gain
```

如果 `faithfulness_gain <= 0`，该 saliency 不得在文档中表述为强关键证据。

之后更新附件 4 解释 CSV 和 explanation cards，明确区分：

```text
routing weight
regression modality contribution
classification modality contribution
local evidence
faithfulness
```

接着只做 Text Mask Audit，不修改模型。读取原始 pkl 中：

```python
text_bert[:, 1, :]
```

attention mask，统计 train/valid/test 的 text 有效长度，并比较 mask=0 位置的 text feature norm；aligned 数据额外检查 text padding 与 audio/vision zero/padding 是否一致。先输出审计报告，禁止在审计完成前修改 text encoder。

若确证大量 text padding 被错误参与建模，则建立独立 `textmask.yaml`，重新训练，绝不复用旧 checkpoint。

然后只在 validation 上搜索 Neutral logit bias，固定最佳参数后只运行一次 test，不允许根据 test 再调参数。

最后完成 Stage 6 消融。

所有阶段必须提交：

```text
[Phase]
[Files Changed]
[What Changed]
[What Did NOT Change]
[Regression Test]
[New Outputs]
[Known Risks]
[Pass/Fail]
```

任何本应“不改变模型”的修改只要导致 E0 四项指标、prediction 或 logits 变化，立即停止并回滚。

---

# 27. 最终成功标准

只有满足以下条件，Problem 3 才可以进入最终论文定稿：

- [ ] E0 baseline 保持可复现
- [ ] explain 实现 bug 已修
- [ ] validation 专项分析完整
- [ ] gate 已改称 routing weight
- [ ] perturbation-based modality contribution 已实现
- [ ] regression / classification attribution 已分开
- [ ] 主要参考模态采用 attribution-based 定义
- [ ] Gate vs attribution consistency 已统计
- [ ] IG 已实现
- [ ] Occlusion faithfulness 已完成
- [ ] Top-vs-Random deletion 已完成
- [ ] 不可靠 attention 不再作为关键证据
- [ ] Text Mask Audit 已完成
- [ ] 是否训练 E_textmask 已有数据依据
- [ ] Neutral 阈值/偏置只在 valid 上选择
- [ ] Stage 6 消融完成
- [ ] 附件 4 CSV 已重新生成
- [ ] Explanation Cards 已重新生成
- [ ] `problem3_实验报告.md` 与最终代码一致
- [ ] `方案设计.md` 与最终代码一致
- [ ] 论文中的“模态作用程度”“主要参考模态”“关键证据”均有明确定义与验证依据

---

## 最终原则

本轮不是追求“模型越复杂越好”，而是追求：

\[
\boxed{
\text{Prediction Correctness}
+
\text{Interpretation Definition}
+
\text{Faithfulness Verification}
+
\text{Reproducibility}
}
\]

所有改动必须做到：

> **一次只改一个问题，一次只验证一个假设，任何新结果都必须能追溯到明确的代码变化。**
