# 解释卡 · 样本 12

> **名词速查**：routing weight＝门控路由权重（网络内部如何分配三个分支，**不是**贡献度）；contribution＝扰动式模态贡献（删除/替换某模态后输出变化幅度，$C_m$）；Δ_m＝同一扰动的**带符号**变化（作用方向）；margin＝分类边界（正确类 logit 减最强其他类 logit）；IG＝Integrated Gradients 积分梯度（逐帧重要度，本报告仅作辅助线索）；occlusion＝遮挡/替换一小段后看输出变化；faithfulness gain＝「Top 窗口」删除效应减「匹配随机窗口」平均效应的差；gain>0 表示在该删除协议下 Top 窗口影响高于随机平均，**不等于**已获得强 faithfulness——解释可信度还需结合 bootstrap CI、样本级状态与跨算子结果综合判断。

## 1. 预测结果
- 情感强度（回归）：**-0.9525**（范围 −3 ~ +3，越大越正面）
- 情感极性（分类）：**Negative**

## 2. 关键证据定位（Primary Evidence，按任务分开）
**分类**
- 主要参考模态：**text**（依据：扰动式模态贡献 $C_m$ 最大）
- 证据位置：text phrase "scores is very" (char 167-181)
- 局部效应：0.539985（signed=0.539985，abs=0.539985）
- **效应方向**：supportive（该局部片段支持原预测类别）
- 证据角色：primary_candidate（报告层主要局部证据**候选**）　|　证据置信：weak　|　局部验证状态：not_applicable
- 窗口选择模式：text_phrase
- 跨扰动算子一致性：candidate_cross_operator_positive（rank=0.764706，K=17，confidence=weak）

**回归**
- 主要参考模态：**text**（依据：扰动式模态贡献 $C_m$ 最大）
- 证据位置：text phrase "scores is very" (char 167-181)
- 局部效应：-0.318803（signed=-0.318803，abs=0.318803）
- **效应方向**：not_applicable
- 证据角色：primary_candidate（报告层主要局部证据**候选**）　|　证据置信：weak　|　局部验证状态：not_applicable
- 窗口选择模式：text_phrase
- 跨扰动算子一致性：candidate_cross_operator_magnitude（rank=0.705882，K=17，confidence=weak）

## 3. 汇总「主要参考模态」（报告层）
- joint contribution（分类/回归等权）：text=0.9128 / audio=0.0291 / vision=0.0581
- **main_reference_modality = text**（仅供结果文件单一字段汇总，不参与预测）
- 分任务主要贡献模态：分类=text，回归=text

## 4. 支撑性诊断（Supporting Diagnostics）
### 4.1 Routing Weight（路由权重，**非**贡献度）
- text=0.379 / audio=0.2736 / vision=0.3473　|　主要路由模态=text
### 4.2 扰动式模态贡献（Contribution：幅度 $C_m$ + **方向 $\Delta_m$**，成对给出）
- 回归：text C=0.8362 Δ=-1.016252 ／ audio C=0.0486 Δ=0.059038 ／ vision C=0.1152 Δ=-0.140033（ok）
- 分类：text C=0.9893 Δ=3.784635 ／ audio C=0.0097 Δ=-0.037057 ／ vision C=0.001 Δ=0.003827（ok）
　（$C_m$=作用**幅度**、$\Delta_m$=作用**方向**；幅度大不等于正向支持——须成对阅读）
### 4.3 文本候选证据（T1 删除重编码 + T2 跨算子一致性）
- 分类支持片段：`scores is very`（char 167-181，margin drop=0.539985）
- 回归强影响片段：`scores is very`（char 167-181，Δ_signed=-0.318803）
### 4.4 音频/视觉局部重要度（IG，辅助线索）
- 分类（audio）：top5_mass=0.027744，lift=1.426，numeric_status=ok
- 回归（vision）：top5_mass=0.033882，lift=1.3078，numeric_status=ok
### 4.5 Occlusion 忠实性验证
- 分类（supportive）：drop=0.002472，random=0.002083，gain=0.000389
- 回归（sensitivity）：drop=0.001542，random=0.00449，gain=-0.002948

## 5. 证据状态小结
- 文本候选状态：ok（截断=False，末端词内截断=False）
- 音频/视觉局部定位：证据角色 = **primary_candidate**（报告层主要局部证据候选），证据置信 = **auxiliary**（该定位未通过删除式 faithfulness 检验，不解释为因果证据）
- attention 相关列（attn_diagnostic_*）与文本 token Top-3 均为 **诊断量**，不作为关键证据。