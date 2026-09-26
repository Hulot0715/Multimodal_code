# 解释卡 · 样本 04

> **名词速查**：routing weight＝门控路由权重（网络内部如何分配三个分支，**不是**贡献度）；contribution＝扰动式模态贡献（删除/替换某模态后输出变化幅度，$C_m$）；Δ_m＝同一扰动的**带符号**变化（作用方向）；margin＝分类边界（正确类 logit 减最强其他类 logit）；IG＝Integrated Gradients 积分梯度（逐帧重要度，本报告仅作辅助线索）；occlusion＝遮挡/替换一小段后看输出变化；faithfulness gain＝「Top 窗口」删除效应减「匹配随机窗口」平均效应的差；gain>0 表示在该删除协议下 Top 窗口影响高于随机平均，**不等于**已获得强 faithfulness——解释可信度还需结合 bootstrap CI、样本级状态与跨算子结果综合判断。

## 1. 预测结果
- 情感强度（回归）：**0.5734**（范围 −3 ~ +3，越大越正面）
- 情感极性（分类）：**Positive**

## 2. 关键证据定位（Primary Evidence，按任务分开）
**分类**
- 主要参考模态：**text**（依据：扰动式模态贡献 $C_m$ 最大）
- 证据位置：text phrase ""GO BLUE" goodbye?]" (char 72-91)
- 局部效应：1.501956（signed=1.501956，abs=1.501956）
- **效应方向**：supportive（该局部片段支持原预测类别）
- 证据角色：primary_candidate（报告层主要局部证据**候选**）　|　证据置信：weak　|　局部验证状态：not_applicable
- 窗口选择模式：text_phrase
- 跨扰动算子一致性：candidate_cross_operator_positive（rank=1.0，K=2，confidence=weak）

**回归**
- 主要参考模态：**audio**（依据：扰动式模态贡献 $C_m$ 最大）
- 证据位置：audio 6.5168-6.9241 s (frame 96-102, keyframe 6.7204 s)
- 局部效应：0.006615（signed=0.006615，abs=0.006615）
- **效应方向**：not_applicable
- 证据角色：primary_candidate（报告层主要局部证据**候选**）　|　证据置信：auxiliary　|　局部验证状态：ok
- 窗口选择模式：magnitude_top

## 3. 汇总「主要参考模态」（报告层）
- joint contribution（分类/回归等权）：text=0.2606 / audio=0.3985 / vision=0.3409
- **main_reference_modality = audio**（仅供结果文件单一字段汇总，不参与预测）
- 分任务主要贡献模态：分类=text，回归=audio

## 4. 支撑性诊断（Supporting Diagnostics）
### 4.1 Routing Weight（路由权重，**非**贡献度）
- text=0.0606 / audio=0.213 / vision=0.7264　|　主要路由模态=vision
### 4.2 扰动式模态贡献（Contribution：幅度 $C_m$ + **方向 $\Delta_m$**，成对给出）
- 回归：text C=0.1854 Δ=-0.130163 ／ audio C=0.4653 Δ=0.326717 ／ vision C=0.3494 Δ=0.245357（ok）
- 分类：text C=0.3359 Δ=-0.524274 ／ audio C=0.3318 Δ=0.517841 ／ vision C=0.3323 Δ=0.518706（ok）
　（$C_m$=作用**幅度**、$\Delta_m$=作用**方向**；幅度大不等于正向支持——须成对阅读）
### 4.3 文本候选证据（T1 删除重编码 + T2 跨算子一致性）
- 分类支持片段：`"GO BLUE" goodbye?]`（char 72-91，margin drop=1.501956）
- 回归强影响片段：`"GO BLUE" goodbye?]`（char 72-91，Δ_signed=0.566967）
### 4.4 音频/视觉局部重要度（IG，辅助线索）
- 分类（vision）：top5_mass=0.07128，lift=1.4684，numeric_status=ok
- 回归（audio）：top5_mass=0.052699，lift=1.444，numeric_status=ok
### 4.5 Occlusion 忠实性验证
- 分类（supportive）：drop=0.01606，random=0.007187，gain=0.008873
- 回归（sensitivity）：drop=0.007474，random=0.00449，gain=0.002985

## 5. 证据状态小结
- 文本候选状态：ok（截断=False，末端词内截断=False）
- 音频/视觉局部定位：证据角色 = **primary_candidate**（报告层主要局部证据候选），证据置信 = **auxiliary**（该定位未通过删除式 faithfulness 检验，不解释为因果证据）
- attention 相关列（attn_diagnostic_*）与文本 token Top-3 均为 **诊断量**，不作为关键证据。