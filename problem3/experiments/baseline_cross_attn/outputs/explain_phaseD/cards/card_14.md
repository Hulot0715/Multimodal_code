# 解释卡 · 样本 14

> **名词速查**：routing weight＝门控路由权重（网络内部如何分配三个分支，**不是**贡献度）；contribution＝扰动式模态贡献（删除/替换某模态后输出变化幅度，$C_m$）；Δ_m＝同一扰动的**带符号**变化（作用方向）；margin＝分类边界（正确类 logit 减最强其他类 logit）；IG＝Integrated Gradients 积分梯度（逐帧重要度，本报告仅作辅助线索）；occlusion＝遮挡/替换一小段后看输出变化；faithfulness gain＝「Top 窗口」删除效应减「匹配随机窗口」平均效应的差；gain>0 表示在该删除协议下 Top 窗口影响高于随机平均，**不等于**已获得强 faithfulness——解释可信度还需结合 bootstrap CI、样本级状态与跨算子结果综合判断。

## 1. 预测结果
- 情感强度（回归）：**0.6304**（范围 −3 ~ +3，越大越正面）
- 情感极性（分类）：**Positive**

## 2. 关键证据定位（Primary Evidence，按任务分开）
**分类**
- 主要参考模态：**vision**（依据：扰动式模态贡献 $C_m$ 最大）
- 证据位置：vision 0.0-0.6359 s (frame 0-7, keyframe 0.318 s)
- 局部效应：0.017941（signed=0.017941，abs=0.017941）
- **效应方向**：supportive（该局部片段支持原预测类别）
- 证据角色：primary_candidate（报告层主要局部证据**候选**）　|　证据置信：auxiliary　|　局部验证状态：ok
- 窗口选择模式：supportive_top（存在支持性窗口，取支持效应最强者）

**回归**
- 主要参考模态：**vision**（依据：扰动式模态贡献 $C_m$ 最大）
- 证据位置：vision 10.1752-10.8111 s (frame 112-119, keyframe 10.4931 s)
- 局部效应：0.009227（signed=0.009227，abs=0.009227）
- **效应方向**：not_applicable
- 证据角色：primary_candidate（报告层主要局部证据**候选**）　|　证据置信：auxiliary　|　局部验证状态：ok
- 窗口选择模式：magnitude_top

## 3. 汇总「主要参考模态」（报告层）
- joint contribution（分类/回归等权）：text=0.2594 / audio=0.213 / vision=0.5276
- **main_reference_modality = vision**（仅供结果文件单一字段汇总，不参与预测）
- 分任务主要贡献模态：分类=vision，回归=vision

## 4. 支撑性诊断（Supporting Diagnostics）
### 4.1 Routing Weight（路由权重，**非**贡献度）
- text=0.0712 / audio=0.1719 / vision=0.7569　|　主要路由模态=vision
### 4.2 扰动式模态贡献（Contribution：幅度 $C_m$ + **方向 $\Delta_m$**，成对给出）
- 回归：text C=0.171 Δ=-0.09026 ／ audio C=0.2454 Δ=0.129537 ／ vision C=0.5836 Δ=0.307998（ok）
- 分类：text C=0.3478 Δ=-0.546925 ／ audio C=0.1805 Δ=0.283881 ／ vision C=0.4716 Δ=0.74151（ok）
　（$C_m$=作用**幅度**、$\Delta_m$=作用**方向**；幅度大不等于正向支持——须成对阅读）
### 4.3 文本候选证据（T1 删除重编码 + T2 跨算子一致性）
- 分类支持片段：`Toronto's York University.`（char 131-157，margin drop=0.249495）
- 回归强影响片段：`former Executive Director`（char 59-84，Δ_signed=-0.159323）
### 4.4 音频/视觉局部重要度（IG，辅助线索）
- 分类（vision）：top5_mass=0.048445，lift=1.4824，numeric_status=ok
- 回归（vision）：top5_mass=0.050892，lift=1.5573，numeric_status=ok
### 4.5 Occlusion 忠实性验证
- 分类（supportive）：drop=0.030264，random=0.02496，gain=0.005305
- 回归（sensitivity）：drop=0.015684，random=0.010468，gain=0.005216

## 5. 证据状态小结
- 文本候选状态：ok（截断=False，末端词内截断=False）
- 音频/视觉局部定位：证据角色 = **primary_candidate**（报告层主要局部证据候选），证据置信 = **auxiliary**（该定位未通过删除式 faithfulness 检验，不解释为因果证据）
- attention 相关列（attn_diagnostic_*）与文本 token Top-3 均为 **诊断量**，不作为关键证据。