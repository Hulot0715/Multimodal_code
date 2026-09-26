# 解释卡 · 样本 06

> **名词速查**：routing weight＝门控路由权重（网络内部如何分配三个分支，**不是**贡献度）；contribution＝扰动式模态贡献（删除/替换某模态后输出变化幅度，$C_m$）；Δ_m＝同一扰动的**带符号**变化（作用方向）；margin＝分类边界（正确类 logit 减最强其他类 logit）；IG＝Integrated Gradients 积分梯度（逐帧重要度，本报告仅作辅助线索）；occlusion＝遮挡/替换一小段后看输出变化；faithfulness gain＝「重要片段」删除效应减「随机同长度片段」删除效应的差（>0 才说明定位有效）。

## 1. 预测结果
- 情感强度（回归）：**1.1005**（范围 −3 ~ +3，越大越正面）
- 情感极性（分类）：**Positive**

## 2. 关键证据定位（Primary Evidence，按任务分开）
**分类**
- 主要参考模态：**text**（依据：扰动式模态贡献 $C_m$ 最大）
- 证据位置：text phrase "out this movie" (char 131-145)
- 局部效应：1.276852（signed=1.276852，abs=1.276852）
- **效应方向**：supportive（该局部片段支持原预测类别）
- 定位角色：primary_text_candidate　|　局部验证状态：not_applicable
- 跨扰动算子一致性：candidate_cross_operator_positive（rank=0.7，K=20，confidence=weak）

**回归**
- 主要参考模态：**text**（依据：扰动式模态贡献 $C_m$ 最大）
- 证据位置：text phrase "out this movie" (char 131-145)
- 局部效应：0.639555（signed=0.639555，abs=0.639555）
- **效应方向**：not_applicable
- 定位角色：primary_text_candidate　|　局部验证状态：not_applicable
- 跨扰动算子一致性：candidate_cross_operator_magnitude（rank=0.75，K=20，confidence=weak）

## 3. 汇总「主要参考模态」（报告层）
- joint contribution（分类/回归等权）：text=0.6829 / audio=0.2206 / vision=0.0965
- **main_reference_modality = text**（仅供结果文件单一字段汇总，不参与预测）
- 分任务主要贡献模态：分类=text，回归=text

## 4. 支撑性诊断（Supporting Diagnostics）
### 4.1 Routing Weight（路由权重，**非**贡献度）
- text=0.1856 / audio=0.4158 / vision=0.3986　|　主要路由模态=audio
### 4.2 扰动式模态贡献（Contribution）
- 回归：text=0.6274 / audio=0.2342 / vision=0.1384（ok）
- 分类：text=0.7384 / audio=0.207 / vision=0.0546（ok）
### 4.3 文本候选证据（T1 删除重编码 + T2 跨算子一致性）
- 分类支持片段：`out this movie`（char 131-145，margin drop=1.276852）
- 回归强影响片段：`out this movie`（char 131-145，Δ_signed=0.639555）
### 4.4 音频/视觉局部重要度（IG，辅助线索）
- 分类（audio）：top5_mass=0.041708，lift=1.3597，numeric_status=ok
- 回归（audio）：top5_mass=0.041497，lift=1.3528，numeric_status=ok
### 4.5 Occlusion 忠实性验证
- 分类（supportive）：drop=0.005607，random=0.003383，gain=0.002223
- 回归（sensitivity）：drop=0.008556，random=0.008728，gain=-0.000172

## 5. 证据状态小结
- 文本候选状态：ok（截断=False，末端词内截断=False）
- 音频/视觉局部定位：统一为 **auxiliary_local_cue**（L1-IG 敏感度排序未通过删除检验；positive-signed 支持性排序仅呈弱方向性信号）
- attention 相关列（attn_diagnostic_*）与文本 token Top-3 均为 **诊断量**，不作为关键证据。