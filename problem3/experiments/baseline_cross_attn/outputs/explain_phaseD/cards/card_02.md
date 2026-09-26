# 解释卡 · 样本 02

> **名词速查**：routing weight＝门控路由权重（网络内部如何分配三个分支，**不是**贡献度）；contribution＝扰动式模态贡献（删除/替换某模态后输出变化幅度，$C_m$）；Δ_m＝同一扰动的**带符号**变化（作用方向）；margin＝分类边界（正确类 logit 减最强其他类 logit）；IG＝Integrated Gradients 积分梯度（逐帧重要度，本报告仅作辅助线索）；occlusion＝遮挡/替换一小段后看输出变化；faithfulness gain＝「重要片段」删除效应减「随机同长度片段」删除效应的差（>0 才说明定位有效）。

## 1. 预测结果
- 情感强度（回归）：**0.1397**（范围 −3 ~ +3，越大越正面）
- 情感极性（分类）：**Positive**

## 2. 关键证据定位（Primary Evidence，按任务分开）
**分类**
- 主要参考模态：**vision**（依据：扰动式模态贡献 $C_m$ 最大）
- 证据位置：vision 1.332-1.48 s (frame 18-20, keyframe 1.406 s)
- 局部效应：-0.004512（signed=-0.004512，abs=0.004512）
- **效应方向**：suppressive（suppressive＝该片段删除后原预测类 margin **上升**，属反证/抑制性局部线索，**不是**支持当前类别的证据）
- 定位角色：auxiliary_local_cue　|　局部验证状态：ok

**回归**
- 主要参考模态：**vision**（依据：扰动式模态贡献 $C_m$ 最大）
- 证据位置：vision 2.072-2.22 s (frame 28-30, keyframe 2.146 s)
- 局部效应：0.005356（signed=-0.005356，abs=0.005356）
- **效应方向**：not_applicable
- 定位角色：auxiliary_local_cue　|　局部验证状态：ok

## 3. 汇总「主要参考模态」（报告层）
- joint contribution（分类/回归等权）：text=0.2641 / audio=0.0585 / vision=0.6774
- **main_reference_modality = vision**（仅供结果文件单一字段汇总，不参与预测）
- 分任务主要贡献模态：分类=vision，回归=vision

## 4. 支撑性诊断（Supporting Diagnostics）
### 4.1 Routing Weight（路由权重，**非**贡献度）
- text=0.1662 / audio=0.1808 / vision=0.653　|　主要路由模态=vision
### 4.2 扰动式模态贡献（Contribution）
- 回归：text=0.2393 / audio=0.0587 / vision=0.702（ok）
- 分类：text=0.289 / audio=0.0584 / vision=0.6527（ok）
### 4.3 文本候选证据（T1 删除重编码 + T2 跨算子一致性）
- 分类支持片段：`each other’s happiness`（char 19-41，margin drop=1.516064）
- 回归强影响片段：`each other’s happiness`（char 19-41，Δ_signed=0.385956）
### 4.4 音频/视觉局部重要度（IG，辅助线索）
- 分类（vision）：top5_mass=0.118212，lift=1.1821，numeric_status=ok
- 回归（vision）：top5_mass=0.120578，lift=1.2058，numeric_status=ok
### 4.5 Occlusion 忠实性验证
- 分类（supportive）：drop=-0.012385，random=-0.01741，gain=0.005026
- 回归（sensitivity）：drop=0.006551，random=0.009109，gain=-0.002558

## 5. 证据状态小结
- 文本候选状态：ok（截断=False，末端词内截断=False）
- 音频/视觉局部定位：统一为 **auxiliary_local_cue**（L1-IG 敏感度排序未通过删除检验；positive-signed 支持性排序仅呈弱方向性信号）
- attention 相关列（attn_diagnostic_*）与文本 token Top-3 均为 **诊断量**，不作为关键证据。