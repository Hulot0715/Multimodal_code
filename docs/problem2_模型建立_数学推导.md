# 问题二：局部模态缺失条件下的鲁棒多模态情感预测模型 —— 数学原理与理论推导

> **本文以最终代码为准**（F0v2，`problem2/configs/default.yaml` + `problem2/src/`）。所有符号定义、掩码语义、注意力屏蔽方式、损失类型与权重数值均逐项对照实现；对照表见 §16。
> 主线：**连续缺失扰动建模 → 缺失感知编码 → 跨模态补偿与动态融合 → 多任务预测**。

---

## 1. 问题形式化

设文本、语音、视觉三种模态的集合为

$$
\mathcal M=\{t,a,v\}.
$$

第 $i$ 个样本的三种模态输入记为

$$
X_i^m=[x_{i,1}^m,x_{i,2}^m,\ldots,x_{i,T}^m]\in\mathbb R^{T\times d_m},\qquad m\in\mathcal M,
$$

本题采用 `aligned_50` 对齐特征，故统一序列长度 $T=50$，维度为

$$
d_t=768,\qquad d_a=74,\qquad d_v=35 .
$$

模型需同时输出连续情感强度

$$
y_i^{(r)}\in[-3,3]
$$

与三分类情感极性

$$
y_i^{(c)}\in\{\text{Negative},\text{Neutral},\text{Positive}\}.
$$

赛题中的缺失**不是整种模态完全不存在**，而是一个或多个模态中**局部连续时间区间不可用**，并要求分析缺失模态**类型**、**位置**、**时长**的影响。因此本文将缺失建模细化到"模态 × 时间位置"二级，而不是仅设置一个模态级缺失变量。

---

## 2. 逐模态有效支撑与缺失状态建模

### 2.1 基础支撑掩码

各模态真实有效长度不一致，且尾部存在 padding，故对每种模态分别定义基础支撑掩码

$$
b_{m,t}=\mathbf 1(t<L_{i,m}),
$$

其中 $L_{i,m}$ 为第 $i$ 个样本中模态 $m$ 的天然有效长度，实现口径为

$$
L_{i,t}=|\{t:\text{attention\_mask}_{i,t}\ne 0\}|,\qquad
L_{i,m}=\big(\text{最后一个非零帧位置}+1\big),\quad m\in\{a,v\}.
$$

于是 $b_{m,t}=1$ 表示该位置属于真实有效序列，$b_{m,t}=0$ 表示天然 padding。
**采用逐模态 $b_{m,t}$ 而非三模态共用的 $b_t$**，可避免把某模态自身的尾部 padding 误当作有效输入（$b_t$ 的全局并集口径会使文本 padding 行参与定义，见 §16 的对照说明）。

### 2.2 连续缺失扰动

训练阶段用完整样本人工构造局部连续缺失。设本次扰动选中的模态集合为 $S\subseteq\mathcal M$，其共同支撑长度为

$$
L_{\mathrm{shared}}=\min_{m\in S}L_m .
$$

给定缺失比例 $r$，连续缺失长度为

$$
L_{\mathrm{miss}}=\max\!\big(1,\ \operatorname{round}(rL_{\mathrm{shared}})\big),
$$

起点在 $s\in\{0,1,\ldots,L_{\mathrm{shared}}-L_{\mathrm{miss}}\}$ 中随机选取（`front/middle/back/random` 四种位置模式等概率），得缺失区间 $[s,s+L_{\mathrm{miss}})$。人工缺失掩码为

$$
q_{m,t}=
\begin{cases}
1,& m\in S,\ s\le t<s+L_{\mathrm{miss}},\\[2pt]
0,& \text{otherwise}.
\end{cases}
$$

**当前可用状态**由下式统一给出：

$$
\boxed{\ a_{m,t}=b_{m,t}\,\mathrm{support}_{m,t}\,\big(1-q_{m,t}\big)\ }
$$

其中 $\mathrm{support}_{m,t}=\mathbf 1(t<L_{i,m})$ 即 §2.1 的逐模态支撑（实现中 `use_modality_support=true`，见 §16）。记有效不可用掩码

$$
q^{\mathrm{eff}}_{m,t}=q_{m,t}\ \vee\ \big(b_{m,t}\wedge\neg\,\mathrm{support}_{m,t}\big),
$$

则上式等价于 $a_{m,t}=b_{m,t}\wedge\neg q^{\mathrm{eff}}_{m,t}$。该式把三种状态严格区分：

$$
\begin{cases}
a=1 &: \text{正常有效位置},\\
b=1,\ a=0 &: \text{局部缺失位置（人工遮蔽或模态自身支撑之外）},\\
b=0 &: \text{天然填充位置}.
\end{cases}
$$

当关闭 support 门控（`use_modality_support=false`）时退化为严格冻结公式 $a_{m,t}=b_{m,t}(1-q_{m,t})$。
在线增广的超参数为 $K\sim U\{1,2,3\}$、$r\sim U(0.10,0.50)$、$p_{\text{shared}}=0.5$（以该概率令 $S$ 中模态共享同一区间，否则各模态独立采样）、`mask_prob=0.5`（约半数样本进入掩码分支，其余样本 $q\equiv 0$、$a\equiv b$）。**$p_{\text{LOMO}}=0$**：题面只规定"部分连续时间段不可用"，并未要求整模态消失，故人工制造 $r=1$ 样本的分支从主协议移除。

---

## 3. 动态缺失增强的风险最小化原理

训练时并不固定使用一份缺失数据，而是在每轮随机生成缺失模式。记完整样本分布为 $(X,Y)\sim P$，随机缺失模式为 $Q\sim\pi(Q)$，缺失算子为 $\mathcal M_Q(X)$，则完整数据训练优化的经验风险为

$$
R_{\mathrm{clean}}(\theta)=\mathbb E_{(X,Y)\sim P}\big[\mathcal L\big(f_\theta(X),Y\big)\big].
$$

本文实际优化的是**缺失条件下的期望风险**

$$
\boxed{\
R_{\mathrm{miss}}(\theta)
=\mathbb E_{(X,Y)\sim P}\ \mathbb E_{Q\sim\pi}
\big[\mathcal L\big(f_\theta(\mathcal M_Q(X)),Y\big)\big]\ }
$$

一个 batch 内独立采样 $Q_i$ 后

$$
\hat R_{\mathrm{miss}}=\frac1B\sum_{i=1}^{B}\mathcal L\big(f_\theta(\mathcal M_{Q_i}(X_i)),Y_i\big),
\qquad
\mathbb E\big[\hat R_{\mathrm{miss}}\big]=R_{\mathrm{miss}},
$$

即在线随机缺失训练是对**缺失条件期望风险的 Monte Carlo 近似**。这解释了实测结论：F1→F2 的主要性能改善来自随机连续置零增强（数据侧），而模块本身提供的是**均衡性与退化幅度**上的收益（§15、`02_ablation.md`）。

---

## 4. 缺失感知模态编码

### 4.1 三状态表示

先将不同维度特征投影至统一隐空间 $W_m\bar x_{m,t}+b_m$，再加入位置编码与状态嵌入：

$$
\boxed{
h_{m,t}^{(0)}
=W_m\bar x_{m,t}+p_t
+a_{m,t}\,e_{\mathrm{valid}}
+\big(b_{m,t}-a_{m,t}\big)e_{\mathrm{missing}}
+\big(1-b_{m,t}\big)e_{\mathrm{pad}}
}
$$

其中 $e_{\mathrm{valid}}$、$e_{\mathrm{missing}}$ 为可学习嵌入，**$e_{\mathrm{pad}}\equiv 0$（默认实现为常量缓冲，不引入额外参数）**：padding 位置的 query 输出不进入任何池化或损失路径，其梯度恒为 0，可学习形式会成为死参数。三状态在表示空间中仍严格可分（$e_{\mathrm{valid}}$、$e_{\mathrm{missing}}$、$0$ 三者互不相同），从而使"真正缺失位置"与"天然 padding"获得不同语义。

---

## 5. Mask-aware Self-Attention

对模态 $m$，令 $Q_m=H_mW_m^Q$、$K_m=H_mW_m^K$、$V_m=H_mW_m^V$。普通注意力为

$$
A_m=\operatorname{softmax}\!\left(\frac{Q_mK_m^\top}{\sqrt d}\right).
$$

为禁止缺失位置继续充当信息源，引入掩码

$$
M_{m,ij}=
\begin{cases}
0,& a_{m,j}=1,\\
-\infty,& a_{m,j}=0,
\end{cases}
\qquad\text{即}\qquad
A_m=\operatorname{softmax}\!\left(\frac{Q_mK_m^\top}{\sqrt d}+M_m\right),\qquad H'_m=A_mV_m .
$$

**性质 1（缺失信息不传播）**：若位置 $j$ 缺失，$a_{m,j}=0$，则 $M_{m,ij}=-\infty$，$\exp(M_{m,ij})=0$，故

$$
\boxed{\ A_{m,ij}=0\ }
$$

即缺失位置作为 Key/Value 时对其它时间位置的特征更新贡献**严格为 0**。这不是"希望网络自己学会忽略缺失"，而是通过数学约束直接禁止缺失信息传播。

**性质 2（缺失位置的输出不参与下游）**：masked mean pooling 与重建损失分别按 $a_{m,t}$、$q_{m,t}$ 选取位置，故缺失位置的 query 输出不进入池化与任何损失。

**数值保障（P0）**：当某模态整段不可用时，若把整行 Key 全部屏蔽，softmax 在整行上均为 $-\infty$ 会产出 NaN。本模型对**逐模态 all-missing** 单独分支：该模态跳过 self-attention，其 pooled 表示直接取可学习兜底嵌入 $e_{\mathrm{null}}$；跨模态注意力中，若某行 KV 全被屏蔽，则该行**原样返回 query**（$H^\sim_m=H_m$）。实现用 PyTorch 的布尔 `src_key_padding_mask = ¬a_m`（语义等价于上式加 $-\infty$）。

---

## 6. 跨模态互补建模

### 6.1 主路径（文本为 query 的非对称结构）

多模态信息具有互补性，某模态局部缺失时可由其它模态提供辅助线索。F0v2 的主路径以文本为 query、以音频与视觉的拼接为 Key/Value：

$$
C_{t\leftarrow a}=\operatorname{softmax}\!\left(\frac{Q_tK_a^\top}{\sqrt d}+M_a\right)V_a,\qquad
C_{t\leftarrow v}=\operatorname{softmax}\!\left(\frac{Q_tK_v^\top}{\sqrt d}+M_v\right)V_v,
$$

$$
\boxed{\ H^{\mathrm{eff}}_t=\operatorname{LN}\Big(H_t+C_{t\leftarrow a}+C_{t\leftarrow v}\Big)\ }
$$

一般写成 $H^{\mathrm{eff}}_m=H_m+\operatorname{CrossAttn}\big(H_m,H_{\neg m},H_{\neg m}\big)$，但需注意 F0v2 的实现是**非对称**的：仅文本侧经跨模态更新，音频/视觉的池化表示直接取自各自编码器（learned fusion query 兜底路径默认关闭，`use_fusion_query=false`）。该机制的目标不是"精确恢复原始信号"，而是让缺失模态的表示能利用其它模态携带的相关情感线索。

### 6.2 重建分支的跨模态增强

重建分支对**每个**模态 $m$ 显式构造跨模态增强表示（此处是对称的，$j\ne m$ 的全部模态作为 KV）：

$$
\boxed{\ \tilde H_m=H_m+\operatorname{CrossAttn}\big(H_m,[H_j]_{j\ne m},[H_j]_{j\ne m}\big)\ }
$$

若配对模态全部不可用，同样按 §5 的数值红线整行跳过，此时 $\tilde H_m=H_m$。

---

## 7. 相对可用率及其数学含义

对模态 $m$ 定义可用率

$$
\boxed{\ u_m=\frac{\sum_t a_{m,t}}{\sum_t b_{m,t}+\varepsilon}=\frac{\sum_t a_{m,t}}{L_m+\varepsilon}\ }
$$

由 $a_{m,t}=b_{m,t}(1-q_{m,t})$（在支撑区间内）得 $\sum_t a_{m,t}=\sum_t b_{m,t}-\sum_t b_{m,t}q_{m,t}$，因此

$$
u_m=1-\frac{\sum_t b_{m,t}q_{m,t}}{\sum_t b_{m,t}}
=1-\frac{L_{\mathrm{miss},m}}{L_m}=1-r_m ,
$$

即 $u_m$ **就是模态剩余有效信息的比例**，而非任意设计的网络特征。样本整体长度比记为

$$
r_L=\frac{\hat L}{T},\qquad \hat L=\max_m L_m .
$$

---

## 8. 可用性感知动态融合

对模态 $m$ 有效位置做 masked mean pooling：

$$
z_m=\frac{\sum_t a_{m,t}H^{\mathrm{eff}}_{m,t}}{\sum_t a_{m,t}+\varepsilon},
$$

若该模态整段不可用，则 $z_m$ 取可学习兜底嵌入 $e_{\mathrm{null}}$。定义"整模态是否仍存在有效信息"

$$
g_m=\mathbf 1\!\left(\sum_t a_{m,t}>0\right),
$$

门控网络输入为

$$
s=f_\theta\big([z_t;z_a;z_v;u_t;u_a;u_v;r_L]\big),
\qquad
s'_m=
\begin{cases}
s_m,& g_m=1,\\
-\infty,& g_m=0,
\end{cases}
\qquad
w_m=\frac{\exp(s'_m)}{\sum_j\exp(s'_j)} .
$$

最终融合表示为

$$
\boxed{\ z=\sum_{m\in\mathcal M}w_mz_m,\qquad \sum_mw_m=1\ }
$$

**性质 3（不可用模态权重严格为 0）**：若某模态完全不可用，$g_m=0$，则 $\exp(s'_m)=\exp(-\infty)=0$，故

$$
\boxed{\ w_m=0\ }
$$

严格成立。因此该融合有两个层次：一是按内容学习不同样本的模态权重；二是以 $u_m$ 显式输入信息完整程度，并通过硬约束**排除完全不可用模态**。

**三模态全缺失 safeguard**：若 $\sum_m g_m=0$，则跳过融合（$w\equiv 0$、$z\equiv 0$），由回归头输出全局先验 $\bar y$（训练集均值 + 偏置）、分类头输出全局类别先验，并单独计数。这在原始数据本身存在天然全零模态（实测全库 153 条 $L_{\text{vision}}=0$：train 110 / valid 15 / test 28）时是必需的数值安全措施。

---

## 9. 跨模态特征重建

训练阶段加入轻量重建头，仅由 MLP 解码器构成：

$$
\hat X_m=D_m\big(\tilde H_m\big),
$$

并**只在人工遮蔽位置**计算重建误差（逐位置损失对特征维取均值，按命中元素数归一，逐模态求和）：

$$
\boxed{
\mathcal L_{\mathrm{rec}}
=\sum_{m}
\frac{
\sum_{t:q_{m,t}=1}\sum_{d=1}^{d_m}
\operatorname{SmoothL1}\big(\hat x_{m,t,d},x^{\mathrm{clean}}_{m,t,d}\big)
}{
\big(\sum_t q_{m,t}\big)\cdot d_m+\varepsilon
}
}
$$

正常位置不参与该项。其意义可由条件风险最小化解解释：设缺失区域特征为 $X_m^{\mathrm{miss}}$，其余可用信息为 $X^{\mathrm{obs}}$，则最优解码器

$$
D_m^*=\arg\min_D\ \mathbb E\Big[\ell\big(D(X^{\mathrm{obs}}),X_m^{\mathrm{miss}}\big)\Big]
$$

学习的是条件分布 $X_m^{\mathrm{miss}}\mid X^{\mathrm{obs}}$ 的统计特征，即模型被迫回答"已知剩余文本、语音与视觉信息时，被遮蔽区域最可能对应什么潜在特征"。

**表述纪律**：该任务的作用是**辅助正则项**，促使跨模态表示保留与缺失区域相关的语义信息；本文**不声称"模型准确恢复了真实缺失信号"**——F3 消融（$\lambda_{\mathrm{rec}}=0$）相对 F0v2 的变化落在单 seed 约 $\pm0.01$ 波动范围内，不足以支持"重建带来显著独立提升"的结论。

---

## 10. 关于完整—缺失表示一致性（F0v2 未启用）

最终配置中 $\lambda_{\mathrm{con}}=0$，故本文主模型**不含**该项，正文目标函数中亦不出现。代码保留该开关（余弦一致性 + 对 clean 分支持 stop-gradient），仅作为后续消融接口，不作为本模型机制的一部分陈述。

---

## 11. 分类—回归双任务预测

融合表示 $z$ 分别进入两个头。

回归头输出 **raw** 值，训练阶段不执行任何截断（避免越界区间梯度为 0）：

$$
\hat y^{(r)}=f_r(z)\quad(\text{训练期无界}),
$$

仅在校验、测试与最终提交时按评价口径截断：

$$
\boxed{\ \hat y^{(r)}_{\mathrm{eval}}=\operatorname{clip}\big(\hat y^{(r)},-3,3\big)\ }
$$

保证满足题目标签范围。分类头为

$$
o=W_cz+b_c,\qquad
p_k=\frac{e^{o_k}}{\sum_{j=1}^{3}e^{o_j}},\qquad
\hat y^{(c)}=\arg\max_k p_k .
$$

---

## 12. 联合目标函数（$\lambda$ 数值取自最终 config）

$$
\boxed{\
\mathcal L=\mathcal L_{\mathrm{reg}}+\lambda_c\mathcal L_{\mathrm{cls}}+\lambda_r\mathcal L_{\mathrm{rec}}
\ }
$$

其中回归项按代码实际采用的 **MSE**：

$$
\mathcal L_{\mathrm{reg}}=\frac1N\sum_{i=1}^N\big(\hat y_i-y_i\big)^2,
$$

分类项为交叉熵

$$
\mathcal L_{\mathrm{cls}}=-\frac1N\sum_{i=1}^N\sum_{k=1}^{3}y_{ik}\log p_{ik},
$$

重建项同 §9。最终 F0v2 的权重为

| 符号 | 含义 | F0v2 取值 |
|---|---|---:|
| $\lambda_c$ | 分类损失权重 | **0.3** |
| $\lambda_r$ | 掩码位置重建权重 | **0.2** |
| $\lambda_s$ | clean–masked 表示一致性 | **0**（未启用，§10） |
| $\lambda_p$ | 回归–分类极性一致性 | **0**（未启用；Agreement rate 仅作辅助评价指标报告） |

因此本模型**不含** $\lambda_s\mathcal L_{\mathrm{con}}$ 与 $\lambda_p\mathcal L_{\mathrm{pc}}$ 两项，正文不再给出其公式，以保持论文与代码严格一致。

---

## 13. 模型鲁棒性的数学解释

本文鲁棒性来源可概括为三个层面：

**（1）输入层**：由 $a_{m,t}=b_{m,t}\mathrm{support}_{m,t}(1-q_{m,t})$ 显式区分有效、局部缺失与 padding 三种状态，使模型能识别缺失位置及其范围。

**（2）信息传播层**：缺失 Key 对应的注意力 logit 为 $-\infty$，故 $A_{ij}=0$，缺失位置无法作为错误信息向其它位置传播；缺失位置的 query 输出亦不进入池化与损失。

**（3）融合层**：完全缺失的模态满足 $g_m=0\Rightarrow w_m=0$，该模态严格不参与最终融合。

综合起来，模型具有

$$
\boxed{\ \text{缺失识别}\rightarrow\text{缺失传播阻断}\rightarrow\text{剩余模态补偿}\rightarrow\text{可靠性自适应融合}\ }
$$

这一完整鲁棒预测链。该表述比宣称某个单独模块"大幅提升性能"更符合本文实测结果。

---

## 14. 缺失规律分析的数学量

### 14.1 缺失时长

以连续缺失位置数

$$
L_{\mathrm{miss}}=e-s
$$

表征缺失时长，归一化缺失比例为

$$
\boxed{\ r=\frac{L_{\mathrm{miss}}}{L_{\mathrm{shared}}}\ }
$$

由于 `aligned_50` 特征不提供逐帧时间戳，无法直接恢复每个序列位置对应的物理秒数，故以"连续缺失的对齐位置数"作为缺失时长的度量，其理论对应关系为

$$
\text{缺失时长}\ \longrightarrow\ L_{\mathrm{miss}}\ \longrightarrow\ r=L_{\mathrm{miss}}/L_{\mathrm{shared}} .
$$

### 14.2 缺失造成的预测扰动

对样本 $i$ 定义回归预测扰动

$$
\Delta_i^{\mathrm{pred}}=\big|\hat y_i^{\mathrm{miss}}-\hat y_i^{\mathrm{clean}}\big|,
$$

$\Delta^{\mathrm{pred}}$ 越大说明局部缺失对模型决策影响越大。在本文实验条件（$r=0.3$、`middle`、单模态）下实测

$$
\Delta_{\text{text}}^{\mathrm{pred}}(0.0547)>\Delta_{\text{audio}}^{\mathrm{pred}}(0.0244)>\Delta_{\text{vision}}^{\mathrm{pred}}(0.0197),
$$

说明文本局部缺失对模型输出造成的扰动最大。**这是当前实验条件下的经验规律，不作为普遍定理陈述。**

---

## 15. 鲁棒退化指标

各模型 clean 性能本身不同，仅比较 masked 指标并不完整，故定义 MAE 的鲁棒退化

$$
\boxed{\ G_{\mathrm{MAE}}=MAE_{\mathrm{masked}}-MAE_{\mathrm{clean}}\ }
$$

对 Corr、Accuracy、F1 等"越大越好"指标定义 $G_M=M_{\mathrm{clean}}-M_{\mathrm{masked}}$。$G\to 0$ 表示模型在局部缺失后性能变化小。实测（valid，n=728，static benchmark）：

| 模型 | $G_{\mathrm{MAE}}$ | $G_{\mathrm{Corr}}$ | $S_{val}$(masked) |
|---|---:|---:|---:|
| F1（仅 clean 训练） | +0.0144 | +0.0203 | 0.72392 |
| F2（仅随机连续掩码） | +0.0158 | +0.0278 | 0.72659 |
| **F0v2（完整 MR-Net）** | **+0.0094** | **+0.0115** | **0.73160** |

因此 F0v2 的优势可严谨表述为：

> 与 F1、F2 相比，完整 MR-Net 并未在所有单项 masked 指标上取得最优结果（F2 的 masked MAE/Corr 更好），但其 clean–masked 性能间隔最小、综合分数 $S_{val}$ 最高，表明其对局部模态缺失具有较好的**稳定性与均衡性**。

---

## 16. 公式与代码对照表（论文—实现一致性核对）

| 论文符号 | 实现位置 | 说明 |
|---|---|---|
| $b_{m,t}=\mathbf 1(t<L_m)$ | `src/masks.py::modality_support`（传入 `MRNet.forward` 的 `support`） | 逐模态支撑；$L_{\text{text}}$ 取 `text_bert.attention_mask`，音/视取"最后非零位置 + 1" |
| $q_{m,t}$、$L_{\mathrm{shared}}$、$L_{\mathrm{miss}}$ | `src/masks.py`（在线采样）、`src/dataset.py`（组装） | $L_{\mathrm{shared}}=\min_{m\in S}L_m$；$K\sim U\{1,2,3\}$、$r\sim U(0.1,0.5)$、$p_{\text{shared}}=0.5$、`mask_prob=0.5`、$p_{\text{LOMO}}=0$ |
| $a_{m,t}=b_{m,t}\mathrm{support}_{m,t}(1-q_{m,t})$ | `src/masks.py::a_mask_from_q` / `q_effective` | `use_modality_support=true`；关闭时退回 $a=b(1-q)$ |
| 三状态嵌入（§4.1） | `src/models/encoders.py:97` | `e_valid`/`e_missing` 可学习；`e_pad≡0`（`learnable_pad_embedding=false`） |
| $M_m$、$H'_m$（§5） | `src/models/encoders.py:103-105`（`src_key_padding_mask=¬a`） | 布尔掩码等价于加 $-\infty$；all-missing 逐模态跳过注意力并取 $e_{\mathrm{null}}$ |
| $H^{\mathrm{eff}}_t$（§6.1） | `src/models/model.py:275-279`（`cross_main`，调用点 :277） | **非对称**：仅文本为 query，KV $=[H_a;H_v]$；`use_fusion_query=false` |
| $\tilde H_m$（§6.2） | `src/models/recon.py:68-70` | 逐模态对称 cross-attention；KV 全屏蔽时整行跳过 |
| $u_m$（§7） | `src/models/model.py:298`（`u = Σa / (L_m+ε)`） | $L_m=\sum_t\mathrm{support}_{m,t}$（:297） |
| $r_L$（§7） | `src/models/model.py:299`（`r_l = max_m L_m / T`） | $T=50$ |
| 动态融合 + 硬屏蔽（§8） | `src/models/fusion.py:96,99` | `g_m=1[\Sigma a>0]$；`masked_fill(¬avail, -inf)`；`hard_mask=true`；全缺失走全局先验（`model.py:303-309`） |
| $\mathcal L_{\mathrm{rec}}$（§9） | `src/models/recon.py::masked_recon_loss` | `reduction="sum"` ÷ 命中元素数（位置数 × 维度），逐模态求和 |
| $\mathcal L_{\mathrm{reg}}$（MSE）、$\mathcal L_{\mathrm{cls}}$、权重 | `src/models/model.py:332-371` | `F.mse_loss`、`F.cross_entropy`；$\lambda_c=0.3$、$\lambda_r=0.2$、$\lambda_s=0$、$\lambda_p=0$ |
| 评价口径截断（§11） | `src/models/model.py::clip_predictions` | forward 内**不 clamp**；评价/提交阶段 `clip(-3,3)` |
| $G_{\mathrm{MAE}}$ 等退化量（§15） | 本文档与 `outputs/final_problem2/02_ablation.csv`（由 `results/leaderboard.csv` 派生） | 正数=退化，越小越好 |

**一致性声明**：本文档不沿用旧版全局 $b_t$、forward 内 clamp 或 $\lambda_p>0$ 的写法；回归损失类型与全部 $\lambda$ 数值均直接读取自 `configs/default.yaml` 与 `src/models/model.py`；$\lambda_s=0$ 故 §10 不含公式。
