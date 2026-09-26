# 问题二 · 收尾实验报告（F1 / F2 / F0v2 / 缺失规律 / 图 / 错误案例）

> 本文件是本次收尾实验的**交接底稿**（与交给主代理的最终汇报一致），所有数字都来自
> `problem2/outputs/` 下落盘的 JSON/CSV，未经手工修饰。运行环境：conda `multimodal`
（python 3.10.21、torch 2.5.1+cu121、RTX 4060 8GB），工作目录 `problem2/`。
> 未改动：`problem3/`、`docs/problem2_实验报告.md`、`problem2/方案设计.md`、
> `problem2/随机掩码后的数据集/`、`outputs/f0/`、`outputs/f0v2/checkpoints/best.pt`。

## 1. 实验设计与命令

| run | 结构 | 训练数据 | 配置 |
|---|---|---|---|
| **F1** | 完整 MR-Net（结构不变） | 100% 干净样本（`mask_prob=0`） | `configs/f1_clean_only.yaml` |
| **F2** | 无缺失感知/无动态门控的普通模型（4 开关全关） | 随机连续置零增强（`mask_prob=0.5`） | `configs/f2_mask_only.yaml` |
| **F0v2** | 完整 MR-Net（主模型，冻结） | 同上（`mask_prob=0.5`） | `configs/default.yaml` |
| F3（可选） | 完整 MR-Net 去重建项（`λ_rec=0`） | 同上 | `configs/f3_no_recon.yaml` |
| F4（可选） | 完整 MR-Net 去主路径 cross-attn（`use_cross=false`） | 同上 | `configs/default.yaml --no-cross` |

三者的 **p_lomo=0、seed=42、早停准则 S_val^masked、AdamW(1e-4/1e-4)、batch 32、epochs 50、
patience 8、bf16** 完全一致，唯一差异是"数据有无缺失增强"与"结构有无缺失感知"。

```bash
# 训练 + 评测（problem2/ 下，conda multimodal）
python -m src.train    --config configs/f1_clean_only.yaml --run-name f1
python -m src.evaluate --config configs/f1_clean_only.yaml --run-name f1      # masked 默认 static
python -m src.train    --config configs/f2_mask_only.yaml  --run-name f2
python -m src.evaluate --config configs/f2_mask_only.yaml  --run-name f2
python -m src.train    --config configs/f3_no_recon.yaml   --run-name f3       # 可选
python -m src.evaluate --config configs/f3_no_recon.yaml   --run-name f3
python -m src.train    --config configs/default.yaml --run-name f4 --no-cross # 可选（产物先在 f4_ovr）
mv outputs/f4_ovr outputs/f4
python -m src.evaluate --config configs/default.yaml       --run-name f4
# 缺失规律（只用冻结 F0v2 checkpoint，不重训）
python -m src.mask_sweep --config configs/default.yaml \
    --checkpoint outputs/f0v2/checkpoints/best.pt --split valid \
    --regularity-dir outputs/f0v2/regularity
# 图 / 汇总表 / 错误案例证据
python scripts/final_artifacts.py --step all
```

## 2. [F1] clean-only 普通模型（最重要的对照）

- 训练：14 epoch 触发早停（patience 8），**best epoch = 6**（与 F0v2 相同），
  `S_val^masked = 0.74356`（在线固定掩码 valid 视图，早停准则本身）、`S_val^clean = 0.73410`，
  用时 **348.0 s（5.8 min）**；`outputs/f1/summary.json`。
- 训练集统计：`n_all_modalities_missing = 0`（三模态全空恒为 0，`p_lomo=0`）；
  天然全零视觉模态仍在（valid 16 / test 28 条 all-missing vision），数值兜底分支照常生效。

| split | view | MAE | Corr | Acc3 | F1_macro | Agreement | S_val |
|---|---|---|---|---|---|---|---|
| valid | clean | 0.6099 | 0.6416 | 0.6277 | 0.5895 | 0.8036 | 0.73410 |
| valid | **masked(static)** | **0.6243** | **0.6213** | **0.6126** | **0.5765** | 0.7747 | 0.72392 |
| test | clean | 0.6582 | 0.6666 | 0.6740 | 0.6180 | 0.8129 | 0.75390 |
| test | masked(static) | 0.6652 | 0.6554 | 0.6685 | 0.6112 | 0.8184 | 0.74913 |

Δ_robust = M_clean − M_masked（正 = clean 更好）：

| split | ΔMAE | ΔCorr | ΔAcc3 | ΔF1_macro |
|---|---|---|---|---|
| valid | −0.014378 | +0.020338 | +0.015110 | +0.013054 |
| test | −0.007008 | +0.011197 | +0.005502 | +0.006816 |

与 F0v2 对比（同一 masked static 口径）：
- valid：F1 MAE 0.6243 / Corr 0.6213 / Acc3 0.6126 / F1 0.5765
  vs F0v2 0.6109 / 0.6213 / 0.6250 / 0.5926 → **F0v2 在 MAE、Acc3、F1_macro 上更好，Corr 打平**；
- Δ_robust（valid）：MAE F1 −0.0144 比 F0v2 −0.0094 **更差（退化更大）**，
  Corr F1 +0.0203 比 F0v2 +0.0115 更大，Acc3/F1 F1 为正而 F0v2 为负（见 §5 判定说明）；
- test：F1 masked MAE 0.6652 / F1_macro 0.6112 vs F0v2 0.6572 / 0.5951。

**结论（如实）**：去掉缺失增强（F1）后，静态 benchmark 上的 MAE/Acc3 明显变差
（valid MAE +0.0134、Acc3 −0.0124），但 F1 的 clean 表现与掩码退化幅度并非一致变差
（test 的 Δ_robust 甚至更小），单看 valid masked 这一判据时 F0v2 仍有优势但幅度有限。

## 3. [F2] 仅随机连续缺失（无缺失感知/无动态门控）

### 3.1 新增开关（默认值 = F0v2 现有行为，全部默认 `True`）

| 开关 | 位置 | 关闭后的语义 |
|---|---|---|
| `missing_aware_embed` | `MRNetConfig` / `ModelConfig` → `MissingAwareEncoder` | 编码器 `h_m = W·x_m + pos`，**不注册也不使用** `e_valid`/`e_missing`/`e_pad`（等价于把标准化后的 x 直接送 encoder） |
| `mask_key_padding` | 同上 → encoder self-attn / 主路径 cross-attn / 重建分支 cross-attn | 都不传 `key_padding_mask`：缺失位置不再被屏蔽（重建分支也随之取消"配对模态全不可用按行跳过"） |
| `gate_use_availability` | 同上 → `AvailabilityAwareFusion` | 门控输入退化为 `[z_t;z_a;z_v]`（不含 `u_m`/`r_L`），`gate[0].in_features` 由 100 → 96（tiny 配置验证） |
| `hard_mask` | 同上 → `AvailabilityAwareFusion` | 不做 `-inf` 硬屏蔽，退化为普通 softmax（不可用模态仍可能分到权重，其 `z_m` 为 `e_null`） |

**必须保留的数值兜底（与开关无关）**：① 逐模态 all-missing 跳过 attention、token/pooled 取
`e_null`；② 三模态全缺失跳过融合（`w≡0, z≡0`）、输出全局先验。二者防 NaN，不是"机制增益"。
开关的 docstring 见 `src/models/{model,encoders,fusion,recon}.py` 与 `src/config.py::ModelConfig`。

### 3.2 默认值不变性证明（位级）

改动前后对**同一个冻结 F0v2 checkpoint** 重跑 `python -m src.evaluate --config configs/default.yaml
--run-name f0v2`，四组（clean/masked × valid/test）的 `pred_md5`（全精度预测矩阵的 md5）与四项
指标**逐位一致**，证据落盘：`outputs/f0v2/invariance_before.json`、`outputs/f0v2/invariance_after.json`。

| view | pred_md5（改动前 = 改动后） |
|---|---|
| valid/clean | `6fd7b91d467ab5d218ace58f2bddcc99` |
| valid/masked | `9b6e4cd7f112895c4446c4ba1fcc715a` |
| test/clean | `c9880e9e0c5619fbce64ee331e70f481` |
| test/masked | `fd3fec19290f9427c3cd16975557979b` |

另：新参数在 `MRNetConfig` 中排在原有字段**之后**，默认 `True` 时 `__init__` 的随机初始化顺序
完全不变，故默认路径的权重与改动前同分布。

### 3.3 训练与四项指标

- 训练：14 epoch 早停，**best epoch = 6**，`S_val^masked = 0.73559`、`S_val^clean = 0.73293`，
  用时 **157.6 s（2.6 min）**；日志确认 4 个开关均为 `False`
  （`outputs/f2/logs/train.log` 第 3 行，`config_resolved.json` 的 `config.model`）。

| split | view | MAE | Corr | Acc3 | F1_macro | Agreement | S_val |
|---|---|---|---|---|---|---|---|
| valid | clean | 0.5864 | 0.6644 | 0.6291 | 0.5681 | 0.8640 | 0.73292 |
| valid | **masked(static)** | **0.6023** | **0.6366** | **0.6236** | **0.5648** | 0.8489 | 0.72659 |
| test | clean | 0.6437 | 0.6741 | 0.6754 | 0.5858 | 0.8872 | 0.74773 |
| test | masked(static) | 0.6507 | 0.6613 | 0.6726 | 0.5940 | 0.8624 | 0.74722 |

Δ_robust：

| split | ΔMAE | ΔCorr | ΔAcc3 | ΔF1_macro |
|---|---|---|---|---|
| valid | −0.015819 | +0.027799 | +0.005495 | +0.003292 |
| test | −0.007021 | +0.012756 | +0.002751 | −0.008249 |

**三级对比（masked static，判定依据 masked valid）**：
F1 → F2 → F0v2：MAE 0.6243 → **0.6023** → 0.6109；Corr 0.6213 → **0.6366** → 0.6213；
Acc3 0.6126 → **0.6236** → 0.6250；F1_macro 0.5765 → 0.5648 → **0.5926**。
即 **随机连续置零增强（F1→F2）带来主要增益；F2→F0v2 的"缺失感知机制"在 MAE/Corr/F1_macro 上
没有再提升（MAE、Corr 反而略降，仅 F1_macro/Acc3 小幅回升）**，但 F0v2 的 Δ_robust 在 MAE 上最小
（0.0094 < F2 0.0158 < F1 0.0144 的排序中 F0v2 最优）。这是本次实验最需要在报告中如实交代的
结果：在 1 seed、n=728 的静态 benchmark 上，机制增益**未被观测到显著优势**。

## 4. [Optional F3/F4]（已跑）

| run | 结构差异 | best epoch | S_val^masked | 用时 | valid masked（MAE/Corr/Acc3/F1） | test masked |
|---|---|---|---|---|---|---|
| F3 | `λ_rec=0`（去重建项） | 6 | 0.73327 | 118.0 s | 0.6093 / 0.6276 / 0.6154 / 0.5734 | 0.6586 / 0.6564 / 0.6479 / 0.5793 |
| F4 | `use_cross=false`（去主路径 cross-attn；重建分支的跨模态增强仍在，未改 λ_r） | 6 | 0.73210 | 136.8 s | 0.6242 / 0.6184 / 0.6168 / 0.5876 | 0.6523 / 0.6619 / 0.6465 / 0.5889 |

两者与 F0v2（valid masked 0.6109/0.6213/0.6250/0.5926）差距都在 ±0.015 量级内，方向不一致：
F3 在 MAE/Corr 上略好、F1_macro 明显低；F4 在 valid 上略差、test MAE 上略好。F4 的产物目录由
`outputs/f4_ovr` 重命名而来（`summary.json` 内的 `run_dir` 字段仍记录旧名，其余不受影响）。

## 5. [Ablation Table] 最终消融表

判定依据：**masked valid**（与训练期早停准则 `S_val^masked` 同口径；test 仅作泛化复核）。
所有 masked 列均为**冻结 benchmark v2（static，`records.csv` 真值 q）**。

### valid（n=728）

| run | view | MAE | Corr | Acc3 | F1_macro | Agreement | S_val |
|---|---|---|---|---|---|---|---|
| F1 | clean | 0.6099 | 0.6416 | 0.6277 | 0.5895 | 0.8036 | 0.73410 |
| F1 | masked | 0.6243 | 0.6213 | 0.6126 | 0.5765 | 0.7747 | 0.72392 |
| F2 | clean | 0.5864 | 0.6644 | 0.6291 | 0.5681 | 0.8640 | 0.73292 |
| F2 | masked | 0.6023 | 0.6366 | 0.6236 | 0.5648 | 0.8489 | 0.72659 |
| F0v2 | clean | 0.6015 | 0.6328 | 0.6113 | 0.5789 | 0.7788 | 0.72658 |
| F0v2 | masked | 0.6109 | 0.6213 | 0.6250 | 0.5926 | 0.7747 | 0.73160 |
| F3 | clean | 0.6009 | 0.6393 | 0.6140 | 0.5695 | 0.8269 | 0.72575 |
| F3 | masked | 0.6093 | 0.6276 | 0.6154 | 0.5734 | 0.8173 | 0.72527 |
| F4 | clean | 0.6136 | 0.6312 | 0.6099 | 0.5783 | 0.7802 | 0.72537 |
| F4 | masked | 0.6242 | 0.6184 | 0.6168 | 0.5876 | 0.7761 | 0.72738 |

### test（n=727）

| run | view | MAE | Corr | Acc3 | F1_macro | Agreement | S_val |
|---|---|---|---|---|---|---|---|
| F1 | clean | 0.6582 | 0.6666 | 0.6740 | 0.6180 | 0.8129 | 0.75390 |
| F1 | masked | 0.6652 | 0.6554 | 0.6685 | 0.6112 | 0.8184 | 0.74913 |
| F2 | clean | 0.6437 | 0.6741 | 0.6754 | 0.5858 | 0.8872 | 0.74773 |
| F2 | masked | 0.6507 | 0.6613 | 0.6726 | 0.5940 | 0.8624 | 0.74722 |
| F0v2 | clean | 0.6456 | 0.6680 | 0.6644 | 0.6044 | 0.8363 | 0.74879 |
| F0v2 | masked | 0.6572 | 0.6572 | 0.6534 | 0.5951 | 0.8294 | 0.74188 |
| F3 | clean | 0.6492 | 0.6666 | 0.6671 | 0.5987 | 0.8542 | 0.74772 |
| F3 | masked | 0.6586 | 0.6564 | 0.6479 | 0.5793 | 0.8487 | 0.73640 |
| F4 | clean | 0.6442 | 0.6705 | 0.6616 | 0.5967 | 0.8308 | 0.74655 |
| F4 | masked | 0.6523 | 0.6619 | 0.6465 | 0.5889 | 0.8074 | 0.73941 |

### Δ_robust = M_clean − M_masked（分指标）

| run | split | ΔMAE | ΔCorr | ΔAcc3 | ΔF1_macro |
|---|---|---|---|---|---|
| F1 | valid | −0.014378 | +0.020338 | +0.015110 | +0.013054 |
| F1 | test | −0.007008 | +0.011197 | +0.005502 | +0.006816 |
| F2 | valid | −0.015819 | +0.027799 | +0.005495 | +0.003292 |
| F2 | test | −0.007021 | +0.012756 | +0.002751 | −0.008249 |
| F0v2 | valid | **−0.009364** | +0.011527 | −0.013736 | −0.013664 |
| F0v2 | test | −0.011582 | +0.010821 | +0.011004 | +0.009301 |
| F3 | valid | −0.008425 | +0.011699 | −0.001374 | −0.003959 |
| F3 | test | −0.009466 | +0.010212 | +0.019257 | +0.019346 |
| F4 | valid | −0.010532 | +0.012789 | −0.006868 | −0.009320 |
| F4 | test | −0.008087 | +0.008596 | +0.015131 | +0.007780 |

（MAE 列全为负是定义使然：MAE 越小越好，`M_clean − M_masked < 0` 表示掩码使 MAE 变大。
`|ΔMAE|` 越小越鲁棒。）

落盘：`problem2/outputs/summary_ablation.csv`（20 行，含全部指标列）、
`problem2/outputs/summary_ablation.md`。

## 6. [Regularity] 三组"缺失规律"实验（F0v2 checkpoint，valid n=728，不重训）

协议（受控扰动，同一样本重复测量）：三模态共享**同一连续区间** ⊆ `[0, L_shared)`，
`L_shared = min(L_text, L_audio, L_vision)`，`L_miss = min(L_shared, max(1, round(r·L_shared)))`，
每模态至少保留 50%；`a_{m,t} = b_{m,t}(1−q_{m,t})`；指标用 `problem3/src/metrics.py::compute_all`；
clean 参照 = `middle/r=0`（`n_changed=0`，四项指标与 `outputs/f0v2/valid_metrics.json` 的
valid/clean 相差 ≤3e-7）。**未做 MixedLM / Holm / 多层 bootstrap**（按任务要求）。
L_shared 统计：min 0 / 中位 22 / max 49；**L_shared=0 的样本 15 条**（恒不可掩码，r>0 时其输入不变）。

### 规律1 · 缺失率/时长（`position=middle`，三模态全遮；含 r=0 参照）

| r | L_miss中位 | n_changed | R_frame | R_energy | MAE | Corr | Acc3 | F1_macro | Δpred中位 |
|---|---|---|---|---|---|---|---|---|---|
| 0.0（参照） | 0 | 0 | 0.000000 | 0.000000 | 0.6015 | 0.6328 | 0.6113 | 0.5789 | 0.00000 |
| 0.1 | 2 | 5277 | 0.097989 | 0.092982 | 0.6005 | 0.6306 | 0.6140 | 0.5842 | 0.02941 |
| 0.3 | 7 | 15609 | 0.289845 | 0.278724 | 0.6006 | 0.6209 | 0.6099 | 0.5788 | 0.07228 |
| 0.5 | 11 | 25917 | 0.481255 | 0.460535 | 0.6113 | 0.6116 | 0.5962 | 0.5650 | 0.10876 |

### 规律2 · 缺失模态类型（`r=0.3`，`position=middle`，每次只遮一个模态）

| 缺失模态 | n_changed | R_frame | R_energy | MAE | Corr | Acc3 | F1_macro | Δpred中位 |
|---|---|---|---|---|---|---|---|---|
| text | 5203 | 0.096615 | 0.191095 | 0.6035 | 0.6192 | 0.6099 | 0.5771 | 0.05465 |
| audio | 5203 | 0.096615 | 0.058797 | 0.6014 | 0.6343 | 0.6071 | 0.5739 | 0.02442 |
| vision | 5203 | 0.096615 | 0.028832 | 0.5987 | 0.6335 | 0.6168 | 0.5817 | 0.01966 |

（同一 q 区间但只作用于一个模态，故 n_changed 约为规律1 中 r=0.3 全遮的 1/3；
`R_energy` 的差异反映被遮位置的原始能量：text 通道的帧能量最大。）

### 规律3 · 缺失位置（`r=0.3`，三模态全遮）

| 位置 | n_changed | R_frame | R_energy | MAE | Corr | Acc3 | F1_macro | Δpred中位 |
|---|---|---|---|---|---|---|---|---|
| front | 15609 | 0.289845 | 0.286996 | 0.6229 | 0.6088 | 0.5920 | 0.5526 | 0.08624 |
| middle | 15609 | 0.289845 | 0.278724 | 0.6006 | 0.6209 | 0.6099 | 0.5788 | 0.07228 |
| back | 15609 | 0.289845 | 0.287373 | 0.6130 | 0.6193 | 0.6154 | 0.5786 | 0.08180 |

**读法（如实）**：① 缺失率 0.1 时 MAE/Acc3/F1 与 clean 参照基本持平甚至略好（0.6005 vs 0.6015），
r=0.3 时 Corr 掉 0.012、F1 掉 0.0001，r=0.5 时四项一致退化（MAE +0.0098、Corr −0.021、Acc3 −0.015、
F1 −0.014）→ **退化在 r=0.5 才明显，r≤0.3 时"局部连续缺失"几乎不伤性能**；
② 单模态缺失里 **text 最敏感**（MAE 0.6035 最差）、vision 最不敏感（0.5987 最好），与路由权重
`w_text≈0.67 > w_vision≈0.19 > w_audio≈0.14` 的模态依赖一致；
③ 位置效应 **front > back > middle**（MAE 0.6229 / 0.6130 / 0.6006），即"开头缺失"最伤
（片头常承载话题与情绪基调）。

产物：`outputs/f0v2/regularity/{rate.csv, modality.csv, position.csv, regularity.json, preds.csv}`；
`regularity.json` 含完整协议说明、clean 参照与外校差、9 个组合的双跑一致性记录。
**确定性**：9 个 (position, r, 模态子集) 组合各算两遍，预测数组与四项指标**逐位一致**。

## 7. [Figures & Error Cases]

图（matplotlib，PNG 200 dpi ≥ 150 要求；**中文字体可用**，用 `Microsoft YaHei`/`SimHei`，
无需回退英文）：

| 文件 | 内容 |
|---|---|
| `outputs/f0v2/figures/fig_rate_vs_metrics.png` | 以 `r` 为横轴的四个子图（MAE/Corr/Acc3/F1_macro），含 r=0 参照点（红★），middle + 三模态全遮 |
| `outputs/f0v2/figures/fig_modality_type.png` | r=0.3、middle 下 `clean(r=0)/text/audio/vision` 的四指标分组柱状图（柱上标数值） |
| `outputs/f0v2/figures/fig_position.png` | r=0.3、三模态全遮下 `clean(r=0)/front/middle/back` 的四指标分组柱状图 |

错误案例表：`outputs/f0v2/error_cases.md`（全文如下，含归因与证据强度说明）。

### 表 1：5 条典型错误（F0v2，test/clean）

| # | id | 真实强度/极性 | 预测强度/极性 | \|误差\| | 归因类别 | 说明 |
|---|---|---|---|---|---|---|
| 1 | `91844$_$5` | +3.000 / 正 | −1.489 / 负 | 4.489 | 语音噪声/韵律误导（推测） | 文本明确正面（"keeps me in suspense … watched it about a million times"），模型给出全测试集最大负向翻转；该段 aE=1.36e6 为候选最高、开头带 "(umm)" 填充音，w_text=0.83 说明文本仍主导 → 归因推测，无逐帧音频标注。 |
| 2 | `198112$_$9` | +2.333 / 正 | −0.995 / 负 | 3.328 | 文本歧义（褒贬混排） | 同句先褒后贬（"one of the best comedies … as opposed to … really stupid with just bad bad (stutter) jokes"），负面词集中在后半句；L_v=25 < L_t=37。 |
| 3 | `135623$_$8` | −1.333 / 负 | +1.431 / 正 | 2.765 | 文本歧义（隐含负面/委婉） | "I think that they could have done a much better job on that movie"：负面以"本可以更好"表达，字面词偏正。 |
| 4 | `198112$_$8` | +2.000 / 正 | −0.327 / 负 | 2.327 | 视觉弱表情（+ 短文本/结巴） | 文本仅 9 词且带结巴；vM=0.429 远低于全测试集 p10=0.934；aE=2.12e5 亦偏低 → 三模态证据同时变弱。 |
| 5 | `91844$_$7` | +0.667 / 正（弱标签，边界） | −1.651 / 负 | 2.317 | 标签边界（弱标签 + 极短文本） | 文本仅 "But I've I've (stutter) watched it a lot"，真实强度落在弱正区间，被放大成相反的强极性。 |

### 表 2：2 条"缺失导致误差明显增大"（valid，`r=0.3 / middle / 三模态全遮`，对照 r=0）

| # | id | 真实强度/极性 | clean 参照 | r=0.3 全遮 | Δerr | Δpred | L_shared（缺失占比） |
|---|---|---|---|---|---|---|---|
| 1 | `2S00zYaVrtc$_$10` | −2.667 / 负 | −1.037（\|e\|=1.630） | −0.124（\|e\|=2.543） | +0.913 | 0.913 | 19（37%） |
| 2 | `rf0yDSeVEUA$_$0` | +2.333 / 正 | +1.787（\|e\|=0.546） | +1.060（\|e\|=1.274） | +0.728 | 0.728 | 27（26%） |

案例 1 的极性证据集中在被遮的中段（"pepper spray incident … deeply regret"）；案例 2 是强烈正面
推广语（"super sweet and awesome promotion"），中段被遮后正向强度下降 0.73 → 典型的
**"缺失抹掉极性证据 → 强度向 0 收缩"**。逐样本预测见 `outputs/f0v2/regularity/preds.csv`。

## 8. [Checks] stage1 / stage2 复跑

| 脚本 | 结果 | 备注 |
|---|---|---|
| `python -m src.checks_stage1` | **50 项 PASS / 0 FAIL，退出码 0** | 数据与掩码协议全部未变（`p_lomo=0`、`mask_prob=0.5`、静态 benchmark 一致性 S10/S14 均 PASS） |
| `python -m src.checks_stage2` | **23 项 PASS / 0 FAIL，退出码 0** | 含 C1/C2/C2b（all-missing + 硬屏蔽 + 三状态嵌入）、C6（`use_cross`/`use_fusion_query` 消融）、C7/C7b/C7c（重建）、C8（`e_pad≡0`）、C9（端到端） |

新开关的默认值为 `True`，等价于原路径，**因此两个 checks 无需参数化**：C2/C2b/C8 走的就是
默认（开启）分支，C1/C4 覆盖的 all-missing/safeguard 兜底在 F2 关闭全部开关后仍然保留
（已用 tiny 配置验证：4 开关全关时 `e_valid` 不存在、`gate.in_features` 100→96、
三模态全缺失行仍 `w≡0`+先验、逐模态 all-missing 仍取 `e_null`、全部输出有限、重建分支有限）。

补充回归（`mask_sweep.py` 默认行为不变性）：用旧 F0 checkpoint 重跑默认模式
（`--out-dir <tmp> --skip-determinism`，12 个 (position, r) 组合），与既有
`outputs/f0/mask_sweep.csv|json` 对比：**CSV 全部 12 行 × 全部列差异数 = 0**，
JSON `rows` 的浮点字段差 < 1e-12、非浮点字段全等，`self_checks`（支撑门控偏移 2031、
`n_changed == Σ3·L_miss` 逐组合成立）一致 → 新增的 `--modalities`/`--regularity-dir`
未影响原路径。

## 9. [What Did NOT Change]

- `problem3/`、`docs/problem2_实验报告.md`、`problem2/方案设计.md`、`problem2/随机掩码后的数据集/`
  下任何数据文件：未触碰（`git status` 中 problem3 的改动来自其它并行写入者，非本次实验）。
- `outputs/f0/`、`outputs/phase0/`、`outputs/phase1/`、`outputs/f0v2/checkpoints/best.pt`（mtime
  仍为 15:02）：未写入、未覆盖。
- 现有 benchmark / 评测口径（`--mask-source static` 为默认）与 `problem3/src/metrics.py`：未改。
- 既有代码的**默认行为**：位级复现（§3.2）。新增的 4 个开关仅为可选消融入口。
- 修改的文件（仅这些）：`src/models/encoders.py`、`src/models/fusion.py`、`src/models/recon.py`、
  `src/models/model.py`、`src/config.py`、`src/train.py`、`src/mask_sweep.py`；
  新增 `configs/{f1_clean_only,f2_mask_only,f3_no_recon}.yaml` 与 `scripts/final_artifacts.py`
  （报告产物脚本，不参与建模/评测流程）。
- `mask_sweep.py` 的**默认行为不变**（`--modalities` 默认 `all`、不加 `--regularity-dir` 时与原来
  完全一致：仍写 `mask_sweep.csv/json` 并打印原有四张表）；新增 `--regularity-dir` 模式只在给定
  时生效，且只写该目录。

## 10. [Known Limitations]

1. **单 seed（42）**：F1/F2/F3/F4 各只跑 1 次，未做多 seed 方差估计；±0.01 量级的差异不具统计意义。
2. **单一缺失协议**：规律实验只覆盖"三模态共享一个连续区间、区间 ⊆ `[0, L_shared)`、每模态至少保留
   50%"，不含整模态擦除（`p_lomo=0`）与多段零散缺失；整模态缺失属 §6.4 的单独 stress test。
3. **`L_shared=0` 的 15 条 valid 样本**恒不可掩码（r>0 时其输入不变），相当于把整体幅度轻微稀释
   （15/728 ≈ 2.1%）；这些样本多来自 `L_vision=0` 的天然全零视觉模态。
4. **早停口径与报告口径不同**：早停用*在线固定掩码* valid（`mask_prob=1.0 + EVAL_MASK_EPOCH`），
   报告表用*冻结 benchmark v2（static）* masked——两者 q 的实现不同（协议本身如此），因此
   `S_val` 列不能与表内 masked 四项指标互相验证。
5. **F1 的 checkpoint 由改动前的代码训练**（`model_config` 不含 4 个新键，加载时取默认 `True`），
   结构与 F0v2 一致，但这意味着 F1 不是用新开关显式构造的；不影响可比性（默认值即原行为，已位级证明）。
6. **F4 目录来自重命名**（`f4_ovr` → `f4`），`summary.json` 里的 `run_dir` 字符串仍是旧值。
7. **错误案例归因是启发式的**：语音噪声/视觉弱表情只能给出能量/幅度级间接证据，无法逐帧证实；
   5 条样本按 |误差| 排序后人工挑选，不代表错误分布。
8. **图 1 的 MAE 子图纵轴自适应**（约 0.600–0.612），因为四项指标量纲不同，未强制从 0 起；
   其余三个子图固定在 [0,1]。
9. **matplotlib 中文字体可用**（Microsoft YaHei/SimHei 命中），故图形标签全部为中文；
   若在无 CJK 字体的机器上重跑，脚本会自动回退英文并在 stdout 说明。
