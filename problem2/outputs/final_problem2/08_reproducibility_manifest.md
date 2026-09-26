# 问题二 · 08 复现清单（Reproducibility Manifest）

> 本清单记录复现问题二全部结果所需的唯一事实来源。**大型数据文件不随提交包分发**（见 §7）。

## 1. 运行环境

| 项 | 值 |
|---|---|
| 操作系统 | Windows（Git Bash 下运行；训练/评测脚本与平台无关） |
| Python 解释器 | conda 环境 `multimodal`：`D:\Anaconda3\envs\multimodal\python.exe`（Python 3.10.21） |
| 关键依赖 | PyTorch **2.5.1+cu121**、NumPy、pandas、matplotlib（中文字体 Microsoft YaHei / SimHei 可用） |
| GPU | NVIDIA RTX 4060 **8 GB**（训练混合精度 bf16） |
| 附件3 文本缓存环境 | conda 环境 `scholarflow`（Python 3.11.15、torch 2.5.1+cu124、transformers 4.48.3、numpy 1.26.4、`bert-base-uncased`，离线加载）；⚠ 该环境 numpy 1.26.4 的 BLAS `dot` 路径在本机崩溃，一律改用**显式规约**（`np.sum(x*x, dtype=np.float64)`），不要使用大矩阵 `x @ y` / `np.linalg.norm(整阵)` |
| 随机种子 | `seed = 42`（训练、评测、受控扰动全部固定） |

## 2. 数据

| 项 | 值 / 路径 |
|---|---|
| 训练/验证/测试集 | 附件2 `aligned_50`：train 3395 / valid 728 / test 727 |
| 数据根目录 | `problem2/data/`（`data/train/aligned_50.pkl`、`data/valid/…`、`data/test/…`） |
| 缺失标注 benchmark | `problem2/随机掩码后的数据集/aligned_50_static_shared_mask.pkl`（993,843,713 B）+ `static_shared_mask_records.csv`（4850 条记录） |
| 附件3 | `problem2/data/test/对齐版本/`（30 个逐样本 pkl，`aligned_50` 版式，无 `text` 特征、无标签）；同目录另有 `problem2/data/test/未对齐版本/` 30 个，共 60 个文件。本文使用**对齐版本** |
| 附件3 文本缓存 | `problem2/data/cache_attachment3/{text.npy, ids.json, meta.json}`（BERT last_hidden_state，shape (30,50,768)，float32；`local_files_only=true`） |
| 文本接口 | **ROUTE_A**：直接使用数据自带的 `text_bert` 特征；与附件2 `text` 字段一致性检验相对误差 1e-6 量级（`outputs/phase0/`） |
| 数据审计 | `outputs/phase1/data_audit.txt`、`outputs/phase1/static_benchmark_stats.txt` |

**数据健康事实（审计结论）**：N = 3395/728/727；split 内重复 = 0；跨 split 重叠 = 0；NaN = 0；Inf = 0；
标签方向冲突 = 0；$L_{\text{vision}} = 0$ 的样本 153 条（train 110 / valid 15 / test 28，**原始 pkl 即如此**）；
原始"三模态同时整块全零"样本数 = 0 / 0 / 0。

## 3. 主模型与权重

| 项 | 值 |
|---|---|
| 主模型 | **F0v2**（完整 MR-Net） |
| checkpoint 路径 | `problem2/outputs/f0v2/checkpoints/best.pt` |
| checkpoint md5 | **`d8c5581ac4329746037a78d7cb1ab8f3`** |
| best epoch | 6（共 14 epoch，早停 `patience=8`） |
| 训练耗时 | 411.8 s |
| 参数量 | 1,979,257（≈1.98 M） |
| 结构 | d_model=128、nhead=4、encoder 2 层、cross-attn 1 层、pre-LN、dropout 0.1；`use_cross=true`、`use_fusion_query=false` |

**static benchmark 的 `q` 记录 md5**（`outputs/f0v2/invariance_after.json`，用于确认评测用的缺失标注未被改动）：

| 视图 | `q_md5`（记录值） | 预测浮点数组 md5（`pred_md5`） |
|---|---|---|
| valid / clean | `clean` | `6fd7b91d467ab5d218ace58f2bddcc99` |
| valid / masked | `99f9fcef` | `9b6e4cd7f112895c4446c4ba1fcc715a` |
| test / clean | `clean` | `c9880e9e0c5619fbce64ee331e70f481` |
| test / masked | `469a4a6f` | `fd3fec19290f9427c3cd16975557979b` |

## 4. 关键训练 / 评测参数

| 参数 | 值 |
|---|---|
| 优化器 | AdamW，lr = 1e-4，weight_decay = 1e-4 |
| batch size | 32 |
| 梯度裁剪 | 5.0 |
| 精度 | bf16 |
| epochs / patience | 50 / 8（实际 best epoch = 6，共跑 14 epoch） |
| 损失权重 | λ_cls = 0.3、λ_rec = 0.2、λ_con = 0、λ_pc = 0 |
| 缺失增强 | `mask_prob = 0.5`、`p_lomo = 0`、`p_shared = 0.5`、`r ∈ [0.10, 0.50]`、`K ∈ {1,2,3}` |
| 评测缺失口径 | **`mask_source = static`**（冻结 benchmark × 记录真值 `q`；默认值） |
| 早停准则 | valid **masked** `S_val = ¼·[(1−MAE/6)+(Corr+1)/2+Acc3+F1_macro]` |
| 附件3 | `L_min = 2`（连续零游程阈值）；ROUTE_A 文本接口 |

## 5. 运行命令（全部在 `problem2/` 下，conda `multimodal`）

```bash
# ---- 主模型 ----
python -m src.train    --config configs/default.yaml --run-name f0v2
python -m src.evaluate --config configs/default.yaml --run-name f0v2 --mask-source static

# ---- 消融 ----
python -m src.train    --config configs/f1_clean_only.yaml --run-name f1
python -m src.evaluate --config configs/f1_clean_only.yaml --run-name f1
python -m src.train    --config configs/f2_mask_only.yaml  --run-name f2
python -m src.evaluate --config configs/f2_mask_only.yaml  --run-name f2
python -m src.train    --config configs/f3_no_recon.yaml   --run-name f3
python -m src.evaluate --config configs/f3_no_recon.yaml   --run-name f3
python -m src.train    --config configs/default.yaml --run-name f4 --no-cross
mv outputs/f4_ovr outputs/f4
python -m src.evaluate --config configs/default.yaml       --run-name f4

# ---- 缺失规律（只读 checkpoint，不重训）----
python -m src.mask_sweep --config configs/default.yaml \
    --checkpoint outputs/f0v2/checkpoints/best.pt --split valid \
    --regularity-dir outputs/f0v2/regularity

# ---- 图 / 汇总表 / 错误案例证据 ----
python scripts/final_artifacts.py --step all
python scripts/redraw_final_figures.py    # 生成 final_problem2/figures/ 三张正式图（仅显示层）

# ---- 附件3（先做文本缓存，用 scholarflow 环境）----
python -m src.precompute_attachment3_text
python -m src.predict_attachment3 --config configs/default.yaml --run-name f0v2

# ---- 自检 ----
python -m src.checks_stage1    # 50 项 PASS / 0 FAIL
python -m src.checks_stage2    # 23 项 PASS / 0 FAIL
```

## 6. 关键产物对照

| 产物 | 路径 |
|---|---|
| 主结果 | `outputs/final_problem2/01_main_performance.md/.csv` |
| 消融 | `outputs/final_problem2/02_ablation.md/.csv` |
| 缺失率/时长 | `outputs/final_problem2/03_missing_rate.md/.csv` |
| 缺失模态类型 | `outputs/final_problem2/04_missing_modality.md/.csv` |
| 缺失位置 | `outputs/final_problem2/05_missing_position.md/.csv` |
| 附件3 预测 | `outputs/final_problem2/problem2_attachment3_predictions.csv`（30 行） |
| 三张正式图 | `outputs/final_problem2/figures/{fig_rate_vs_metrics, fig_modality_type, fig_position}.png`（200 dpi，中文标注） |
| 原始指标 | `outputs/f0v2/{valid_metrics.json, test_metrics.json, summary.json, config_resolved.json}` |
| 规律实验 | `outputs/f0v2/regularity/{rate.csv, modality.csv, position.csv, regularity.json, preds.csv}` |
| 错误案例 | `outputs/f0v2/error_cases.md` |
| 数据审计 | `outputs/phase1/{data_audit.txt, static_benchmark_stats.txt}` |
| 实验报告 / 方案设计 | `docs/problem2_实验报告.md`（v1.7）、`problem2/方案设计.md`（v2.6） |
| 论文用稿（数学推导 + 代码对照） | `docs/problem2_模型建立_数学推导.md`（以最终 F0v2 代码为准；$\lambda_s=\lambda_p=0$ 故主目标函数不含一致性与极性一致项） |

## 7. 提交包与体积约定

- **不得**把原始 pkl 复制进提交包：`aligned_50.pkl`、`aligned_50_static_shared_mask.pkl`（≈994 MB）、
  `text_cache_*` 等大文件均保留在 `problem2/data/` 与 `problem2/随机掩码后的数据集/`，仅以路径引用。
- 提交包只需：源码 `src/`、配置 `configs/`、脚本 `scripts/`、`outputs/final_problem2/`（含 10 个交付文件 + 3 张图 + 附件3 CSV）、
  `outputs/f0v2/` 的小体积 JSON/CSV、checkpoint `best.pt`（7,963,557 B ≈ 7.6 MB）、附件3 文本缓存 `data/cache_attachment3/`（≈4.6 MB）、
  仓库根 `environment.yml`、文档（`docs/problem2_实验报告.md`、`problem2/{方案设计.md, introduction2.md}`）。
  ⚠ `problem2/` 下没有独立的 `requirements.txt`，问题二依赖以 `environment.yml` 与 `introduction2.md` 的环境说明为准
  （关键项：PyTorch 2.5.1+cu121、matplotlib、pandas、numpy）。
- 评测确定性：同一 checkpoint × 同一 `mask-source` 连续两次 `evaluate`，预测全精度矩阵**逐位相等**
  （`max|Δ| = 0.0`，`outputs/f0v2/invariance_after.json` 的 `identical = true`）。
