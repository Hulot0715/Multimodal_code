# Multimodal_code
多模态代码

建议当前Python版本统一设置为3.10。

## 复现实验与保护归档

问题二、三的主训练入口只创建新目录。同名目录已存在时请用 `--run-name` 指定新名称。使用命令行覆盖训练参数时请以日志中的实际路径为准，部分覆盖会加 `_ovr` 后缀。

- 问题二的 `src.evaluate`、`src.predict_attachment3`、默认 `src.mask_sweep` 和问题三的 `evaluate.py`、`explain.py`、`run_attribution.py`、`verify_baseline.py`、`analyze_valid.py`、`search_neutral_bias.py` 在各自的 `outputs/runs/` 下独立输出。每次评测都有自己的 `leaderboard.csv`，历史 `results/leaderboard.csv` 保持原样。可以按 `run_id` 合并新榜单。主评测的 `run.json` 记录配置、权重路径和 SHA-256。
- 问题二的 `--run-name` 在评测时选择训练目录。在线验证与评测的掩码种子为顶层配置 `eval_mask_seed`，默认 42，与原正式实验相同。复现曾使用其他种子同时生成掩码的旧实验时，请显式将它设为原种子。静态掩码仍由原始记录决定。
- 问题三默认按配置文件名查找历史权重。评测新训练时请显式给出 `--checkpoint`。启用 `model.use_text_mask` 后，所用 split 必须有与样本一一对应的二值 `text_mask.npy`，附件 4 必须含有效 `text_bert`。E0 保留原有无掩码行为。旧权重不含完整配置，需配套使用原 YAML。
- 问题二的历史 F2 保留普通动态门控、掩码池化和重建。旧交付包沿用归档时的名称，实验定义以 [更新的实验报告](docs/problem2_实验报告.md) 第 8.6.2 节为准。本次未改动归档权重与指标。
- 上述隔离覆盖所列入口。复刻历史论文的独立制图、审计和打包脚本仍可能使用固定目录。请在单独的工作副本中运行这些脚本。问题二 `scripts/final_artifacts.py` 默认只读历史指标并生成新的报告副本。

### 示例

在 `problem2/` 下复评已有权重，以下两次运行会分别保留结果。

```bash
python -m src.evaluate --config configs/default.yaml --run-name f0v2 --splits valid --mask-source static
python -m src.evaluate --config configs/default.yaml --run-name f0v2 --splits valid --mask-source online
python -m unittest discover -s tests -p test_phase1_runs.py
```

在 `problem3/` 下使用新名称训练并评测。数据准备步骤保持不变。

```bash
python experiments/baseline_cross_attn/train.py --config experiments/baseline_cross_attn/configs/default.yaml --run-name e0_repeat
python experiments/baseline_cross_attn/evaluate.py --config experiments/baseline_cross_attn/configs/default.yaml --checkpoint experiments/baseline_cross_attn/outputs/e0_repeat/checkpoints/best.pt
python -m unittest discover -s tests
```
