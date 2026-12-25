# 多模态情感识别

用文本、语音和视频预测情感强度与极性，比较模态局部缺失时的预测误差，并定位影响预测的片段。

| 目录 | 任务 |
| --- | --- |
| [problem1](problem1/README.md) | 提取三种模态的特征，按词对齐并检查样本质量 |
| [problem2](docs/problem2_实验报告.md) | 评估连续片段缺失对 MR-Net 的影响 |
| [problem3](docs/problem3_实验报告.md) | 用跨模态注意力模型预测情感，分析各模态和局部片段的作用 |

## 环境和数据

问题二和问题三使用 Python 3.10。在仓库根目录执行以下命令，默认安装 CUDA 12.1 版 PyTorch。

```bash
conda env create -f environment.yml
conda activate multimodal
```

赛题原始特征需另行准备。问题二使用 `problem2/data/train/aligned_50.pkl`，问题三默认使用 `problem3/data/train/unaligned_50.pkl`。问题一的工具和环境见[预处理说明](problem1/README.md)。

## 问题二

在 `problem2/` 下运行。静态评测使用 `随机掩码后的数据集/` 中的掩码副本和记录表，在线评测按固定种子生成缺失区间。

```bash
python -m src.evaluate --config configs/default.yaml --run-name f0v2 --splits valid --mask-source static
python -m src.evaluate --config configs/default.yaml --run-name f0v2 --splits valid --mask-source online
```

`--run-name` 指定权重所在的训练目录。在线验证和评测使用 `eval_mask_seed`，默认值为 42。若旧实验用训练种子生成验证掩码，复现时将 `eval_mask_seed` 设为该种子。

F2 保留了动态门控、掩码池化和重建。与完整模型的区别见[实验报告第 8.6.2 节](docs/problem2_实验报告.md)。

## 问题三

在 `problem3/` 下运行。以下示例先生成缓存，再用新目录训练 E0 并评测。

```bash
python -m src.preprocess
python experiments/baseline_cross_attn/train.py --config experiments/baseline_cross_attn/configs/default.yaml --run-name e0_repeat
python experiments/baseline_cross_attn/evaluate.py --config experiments/baseline_cross_attn/configs/default.yaml --checkpoint experiments/baseline_cross_attn/outputs/e0_repeat/checkpoints/best.pt
```

评测还会读取附件 4 的未对齐样本，路径由 `data.test_dir` 指定。省略 `--checkpoint` 时，程序按配置文件名查找权重。旧权重只记录了配置文件路径，复现时需要原 YAML。

E0 默认使用全部 50 个文本位置。启用 `model.use_text_mask` 时，每个参与训练或评测的数据划分都需要与样本顺序一致的 `text_mask.npy`，附件 4 样本需要包含 `text_bert`。

## 输出和测试

训练目录已存在时，换一个 `--run-name` 即可。部分命令行参数会让目录名带上 `_ovr` 后缀，实际路径见训练日志。

评测和推理默认在各自的 `outputs/runs/` 下创建目录。评测目录里的 `run.json` 记录配置、权重路径和文件摘要，`leaderboard.csv` 记录本次指标。历史榜单保存在 `results/leaderboard.csv`。部分论文制图、审计和打包脚本仍使用固定路径，建议在独立副本中运行。

在仓库根目录下执行回归测试。

```bash
(cd problem2 && python -m unittest discover -s tests -p test_experiment_runs.py)
(cd problem3 && python -m unittest discover -s tests)
```
