# 问题2目录说明

本目录用于“模态信息缺失条件下的情感预测建模与验证”。当前采用附件2的
`aligned_50.pkl`，三模态均按 50 个相互对应的序列位置组织。附件2的
train/valid/test 默认全部生成掩码；附件3本身已包含官方随机模态缺失，推理时
不得再次掩码。

- `aligned_50.pkl`：赛题原始特征文件，不修改、不纳入最终附件（实际位于
  `data/train/aligned_50.pkl`）。
- `prepare_data.py`：局部连续模态缺失数据生成与校验脚本（v2：逐模态支撑口径）。
- `aligned_50_static_shared_mask.pkl`：脚本生成的 train/valid/test 静态掩码副本
  （**冻结 benchmark**，seed=42，2026-09-26 按逐模态支撑口径生成；缺失区间完整落在
  被选模态的真实内容内）。
- `static_shared_mask_records.csv`：逐样本掩码位置、长度、比例及模态记录
  （4850 行；前 14 列与 v1 同名同序，末尾追加 `L_text,L_audio,L_vision,L_hat,L_shared`）。
- `static_shared_mask_records_v1_validlen50.csv` /
  `aligned_50_static_shared_mask_v1_validlen50.pkl`：**旧版（v1）保留不删**。v1 以
  “三模态非零并集”作 `valid_len`（本数据集恒为 50）抽取区间，导致全量 4850 条中
  68.1% 的区间末端超出真实支撑、11.6% 的掩码不改变任何数值；仅作历史对照，不再用于
  训练或评测。
- `问题2提交材料说明.md`：论文正文与附件的规范化内容模板。

运行方式（在 `problem2/` 目录下执行；默认输入 `data/train/aligned_50.pkl`，
默认输出即上面的 canonical benchmark 文件名）：

```bash
python 随机掩码后的数据集/prepare_data.py
```

统计与审计产物见 `outputs/phase1/static_benchmark_stats.txt`
（生成脚本 `outputs/phase1/audit_static_benchmark.py`）。

原始 PKL 和生成后的 PKL 均接近 1 GB，超过赛题总附件 50 MB 限制，不应放入
最终提交附件。最终附件保留核心代码、配置、运行说明、压缩后的模型参数以及
附件3预测结果 CSV 即可。
