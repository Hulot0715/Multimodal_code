# 问题2目录说明

本目录用于“模态信息缺失条件下的情感预测建模与验证”。当前采用附件2的
`aligned_50.pkl`，三模态均按 50 个相互对应的序列位置组织。附件2的
train/valid/test 默认全部生成掩码；附件3本身已包含官方随机模态缺失，推理时
不得再次掩码。

- `aligned_50.pkl`：赛题原始特征文件，不修改、不纳入最终附件。
- `prepare_data.py`：局部连续模态缺失数据生成与校验脚本。
- `aligned_50_static_shared_mask.pkl`：脚本生成的 train/valid/test 静态掩码副本。
- `static_shared_mask_records.csv`：逐样本掩码位置、长度、比例及模态记录。
- `问题2提交材料说明.md`：论文正文与附件的规范化内容模板。

运行方式：

```bash
python problem2/prepare_data.py
```

原始 PKL 和生成后的 PKL 均接近 1 GB，超过赛题总附件 50 MB 限制，不应放入
最终提交附件。最终附件保留核心代码、配置、运行说明、压缩后的模型参数以及
附件3预测结果 CSV 即可。
