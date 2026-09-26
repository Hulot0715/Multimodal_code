# 未迁移文件清单

源目录 `problem 1` 保持原样；下列内容仅未复制到团队仓库。

| 源内容 | 原因 |
|---|---|
| `data/MOSEI数据集部分原始视频-100条/**` | 原始视频和 `label-100.xlsx` 不上传 |
| `outputs/runs/**/problem1_features_all100_*.pkl` | 完整大型 PKL；只迁移摘要、清单和校验报告 |
| `outputs/step*.pkl` | 大型中间特征或对齐缓存 |
| `outputs/audio_16k_mono/**`、`*.wav` | 派生音频不上传 |
| `outputs/openface_raw/**` | OpenFace 原始 CSV/日志不上传 |
| `outputs/covarep_work*/**`、`*.mat` | COVAREP 中间 MAT 不上传 |
| `outputs/runtime_configs/**`、`outputs/**/*.log` | 含本机路径的运行配置与日志 |
| `outputs/step1_*` 至 `outputs/step10_*` 的一般运行产物 | 可由正式流程重建；仅保留成套最终摘要 |
| `reviews/*.csv`、`reviews/records/**` | 含历史人工记录；公共模板必须为空 |
| `configs/problem1.local.yaml` | 真实本机配置 |
| `configs/step1_*.yaml` 至 `step10_*.yaml`（两个 legacy 配置除外） | 统一入口会生成运行时配置，旧文件重复且可能形成双重事实源 |
| `src/problem1/problem1_pipeline.py` | 早期仅支持质量阶段的入口，已被正式入口完全替代 |
| `problem1_实验流程报告.md` | 早期文本阶段报告仍称音频、视觉和对齐未实现，已被当前代码、结果和正式论文材料完全取代 |
| 论文源文件、图表、参考文献和编译产物 | 不属于问题一程序复现的提交范围 |
| `skill_sources/**`、`skill_workspace/**` | 技能安装源、缓存和临时试验，不属于项目成果 |
| `.idea/**`、`__pycache__/**`、`.pytest_cache/**` | IDE/缓存文件 |
| 软件本体、模型权重、Hugging Face 缓存 | 体积大且需由使用者本机准备 |

目标仓库原先已经跟踪 `problem1/label-100.xlsx`。本次迁移没有复制、修改或删除
该文件；是否从团队仓库历史中移除需要仓库维护者单独决定。
