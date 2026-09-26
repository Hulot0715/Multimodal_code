# 问题一：多模态特征提取与词级时序对齐

本目录整理题目附件中的 100 条 CMU-MOSEI 视频片段，目标是生成与题目附件
PKL 接口尽量一致的三模态变长序列。代码和文档来自已经完成的 `problem 1`
项目，本次迁移没有重新实现特征算法，也没有重新运行 BERT、Whisper、
OpenFace、COVAREP 或 wav2vec2 CTC。

## 方法流程

1. 审计 Excel、视频对应关系及媒体属性；
2. 规范化题目给定的固定文本，并用 BERT 提取 768 维词级文本特征；
3. 转换 16 kHz 单声道音频，检查静音，用 Whisper ASR 评估音频与固定文本的
   一致性；ASR 只用于质量检查，不替换题目文本；
4. 用 OpenFace 提取 49 维帧级视觉特征并检查人脸置信度；
5. 用 COVAREP 提取 74 维帧级声学特征；
6. 用固定文本执行 wav2vec2 CTC 强制对齐；
7. 按词级时间区间对声学和视觉帧做时间重叠加权汇聚；
8. 保持每个样本的真实词数，不统一截断，封装最终 PKL 并执行 schema 校验。

文本、语音、画面明显不对应的样本不会伪装成正常三模态样本。异常源样本仍
保留索引、标签和文本；音频/视觉特征使用符合 schema 的零向量和显式
`False` 掩码。`invalid_source` 与 `alignment_failed` 是不同状态：前者表示源
材料不成立，后者表示源材料可用但 CTC 对齐不可用。

## 目录

```text
problem1/
├─ configs/                 公共配置、本机配置示例和旧脚本配置
├─ data/                    用户自行放置的本地原始数据（不提交）
├─ docs/                    字段、复现、历史脚本和迁移说明
├─ examples/                不含真实特征的小型结构示例
├─ results/                 小型历史结果、校验报告和模式对比
├─ reviews/templates/       空白公共人工复核模板
├─ scripts/legacy/          已被正式模块替代但可独立复查的旧脚本
├─ scripts/reporting/       结果汇总与结果包比较脚本
├─ src/problem1/            配置、质量规则、封装和 schema 正式模块
├─ src/problem1_pipeline.py 正式一体化入口
└─ tests/                   原有单元测试
```

## 数据输入

本地数据应放置为：

```text
problem1/data/MOSEI数据集部分原始视频-100条/label-100.xlsx
problem1/data/MOSEI数据集部分原始视频-100条/<video_id>/<clip_id>.mp4
```

程序用 `(video_id, clip_id)` 作为联合索引。原始视频、Excel、WAV、中间 MAT、
OpenFace 原始 CSV 和完整 PKL 均不进入仓库。

`data/` 是输入目录，必须由用户自行建立并按上述结构放入 Excel 和视频。程序不
创建 `data/`、配置中的 `dataset_root`、Excel 路径或其他输入目录；正式运行会先
检查输入，缺失时报告“输入数据不存在”并停止。也可单独执行配置检查：

```powershell
python src/problem1/config.py --config configs/problem1.yaml --check-inputs
```

`outputs/` 及其 `runtime_configs/` 子目录属于运行时输出，不使用 `README.md`、
`.gitkeep` 或真实产物占位，也不提交 Git。正式执行时，程序会用
`Path.mkdir(parents=True, exist_ok=True)` 按需创建输出根目录；各阶段在写入日志、
中间文件、复核输出或缓存前也会创建对应父目录。`--dry-run` 只展示执行计划，
不创建输出目录。

默认配置没有必须预建的顶层 `runtime/`、`logs/` 或 `cache/` 目录；若外部工具或
阶段运行时产生同类目录，它们仍属于本地运行状态并由现有 `.gitignore` 规则排除。

## 自动主流程

自动筛选是主方法，默认不读取或要求人工文件：

```powershell
cd problem1
python src/problem1_pipeline.py --mode automatic --stage all `
  --local-config configs/problem1.local.yaml
```

不传 `--mode` 时同样使用 `automatic`。自动规则综合媒体解码、静音、ASR 与
固定文本一致性、OpenFace 可用性和 CTC 状态；低人脸有效率本身只触发警告和
掩码，不单独删除样本。可用单阶段名为 `audit`、`preview`、`vision`、`audio`、
`asr`、`source`、`text`、`acoustic`、`ctc`、`quality`、`align`、`package`；
`finalize` 只重建质量总账、词级聚合和最终封装。

查看计划而不运行：

```powershell
python src/problem1_pipeline.py --mode automatic --stage all --dry-run
```

## 人工辅助对比流程

人工辅助只用于与自动规则对比，不是主流程条件：

```powershell
python src/problem1_pipeline.py --mode human-assisted --stage all `
  --local-config configs/problem1.local.yaml
```

第一次运行在自动检测后生成 `reviews/source_auto_pass.csv` 和
`reviews/source_auto_fail.csv`，然后以 `awaiting_optional_human_review` 停止；
人工列可全部留空。第二次运行在自动检测指纹未变化时继续，空白项回退自动
规则，填写项才作为人工确认或修正。仓库中的 `reviews/templates/*.csv` 只有
表头，不包含历史人工结论；历史人工结果仅以 `results/human_assisted/` 下的
明确对比记录保留。

## 配置和环境

```powershell
conda env create -f environment-cpu.yml
conda activate multimodal-q1
Copy-Item configs/problem1.local.example.yaml configs/problem1.local.yaml
```

`configs/problem1.yaml` 只含公共参数和相对路径；
`configs/problem1.local.yaml` 只保存本机工具路径并已被 `.gitignore` 排除。
FFmpeg/ffprobe、OpenFace 2.2.0、MATLAB、COVAREP 以及模型缓存均需在本机另行
准备，不随仓库分发。Python 环境中主要使用 PyTorch、Transformers、NumPy、
SciPy、PyYAML、openpyxl、jiwer 和 tqdm。

## 测试与 schema 校验

```powershell
cd problem1
python src/problem1_pipeline.py --test
python src/problem1/schema.py outputs/problem1_features_all100.pkl `
  --expected-count 100
```

schema 命令返回码为 0 且输出 `ok: true` 才表示当前 PKL 有效。最终 PKL 的完整
字段、数据类型、变长维度、时间区间、掩码和异常样本约束见
[`docs/data_format.md`](docs/data_format.md)。仓库不保存完整 PKL；
`examples/problem1_schema_example.json` 是无真实特征的结构示例。

## 已核实的历史结果

以下数字来自 2026-09-25 的成套结果文件，而非本 README 手工推断。自动版为
主复现口径；人工辅助版单独列为对比，二者不得混用。

| 指标 | 自动主流程 | 人工辅助对比 |
|---|---:|---:|
| 样本总数 | 100 | 100 |
| 可用样本 | 80 | 80 |
| 无效源样本 | 20 | 20 |
| 对齐不可用样本 | 0 | 0 |
| 总词数（含保留文本的异常样本） | 1931 | 1931 |
| 音频有效词位置 | 1640 | 1636 |
| 视觉有效词位置 | 1610 | 1609 |
| schema 错误 | 0 | 0 |
| schema 警告 | 0 | 0 |

自动版 20 个无效源样本由 `audio_text_mismatch` 18 个和 `no_speech` 2 个组成。
人工辅助版细分为音频文本不匹配 15 个、语言不匹配 3 个、无语音 2 个。两种
源样本决策一致 98/100，Cohen's kappa 为 0.9375。直接证据见：

- `results/automatic/problem1_summary_automatic.json`
- `results/human_assisted/problem1_summary_human_assisted.json`
- `results/comparison/problem1_mode_comparison_summary.json`
- `results/validation_automatic.json`
- `results/validation_human_assisted.json`

## 已知限制与复现注意事项

- 模型版本、外部工具版本和阈值应保持与公共配置及历史摘要一致；
- 完整复现会运行较重的 CPU/模型任务，应在模型缓存和外部软件就绪后执行；
- 题目固定文本是文本模态和 CTC 约束，Whisper 转写不能替代它；
- 自动模式把无法可靠细分的外语/内容错配先记为 `audio_text_mismatch`，只有
  人工辅助对比可进一步标为 `language_mismatch`；
- 完整 PKL、模型缓存和中间产物必须在本地生成并保持未跟踪。

更详细的执行顺序见 [`docs/reproduction.md`](docs/reproduction.md)，历史脚本与
未迁移文件见 [`docs/historical_scripts.md`](docs/historical_scripts.md) 和
[`docs/unmigrated_files.md`](docs/unmigrated_files.md)。
