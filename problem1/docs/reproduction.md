# 问题一复现说明

## 1. 准备环境与本地数据

从仓库根目录进入 `problem1`：

```powershell
conda env create -f environment-cpu.yml
conda activate multimodal-q1
Copy-Item configs/problem1.local.example.yaml configs/problem1.local.yaml
```

仅在未跟踪的 `configs/problem1.local.yaml` 中设置 OpenFace 和 COVAREP 等本机
路径。把题目 Excel 与视频放入 `data/MOSEI数据集部分原始视频-100条/`；不要
改名、移动或修改原始数据。

## 2. 轻量检查

```powershell
python src/problem1_pipeline.py --test
python src/problem1_pipeline.py --mode automatic --stage all --dry-run
```

测试不需要下载模型。`--dry-run` 只解析配置并列出阶段，不执行 BERT、Whisper、
OpenFace、COVAREP 或 CTC。

## 3. 自动主流程

```powershell
python src/problem1_pipeline.py --mode automatic --stage all `
  --local-config configs/problem1.local.yaml
```

默认模式就是 `automatic`。该模式忽略人工反馈文件，按以下顺序运行：

```text
数据审计 → 单样本预览（可在配置中关闭） → OpenFace → 音频/静音检查
→ Whisper一致性检查 → 自动源质量清单 → BERT → COVAREP
→ 固定文本CTC强制对齐 → 自动对齐质量总账 → 词级汇聚 → PKL封装与schema校验
```

可用 `--stage <名称>` 单独执行已有阶段。`--stage finalize` 只读取已有阶段产物，
依次运行 `quality`、`align`、`package`，不会重新提取 BERT/OpenFace/COVAREP 或
重新执行 CTC。

## 4. 可选人工辅助对比

```powershell
python src/problem1_pipeline.py --mode human-assisted --stage all `
  --local-config configs/problem1.local.yaml
```

第一次运行只完成自动检测并生成：

```text
reviews/source_auto_pass.csv
reviews/source_auto_fail.csv
```

两表字段均为：

```text
video_id,clip_id,human_decision,human_reason
```

人工列允许全部留空。`exclude` 必须填写固定异常原因；`keep` 的原因留空。再次
运行相同命令时，自动检测指纹未变化才会继续；空白记录回退自动规则。此模式只
用于对比，不是生成自动主结果的先决条件。

公共空白模板位于 `reviews/templates/`。运行生成的人工工作表和本机人工记录均
被 `.gitignore` 排除，不应提交。

## 5. 最终产物与校验

本地完整流程生成：

```text
outputs/problem1_features_all100.pkl
outputs/problem1_inventory_all100.csv
outputs/problem1_summary.json
```

校验命令：

```powershell
python src/problem1/schema.py outputs/problem1_features_all100.pkl `
  --expected-count 100
```

只有返回码为 0、JSON 中 `ok` 为 `true` 且错误列表为空时，PKL 才满足当前
schema。仓库只保留代码、字段说明、轻量结构示例、历史摘要和校验报告，不保留
完整 PKL。

## 6. 模式口径

- `automatic`：主方法；完全采用自动规则，不要求人工文件；
- `human-assisted`：对比方法；入口把内部复核模式设为 `optional`，有人工记录
  时采用，缺失时回退自动规则；
- 模块仍支持 `required` 复核语义，但统一入口不把它作为公开主流程。

自动版和人工辅助版必须输出到不同目录或及时归档，避免后一次运行覆盖前一次
结果后混合统计。仓库内历史记录已经分别放在 `results/automatic/` 和
`results/human_assisted/`。

## 7. 提交前检查

从仓库根目录运行：

```powershell
git status --short
git diff --check
git ls-files problem1 | Select-String -Pattern '\.(mp4|wav|mat|pkl|pt|pth)$'
Get-ChildItem problem1 -Recurse -File |
  Where-Object Length -GT 10MB |
  Select-Object FullName, Length
```

还应搜索真实本机绝对路径，并确认 `outputs/`、`runtime/`、缓存、日志、IDE 文件
和人工工作表没有成为 Git 候选。
