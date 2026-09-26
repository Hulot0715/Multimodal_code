# 历史 step 脚本说明

统一入口 `src/problem1_pipeline.py` 通过 `src/problem1/runner.py` 编排现有阶段，
不是一套重新开发的流程。

## 正式流程仍直接调用

以下脚本保留在 `src/`，因为统一运行器仍直接执行它们：

| 脚本 | 用途 |
|---|---|
| `step1_audit_data.py` | Excel/视频映射及媒体属性审计 |
| `step2_prepare_sample.py` | 可选单样本媒体预览 |
| `step3_extract_openface.py` | OpenFace 49维视觉特征 |
| `step4_prepare_audio.py` | 16 kHz音频转换与静音检查 |
| `step5_asr_text_check.py` | Whisper与固定文本一致性检查 |
| `step7_extract_bert.py` | BERT 768维词级文本特征 |
| `step8_extract_covarep.py`、`step8_run_covarep.m` | COVAREP 74维声学特征 |
| `step9_ctc_forced_alignment.py` | 固定文本CTC强制对齐 |
| `step10_align_modalities.py` | 按词时间区间汇聚三模态特征 |

这些脚本的运行时扁平配置由统一配置动态写入本地 `outputs/runtime_configs/`；旧的
逐阶段 YAML 没有迁移，以避免重复配置和本机路径泄漏。

## 独立复查价值

以下程序已被 `src/problem1/manifest.py`、`review.py` 和统一质量总账替代，但仍
有独立复查价值，因此放入 `scripts/legacy/`：

- `step6_finalize_quality.py`：旧版质量合并和人工 Excel 判定；
- `step9_review_alignment.py`：本地交互式 CTC 对齐复核页生成器。

对应配置保存在 `configs/legacy/`。它们不是自动主流程依赖，也不应被误认为
正式结果入口。

## 未保留的旧入口

源项目中的 `src/problem1/problem1_pipeline.py` 是只支持 `quality` 的早期包内
入口，已经被根级统一入口完全替代，故未迁移。完整清单见
`docs/unmigrated_files.md`。
