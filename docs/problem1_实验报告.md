# 问题一：多模态特征提取与词级时序对齐实验报告

> 本报告对应仓库中的 `problem1/` 工程。报告以正式代码、运行配置、成套结果摘要和 Schema 校验报告为依据；自动筛选版为主方法，人工辅助版仅作为对比，不是主流程的必要条件。

## 1. 实验目标与完成情况

问题一要求从 100 条原始视频及其固定文本、标签出发，建立文本、语音和视觉三模态特征，并把不同采样频率的模态对齐到统一的词级时间轴。处理过程还需识别近静音、音频内容与固定文本不一致、人脸检测不稳定以及强制对齐失败等异常，最终形成可供后续建模读取的变长序列 PKL。

当前工程已经完成以下闭环：

1. Excel、视频映射与媒体属性审计；
2. 固定文本规范化及 BERT 词级特征提取；
3. 音频转码、近静音检测和 Whisper 一致性检查；
4. OpenFace 视觉特征和人脸置信度检查；
5. COVAREP 声学特征提取；
6. 基于固定文本的 wav2vec2 CTC 强制对齐；
7. 按词级时间区间汇聚音频与视觉帧；
8. 变长三模态序列封装、质量状态记录和 Schema 校验。

因此，本报告描述的是已完成的三模态流程，而不是仅有文本分支的设计方案。正式一体化入口为 `problem1/src/problem1_pipeline.py`。

## 2. 证据口径

本文将两次成套结果严格分开：

| 结果口径 | 定位 | 生成时间 | 用途 |
|---|---|---|---|
| 自动筛选版 | 主方法、主要复现结果 | 2026-09-25 20:11:28 | 正文主结果 |
| 人工辅助版 | 自动方法的对比基准 | 2026-09-25 17:59:41 | 敏感性和一致性对照 |

自动版不读取或要求人工复核文件。人工辅助版只在自动检测后允许人工确认或修正边界样本；若人工项为空，则回退自动规则。两种结果不能混合统计。

主要证据位于：

- `problem1/results/automatic/`：自动主流程摘要、清单和检查点；
- `problem1/results/human_assisted/`：人工辅助对照结果；
- `problem1/results/comparison/`：两种模式逐样本比较；
- `problem1/results/validation_automatic.json` 与 `validation_human_assisted.json`：Schema 校验报告；

完整 PKL、原始媒体和大型中间产物不进入仓库。

## 3. 数据组织与原始审计

第 \(j\) 条样本由视频编号和片段编号共同确定：

\[
s_j=(v_j,c_j),\qquad
\operatorname{id}_j=v_j\mathbin{\Vert}\texttt{\"\$_\$\"}\mathbin{\Vert}c_j .
\]

联合键而不是文件遍历顺序决定 Excel 记录与视频的对应关系，Excel 原顺序贯穿阶段清单和最终 PKL。审计结果为：标签记录 100 条、MP4 文件 100 个、唯一匹配 100 条，重复键、缺失视频和多余视频均为 0；全部 100 个媒体容器均可由 ffprobe 解析。原视频时长为 2.257–29.288021 s，中位数为 6.7224935 s。这里的“可解析”只表示容器和媒体流能够读取，不等同于逐帧完整解码证明。

标签映射为 `Negative=0`、`Neutral=1`、`Positive=2`，原始数值标签范围为 \([-3,3]\)。最终标签构成为 Negative 18 条、Neutral 25 条、Positive 57 条；该分布只是数据描述，不是情感预测结果。

## 4. 三模态特征提取

### 4.1 文本特征

题目 Excel 中的文本是固定参考文本。Whisper ASR 仅用于检查音频是否与固定文本一致，不能替换文本模态。预处理只删除已确认不发音的方括号说话人标记和脱字符；100 条文本中有 8 条发生此类清理。

文本编码器为 `google-bert/bert-base-uncased`。利用快速分词器的字符偏移把 WordPiece 子词映射回实际词。若词 \(w_{ji}\) 对应的子词集合为 \(\mathcal S_{ji}\)，则其 768 维表示为

\[
\mathbf t_{ji}=
\frac{1}{|\mathcal S_{ji}|}
\sum_{p\in\mathcal S_{ji}}\mathbf h_{jp},
\]

其中 \(\mathbf h_{jp}\) 为 BERT 最后隐藏层的子词表示。100 条文本均成功提取，没有未映射词或截断。最终文本序列按实际词数保存，不统一截断到固定长度。

### 4.2 声学特征

视频音轨首先转换为 16 kHz、单声道、16-bit PCM WAV。信号检查采用 30 ms 分析帧、\(-45\) dBFS 近静音阈值和 0.01 最小活跃帧比例。该检查只识别近静音，不等同于完整语音活动检测。

源材料有效的 80 条样本进入 COVAREP，输出 74 维帧级声学特征，帧移为 0.01 s。特征包括基频与清浊音、声门及频谱相关指标、25 维 MCEP、25 维 HMPDM 和 13 维 HMPDD。每帧均保留时间区间，用于后续词窗汇聚。

### 4.3 视觉特征

视觉分支采用 OpenFace 2.2.0，并以 `-aus -pose -gaze` 提取 49 维帧级特征：8 个视线方向或角度、6 个头姿量、17 个动作单元强度和 18 个动作单元出现标记。

当 `success=1` 且 `confidence>=0.80` 时，视觉帧才记为有效。100 条视频均完成 OpenFace 提取；视觉质量标记为 acceptable 87 条、low_valid_ratio 9 条、no_valid_face 4 条。低人脸有效率只触发警告并影响局部视觉掩码，不单独导致整条样本被自动删除。

### 4.4 特征尺度

| 模态 | 工具或模型 | 原始尺度 | 最终词级形状 |
|---|---|---|---|
| 文本 | BERT base uncased | 子词，768 维 | \((L_j,768)\) |
| 语音 | COVAREP | 10 ms 帧，74 维 | \((L_j,74)\) |
| 视觉 | OpenFace 2.2.0 | 视频帧，49 维 | \((L_j,49)\) |

其中 \(L_j\) 是第 \(j\) 条样本经规范化后的实际词数。

## 5. 自动源材料质量筛选

源材料筛选发生在 CTC 对齐之前。Whisper 模型为 `openai/whisper-base.en`，其转写与固定文本在统一规范化后计算词错误率 WER、字符错误率 CER 和词覆盖率。

设参考词数为 \(N_w\)，替换、删除和插入数分别为 \(S_w,D_w,I_w\)，则

\[
\operatorname{WER}=\frac{S_w+D_w+I_w}{N_w}.
\]

字符级指标同理定义。词覆盖率采用参考词与 ASR 词的多重集合交集：

\[
R_{word}=\frac{\sum_u\min\{n_{ref}(u),n_{asr}(u)\}}{N_w}.
\]

自动分流规则为：

- WER 不高于 0.40 且 CER 不高于 0.30：`consistent`；
- 参考文本不少于 4 词、WER 不低于 0.90、CER 不低于 0.70 且词覆盖率不高于 0.20：`high_risk`；
- 其他非空转写：`manual_review`；
- 近静音样本：`skipped_no_speech`。

这些阈值是固定工程筛查参数，不宣称为理论最优边界。自动规则按“媒体或提取失败、无有效语音、ASR 高风险、其他情况保留”的优先级确定源材料状态。

本次自动运行得到 consistent 68 条、manual_review 12 条、high_risk 18 条、skipped_no_speech 2 条。最终自动筛选保留 80 条，排除 20 条；排除原因是 audio_text_mismatch 18 条、no_speech 2 条。

## 6. 固定文本 CTC 强制对齐

对源材料有效样本，使用 `facebook/wav2vec2-base-960h` 计算帧级后验，并在固定文本约束的 CTC 状态图上执行 Viterbi 搜索。设 \(\mathcal A(y_j)\) 为折叠后等于固定发音序列 \(y_j\) 的合法路径集合，则

\[
\widehat{\boldsymbol\pi}_j=
\arg\max_{\boldsymbol\pi\in\mathcal A(y_j)}
\sum_{t=1}^{T_j}\log P(\pi_t\mid x_{jt}).
\]

这一步不是自由 ASR 解码，而是在题目固定文本约束下寻找最可能的帧路径。数字、序数和带逗号数字最多枚举 32 种发音形式，并按 token 平均对数后验选择候选。

低置信度词阈值为 0.25；样本平均置信度低于 0.50、最小置信度低于 0.10，或低置信度词比例高于 0.25 时触发复核建议。阈值只产生警告，不直接删除样本。

80 条源材料有效样本全部完成 CTC 对齐，对齐失败为 0；其中 60 条状态为 `aligned`，20 条为 `aligned_with_warning`。20 条源材料异常样本不进入对齐，状态为 `not_applicable`。因此，`invalid_source`、`alignment_failed` 和低置信度警告是三种不同状态，不能混为一谈。

## 7. 词级时间汇聚

设第 \(i\) 个词区间为 \(I_{ji}=[b_{ji},e_{ji})\)，某模态第 \(k\) 帧区间为 \(F_{jk}=[u_{jk},v_{jk})\)，二者的重叠时长定义为

\[
\omega_{jik}=\max\!\left(0,\min(e_{ji},v_{jk})-\max(b_{ji},u_{jk})\right).
\]

对与词窗有正重叠且质量有效的帧集合 \(\mathcal K_{ji}\)，使用重叠时长加权平均：

\[
\overline{\mathbf x}_{ji}=
\frac{\sum_{k\in\mathcal K_{ji}}\omega_{jik}\mathbf x_{jk}}
{\sum_{k\in\mathcal K_{ji}}\omega_{jik}}.
\]

声学帧均可参与计算；视觉帧还必须通过 OpenFace 有效性检查。若词窗中没有有效帧，则输出相应维数的零向量，并把该模态掩码设为 `False`。因此，真实零值与缺失位置必须依靠掩码区分。

## 8. 最终 PKL 与异常状态

最终文件格式版本为 2.0，顶层结构为：

```text
{
  "metadata": {...},
  "all": {
    "id": [...],
    "raw_text": [...],
    "text": [...],
    "audio": [...],
    "vision": [...],
    "text_mask": [...],
    "audio_mask": [...],
    "vision_mask": [...],
    "alignment_mask": [...],
    "lengths": [...],
    "labels": {...},
    "source_quality_status": [...],
    "alignment_status": [...],
    "model_usable": [...]
  }
}
```

正常样本的三模态形状分别为 \((L_j,768)\)、\((L_j,74)\) 和 \((L_j,49)\)。源材料异常样本仍保留联合索引、固定文本、标签和长度；音频、视觉特征按同样词数保存为零矩阵，音频、视觉和对齐掩码均为 `False`，时间区间及帧范围使用无效标记。对齐失败样本也会保留索引，但 `model_usable=False`；本次最终结果中此类样本为 0。

完整字段、数据类型和约束见 `problem1/docs/data_format.md`。仓库只保留结构示例、摘要和校验报告，不保存完整大型 PKL。

## 9. 自动主结果

自动版是本文采用的正式结果：

| 指标 | 结果 |
|---|---:|
| 样本总数 | 100 |
| 可用样本 | 80 |
| 无效源样本 | 20 |
| 源材料有效但对齐不可用 | 0 |
| 最终总词数 | 1931 |
| 音频有效词位置 | 1640 |
| 视觉有效词位置 | 1610 |
| Schema 错误 | 0 |
| Schema 警告 | 0 |

80 条可建模样本共包含 1640 个词位。音频有效词位为 1640，覆盖率为 100%；视觉有效词位为 1610，覆盖率约为 98.17%。7 条可用样本存在局部视觉缺失，合计 30 个词位；这些位置由视觉掩码显式表示，不需要删除整条样本。

审计阶段按原始空白切分得到 1932 词，最终 PKL 为 1931 词。两者属于不同口径；正式结果以清理后的 `spoken_text` 和 PKL `lengths` 为准。

## 10. 人工辅助对照

人工辅助版只用于评估自动规则对边界样本的敏感性：

| 指标 | 自动主流程 | 人工辅助对照 |
|---|---:|---:|
| 总样本 | 100 | 100 |
| 可用样本 | 80 | 80 |
| 无效源样本 | 20 | 20 |
| 对齐不可用样本 | 0 | 0 |
| 总词数 | 1931 | 1931 |
| 音频有效词位置 | 1640 | 1636 |
| 视觉有效词位置 | 1610 | 1609 |
| Schema 错误/警告 | 0/0 | 0/0 |

人工辅助版的异常原因是 audio_text_mismatch 15 条、language_mismatch 3 条、no_speech 2 条。两种模式共同保留 79 条、共同排除 19 条，另有 2 条发生相反方向的变化，最终决定一致 98/100，Cohen's \(\kappa=0.9375\)。该指标表示两种判定方式的一致程度，不是自动筛选准确率，人工判断也不被视为绝对真值。

仓库中的 `problem1/reviews/templates/*.csv` 只有表头，不包含历史人工结论。人工复核不是自动主流程的运行条件。

## 11. 验证与复现

从仓库根目录进入 `problem1` 后，可执行轻量验证：

```powershell
python src/problem1_pipeline.py --test
python src/problem1_pipeline.py --mode automatic --stage all --dry-run
```

完整单元测试共 142 项，其中 141 项通过、0 项失败，1 项因目标仓库未包含真实数据而跳过。`--dry-run` 只解析配置并列出阶段，不运行 BERT、Whisper、OpenFace、COVAREP 或 CTC。

本地已有完整 PKL 时，执行：

```powershell
python src/problem1/schema.py outputs/problem1_features_all100.pkl --expected-count 100
```

只有返回码为 0、`ok=true` 且错误列表为空时才视为通过。自动版与人工辅助版的已归档结果均为 0 错误、0 警告。

完整流程入口为：

```powershell
# 自动主流程
python src/problem1_pipeline.py --mode automatic --stage all `
  --local-config configs/problem1.local.yaml

# 可选人工辅助对照
python src/problem1_pipeline.py --mode human-assisted --stage all `
  --local-config configs/problem1.local.yaml
```

公共参数位于 `problem1/configs/problem1.yaml`；真实工具路径只写入未跟踪的 `problem1/configs/problem1.local.yaml`。FFmpeg/ffprobe、OpenFace 2.2.0、MATLAB、COVAREP 和模型缓存需要在本机准备，不随仓库分发。

## 12. 局限性

1. Whisper 一致性筛查依赖编辑距离和词覆盖率，自动规则不能稳定区分外语语音与一般音频文本不匹配；
2. ASR 与 CTC 阈值属于固定工程参数，尚未通过独立验证集证明为统计最优；
3. CTC 词置信度适合相对筛查，但不是经过校准的正确概率；
4. 最终元数据没有固定 COVAREP 的具体提交版本，严格复现仍需补充版本或源码哈希；
5. ffprobe 可解析只能验证容器和媒体流结构，不能替代逐帧完整解码测试；
6. 本问验证的是特征构建、覆盖、对齐和结构约束，没有训练情感预测模型，不能据此推断后续预测性能。

## 13. 实验结论

本项目完成了从 100 条原始视频到词级三模态变长序列的处理闭环。方法以题目固定文本为语义锚点，使用 BERT、COVAREP 和 OpenFace 分别构造 768、74 和 49 维特征，通过固定文本 CTC 得到词区间，再用时间重叠加权把帧级声学和视觉特征汇聚到词级。自动质量流程识别出 80 条可建模样本和 20 条无效源样本；全部有效源样本均完成对齐，没有把源材料异常误记为对齐失败。最终自动版包含 1931 个词位、1640 个音频有效词位和 1610 个视觉有效词位，并通过 Schema 校验，错误和警告均为 0。
