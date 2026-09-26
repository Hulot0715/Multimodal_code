# 问题一多模态特征文件格式

## 1 设计目标

最终文件 `problem1_features_all100.pkl` 用于保存附件1全部100条样本的文本、语音和视觉特征。文件参考赛题附件2的字段集中存储方式，同一索引位置的字段共同描述同一条样本，读取形式为：

```python
data["all"][field_name][j]
```

与附件2不同，本文件不把序列统一截断或填充到50个位置。每条样本按照实际词数保存，因此 `text`、`audio`、`vision` 等时序字段是长度为100的Python列表，列表中的每个元素是可变长度NumPy数组。

文件必须保留全部100条样本。源材料异常只影响 `model_usable`、对齐状态和模态掩码，不得从文件中删除样本或修改题目给定标签。

## 2 顶层结构

```python
data = {
    "metadata": {...},
    "all": {...}
}
```

`metadata`记录格式版本、样本数量、特征维度、特征提取工具和缺失值规则。`all`按字段集中保存100条样本。

附件1没有训练、验证和测试划分，因此不人为建立 `train`、`valid`、`test`，统一使用 `all`。

## 3 metadata字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `format_version` | `str` | 当前固定为`2.0` |
| `sample_count` | `int` | 必须为100 |
| `valid_sample_count` | `int` | `model_usable=True`的样本数 |
| `invalid_source_sample_count` | `int` | 源材料异常样本数 |
| `alignment_unusable_sample_count` | `int` | 源材料有效但对齐失败或待重对齐的样本数 |
| `alignment_level` | `str` | 固定为`word` |
| `padding_rule` | `str` | 固定为`none_variable_length` |
| `missing_feature_rule` | `str` | 固定为`zero_vector_with_explicit_mask` |
| `invalid_interval_value` | `float` | 固定为`-1.0` |
| `feature_dims` | `dict` | 文本768维、语音74维、视觉49维 |
| `label_mapping` | `dict` | Negative=0、Neutral=1、Positive=2 |
| `extractors` | `dict` | BERT、COVAREP、OpenFace和CTC模型信息 |
| `feature_names` | `dict` | 语音和视觉各维特征名称 |

## 4 附件2同名字段

以下字段沿用附件2的字段名和含义。

| 字段 | 长度或形状 | 类型 | 说明 |
|---|---:|---|---|
| `id` | 100 | `list[str]` | `video_id$_$clip_id` |
| `raw_text` | 100 | `list[str]` | Excel原始英文转写 |
| `text` | 100个`(L_j,768)` | `list[np.ndarray]` | BERT词级上下文特征 |
| `audio` | 100个`(L_j,74)` | `list[np.ndarray]` | COVAREP词级特征 |
| `vision` | 100个`(L_j,49)` | `list[np.ndarray]` | OpenFace词级特征 |
| `annotations` | 100 | `list[str]` | Negative、Neutral或Positive |
| `classification_labels` | `(100,)` | `int64 ndarray` | 负向0、中性1、正向2 |
| `regression_labels` | `(100,)` | `float32 ndarray` | 题目给定连续标签，范围[-3,3] |

这里的 `L_j` 是第 `j` 条样本的实际词数，不同样本可以不同。

正式文件不保存附件2中的 `text_bert`。本项目已经保存编码后的768维 `text`，BERT输入ID、注意力掩码和子词级中间结果仅保留在缓存中。

## 5 文本来源字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `raw_text` | `list[str]` | Excel给定的原始转写，作为固定文本模态和标签对应依据 |
| `spoken_text` | `list[str]` | 仅对`raw_text`作CTC兼容的大小写、标点和空白规范化后得到的文本 |
| `words` | `list[list[str]]` | 从`spoken_text`得到的词序列，也是三模态共同的词级位置 |

`spoken_text`不得由ASR识别文本替换。ASR文本只用于检查音频是否与题目给定文本一致，不作为BERT输入，也不改变题目给定文本。

## 6 可变长度和掩码字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `lengths` | `int32 ndarray` | 每条样本的公共词级位置数 |
| `text_mask` | `list[bool ndarray]` | 文本有效位置 |
| `audio_mask` | `list[bool ndarray]` | 语音有效位置 |
| `vision_mask` | `list[bool ndarray]` | 视觉有效位置 |
| `alignment_mask` | `list[bool ndarray]` | 词级时间对齐是否有效 |
| `text_valid_lengths` | `int32 ndarray` | `text_mask`中True的数量 |
| `audio_valid_lengths` | `int32 ndarray` | `audio_mask`中True的数量 |
| `vision_valid_lengths` | `int32 ndarray` | `vision_mask`中True的数量 |

所有被掩码的位置必须使用零向量。零向量必须与布尔掩码同时保存，不能仅依靠数值是否为零判断模态是否缺失。

## 7 时间和原始帧对应字段

| 字段 | 单样本形状 | 类型 | 说明 |
|---|---:|---|---|
| `words` | 长度`L_j` | `list[str]` | 用于BERT和CTC的词序列 |
| `word_intervals_audio` | `(L_j,2)` | `float64 ndarray` | 相对提取音频起点的词区间 |
| `word_intervals_video` | `(L_j,2)` | `float64 ndarray` | 相对视频容器起点的词区间 |
| `audio_frame_ranges` | `(L_j,2)` | `int32 ndarray` | COVAREP帧起止索引，左闭右开 |
| `vision_frame_ranges` | `(L_j,2)` | `int32 ndarray` | OpenFace原始帧编号范围，左闭右开 |
| `alignment_confidence` | `(L_j,)` | `float32 ndarray` | CTC词级相对置信度 |

正常对齐位置满足：

```text
0 <= start < end <= duration_seconds
```

无法对齐的位置统一使用：

```python
word_intervals_audio[k] = [-1.0, -1.0]
word_intervals_video[k] = [-1.0, -1.0]
audio_frame_ranges[k] = [-1, -1]
vision_frame_ranges[k] = [-1, -1]
alignment_confidence[k] = 0.0
alignment_mask[k] = False
```

不使用 `[0,0]` 表示无效区间，以免与视频起点附近的真实时间混淆。

## 8 原始素材对应字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `video_id` | `list[str]` | 视频标识 |
| `clip_id` | `list[str]` | 片段标识 |
| `video_path` | `list[str]` | 项目根目录相对路径，统一使用`/` |
| `audio_path` | `list[str]` | 16 kHz单声道音频相对路径 |
| `duration_seconds` | `float64 ndarray` | 原始样本有效时长 |

文件中禁止保存用户目录、盘符或其他计算机特有的绝对路径。

## 9 质量和人工复核字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `source_quality_status` | `list[str]` | `valid`或`invalid_source` |
| `source_quality_reason` | `list[str]` | 空字符串或固定异常代码 |
| `source_auto_decision` | `list[str]` | 自动质量门控的`keep`或`exclude` |
| `source_auto_reason` | `list[str]` | 自动排除原因；自动保留时为空 |
| `source_review_required` | `bool ndarray` | 是否由自动规则触发源材料复核 |
| `source_review_status` | `list[str]` | `not_required/not_used/not_provided/completed` |
| `source_review_decision` | `list[str]` | `not_reviewed/keep/exclude` |
| `source_final_decision` | `list[str]` | 合并自动规则和可选反馈后的结论 |
| `source_decision_source` | `list[str]` | 自动规则、自动回退、人工确认或人工修正 |
| `alignment_status` | `list[str]` | 简化状态：`aligned/not_aligned/not_applicable` |
| `alignment_auto_status` | `list[str]` | CTC自动结果及低置信度警告 |
| `alignment_review_required` | `bool ndarray` | 是否触发对齐复核 |
| `alignment_review_status` | `list[str]` | `not_required/not_used/not_provided/completed` |
| `alignment_review_decision` | `list[str]` | `not_reviewed/accept/exclude/realign` |
| `alignment_final_status` | `list[str]` | 合并自动规则和可选反馈后的对齐状态 |
| `alignment_decision_source` | `list[str]` | 自动规则、自动回退、人工确认或人工修正 |
| `model_usable` | `bool ndarray` | 是否允许进入后续建模 |

异常原因限定为：

```text
audio_text_mismatch
language_mismatch
no_speech
missing_face
media_decode_failed
```

复核模式包括：

- `automatic`：忽略人工反馈，完全使用自动规则；
- `optional`：有反馈时采用，缺失时回退自动规则；
- `required`：所有触发项必须完成复核，否则不封装正式文件。

人工复核文件采用窄表，不重复保存自动检测指标。每个待复核样本占一行：

```text
source_auto_pass.csv / source_auto_fail.csv:
video_id,clip_id,human_decision,human_reason

alignment_review.csv:
video_id,clip_id,human_decision
```

前两列是题目 `label-100.xlsx` 的联合索引，样本顺序与题目原表一致。程序
使用 `video_id` 与 `clip_id` 构造内部主键，并在需要显示文本、标签或情感
类别时回查源文件，不在人工复核表中复制这些内容。旧版包含 `sample_id` 的
复核表仍可读取。
两张源材料表分别保存自动通过和自动不通过样本，但人工列规则完全相同。
`human_decision` 只允许 `keep/exclude`；选择 `exclude` 时，
`human_reason` 必须填写上面的固定异常代码之一。选择 `keep` 时该列留空。
人工列全部留空是合法状态，此时采用自动判断。自动通过样本也允许人工改为
`exclude`，自动不通过样本也允许人工改为`keep`。程序重新生成表格时保留
已经填写的人工列。
对齐的 `human_decision` 只允许 `accept/exclude/realign`。自动指标及触发原因
保留在程序生成的完整质量报告中，不要求人工复核表再次携带。

### 9.1 自动源材料筛选规则

按下列优先级执行：

1. 媒体或特征提取失败：自动排除，原因记为`media_decode_failed`；
2. 近静音或无有效语音：自动排除，原因记为`no_speech`；
3. ASR与固定文本高度不一致：自动排除，原因记为`audio_text_mismatch`；
4. ASR处于边界区间：自动保留，同时建议人工复核；
5. OpenFace有效比例低或无有效人脸：自动保留并触发复核，只对缺失视觉位置置零和mask，不凭人脸置信度单独删除样本；
6. 其他通过检查的样本自动保留。

自动模式无法可靠区分外语内容和一般音频文本不匹配，因此统一先记为`audio_text_mismatch`；人工复核可将原因细化为`language_mismatch`。

### 9.2 自动对齐筛选规则

- CTC成功且未触发阈值：`aligned`；
- CTC成功但触发低置信度阈值：`aligned_with_warning`，自动模式仍可使用；
- CTC失败：`alignment_failed`，不可用于建模；
- 人工`accept`把警告样本确认为`aligned`；
- 人工`realign`标记为`realign_required`，完成重对齐前不可用于建模；
- 人工`exclude`标记为`alignment_failed`。

### 9.3 对齐前源材料清单

完成阶段1、3、4、5后，统一程序生成
`outputs/problem1_source_manifest.csv`。它按照题目标签表的100条原始顺序
保存，只包含联合索引、音频/ASR/视觉检查状态、源材料自动判断、可选人工
分类和源材料最终结论。该文件不读取阶段9的CTC结果，是步骤8和步骤9选择
可处理样本的唯一质量入口：

```text
video_id,clip_id,...,source_final_decision,source_final_reason,source_decision_source
```

### 9.4 对齐后质量总账

CTC完成后，统一程序生成 `outputs/problem1_quality_manifest.csv`。该文件继承
对齐前源材料清单的结论，再追加对齐自动状态、可选人工分类和最终可建模
状态。每个样本占一行，不复制原始文本：

```text
video_id,clip_id,...,source_final_decision,...,alignment_final_status,...,model_usable
```

两个清单中的源材料结论必须逐样本完全一致；最终总账不能反向作为源材料
筛选或CTC输入选择的依据，以避免处理流程发生循环依赖。

程序使用 `video_id` 与 `clip_id` 回查标签表和各阶段特征文件。质量总账由阶段
1、3、4、5、9的原始清单重新计算，不直接继承旧版阶段六表中的自由文本意见。
只有 `source_final_decision=keep` 且最终对齐可用的样本，`model_usable` 才为
`True`。源材料排除的样本统一将对齐状态记为 `not_applicable`。

## 10 正常样本规则

正常样本满足：

```python
source_quality_status[j] == "valid"
alignment_status[j] == "aligned"
model_usable[j] is True
alignment_mask[j].all()
text[j].shape == (lengths[j], 768)
audio[j].shape == (lengths[j], 74)
vision[j].shape == (lengths[j], 49)
```

允许正常样本存在局部视觉缺失。该位置的视觉向量为零，同时 `vision_mask=False`，但不影响整个样本的 `model_usable`。

## 11 源材料异常样本规则

源材料异常样本仍保留相同字段和词级长度：

```python
source_quality_status[j] == "invalid_source"
alignment_status[j] == "not_applicable"
model_usable[j] is False

text_mask[j].all()
not audio_mask[j].any()
not vision_mask[j].any()
not alignment_mask[j].any()

audio[j] == 0
vision[j] == 0
```

异常样本的原始帧级COVAREP和OpenFace结果保留在缓存文件中，不在主接口中伪造词级对应。

## 12 读取示例

```python
import pickle

with open("outputs/problem1_features_all100.pkl", "rb") as handle:
    data = pickle.load(handle)

group = data["all"]
for j, sample_id in enumerate(group["id"]):
    text = group["text"][j]
    audio = group["audio"][j]
    vision = group["vision"][j]
    usable = bool(group["model_usable"][j])

    assert text.shape[0] == group["lengths"][j]
    assert audio.shape[0] == group["lengths"][j]
    assert vision.shape[0] == group["lengths"][j]

    print(sample_id, text.shape, audio.shape, vision.shape, usable)
```

## 13 版本兼容规则

读取程序必须先检查 `metadata["format_version"]`。同一主版本内允许增加可选审计字段，不允许改变已有字段的含义、数据类型或索引对应关系。改变核心接口时必须提升主版本号。
