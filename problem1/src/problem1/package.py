"""把阶段结果封装为题目风格的100条多模态特征PKL。"""

from __future__ import annotations

import csv
import json
import math
import os
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping

import numpy as np

from .config import PipelineConfig
from .manifest import ManifestDataError, _read_indexed_csv, _read_label_index
from .schema import (
    FEATURE_DIMS,
    FORMAT_VERSION,
    INVALID_INTERVAL_VALUE,
    LABEL_MAPPING,
    SafeNumpyUnpickler,
    ValidationReport,
    load_feature_package,
    validate_feature_package,
)


class PackagingError(ValueError):
    """阶段文件无法一致地封装为最终接口。"""


@dataclass(frozen=True)
class PackageResult:
    payload: dict[str, Any]
    inventory_rows: list[dict[str, Any]]
    validation: ValidationReport
    summary: dict[str, Any]


INVENTORY_FIELDS = [
    "N",
    "video_id",
    "clip_id",
    "word_count",
    "label",
    "annotation",
    "source_quality_status",
    "source_quality_reason",
    "alignment_status",
    "model_usable",
    "audio_valid_word_count",
    "vision_valid_word_count",
    "video_path",
    "audio_path",
]


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _sample_id(video_id: Any, clip_id: Any) -> str:
    left, right = _clean(video_id), _clean(clip_id)
    if not left or not right:
        raise PackagingError("video_id或clip_id为空")
    return f"{left}$_${right}"


def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = _clean(value).lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise PackagingError(f"{field_name}不是合法布尔值：{value!r}")


def _finite_float(value: Any, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PackagingError(f"{field_name}不是合法数值：{value!r}") from exc
    if not math.isfinite(number):
        raise PackagingError(f"{field_name}不是有限数值")
    return number


def _portable_path(value: Any, field_name: str) -> str:
    text = _clean(value)
    if (
        not text
        or "\\" in text
        or Path(text).is_absolute()
        or PureWindowsPath(text).is_absolute()
        or ".." in Path(text).parts
    ):
        raise PackagingError(f"{field_name}必须是使用/的项目相对路径：{text!r}")
    return Path(text).as_posix()


def _load_stage_pickle(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PackagingError(f"阶段PKL不存在：{path}")
    try:
        with path.open("rb") as handle:
            payload = SafeNumpyUnpickler(handle).load()
    except (OSError, pickle.UnpicklingError) as exc:
        raise PackagingError(f"无法安全读取阶段PKL {path.name}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("samples"), dict):
        raise PackagingError(f"阶段PKL必须包含samples字典：{path.name}")
    return payload


def _require_key_set(name: str, actual: set[str], expected: set[str]) -> None:
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise PackagingError(
            f"{name}索引不一致：缺失{len(missing)}条，多余{len(extra)}条"
        )


def _matrix(value: Any, shape: tuple[int, ...], field_name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise PackagingError(
            f"{field_name}应为shape={shape}的有限数值数组，实际为{array.shape}"
        )
    return np.ascontiguousarray(array, dtype=np.float32)


def _vector_bool(value: Any, length: int, field_name: str) -> np.ndarray:
    array = np.asarray(value, dtype=bool)
    if array.shape != (length,):
        raise PackagingError(f"{field_name}应为长度{length}的布尔数组")
    return np.ascontiguousarray(array, dtype=bool)


def frame_intervals_from_timestamps(timestamps: Any) -> np.ndarray:
    """把帧中心时间转换为连续的左闭右开近似帧区间。"""
    times = np.asarray(timestamps, dtype=np.float64)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(times < 0.0):
        raise PackagingError("视觉时间戳必须是一维非负有限数组")
    if times.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if times.size == 1:
        half = 1.0 / 60.0
        return np.asarray([[max(0.0, times[0] - half), times[0] + half]])
    differences = np.diff(times)
    if np.any(differences <= 0.0):
        raise PackagingError("视觉时间戳必须严格递增")
    midpoints = (times[:-1] + times[1:]) / 2.0
    starts = np.concatenate(([max(0.0, times[0] - differences[0] / 2.0)], midpoints))
    ends = np.concatenate((midpoints, [times[-1] + differences[-1] / 2.0]))
    return np.column_stack((starts, ends)).astype(np.float64, copy=False)


def overlapping_frame_ranges(
    frame_intervals: Any,
    word_intervals: Any,
    *,
    valid_mask: Any | None = None,
    frame_indices: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """返回每个词实际参与汇聚的帧范围及是否存在有效帧。"""
    frames = np.asarray(frame_intervals, dtype=np.float64)
    words = np.asarray(word_intervals, dtype=np.float64)
    if frames.ndim != 2 or frames.shape[1:] != (2,):
        raise PackagingError("帧时间区间必须为(F,2)")
    if words.ndim != 2 or words.shape[1:] != (2,):
        raise PackagingError("词时间区间必须为(L,2)")
    if not np.isfinite(frames).all() or not np.isfinite(words).all():
        raise PackagingError("帧或词时间区间包含非有限值")
    if np.any(frames[:, 1] <= frames[:, 0]) or np.any(words[:, 1] <= words[:, 0]):
        raise PackagingError("帧或词时间区间无效")

    valid = (
        np.ones(frames.shape[0], dtype=bool)
        if valid_mask is None
        else np.asarray(valid_mask, dtype=bool)
    )
    if valid.shape != (frames.shape[0],):
        raise PackagingError("有效帧掩码长度与帧数不一致")
    indices = (
        np.arange(frames.shape[0], dtype=np.int64)
        if frame_indices is None
        else np.asarray(frame_indices, dtype=np.int64)
    )
    if indices.shape != (frames.shape[0],):
        raise PackagingError("原始帧索引长度与帧数不一致")

    ranges = np.full((words.shape[0], 2), -1, dtype=np.int32)
    covered = np.zeros(words.shape[0], dtype=bool)
    for position, (start, end) in enumerate(words):
        overlap = np.minimum(frames[:, 1], end) - np.maximum(frames[:, 0], start)
        selected = (overlap > 0.0) & valid
        if not np.any(selected):
            continue
        selected_indices = indices[selected]
        lower = int(selected_indices.min())
        upper = int(selected_indices.max()) + 1
        if lower < np.iinfo(np.int32).min or upper > np.iinfo(np.int32).max:
            raise PackagingError("帧索引超出int32范围")
        ranges[position] = (lower, upper)
        covered[position] = True
    return ranges, covered


def _normalise_annotation(value: Any) -> str:
    annotation = _clean(value).capitalize()
    if annotation not in LABEL_MAPPING:
        raise PackagingError(f"annotation取值无效：{value!r}")
    return annotation


def _quality_index(rows: list[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for source in rows:
        row = dict(source)
        sample_id = _sample_id(row.get("video_id"), row.get("clip_id"))
        if sample_id in result:
            raise PackagingError(f"质量总账存在重复样本：{sample_id}")
        result[sample_id] = row
    return result


def _read_quality_manifest(path: Path) -> list[dict[str, str]]:
    required = {
        "video_id",
        "clip_id",
        "source_auto_decision",
        "source_auto_reason",
        "source_review_required",
        "source_review_status",
        "source_review_decision",
        "source_final_decision",
        "source_final_reason",
        "source_decision_source",
        "alignment_auto_status",
        "alignment_review_required",
        "alignment_review_status",
        "alignment_review_decision",
        "alignment_final_status",
        "alignment_decision_source",
        "model_usable",
    }
    if not path.is_file():
        raise PackagingError(f"质量总账不存在：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise PackagingError(f"质量总账缺少字段：{sorted(missing)}")
        return [
            {key: _clean(value) for key, value in row.items() if key is not None}
            for row in reader
        ]


def _invalid_modalities(length: int) -> dict[str, np.ndarray]:
    return {
        "audio": np.zeros((length, FEATURE_DIMS["audio"]), dtype=np.float32),
        "vision": np.zeros((length, FEATURE_DIMS["vision"]), dtype=np.float32),
        "audio_mask": np.zeros(length, dtype=bool),
        "vision_mask": np.zeros(length, dtype=bool),
        "alignment_mask": np.zeros(length, dtype=bool),
        "word_intervals_audio": np.full(
            (length, 2), INVALID_INTERVAL_VALUE, dtype=np.float64
        ),
        "word_intervals_video": np.full(
            (length, 2), INVALID_INTERVAL_VALUE, dtype=np.float64
        ),
        "audio_frame_ranges": np.full((length, 2), -1, dtype=np.int32),
        "vision_frame_ranges": np.full((length, 2), -1, dtype=np.int32),
        "alignment_confidence": np.zeros(length, dtype=np.float32),
    }


def assemble_final_package(
    *,
    label_rows: list[Mapping[str, Any]],
    quality_rows: list[Mapping[str, Any]],
    audit_rows: Mapping[str, Mapping[str, Any]],
    audio_inventory_rows: Mapping[str, Mapping[str, Any]],
    text_payload: Mapping[str, Any],
    aligned_payload: Mapping[str, Any],
    audio_frame_payload: Mapping[str, Any],
    vision_frame_payload: Mapping[str, Any],
    expected_sample_count: int,
    text_model_name: str,
    alignment_model_name: str,
    openface_version: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """在内存中合并100条索引、标签、质量决策和三模态特征。"""
    label_ids = [str(row["sample_id"]) for row in label_rows]
    if len(label_ids) != expected_sample_count or len(set(label_ids)) != len(label_ids):
        raise PackagingError(
            f"标签样本应为{expected_sample_count}条且不得重复，实际为{len(label_ids)}条"
        )
    expected_ids = set(label_ids)
    quality = _quality_index(quality_rows)
    _require_key_set("质量总账", set(quality), expected_ids)
    _require_key_set("审计清单", set(audit_rows), expected_ids)
    _require_key_set("音频清单", set(audio_inventory_rows), expected_ids)

    text_samples = text_payload.get("samples")
    aligned_samples = aligned_payload.get("samples")
    audio_frames = audio_frame_payload.get("samples")
    vision_frames = vision_frame_payload.get("samples")
    for name, value in (
        ("文本特征", text_samples),
        ("已对齐特征", aligned_samples),
        ("声学帧特征", audio_frames),
        ("视觉帧特征", vision_frames),
    ):
        if not isinstance(value, Mapping):
            raise PackagingError(f"{name}PKL缺少samples字典")
    _require_key_set("文本特征", set(text_samples), expected_ids)

    usable_ids = {
        sample_id
        for sample_id, row in quality.items()
        if _parse_bool(row.get("model_usable"), f"{sample_id}.model_usable")
    }
    _require_key_set("已对齐特征", set(aligned_samples), usable_ids)
    missing_audio = usable_ids - set(audio_frames)
    missing_vision = usable_ids - set(vision_frames)
    if missing_audio or missing_vision:
        raise PackagingError(
            f"可建模样本缺少帧级缓存：audio={len(missing_audio)}，vision={len(missing_vision)}"
        )

    list_fields = [
        "id", "raw_text", "spoken_text", "text", "audio", "vision",
        "annotations", "text_mask", "audio_mask", "vision_mask",
        "alignment_mask", "words", "word_intervals_audio",
        "word_intervals_video", "audio_frame_ranges", "vision_frame_ranges",
        "alignment_confidence", "video_id", "clip_id", "video_path",
        "audio_path", "source_quality_status", "source_quality_reason",
        "source_auto_decision", "source_auto_reason", "source_review_status",
        "source_review_decision", "source_final_decision",
        "source_decision_source", "alignment_status", "alignment_auto_status",
        "alignment_review_status", "alignment_review_decision",
        "alignment_final_status", "alignment_decision_source",
    ]
    group: dict[str, Any] = {field: [] for field in list_fields}
    vector_values: dict[str, list[Any]] = {
        "classification_labels": [], "regression_labels": [], "lengths": [],
        "text_valid_lengths": [], "audio_valid_lengths": [],
        "vision_valid_lengths": [], "duration_seconds": [], "model_usable": [],
        "source_review_required": [], "alignment_review_required": [],
    }
    inventory: list[dict[str, Any]] = []

    for sequence_number, label_row in enumerate(label_rows, start=1):
        sample_id = str(label_row["sample_id"])
        video_id = _clean(label_row.get("video_id"))
        clip_id = _clean(label_row.get("clip_id"))
        if sample_id != _sample_id(video_id, clip_id):
            raise PackagingError(f"{sample_id}: 标签联合索引不一致")
        raw_text = _clean(label_row.get("text"))
        if not raw_text:
            raise PackagingError(f"{sample_id}: 原始文本为空")
        label = _finite_float(label_row.get("label"), f"{sample_id}.label")
        if not -3.0 <= label <= 3.0:
            raise PackagingError(f"{sample_id}: label超出[-3,3]")
        annotation = _normalise_annotation(label_row.get("annotation"))
        expected_annotation = (
            "Positive" if label > 0.0 else "Negative" if label < 0.0 else "Neutral"
        )
        if annotation != expected_annotation:
            raise PackagingError(f"{sample_id}: annotation与label符号不一致")

        quality_row = quality[sample_id]
        source_final = _clean(quality_row.get("source_final_decision")).lower()
        source_reason = _clean(quality_row.get("source_final_reason")).lower()
        model_usable = _parse_bool(
            quality_row.get("model_usable"), f"{sample_id}.model_usable"
        )
        if source_final not in {"keep", "exclude"}:
            raise PackagingError(f"{sample_id}: source_final_decision无效")
        if source_final == "exclude" and (not source_reason or model_usable):
            raise PackagingError(f"{sample_id}: 源材料排除状态不一致")
        if source_final == "keep" and source_reason:
            raise PackagingError(f"{sample_id}: 源材料保留样本不能填写异常原因")

        text_sample = text_samples[sample_id]
        text_raw = _clean(text_sample.get("raw_text", raw_text))
        if text_raw != raw_text:
            raise PackagingError(f"{sample_id}: BERT原始文本与标签表不一致")
        spoken_text = _clean(text_sample.get("spoken_text", text_sample.get("text")))
        words = list(text_sample.get("words", []))
        if not spoken_text or not words or any(not isinstance(word, str) or not word for word in words):
            raise PackagingError(f"{sample_id}: BERT口语文本或词序列无效")
        length = len(words)
        text = _matrix(
            text_sample.get("word_features"),
            (length, FEATURE_DIMS["text"]),
            f"{sample_id}.text",
        )

        if model_usable:
            aligned = aligned_samples[sample_id]
            if (
                _clean(aligned.get("raw_text")) != raw_text
                or _clean(aligned.get("spoken_text")) != spoken_text
                or list(aligned.get("words", [])) != words
            ):
                raise PackagingError(f"{sample_id}: 步骤10与步骤7文本索引不一致")
            # 步骤10中的text只是当时用于对齐的冗余副本。步骤7按100条重新运行后，
            # 批次填充长度变化可能造成CPU浮点末位差异，因此这里只验证形状和有限性；
            # 最终文件始终采用当前步骤7的text。跨阶段对应关系由原文、口语文本和
            # 完整词序列严格保证。
            _matrix(
                aligned.get("text"), (length, FEATURE_DIMS["text"]),
                f"{sample_id}.aligned_text",
            )
            audio = _matrix(
                aligned.get("audio"), (length, FEATURE_DIMS["audio"]),
                f"{sample_id}.audio",
            )
            vision = _matrix(
                aligned.get("vision"), (length, FEATURE_DIMS["vision"]),
                f"{sample_id}.vision",
            )
            audio_mask = _vector_bool(aligned.get("audio_mask"), length, f"{sample_id}.audio_mask")
            vision_mask = _vector_bool(aligned.get("vision_mask"), length, f"{sample_id}.vision_mask")
            word_audio = np.asarray(aligned.get("word_intervals_audio"), dtype=np.float64)
            word_video = np.asarray(aligned.get("word_intervals_video"), dtype=np.float64)
            confidence = np.asarray(aligned.get("alignment_confidence"), dtype=np.float32)
            if word_audio.shape != (length, 2) or word_video.shape != (length, 2):
                raise PackagingError(f"{sample_id}: 词时间区间形状无效")
            if confidence.shape != (length,) or not np.isfinite(confidence).all():
                raise PackagingError(f"{sample_id}: 对齐置信度无效")

            audio_source = audio_frames[sample_id]
            audio_intervals = np.asarray(audio_source.get("intervals"), dtype=np.float64)
            audio_ranges, derived_audio_mask = overlapping_frame_ranges(
                audio_intervals, word_audio
            )
            if not np.array_equal(derived_audio_mask, audio_mask):
                raise PackagingError(f"{sample_id}: COVAREP帧范围与步骤10音频mask不一致")

            vision_source = vision_frames[sample_id]
            vision_intervals = frame_intervals_from_timestamps(
                vision_source.get("timestamps")
            )
            vision_ranges, derived_vision_mask = overlapping_frame_ranges(
                vision_intervals,
                word_video,
                valid_mask=vision_source.get("valid_mask"),
                frame_indices=vision_source.get("frame_indices"),
            )
            if not np.array_equal(derived_vision_mask, vision_mask):
                raise PackagingError(f"{sample_id}: OpenFace帧范围与步骤10视觉mask不一致")
            alignment_mask = np.ones(length, dtype=bool)
            modality_values = {
                "audio": audio,
                "vision": vision,
                "audio_mask": audio_mask,
                "vision_mask": vision_mask,
                "alignment_mask": alignment_mask,
                "word_intervals_audio": np.ascontiguousarray(word_audio, dtype=np.float64),
                "word_intervals_video": np.ascontiguousarray(word_video, dtype=np.float64),
                "audio_frame_ranges": audio_ranges,
                "vision_frame_ranges": vision_ranges,
                "alignment_confidence": np.ascontiguousarray(confidence, dtype=np.float32),
            }
        else:
            modality_values = _invalid_modalities(length)

        audit = audit_rows[sample_id]
        audio_inventory = audio_inventory_rows[sample_id]
        video_path = _portable_path(audit.get("video_path"), f"{sample_id}.video_path")
        audio_path = _portable_path(audio_inventory.get("audio_path"), f"{sample_id}.audio_path")
        duration = _finite_float(audit.get("duration_seconds"), f"{sample_id}.duration_seconds")
        if duration <= 0.0:
            raise PackagingError(f"{sample_id}: duration_seconds必须为正数")

        alignment_final = _clean(quality_row.get("alignment_final_status")).lower()
        if source_final == "exclude":
            alignment_status = "not_applicable"
        elif model_usable:
            alignment_status = "aligned"
        else:
            alignment_status = "not_aligned"
        quality_status = "valid" if source_final == "keep" else "invalid_source"

        group["id"].append(sample_id)
        group["raw_text"].append(raw_text)
        group["spoken_text"].append(spoken_text)
        group["text"].append(text)
        group["audio"].append(modality_values["audio"])
        group["vision"].append(modality_values["vision"])
        group["annotations"].append(annotation)
        group["text_mask"].append(np.ones(length, dtype=bool))
        group["audio_mask"].append(modality_values["audio_mask"])
        group["vision_mask"].append(modality_values["vision_mask"])
        group["alignment_mask"].append(modality_values["alignment_mask"])
        group["words"].append(words)
        for field in (
            "word_intervals_audio", "word_intervals_video", "audio_frame_ranges",
            "vision_frame_ranges", "alignment_confidence",
        ):
            group[field].append(modality_values[field])
        group["video_id"].append(video_id)
        group["clip_id"].append(clip_id)
        group["video_path"].append(video_path)
        group["audio_path"].append(audio_path)
        group["source_quality_status"].append(quality_status)
        group["source_quality_reason"].append(source_reason)
        for field in (
            "source_auto_decision", "source_auto_reason", "source_review_status",
            "source_review_decision", "source_final_decision", "source_decision_source",
            "alignment_auto_status", "alignment_review_status",
            "alignment_review_decision", "alignment_final_status",
            "alignment_decision_source",
        ):
            group[field].append(_clean(quality_row.get(field)).lower())
        group["alignment_status"].append(alignment_status)

        vector_values["classification_labels"].append(LABEL_MAPPING[annotation])
        vector_values["regression_labels"].append(label)
        vector_values["lengths"].append(length)
        vector_values["text_valid_lengths"].append(length)
        vector_values["audio_valid_lengths"].append(int(modality_values["audio_mask"].sum()))
        vector_values["vision_valid_lengths"].append(int(modality_values["vision_mask"].sum()))
        vector_values["duration_seconds"].append(duration)
        vector_values["model_usable"].append(model_usable)
        vector_values["source_review_required"].append(
            _parse_bool(quality_row.get("source_review_required"), f"{sample_id}.source_review_required")
        )
        vector_values["alignment_review_required"].append(
            _parse_bool(quality_row.get("alignment_review_required"), f"{sample_id}.alignment_review_required")
        )

        inventory.append(
            {
                "N": sequence_number,
                "video_id": video_id,
                "clip_id": clip_id,
                "word_count": length,
                "label": label,
                "annotation": annotation,
                "source_quality_status": quality_status,
                "source_quality_reason": source_reason,
                "alignment_status": alignment_status,
                "model_usable": model_usable,
                "audio_valid_word_count": int(modality_values["audio_mask"].sum()),
                "vision_valid_word_count": int(modality_values["vision_mask"].sum()),
                "video_path": video_path,
                "audio_path": audio_path,
            }
        )

    dtype_map = {
        "classification_labels": np.int64,
        "regression_labels": np.float32,
        "lengths": np.int32,
        "text_valid_lengths": np.int32,
        "audio_valid_lengths": np.int32,
        "vision_valid_lengths": np.int32,
        "duration_seconds": np.float64,
        "model_usable": bool,
        "source_review_required": bool,
        "alignment_review_required": bool,
    }
    for field, values in vector_values.items():
        group[field] = np.asarray(values, dtype=dtype_map[field])

    audio_names = aligned_payload.get("metadata", {}).get("audio_feature_names")
    if audio_names is None:
        audio_names = audio_frame_payload.get("metadata", {}).get("feature_names")
    vision_names = aligned_payload.get("metadata", {}).get("vision_feature_names")
    if vision_names is None:
        vision_names = vision_frame_payload.get("feature_names")
    if not isinstance(audio_names, list) or len(audio_names) != FEATURE_DIMS["audio"]:
        raise PackagingError("COVAREP特征名称应为74项")
    if not isinstance(vision_names, list) or len(vision_names) != FEATURE_DIMS["vision"]:
        raise PackagingError("OpenFace特征名称应为49项")

    model_usable_array = group["model_usable"]
    source_final_values = group["source_final_decision"]
    valid_count = int(model_usable_array.sum())
    invalid_source_count = sum(value == "exclude" for value in source_final_values)
    alignment_unusable_count = sum(
        value == "keep" and not bool(model_usable_array[index])
        for index, value in enumerate(source_final_values)
    )
    payload = {
        "metadata": {
            "format_version": FORMAT_VERSION,
            "created_at": datetime.now().astimezone().isoformat(),
            "sample_count": len(label_rows),
            "valid_sample_count": valid_count,
            "invalid_source_sample_count": invalid_source_count,
            "alignment_unusable_sample_count": alignment_unusable_count,
            "alignment_level": "word",
            "padding_rule": "none_variable_length",
            "missing_feature_rule": "zero_vector_with_explicit_mask",
            "invalid_interval_value": INVALID_INTERVAL_VALUE,
            "feature_dims": dict(FEATURE_DIMS),
            "label_mapping": dict(LABEL_MAPPING),
            "extractors": {
                "text": text_model_name,
                "audio": "COVAREP",
                "vision": f"OpenFace {openface_version}",
                "alignment": alignment_model_name,
            },
            "feature_names": {
                "audio": list(audio_names),
                "vision": list(vision_names),
            },
        },
        "all": group,
    }
    return payload, inventory


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INVENTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _atomic_pickle(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_final_package_from_config(config: PipelineConfig) -> PackageResult:
    """读取统一配置中的阶段产物，校验并写出最终三项结果。"""
    label_rows = _read_label_index(
        config.project_path("data", "excel_path"),
        config.value("data", "main_sheet"),
    )
    quality_rows = _read_quality_manifest(config.output_path("quality_manifest_csv"))
    audit_rows = _read_indexed_csv(
        config.project_path("artifacts", "audit_inventory_csv"),
        required_fields={"sample_id", "video_path", "duration_seconds"},
    )
    audio_inventory_rows = _read_indexed_csv(
        config.project_path("artifacts", "audio_inventory_csv"),
        required_fields={"sample_id", "audio_path"},
    )
    text_payload = _load_stage_pickle(
        config.project_path("artifacts", "text_features_pkl")
    )
    aligned_payload = _load_stage_pickle(
        config.project_path("artifacts", "aligned_features_pkl")
    )
    audio_payload = _load_stage_pickle(
        config.project_path("artifacts", "acoustic_features_pkl")
    )
    vision_payload = _load_stage_pickle(
        config.project_path("artifacts", "vision_features_pkl")
    )
    payload, inventory = assemble_final_package(
        label_rows=label_rows,
        quality_rows=quality_rows,
        audit_rows=audit_rows,
        audio_inventory_rows=audio_inventory_rows,
        text_payload=text_payload,
        aligned_payload=aligned_payload,
        audio_frame_payload=audio_payload,
        vision_frame_payload=vision_payload,
        expected_sample_count=int(config.value("project", "expected_sample_count")),
        text_model_name=str(config.value("text", "model_name")),
        alignment_model_name=str(config.value("alignment", "model_name")),
        openface_version=str(config.value("vision", "openface_version")),
    )
    validation = validate_feature_package(
        payload, expected_sample_count=int(config.value("project", "expected_sample_count"))
    )
    validation.raise_for_errors()

    final_path = config.output_path("final_pkl")
    inventory_path = config.output_path("final_inventory_csv")
    summary_path = config.output_path("final_summary_json")
    _atomic_pickle(final_path, payload)
    # 再从磁盘安全加载并校验一次，保证最终交付字节而不只是内存对象满足接口。
    serialized_validation = validate_feature_package(
        load_feature_package(final_path),
        expected_sample_count=int(config.value("project", "expected_sample_count")),
    )
    serialized_validation.raise_for_errors()
    _write_csv(inventory_path, inventory)
    summary = {
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "success",
        "format_version": FORMAT_VERSION,
        **validation.statistics,
        "schema_warning_count": len(serialized_validation.warnings),
        "schema_warnings": serialized_validation.warnings,
        "paths": {
            "final_pkl": final_path.relative_to(config.project_root).as_posix(),
            "final_inventory_csv": inventory_path.relative_to(config.project_root).as_posix(),
            "quality_manifest_csv": config.output_path("quality_manifest_csv").relative_to(config.project_root).as_posix(),
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return PackageResult(payload, inventory, serialized_validation, summary)


__all__ = [
    "INVENTORY_FIELDS",
    "PackageResult",
    "PackagingError",
    "assemble_final_package",
    "build_final_package_from_config",
    "frame_intervals_from_timestamps",
    "overlapping_frame_ranges",
]
