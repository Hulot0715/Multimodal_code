"""问题一最终PKL接口定义与结构校验。

本模块只校验文件格式和跨字段一致性，不执行特征提取。校验器既供单元测试
使用，也将在统一主程序写出最终PKL之前作为提交门禁调用。
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np


FORMAT_VERSION = "2.0"
FEATURE_DIMS = {"text": 768, "audio": 74, "vision": 49}
LABEL_MAPPING = {"Negative": 0, "Neutral": 1, "Positive": 2}
INVALID_INTERVAL_VALUE = -1.0

OFFICIAL_FIELDS = {
    "id",
    "raw_text",
    "text",
    "audio",
    "vision",
    "annotations",
    "classification_labels",
    "regression_labels",
}

REQUIRED_FIELDS = OFFICIAL_FIELDS | {
    "spoken_text",
    "lengths",
    "text_mask",
    "audio_mask",
    "vision_mask",
    "alignment_mask",
    "text_valid_lengths",
    "audio_valid_lengths",
    "vision_valid_lengths",
    "words",
    "word_intervals_audio",
    "word_intervals_video",
    "audio_frame_ranges",
    "vision_frame_ranges",
    "alignment_confidence",
    "video_id",
    "clip_id",
    "video_path",
    "audio_path",
    "duration_seconds",
    "source_quality_status",
    "source_quality_reason",
    "source_auto_decision",
    "source_auto_reason",
    "source_review_required",
    "source_review_status",
    "source_review_decision",
    "source_final_decision",
    "source_decision_source",
    "alignment_status",
    "alignment_auto_status",
    "alignment_review_required",
    "alignment_review_status",
    "alignment_review_decision",
    "alignment_final_status",
    "alignment_decision_source",
    "model_usable",
}

SEQUENCE_LIST_FIELDS = {
    "id",
    "raw_text",
    "spoken_text",
    "text",
    "audio",
    "vision",
    "annotations",
    "text_mask",
    "audio_mask",
    "vision_mask",
    "alignment_mask",
    "words",
    "word_intervals_audio",
    "word_intervals_video",
    "audio_frame_ranges",
    "vision_frame_ranges",
    "alignment_confidence",
    "video_id",
    "clip_id",
    "video_path",
    "audio_path",
    "source_quality_status",
    "source_quality_reason",
    "source_auto_decision",
    "source_auto_reason",
    "source_review_status",
    "source_review_decision",
    "source_final_decision",
    "source_decision_source",
    "alignment_status",
    "alignment_auto_status",
    "alignment_review_status",
    "alignment_review_decision",
    "alignment_final_status",
    "alignment_decision_source",
}

VECTOR_FIELDS = {
    "classification_labels": np.dtype("int64"),
    "regression_labels": np.dtype("float32"),
    "lengths": np.dtype("int32"),
    "text_valid_lengths": np.dtype("int32"),
    "audio_valid_lengths": np.dtype("int32"),
    "vision_valid_lengths": np.dtype("int32"),
    "duration_seconds": np.dtype("float64"),
    "model_usable": np.dtype("bool"),
    "source_review_required": np.dtype("bool"),
    "alignment_review_required": np.dtype("bool"),
}

ALLOWED_QUALITY_STATUS = {"valid", "invalid_source"}
ALLOWED_ALIGNMENT_STATUS = {"aligned", "not_aligned", "not_applicable"}
ALLOWED_INVALID_REASONS = {
    "audio_text_mismatch",
    "language_mismatch",
    "no_speech",
    "missing_face",
    "media_decode_failed",
}
ALLOWED_SOURCE_DECISIONS = {"keep", "exclude"}
ALLOWED_REVIEW_STATUS = {"not_required", "not_used", "not_provided", "completed"}
ALLOWED_SOURCE_REVIEW_DECISIONS = {"not_reviewed", "keep", "exclude"}
ALLOWED_ALIGNMENT_AUTO_STATUS = {
    "aligned",
    "aligned_with_warning",
    "alignment_failed",
    "not_applicable",
}
ALLOWED_ALIGNMENT_REVIEW_DECISIONS = {
    "not_reviewed",
    "accept",
    "exclude",
    "realign",
}
ALLOWED_ALIGNMENT_FINAL_STATUS = {
    "aligned",
    "aligned_with_warning",
    "alignment_failed",
    "realign_required",
    "not_applicable",
}
ALLOWED_DECISION_SOURCES = {
    "automatic_rule",
    "automatic_fallback",
    "human_confirmation",
    "human_override",
    "not_applicable",
}


class SchemaValidationError(ValueError):
    """最终特征文件不满足固定接口时抛出的异常。"""


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    statistics: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def add_error(self, message: str) -> None:
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": self.errors,
            "warnings": self.warnings,
            "statistics": self.statistics,
        }

    def raise_for_errors(self) -> None:
        if self.errors:
            details = "\n".join(f"- {message}" for message in self.errors)
            raise SchemaValidationError(f"特征文件接口校验失败：\n{details}")


class SafeNumpyUnpickler(pickle.Unpickler):
    """仅允许加载字典、列表、标量和NumPy数组重建对象。"""

    ALLOWED = {
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"PKL包含未允许的对象：{module}.{name}")


def load_feature_package(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        value = SafeNumpyUnpickler(handle).load()
    if not isinstance(value, dict):
        raise SchemaValidationError("PKL顶层必须是字典")
    return value


def _is_portable_relative_path(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    if "\\" in value:
        return False
    return not Path(value).is_absolute() and not PureWindowsPath(value).is_absolute()


def _is_exact_array(value: Any, shape: tuple[int, ...], dtype: np.dtype[Any]) -> bool:
    return isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype


def _check_zero_rows(
    matrix: np.ndarray, mask: np.ndarray, sample_id: str, field_name: str, report: ValidationReport
) -> None:
    missing = ~mask
    if np.any(missing) and not np.all(matrix[missing] == 0.0):
        report.add_error(f"{sample_id}: {field_name}中掩码为False的位置必须为零向量")


def _check_metadata(metadata: Any, report: ValidationReport) -> None:
    if not isinstance(metadata, dict):
        report.add_error("metadata必须为字典")
        return
    expected_values = {
        "format_version": FORMAT_VERSION,
        "alignment_level": "word",
        "padding_rule": "none_variable_length",
        "missing_feature_rule": "zero_vector_with_explicit_mask",
        "invalid_interval_value": INVALID_INTERVAL_VALUE,
    }
    for key, expected in expected_values.items():
        if metadata.get(key) != expected:
            report.add_error(f"metadata.{key}应为{expected!r}")
    if metadata.get("feature_dims") != FEATURE_DIMS:
        report.add_error(f"metadata.feature_dims应为{FEATURE_DIMS}")
    if metadata.get("label_mapping") != LABEL_MAPPING:
        report.add_error(f"metadata.label_mapping应为{LABEL_MAPPING}")
    for key in (
        "sample_count",
        "valid_sample_count",
        "invalid_source_sample_count",
        "alignment_unusable_sample_count",
    ):
        if not isinstance(metadata.get(key), int) or metadata[key] < 0:
            report.add_error(f"metadata.{key}必须为非负整数")
    if not isinstance(metadata.get("extractors"), dict):
        report.add_error("metadata.extractors必须为字典")
    if not isinstance(metadata.get("feature_names"), dict):
        report.add_error("metadata.feature_names必须为字典")


def validate_feature_package(
    payload: Any, expected_sample_count: int = 100
) -> ValidationReport:
    """校验最终PKL结构、类型、维度、标签、时间和异常掩码规则。"""
    report = ValidationReport()
    if not isinstance(payload, dict):
        report.add_error("PKL顶层必须为字典")
        return report
    extra_top = set(payload) - {"metadata", "all"}
    missing_top = {"metadata", "all"} - set(payload)
    if missing_top:
        report.add_error(f"PKL顶层缺少字段：{sorted(missing_top)}")
        return report
    if extra_top:
        report.add_warning(f"PKL顶层存在扩展字段：{sorted(extra_top)}")

    metadata = payload["metadata"]
    group = payload["all"]
    _check_metadata(metadata, report)
    if not isinstance(group, dict):
        report.add_error("all必须为字段字典")
        return report
    missing_fields = sorted(REQUIRED_FIELDS - set(group))
    if missing_fields:
        report.add_error(f"all缺少字段：{missing_fields}")
        return report

    ids = group["id"]
    if not isinstance(ids, list):
        report.add_error("all.id必须为list[str]")
        return report
    sample_count = len(ids)
    if sample_count != expected_sample_count:
        report.add_error(f"样本数应为{expected_sample_count}，实际为{sample_count}")
    if isinstance(metadata, dict) and metadata.get("sample_count") != sample_count:
        report.add_error("metadata.sample_count与all.id长度不一致")

    for field_name in sorted(SEQUENCE_LIST_FIELDS):
        value = group[field_name]
        if not isinstance(value, list):
            report.add_error(f"all.{field_name}必须为列表")
        elif len(value) != sample_count:
            report.add_error(f"all.{field_name}长度与all.id不一致")

    for field_name, dtype in VECTOR_FIELDS.items():
        value = group[field_name]
        if not _is_exact_array(value, (sample_count,), dtype):
            report.add_error(
                f"all.{field_name}必须是shape=({sample_count},)、dtype={dtype}的NumPy数组"
            )

    if report.errors:
        return report
    if any(not isinstance(value, str) or not value for value in ids):
        report.add_error("all.id包含空值或非字符串")
    if len(ids) != len(set(ids)):
        report.add_error("all.id存在重复样本")

    valid_count = 0
    invalid_count = 0
    alignment_unusable_count = 0
    total_words = 0
    audio_valid_positions = 0
    vision_valid_positions = 0
    id_pattern = re.compile(r"^.+\$_\$.+$")

    for index, sample_id in enumerate(ids):
        prefix = sample_id if isinstance(sample_id, str) and sample_id else f"index={index}"
        video_id = group["video_id"][index]
        clip_id = group["clip_id"][index]
        if not isinstance(sample_id, str) or not id_pattern.match(sample_id):
            report.add_error(f"{prefix}: id不符合video_id$_$clip_id格式")
        elif sample_id != f"{video_id}$_${clip_id}":
            report.add_error(f"{prefix}: id与video_id、clip_id不一致")
        for path_field in ("video_path", "audio_path"):
            if not _is_portable_relative_path(group[path_field][index]):
                report.add_error(f"{prefix}: {path_field}必须是使用/的项目相对路径")

        raw_text = group["raw_text"][index]
        spoken_text = group["spoken_text"][index]
        words = group["words"][index]
        if not isinstance(raw_text, str) or not raw_text.strip():
            report.add_error(f"{prefix}: raw_text为空或不是字符串")
        if not isinstance(spoken_text, str) or not spoken_text.strip():
            report.add_error(f"{prefix}: spoken_text为空或不是字符串")
        if not isinstance(words, list) or not words or any(
            not isinstance(word, str) or not word for word in words
        ):
            report.add_error(f"{prefix}: words必须是非空字符串列表")
            continue

        length = int(group["lengths"][index])
        if length <= 0 or length != len(words):
            report.add_error(f"{prefix}: lengths必须等于words长度且大于0")
            continue
        total_words += length

        matrices = {
            "text": (group["text"][index], FEATURE_DIMS["text"]),
            "audio": (group["audio"][index], FEATURE_DIMS["audio"]),
            "vision": (group["vision"][index], FEATURE_DIMS["vision"]),
        }
        matrix_values: dict[str, np.ndarray] = {}
        for field_name, (value, dim) in matrices.items():
            if not _is_exact_array(value, (length, dim), np.dtype("float32")):
                report.add_error(
                    f"{prefix}: {field_name}必须为shape=({length},{dim})、dtype=float32"
                )
            elif not np.isfinite(value).all():
                report.add_error(f"{prefix}: {field_name}包含非有限值")
            else:
                matrix_values[field_name] = value

        masks: dict[str, np.ndarray] = {}
        for field_name in ("text_mask", "audio_mask", "vision_mask", "alignment_mask"):
            value = group[field_name][index]
            if not _is_exact_array(value, (length,), np.dtype("bool")):
                report.add_error(f"{prefix}: {field_name}必须为长度{length}的bool数组")
            else:
                masks[field_name] = value
        if "text_mask" in masks and not masks["text_mask"].all():
            report.add_error(f"{prefix}: 当前格式要求所有文本词位置有效")

        if "audio" in matrix_values and "audio_mask" in masks:
            _check_zero_rows(matrix_values["audio"], masks["audio_mask"], prefix, "audio", report)
        if "vision" in matrix_values and "vision_mask" in masks:
            _check_zero_rows(matrix_values["vision"], masks["vision_mask"], prefix, "vision", report)

        expected_valid_counts = {
            "text_valid_lengths": int(masks.get("text_mask", np.zeros(length, bool)).sum()),
            "audio_valid_lengths": int(masks.get("audio_mask", np.zeros(length, bool)).sum()),
            "vision_valid_lengths": int(masks.get("vision_mask", np.zeros(length, bool)).sum()),
        }
        for field_name, expected in expected_valid_counts.items():
            if int(group[field_name][index]) != expected:
                report.add_error(f"{prefix}: {field_name}与对应mask的True数量不一致")
        audio_valid_positions += expected_valid_counts["audio_valid_lengths"]
        vision_valid_positions += expected_valid_counts["vision_valid_lengths"]

        interval_fields = ("word_intervals_audio", "word_intervals_video")
        intervals: dict[str, np.ndarray] = {}
        for field_name in interval_fields:
            value = group[field_name][index]
            if not _is_exact_array(value, (length, 2), np.dtype("float64")):
                report.add_error(f"{prefix}: {field_name}必须为shape=({length},2)、dtype=float64")
            elif not np.isfinite(value).all():
                report.add_error(f"{prefix}: {field_name}包含非有限值")
            else:
                intervals[field_name] = value
        frame_ranges: dict[str, np.ndarray] = {}
        for field_name in ("audio_frame_ranges", "vision_frame_ranges"):
            value = group[field_name][index]
            if not _is_exact_array(value, (length, 2), np.dtype("int32")):
                report.add_error(f"{prefix}: {field_name}必须为shape=({length},2)、dtype=int32")
            else:
                frame_ranges[field_name] = value
        confidence = group["alignment_confidence"][index]
        if not _is_exact_array(confidence, (length,), np.dtype("float32")):
            report.add_error(f"{prefix}: alignment_confidence必须为长度{length}的float32数组")
        elif not np.isfinite(confidence).all() or np.any((confidence < 0.0) | (confidence > 1.0)):
            report.add_error(f"{prefix}: alignment_confidence必须位于[0,1]")

        duration = float(group["duration_seconds"][index])
        if not math.isfinite(duration) or duration <= 0.0:
            report.add_error(f"{prefix}: duration_seconds必须为正有限数")

        annotation = group["annotations"][index]
        classification = int(group["classification_labels"][index])
        regression = float(group["regression_labels"][index])
        if annotation not in LABEL_MAPPING:
            report.add_error(f"{prefix}: annotations取值无效")
        elif classification != LABEL_MAPPING[annotation]:
            report.add_error(f"{prefix}: classification_labels与annotations不一致")
        if not math.isfinite(regression) or not -3.0 <= regression <= 3.0:
            report.add_error(f"{prefix}: regression_labels必须位于[-3,3]")
        else:
            expected_annotation = (
                "Positive" if regression > 0.0 else "Negative" if regression < 0.0 else "Neutral"
            )
            if annotation != expected_annotation:
                report.add_error(f"{prefix}: annotations与regression_labels符号不一致")

        quality = group["source_quality_status"][index]
        reason = group["source_quality_reason"][index]
        source_auto = group["source_auto_decision"][index]
        source_auto_reason = group["source_auto_reason"][index]
        source_review_required = bool(group["source_review_required"][index])
        source_review_status = group["source_review_status"][index]
        source_review_decision = group["source_review_decision"][index]
        source_final = group["source_final_decision"][index]
        source_decision_source = group["source_decision_source"][index]

        alignment_status = group["alignment_status"][index]
        alignment_auto = group["alignment_auto_status"][index]
        alignment_review_required = bool(group["alignment_review_required"][index])
        alignment_review_status = group["alignment_review_status"][index]
        alignment_review_decision = group["alignment_review_decision"][index]
        alignment_final = group["alignment_final_status"][index]
        alignment_decision_source = group["alignment_decision_source"][index]
        usable = bool(group["model_usable"][index])

        if quality not in ALLOWED_QUALITY_STATUS:
            report.add_error(f"{prefix}: source_quality_status取值无效")
        if reason and reason not in ALLOWED_INVALID_REASONS:
            report.add_error(f"{prefix}: source_quality_reason取值无效")
        if source_auto not in ALLOWED_SOURCE_DECISIONS:
            report.add_error(f"{prefix}: source_auto_decision取值无效")
        if source_auto_reason and source_auto_reason not in ALLOWED_INVALID_REASONS:
            report.add_error(f"{prefix}: source_auto_reason取值无效")
        if source_final not in ALLOWED_SOURCE_DECISIONS:
            report.add_error(f"{prefix}: source_final_decision取值无效")
        if source_review_status not in ALLOWED_REVIEW_STATUS:
            report.add_error(f"{prefix}: source_review_status取值无效")
        if source_review_decision not in ALLOWED_SOURCE_REVIEW_DECISIONS:
            report.add_error(f"{prefix}: source_review_decision取值无效")
        if source_decision_source not in ALLOWED_DECISION_SOURCES:
            report.add_error(f"{prefix}: source_decision_source取值无效")
        if source_auto == "keep" and source_auto_reason:
            report.add_error(f"{prefix}: 自动保留样本不能填写source_auto_reason")
        if source_auto == "exclude" and not source_auto_reason:
            report.add_error(f"{prefix}: 自动排除样本必须填写source_auto_reason")
        if source_final == "keep":
            if reason or quality != "valid":
                report.add_error(f"{prefix}: 最终保留样本的源质量状态不一致")
        elif not reason or quality != "invalid_source":
            report.add_error(f"{prefix}: 最终排除样本必须记录源材料异常原因")

        if not source_review_required:
            if (
                source_review_status != "not_required"
                or source_review_decision != "not_reviewed"
                or source_decision_source != "automatic_rule"
                or source_final != source_auto
            ):
                report.add_error(f"{prefix}: 未触发源质量复核时字段不一致")
        elif source_review_status == "completed":
            if source_review_decision not in ALLOWED_SOURCE_DECISIONS:
                report.add_error(f"{prefix}: 已完成源质量复核但没有有效结论")
            expected_source = (
                "human_confirmation"
                if source_review_decision == source_auto
                else "human_override"
            )
            if source_decision_source != expected_source or source_final != source_review_decision:
                report.add_error(f"{prefix}: 源质量人工结论与最终结论不一致")
        elif (
            source_review_status not in {"not_used", "not_provided"}
            or source_review_decision != "not_reviewed"
            or source_decision_source != "automatic_fallback"
            or source_final != source_auto
        ):
            report.add_error(f"{prefix}: 缺少源质量反馈时必须回退自动规则")

        if alignment_status not in ALLOWED_ALIGNMENT_STATUS:
            report.add_error(f"{prefix}: alignment_status取值无效")
        if alignment_auto not in ALLOWED_ALIGNMENT_AUTO_STATUS:
            report.add_error(f"{prefix}: alignment_auto_status取值无效")
        if alignment_final not in ALLOWED_ALIGNMENT_FINAL_STATUS:
            report.add_error(f"{prefix}: alignment_final_status取值无效")
        if alignment_review_status not in ALLOWED_REVIEW_STATUS:
            report.add_error(f"{prefix}: alignment_review_status取值无效")
        if alignment_review_decision not in ALLOWED_ALIGNMENT_REVIEW_DECISIONS:
            report.add_error(f"{prefix}: alignment_review_decision取值无效")
        if alignment_decision_source not in ALLOWED_DECISION_SOURCES:
            report.add_error(f"{prefix}: alignment_decision_source取值无效")

        if source_final == "exclude":
            invalid_count += 1
            if (
                alignment_auto != "not_applicable"
                or alignment_final != "not_applicable"
                or alignment_status != "not_applicable"
                or alignment_review_required
                or alignment_review_status != "not_required"
                or alignment_review_decision != "not_reviewed"
                or alignment_decision_source != "not_applicable"
                or usable
            ):
                report.add_error(f"{prefix}: 源材料异常样本的对齐状态必须为not_applicable")
        else:
            if alignment_auto == "not_applicable" or alignment_final == "not_applicable":
                report.add_error(f"{prefix}: 源质量有效样本不能把对齐标为not_applicable")
            if not alignment_review_required:
                if (
                    alignment_review_status != "not_required"
                    or alignment_review_decision != "not_reviewed"
                    or alignment_decision_source != "automatic_rule"
                    or alignment_final != alignment_auto
                ):
                    report.add_error(f"{prefix}: 未触发对齐复核时字段不一致")
            elif alignment_review_status == "completed":
                if alignment_review_decision not in ALLOWED_ALIGNMENT_REVIEW_DECISIONS - {"not_reviewed"}:
                    report.add_error(f"{prefix}: 已完成对齐复核但没有有效结论")
                if alignment_review_decision == "accept":
                    expected_alignment_final = "aligned"
                    expected_alignment_source = "human_confirmation"
                    if alignment_auto == "alignment_failed":
                        report.add_error(f"{prefix}: 对齐失败样本不能直接人工accept")
                elif alignment_review_decision == "exclude":
                    expected_alignment_final = "alignment_failed"
                    expected_alignment_source = (
                        "human_confirmation"
                        if alignment_auto == "alignment_failed"
                        else "human_override"
                    )
                else:
                    expected_alignment_final = "realign_required"
                    expected_alignment_source = "human_override"
                if (
                    alignment_final != expected_alignment_final
                    or alignment_decision_source != expected_alignment_source
                ):
                    report.add_error(f"{prefix}: 对齐人工结论与最终状态不一致")
            elif (
                alignment_review_status not in {"not_used", "not_provided"}
                or alignment_review_decision != "not_reviewed"
                or alignment_decision_source != "automatic_fallback"
                or alignment_final != alignment_auto
            ):
                report.add_error(f"{prefix}: 缺少对齐反馈时必须回退自动规则")

            expected_usable = alignment_final in {"aligned", "aligned_with_warning"}
            expected_status = "aligned" if expected_usable else "not_aligned"
            if usable != expected_usable or alignment_status != expected_status:
                report.add_error(f"{prefix}: model_usable与最终对齐状态不一致")
            if not expected_usable:
                alignment_unusable_count += 1

        if usable:
            valid_count += 1
            if quality != "valid" or reason or alignment_status != "aligned":
                report.add_error(f"{prefix}: 可用于建模的样本质量和对齐状态不一致")
            if "alignment_mask" in masks and not masks["alignment_mask"].all():
                report.add_error(f"{prefix}: 已对齐样本的alignment_mask必须全True")
            for field_name, value in intervals.items():
                if np.any(value[:, 0] < 0.0) or np.any(value[:, 1] <= value[:, 0]):
                    report.add_error(f"{prefix}: {field_name}存在无效时间区间")
                if field_name == "word_intervals_audio" and np.any(value[:, 1] > duration + 1e-6):
                    report.add_error(f"{prefix}: 音频词区间超过duration_seconds")
                if np.any(np.diff(value[:, 0]) < -1e-9):
                    report.add_error(f"{prefix}: {field_name}未按时间单调排列")
        else:
            for field_name in ("audio_mask", "vision_mask", "alignment_mask"):
                if field_name in masks and masks[field_name].any():
                    report.add_error(f"{prefix}: 不可用于建模样本的{field_name}必须全False")
            for field_name in ("audio", "vision"):
                if field_name in matrix_values and np.any(matrix_values[field_name] != 0.0):
                    report.add_error(f"{prefix}: 不可用于建模样本的{field_name}必须为零矩阵")
            for field_name, value in intervals.items():
                if not np.all(value == INVALID_INTERVAL_VALUE):
                    report.add_error(f"{prefix}: 不可用于建模样本的{field_name}必须全部为-1")
            for field_name, value in frame_ranges.items():
                if not np.all(value == -1):
                    report.add_error(f"{prefix}: 不可用于建模样本的{field_name}必须全部为-1")
            if isinstance(confidence, np.ndarray) and np.any(confidence != 0.0):
                report.add_error(f"{prefix}: 不可用于建模样本的alignment_confidence必须为零")

    if isinstance(metadata, dict):
        if metadata.get("valid_sample_count") != valid_count:
            report.add_error("metadata.valid_sample_count与model_usable统计不一致")
        if metadata.get("invalid_source_sample_count") != invalid_count:
            report.add_error("metadata.invalid_source_sample_count与质量状态统计不一致")
        if metadata.get("alignment_unusable_sample_count") != alignment_unusable_count:
            report.add_error("metadata.alignment_unusable_sample_count与对齐状态统计不一致")
        if metadata.get("sample_count") != valid_count + invalid_count + alignment_unusable_count:
            report.add_error("metadata中的有效、源异常与对齐不可用样本数之和不等于sample_count")

    report.statistics = {
        "sample_count": sample_count,
        "valid_sample_count": valid_count,
        "invalid_source_sample_count": invalid_count,
        "alignment_unusable_sample_count": alignment_unusable_count,
        "total_word_count": total_words,
        "audio_valid_position_count": audio_valid_positions,
        "vision_valid_position_count": vision_valid_positions,
    }
    return report


def validate_pickle(path: Path, expected_sample_count: int = 100) -> ValidationReport:
    return validate_feature_package(load_feature_package(path), expected_sample_count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验问题一最终PKL的数据接口")
    parser.add_argument("pkl_path", type=Path, help="待校验的PKL文件")
    parser.add_argument("--expected-count", type=int, default=100, help="预期样本数")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = validate_pickle(args.pkl_path, args.expected_count)
    except (OSError, pickle.UnpicklingError, SchemaValidationError) as exc:
        print(f"无法完成接口校验：{exc}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
