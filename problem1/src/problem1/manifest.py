"""合并阶段清单、自动规则和可选人工分类，生成100条样本质量总账。"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from openpyxl import load_workbook

from .config import PipelineConfig
from .review import (
    ALIGNMENT_DECISIONS,
    SOURCE_DECISIONS,
    ReviewDataError,
    automatic_alignment_decision,
    automatic_source_decision,
    merge_alignment_review,
    merge_source_review,
    read_review_csv,
    source_agreement_statistics,
)


QUALITY_MANIFEST_FIELDS = [
    "video_id",
    "clip_id",
    "signal_activity_status",
    "asr_status",
    "vision_quality_flag",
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
]

SOURCE_MANIFEST_FIELDS = QUALITY_MANIFEST_FIELDS[:13]


class ManifestDataError(ValueError):
    """阶段清单缺失、重复或互相矛盾。"""


@dataclass(frozen=True)
class ManifestResult:
    rows: list[dict[str, Any]]
    summary: dict[str, Any]


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _sample_id(video_id: Any, clip_id: Any) -> str:
    left, right = _clean(video_id), _clean(clip_id)
    if not left or not right:
        raise ManifestDataError("video_id或clip_id为空")
    return f"{left}$_${right}"


def _read_indexed_csv(
    path: Path,
    *,
    required_fields: set[str],
) -> dict[str, dict[str, str]]:
    if not path.exists():
        raise ManifestDataError(f"阶段清单不存在：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = required_fields - fields
        if missing:
            raise ManifestDataError(f"阶段清单 {path.name} 缺少字段：{sorted(missing)}")
        rows: dict[str, dict[str, str]] = {}
        for line_number, source in enumerate(reader, start=2):
            row = {key: _clean(value) for key, value in source.items() if key is not None}
            sample_id = row.get("sample_id") or _sample_id(
                row.get("video_id"), row.get("clip_id")
            )
            if sample_id in rows:
                raise ManifestDataError(
                    f"阶段清单 {path.name} 存在重复sample_id：{sample_id}"
                )
            rows[sample_id] = row
    return rows


def _read_label_index(path: Path, sheet_name: str) -> list[dict[str, str]]:
    if not path.exists():
        raise ManifestDataError(f"标签文件不存在：{path}")
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise ManifestDataError(f"标签文件缺少工作表：{sheet_name}")
        sheet = workbook[sheet_name]
        values = sheet.iter_rows(values_only=True)
        try:
            headers = [_clean(value) for value in next(values)]
        except StopIteration as exc:
            raise ManifestDataError("标签工作表为空") from exc
        required = {"video_id", "clip_id", "text", "label", "annotation"}
        missing = required - set(headers)
        if missing:
            raise ManifestDataError(f"标签工作表缺少字段：{sorted(missing)}")
        rows: list[dict[str, str]] = []
        seen: set[str] = set()
        for excel_row, values_row in enumerate(values, start=2):
            row = {name: _clean(value) for name, value in zip(headers, values_row)}
            if not any(row.values()):
                continue
            sample_id = _sample_id(row["video_id"], row["clip_id"])
            if sample_id in seen:
                raise ManifestDataError(f"标签工作表存在重复样本：{sample_id}")
            seen.add(sample_id)
            row["sample_id"] = sample_id
            row["excel_row"] = str(excel_row)
            rows.append(row)
        return rows
    finally:
        workbook.close()


def _require_same_keys(
    name: str,
    actual: Mapping[str, Any],
    expected: set[str],
) -> None:
    actual_keys = set(actual)
    missing = sorted(expected - actual_keys)
    extra = sorted(actual_keys - expected)
    if missing or extra:
        raise ManifestDataError(
            f"{name}与标签索引不一致：缺失{len(missing)}条，多余{len(extra)}条"
        )


def _vision_flag(row: Mapping[str, str], low_valid_ratio: float) -> str:
    status = _clean(row.get("status")).lower()
    if status != "success":
        return "no_valid_face"
    try:
        valid_count = int(row.get("valid_frame_count", ""))
        valid_ratio = float(row.get("valid_ratio", ""))
    except (TypeError, ValueError) as exc:
        raise ManifestDataError("视觉清单中的有效帧数量或比例不是合法数值") from exc
    if valid_count <= 0 or valid_ratio <= 0.0:
        return "no_valid_face"
    return "low_valid_ratio" if valid_ratio < low_valid_ratio else "acceptable"


def assemble_source_manifest(
    *,
    label_rows: list[Mapping[str, str]],
    audit_rows: Mapping[str, Mapping[str, str]],
    vision_rows: Mapping[str, Mapping[str, str]],
    audio_rows: Mapping[str, Mapping[str, str]],
    asr_rows: Mapping[str, Mapping[str, str]],
    source_reviews: Mapping[str, Mapping[str, str]],
    review_mode: str,
    vision_low_valid_ratio: float,
) -> ManifestResult:
    """在CTC之前生成源材料质量结论，不读取任何对齐结果。"""
    expected = {row["sample_id"] for row in label_rows}
    if len(expected) != len(label_rows):
        raise ManifestDataError("标签索引存在重复")
    for name, stage in (
        ("审计清单", audit_rows),
        ("视觉清单", vision_rows),
        ("音频清单", audio_rows),
        ("ASR清单", asr_rows),
    ):
        _require_same_keys(name, stage, expected)
    if not set(source_reviews) <= expected:
        raise ManifestDataError("源材料人工分类包含标签表之外的样本")

    records: list[dict[str, Any]] = []
    source_results = []
    for label_row in label_rows:
        sample_id = label_row["sample_id"]
        vision = vision_rows[sample_id]
        audio = audio_rows[sample_id]
        asr = asr_rows[sample_id]
        source_input = {
            "signal_activity_status": audio.get("signal_activity_status"),
            "asr_status": asr.get("text_check_status", asr.get("asr_status")),
            "vision_status": vision.get("status"),
            "vision_quality_flag": _vision_flag(vision, vision_low_valid_ratio),
        }
        automatic_source = automatic_source_decision(source_input)
        source = merge_source_review(
            sample_id, automatic_source, source_reviews, review_mode
        )
        source_results.append(source)
        records.append(
            {
                "video_id": label_row["video_id"],
                "clip_id": label_row["clip_id"],
                "signal_activity_status": source_input["signal_activity_status"],
                "asr_status": source_input["asr_status"],
                "vision_quality_flag": source_input["vision_quality_flag"],
                "source_auto_decision": source.auto_decision,
                "source_auto_reason": source.auto_reason,
                "source_review_required": source.review_required,
                "source_review_status": source.review_status,
                "source_review_decision": source.review_decision,
                "source_final_decision": source.final_decision,
                "source_final_reason": source.final_reason,
                "source_decision_source": source.decision_source,
            }
        )

    final_counts = Counter(row["source_final_decision"] for row in records)
    reason_counts = Counter(
        row["source_final_reason"] for row in records if row["source_final_reason"]
    )
    summary = {
        "sample_count": len(records),
        "source_keep_count": final_counts.get("keep", 0),
        "source_exclude_count": final_counts.get("exclude", 0),
        "source_exclusion_reasons": dict(sorted(reason_counts.items())),
        "source_review_required_count": sum(
            bool(row["source_review_required"]) for row in records
        ),
        "source_review_completed_count": sum(
            row["source_review_status"] == "completed" for row in records
        ),
        "automatic_source_agreement": source_agreement_statistics(source_results),
    }
    return ManifestResult(records, summary)


def assemble_quality_manifest(
    *,
    label_rows: list[Mapping[str, str]],
    audit_rows: Mapping[str, Mapping[str, str]],
    vision_rows: Mapping[str, Mapping[str, str]],
    audio_rows: Mapping[str, Mapping[str, str]],
    asr_rows: Mapping[str, Mapping[str, str]],
    alignment_rows: Mapping[str, Mapping[str, str]],
    source_reviews: Mapping[str, Mapping[str, str]],
    alignment_reviews: Mapping[str, Mapping[str, str]],
    review_mode: str,
    vision_low_valid_ratio: float,
) -> ManifestResult:
    """按标签表顺序生成质量总账；不复制原始文本到CSV。"""
    expected = {row["sample_id"] for row in label_rows}
    if not set(alignment_reviews) <= expected:
        raise ManifestDataError("对齐人工分类包含标签表之外的样本")

    source_manifest = assemble_source_manifest(
        label_rows=label_rows,
        audit_rows=audit_rows,
        vision_rows=vision_rows,
        audio_rows=audio_rows,
        asr_rows=asr_rows,
        source_reviews=source_reviews,
        review_mode=review_mode,
        vision_low_valid_ratio=vision_low_valid_ratio,
    )
    records: list[dict[str, Any]] = []
    for label_row, source_row in zip(label_rows, source_manifest.rows):
        sample_id = label_row["sample_id"]
        if source_row["source_final_decision"] == "keep":
            if sample_id not in alignment_rows:
                raise ManifestDataError(f"保留样本缺少CTC对齐记录：{sample_id}")
            automatic_alignment = automatic_alignment_decision(
                alignment_rows[sample_id]
            )
            alignment = merge_alignment_review(
                sample_id,
                automatic_alignment,
                alignment_reviews,
                review_mode,
            )
            alignment_values = {
                "alignment_auto_status": alignment.auto_status,
                "alignment_review_required": alignment.review_required,
                "alignment_review_status": alignment.review_status,
                "alignment_review_decision": alignment.review_decision,
                "alignment_final_status": alignment.final_status,
                "alignment_decision_source": alignment.decision_source,
                "model_usable": alignment.model_usable,
            }
        else:
            alignment_values = {
                "alignment_auto_status": "not_applicable",
                "alignment_review_required": False,
                "alignment_review_status": "not_required",
                "alignment_review_decision": "not_reviewed",
                "alignment_final_status": "not_applicable",
                "alignment_decision_source": "not_applicable",
                "model_usable": False,
            }

        records.append(
            {
                **source_row,
                **alignment_values,
            }
        )

    final_source_counts = Counter(row["source_final_decision"] for row in records)
    final_reason_counts = Counter(
        row["source_final_reason"]
        for row in records
        if row["source_final_reason"]
    )
    alignment_counts = Counter(row["alignment_final_status"] for row in records)
    summary = {
        "sample_count": len(records),
        "source_keep_count": final_source_counts.get("keep", 0),
        "source_exclude_count": final_source_counts.get("exclude", 0),
        "source_exclusion_reasons": dict(sorted(final_reason_counts.items())),
        "alignment_final_status_counts": dict(sorted(alignment_counts.items())),
        "model_usable_count": sum(bool(row["model_usable"]) for row in records),
        "source_review_completed_count": sum(
            row["source_review_status"] == "completed" for row in records
        ),
        "alignment_review_completed_count": sum(
            row["alignment_review_status"] == "completed" for row in records
        ),
        "automatic_source_agreement": source_manifest.summary[
            "automatic_source_agreement"
        ],
    }
    return ManifestResult(records, summary)


def write_quality_manifest(path: Path, result: ManifestResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUALITY_MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(result.rows)


def write_source_manifest(path: Path, result: ManifestResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOURCE_MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(result.rows)


def build_source_manifest_from_config(config: PipelineConfig) -> ManifestResult:
    """读取阶段1、3、4、5结果，写出不依赖CTC的源材料质量清单。"""
    label_rows = _read_label_index(
        config.project_path("data", "excel_path"),
        config.value("data", "main_sheet"),
    )
    expected_count = config.value("project", "expected_sample_count")
    if len(label_rows) != expected_count:
        raise ManifestDataError(
            f"标签样本数应为{expected_count}，实际为{len(label_rows)}"
        )
    audit_rows = _read_indexed_csv(
        config.project_path("artifacts", "audit_inventory_csv"),
        required_fields={"sample_id", "video_id", "clip_id"},
    )
    vision_rows = _read_indexed_csv(
        config.project_path("artifacts", "vision_inventory_csv"),
        required_fields={"sample_id", "status", "valid_frame_count", "valid_ratio"},
    )
    audio_rows = _read_indexed_csv(
        config.project_path("artifacts", "audio_inventory_csv"),
        required_fields={"sample_id", "signal_activity_status"},
    )
    asr_rows = _read_indexed_csv(
        config.project_path("artifacts", "asr_inventory_csv"),
        required_fields={"sample_id", "text_check_status"},
    )
    mode = config.value("review", "default_mode")
    source_reviews = read_review_csv(
        config.project_path("review", "source_review_csv"),
        allowed_decisions=SOURCE_DECISIONS,
        missing_ok=mode != "required",
    )
    result = assemble_source_manifest(
        label_rows=label_rows,
        audit_rows=audit_rows,
        vision_rows=vision_rows,
        audio_rows=audio_rows,
        asr_rows=asr_rows,
        source_reviews=source_reviews,
        review_mode=mode,
        vision_low_valid_ratio=float(config.value("vision", "low_valid_ratio")),
    )
    write_source_manifest(config.output_path("source_manifest_csv"), result)
    return result


def build_quality_manifest_from_config(config: PipelineConfig) -> ManifestResult:
    """从统一配置解析各阶段文件并写出质量总账。"""
    label_rows = _read_label_index(
        config.project_path("data", "excel_path"),
        config.value("data", "main_sheet"),
    )
    expected_count = config.value("project", "expected_sample_count")
    if len(label_rows) != expected_count:
        raise ManifestDataError(
            f"标签样本数应为{expected_count}，实际为{len(label_rows)}"
        )
    paths = {
        key: config.project_path("artifacts", key)
        for key in (
            "audit_inventory_csv",
            "vision_inventory_csv",
            "audio_inventory_csv",
            "asr_inventory_csv",
            "alignment_inventory_csv",
        )
    }
    audit_rows = _read_indexed_csv(
        paths["audit_inventory_csv"],
        required_fields={"sample_id", "video_id", "clip_id"},
    )
    vision_rows = _read_indexed_csv(
        paths["vision_inventory_csv"],
        required_fields={"sample_id", "status", "valid_frame_count", "valid_ratio"},
    )
    audio_rows = _read_indexed_csv(
        paths["audio_inventory_csv"],
        required_fields={"sample_id", "signal_activity_status"},
    )
    asr_rows = _read_indexed_csv(
        paths["asr_inventory_csv"],
        required_fields={"sample_id", "text_check_status"},
    )
    alignment_rows = _read_indexed_csv(
        paths["alignment_inventory_csv"],
        required_fields={"sample_id", "status", "review_recommended", "review_reasons"},
    )
    mode = config.value("review", "default_mode")
    source_reviews = read_review_csv(
        config.project_path("review", "source_review_csv"),
        allowed_decisions=SOURCE_DECISIONS,
        missing_ok=mode != "required",
    )
    alignment_reviews = read_review_csv(
        config.project_path("review", "alignment_review_csv"),
        allowed_decisions=ALIGNMENT_DECISIONS,
        missing_ok=mode != "required",
    )
    result = assemble_quality_manifest(
        label_rows=label_rows,
        audit_rows=audit_rows,
        vision_rows=vision_rows,
        audio_rows=audio_rows,
        asr_rows=asr_rows,
        alignment_rows=alignment_rows,
        source_reviews=source_reviews,
        alignment_reviews=alignment_reviews,
        review_mode=mode,
        vision_low_valid_ratio=float(config.value("vision", "low_valid_ratio")),
    )
    write_quality_manifest(config.output_path("quality_manifest_csv"), result)
    return result
