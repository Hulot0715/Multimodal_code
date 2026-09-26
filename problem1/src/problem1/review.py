"""自动质量门控与可选人工复核。

自动规则是主流程，人工反馈只作用于自动规则已经标记为需要复核的样本。
支持三种模式：

``automatic``
    完全忽略人工反馈。
``optional``
    有有效人工反馈时采用；缺失时回退自动规则。
``required``
    所有触发复核的样本必须完成反馈，否则停止最终封装。
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


REVIEW_MODES = {"automatic", "optional", "required"}
SOURCE_DECISIONS = {"keep", "exclude"}
SOURCE_REASONS = {
    "audio_text_mismatch",
    "language_mismatch",
    "no_speech",
    "missing_face",
    "media_decode_failed",
}
ALIGNMENT_DECISIONS = {"accept", "exclude", "realign"}

SOURCE_REVIEW_FIELDS = [
    "video_id",
    "clip_id",
    "human_decision",
    "human_reason",
]

ALIGNMENT_REVIEW_FIELDS = [
    "video_id",
    "clip_id",
    "human_decision",
]

SAMPLE_ID_SEPARATOR = "$_$"


class ReviewDataError(ValueError):
    """输入清单或人工反馈的字段和值不合法。"""


class PendingReviewError(ReviewDataError):
    """required模式下仍存在尚未完成的复核。"""


@dataclass(frozen=True)
class AutomaticSourceDecision:
    decision: str
    reason: str
    review_required: bool
    triggers: tuple[str, ...]


@dataclass(frozen=True)
class SourceDecisionResult:
    sample_id: str
    auto_decision: str
    auto_reason: str
    review_required: bool
    review_triggers: tuple[str, ...]
    review_status: str
    review_decision: str
    final_decision: str
    final_reason: str
    decision_source: str


@dataclass(frozen=True)
class AutomaticAlignmentDecision:
    status: str
    review_required: bool
    triggers: tuple[str, ...]


@dataclass(frozen=True)
class AlignmentDecisionResult:
    sample_id: str
    auto_status: str
    review_required: bool
    review_triggers: tuple[str, ...]
    review_status: str
    review_decision: str
    final_status: str
    decision_source: str
    model_usable: bool


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _split_sample_id(sample_id: str) -> tuple[str, str]:
    """把内部sample_id还原为题目给定的video_id和clip_id。"""
    parts = sample_id.rsplit(SAMPLE_ID_SEPARATOR, 1)
    if len(parts) != 2 or not all(parts):
        raise ReviewDataError(f"sample_id格式无效：{sample_id!r}")
    return parts[0], parts[1]


def _review_sample_id(row: Mapping[str, Any], line_number: int) -> str:
    """兼容旧式sample_id和题目式video_id、clip_id两种复核表。"""
    sample_id = _clean(row.get("sample_id"))
    video_id = _clean(row.get("video_id"))
    clip_id = _clean(row.get("clip_id"))
    if sample_id:
        if video_id or clip_id:
            if not video_id or not clip_id:
                raise ReviewDataError(
                    f"人工复核文件第{line_number}行video_id或clip_id缺失"
                )
            expected = f"{video_id}{SAMPLE_ID_SEPARATOR}{clip_id}"
            if sample_id != expected:
                raise ReviewDataError(
                    f"人工复核文件第{line_number}行sample_id与video_id、clip_id不一致"
                )
        return sample_id
    if not video_id or not clip_id:
        raise ReviewDataError(
            f"人工复核文件第{line_number}行必须提供sample_id，"
            "或同时提供video_id和clip_id"
        )
    return f"{video_id}{SAMPLE_ID_SEPARATOR}{clip_id}"


def _review_index_fields(row: Mapping[str, Any], sample_id: str) -> dict[str, str]:
    """生成用于回查题目原始表的video_id和clip_id。"""
    fallback_video_id, fallback_clip_id = _split_sample_id(sample_id)
    video_id = _clean(row.get("video_id")) or fallback_video_id
    clip_id = _clean(row.get("clip_id")) or fallback_clip_id
    expected = f"{video_id}{SAMPLE_ID_SEPARATOR}{clip_id}"
    if expected != sample_id:
        raise ReviewDataError(f"样本 {sample_id} 的video_id、clip_id与sample_id不一致")
    return {
        "video_id": video_id,
        "clip_id": clip_id,
    }


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    text = _clean(value).lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", ""}:
        return False
    raise ReviewDataError(f"{name} 不是合法布尔值：{value!r}")


def automatic_source_decision(row: Mapping[str, Any]) -> AutomaticSourceDecision:
    """根据预先固定的信号、ASR和视觉规则产生源材料自动判断。

    规则优先级：媒体失败 > 无有效语音 > ASR高风险 > 其余保留。
    视觉低置信度只触发复核和局部mask，不单独自动删除整个样本。
    """
    signal_status = _clean(row.get("signal_activity_status")).lower()
    asr_status = _clean(row.get("asr_status", row.get("text_check_status"))).lower()
    vision_status = _clean(row.get("vision_status")).lower()
    vision_flag = _clean(row.get("vision_quality_flag")).lower()

    allowed_signal = {"active_candidate", "near_silent"}
    allowed_asr = {"consistent", "manual_review", "high_risk", "skipped_no_speech", "failed"}
    allowed_vision_status = {"success", "failed"}
    allowed_vision_flag = {"acceptable", "low_valid_ratio", "no_valid_face"}
    if signal_status not in allowed_signal:
        raise ReviewDataError(f"未知 signal_activity_status：{signal_status!r}")
    if asr_status not in allowed_asr:
        raise ReviewDataError(f"未知 asr_status：{asr_status!r}")
    if vision_status not in allowed_vision_status:
        raise ReviewDataError(f"未知 vision_status：{vision_status!r}")
    if vision_flag not in allowed_vision_flag:
        raise ReviewDataError(f"未知 vision_quality_flag：{vision_flag!r}")

    triggers: list[str] = []
    if vision_flag == "low_valid_ratio":
        triggers.append("vision_low_valid_ratio")
    elif vision_flag == "no_valid_face":
        triggers.append("vision_no_valid_face")

    if vision_status == "failed" or asr_status == "failed":
        triggers.insert(0, "media_or_extractor_failed")
        return AutomaticSourceDecision("exclude", "media_decode_failed", True, tuple(triggers))
    if signal_status == "near_silent" or asr_status == "skipped_no_speech":
        triggers.insert(0, "no_speech")
        return AutomaticSourceDecision("exclude", "no_speech", True, tuple(triggers))
    if asr_status == "high_risk":
        triggers.insert(0, "asr_high_risk")
        return AutomaticSourceDecision(
            "exclude", "audio_text_mismatch", True, tuple(triggers)
        )
    if asr_status == "manual_review":
        triggers.insert(0, "asr_borderline")
    return AutomaticSourceDecision("keep", "", bool(triggers), tuple(triggers))


def automatic_alignment_decision(row: Mapping[str, Any]) -> AutomaticAlignmentDecision:
    status = _clean(row.get("status")).lower()
    if status not in {"success", "failed"}:
        raise ReviewDataError(f"未知CTC状态：{status!r}")
    if status == "failed":
        return AutomaticAlignmentDecision(
            "alignment_failed", True, ("alignment_failed",)
        )
    review_recommended = _as_bool(row.get("review_recommended"), "review_recommended")
    reasons = tuple(
        item for item in _clean(row.get("review_reasons")).split("|") if item
    )
    if review_recommended:
        return AutomaticAlignmentDecision(
            "aligned_with_warning", True, reasons or ("low_ctc_confidence",)
        )
    return AutomaticAlignmentDecision("aligned", False, ())


def _review_status_and_row(
    sample_id: str,
    review_required: bool,
    review_rows: Mapping[str, Mapping[str, Any]],
    mode: str,
    allowed_decisions: set[str],
) -> tuple[str, str, Mapping[str, Any] | None]:
    if mode not in REVIEW_MODES:
        raise ReviewDataError(f"未知复核模式：{mode!r}")
    if mode == "automatic":
        status = "not_used" if review_required else "not_required"
        return status, "not_reviewed", None
    row = review_rows.get(sample_id)
    decision = _clean(row.get("human_decision") if row else "").lower()
    # 自动通过样本也允许人工主动标记异常；没有填写时才保持not_required。
    if not review_required and not decision:
        return "not_required", "not_reviewed", None
    if not decision:
        if mode == "required":
            raise PendingReviewError(f"样本 {sample_id} 尚未完成人工复核")
        return "not_provided", "not_reviewed", None
    if decision not in allowed_decisions:
        raise ReviewDataError(f"样本 {sample_id} 的人工结论无效：{decision!r}")
    return "completed", decision, row


def merge_source_review(
    sample_id: str,
    automatic: AutomaticSourceDecision,
    review_rows: Mapping[str, Mapping[str, Any]],
    mode: str,
) -> SourceDecisionResult:
    status, decision, review_row = _review_status_and_row(
        sample_id, automatic.review_required, review_rows, mode, SOURCE_DECISIONS
    )
    if status != "completed":
        source = "automatic_rule" if not automatic.review_required else "automatic_fallback"
        return SourceDecisionResult(
            sample_id,
            automatic.decision,
            automatic.reason,
            automatic.review_required,
            automatic.triggers,
            status,
            decision,
            automatic.decision,
            automatic.reason,
            source,
        )

    if decision == "exclude":
        reason = _clean(review_row.get("human_reason"))
        if reason not in SOURCE_REASONS:
            raise ReviewDataError(
                f"样本 {sample_id} 被人工排除时必须填写合法 human_reason"
            )
        final_reason = reason
    else:
        final_reason = ""
    source = (
        "human_confirmation" if decision == automatic.decision else "human_override"
    )
    return SourceDecisionResult(
        sample_id,
        automatic.decision,
        automatic.reason,
        automatic.review_required,
        automatic.triggers,
        status,
        decision,
        decision,
        final_reason,
        source,
    )


def merge_alignment_review(
    sample_id: str,
    automatic: AutomaticAlignmentDecision,
    review_rows: Mapping[str, Mapping[str, Any]],
    mode: str,
) -> AlignmentDecisionResult:
    status, decision, review_row = _review_status_and_row(
        sample_id, automatic.review_required, review_rows, mode, ALIGNMENT_DECISIONS
    )
    if status != "completed":
        source = "automatic_rule" if not automatic.review_required else "automatic_fallback"
        final_status = automatic.status
    elif decision == "accept":
        if automatic.status == "alignment_failed":
            raise ReviewDataError(
                f"样本 {sample_id} 的CTC对齐失败，不能直接人工标记为accept"
            )
        final_status = "aligned"
        source = (
            "human_confirmation"
            if automatic.status in {"aligned", "aligned_with_warning"}
            else "human_override"
        )
    elif decision == "exclude":
        final_status = "alignment_failed"
        source = "human_override"
    else:
        final_status = "realign_required"
        source = "human_override"
    model_usable = final_status in {"aligned", "aligned_with_warning"}
    return AlignmentDecisionResult(
        sample_id,
        automatic.status,
        automatic.review_required,
        automatic.triggers,
        status,
        decision,
        final_status,
        source,
        model_usable,
    )


def read_review_csv(
    path: Path,
    *,
    allowed_decisions: set[str],
    missing_ok: bool = False,
) -> dict[str, dict[str, str]]:
    """读取人工反馈。空结论保留为待复核，重复sample_id直接报错。"""
    if not path.exists():
        if missing_ok:
            return {}
        raise ReviewDataError(f"人工复核文件不存在：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"human_decision"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ReviewDataError(f"人工复核文件缺少字段：{sorted(missing)}")
        fields = set(reader.fieldnames or [])
        if "sample_id" not in fields and not {"video_id", "clip_id"} <= fields:
            raise ReviewDataError(
                "人工复核文件必须包含sample_id，或同时包含video_id和clip_id"
            )
        rows: dict[str, dict[str, str]] = {}
        for line_number, source in enumerate(reader, start=2):
            sample_id = _review_sample_id(source, line_number)
            if sample_id in rows:
                raise ReviewDataError(f"人工复核文件存在重复sample_id：{sample_id}")
            row = {key: _clean(value) for key, value in source.items() if key is not None}
            row["sample_id"] = sample_id
            decision = row.get("human_decision", "").lower()
            if decision and decision not in allowed_decisions:
                raise ReviewDataError(f"样本 {sample_id} 的人工结论无效：{decision!r}")
            rows[sample_id] = row
    return rows


def write_source_review_template(
    path: Path, rows: Iterable[Mapping[str, Any]]
) -> int:
    """为触发源材料复核的样本生成可填写CSV。"""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        sample_id = _clean(row.get("sample_id"))
        if not sample_id or sample_id in seen:
            raise ReviewDataError(f"质量清单sample_id为空或重复：{sample_id!r}")
        seen.add(sample_id)
        automatic = automatic_source_decision(row)
        if not automatic.review_required:
            continue
        record = _review_index_fields(row, sample_id)
        record.update({"human_decision": "", "human_reason": ""})
        records.append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOURCE_REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return len(records)


def write_alignment_review_template(
    path: Path, rows: Iterable[Mapping[str, Any]]
) -> int:
    """为CTC失败或低置信度样本生成可填写CSV。"""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        sample_id = _clean(row.get("sample_id"))
        if not sample_id or sample_id in seen:
            raise ReviewDataError(f"对齐清单sample_id为空或重复：{sample_id!r}")
        seen.add(sample_id)
        automatic = automatic_alignment_decision(row)
        if not automatic.review_required:
            continue
        record = _review_index_fields(row, sample_id)
        record.update({"human_decision": ""})
        records.append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ALIGNMENT_REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return len(records)


def source_agreement_statistics(results: Iterable[SourceDecisionResult]) -> dict[str, Any]:
    """把已完成人工复核的样本作为参照，统计自动筛选的一致性。"""
    reviewed = [item for item in results if item.review_status == "completed"]
    true_positive = sum(
        item.auto_decision == "exclude" and item.review_decision == "exclude"
        for item in reviewed
    )
    false_positive = sum(
        item.auto_decision == "exclude" and item.review_decision == "keep"
        for item in reviewed
    )
    false_negative = sum(
        item.auto_decision == "keep" and item.review_decision == "exclude"
        for item in reviewed
    )
    true_negative = sum(
        item.auto_decision == "keep" and item.review_decision == "keep"
        for item in reviewed
    )
    total = len(reviewed)

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    precision = ratio(true_positive, true_positive + false_positive)
    recall = ratio(true_positive, true_positive + false_negative)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    return {
        "reviewed_count": total,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "accuracy": ratio(true_positive + true_negative, total),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positive_class": "exclude",
    }


def finite_optional_float(value: Any) -> float | None:
    """报告层读取可选数值时使用；空值返回None，非有限值报错。"""
    text = _clean(value)
    if not text:
        return None
    number = float(text)
    if not math.isfinite(number):
        raise ReviewDataError(f"数值不是有限数：{value!r}")
    return number
