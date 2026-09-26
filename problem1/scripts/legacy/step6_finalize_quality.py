"""阶段六：合并多阶段质量结果，生成最终样本清单。

本程序分别保留音频自动筛查、音频人工核验、视觉触发人工核验和最终决策。

视觉有效率只生成质量标记，不会单独触发样本删除。这样可以区分
“视频内容错配”和“内容对应但人脸短暂、遮挡或不可见”两类情况。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class QualityConfig:
    step1_inventory_csv: Path
    step3_vision_inventory_csv: Path
    step4_audio_inventory_csv: Path
    step5_asr_inventory_csv: Path
    human_review_xlsx: Path
    human_review_sheet: str
    confirmed_exclusion_sheet: str
    vision_review_csv: Path
    output_manifest_csv: Path
    summary_output_json: Path
    log_file: Path
    vision_low_valid_ratio: float


@dataclass(frozen=True)
class HumanReview:
    decision: str
    conclusion_raw: str
    issue_raw: str
    note_raw: str
    source_sheet: str


@dataclass(frozen=True)
class VisionReview:
    sample_decision: str
    review_trigger: str
    visual_usability: str
    issue_type: str
    note_raw: str


def parse_scalar(value: str) -> Any:
    value = value.strip()
    if not value:
        return ""
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none", "~"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def load_flat_config(path: Path) -> dict[str, Any]:
    values: dict[str, Any] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("-", "[", "{")) or ":" not in line:
                raise ValueError(f"配置第 {line_number} 行不是支持的扁平 key: value 格式")
            key, raw_value = line.split(":", 1)
            key = key.strip()
            if not key or key in values:
                raise ValueError(f"配置第 {line_number} 行的键为空或重复：{key!r}")
            values[key] = parse_scalar(raw_value)
    return values


def resolve_project_path(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_config(path: Path) -> QualityConfig:
    raw = load_flat_config(path)
    required = {
        "step1_inventory_csv",
        "step3_vision_inventory_csv",
        "step4_audio_inventory_csv",
        "step5_asr_inventory_csv",
        "human_review_xlsx",
        "human_review_sheet",
        "confirmed_exclusion_sheet",
        "vision_review_csv",
        "output_manifest_csv",
        "summary_output_json",
        "log_file",
        "vision_low_valid_ratio",
    }
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"配置缺少字段：{', '.join(missing)}")
    config = QualityConfig(
        step1_inventory_csv=resolve_project_path(raw["step1_inventory_csv"]),
        step3_vision_inventory_csv=resolve_project_path(raw["step3_vision_inventory_csv"]),
        step4_audio_inventory_csv=resolve_project_path(raw["step4_audio_inventory_csv"]),
        step5_asr_inventory_csv=resolve_project_path(raw["step5_asr_inventory_csv"]),
        human_review_xlsx=resolve_project_path(raw["human_review_xlsx"]),
        human_review_sheet=str(raw["human_review_sheet"]),
        confirmed_exclusion_sheet=str(raw["confirmed_exclusion_sheet"]),
        vision_review_csv=resolve_project_path(raw["vision_review_csv"]),
        output_manifest_csv=resolve_project_path(raw["output_manifest_csv"]),
        summary_output_json=resolve_project_path(raw["summary_output_json"]),
        log_file=resolve_project_path(raw["log_file"]),
        vision_low_valid_ratio=float(raw["vision_low_valid_ratio"]),
    )
    if not 0.0 <= config.vision_low_valid_ratio <= 1.0:
        raise ValueError("vision_low_valid_ratio 必须位于 [0, 1]")
    return config


def relative_to_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def configure_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("step6_finalize_quality")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def read_csv_index(path: Path, required_fields: set[str]) -> tuple[list[str], dict[str, dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV 缺少表头：{path}")
        missing = sorted(required_fields - set(reader.fieldnames))
        if missing:
            raise ValueError(f"{path.name} 缺少字段：{', '.join(missing)}")
        order: list[str] = []
        indexed: dict[str, dict[str, str]] = {}
        for row in reader:
            sample_id = (row.get("sample_id") or "").strip()
            if not sample_id:
                raise ValueError(f"{path.name} 存在空 sample_id")
            if sample_id in indexed:
                raise ValueError(f"{path.name} 存在重复 sample_id：{sample_id}")
            order.append(sample_id)
            indexed[sample_id] = dict(row)
    if not order:
        raise ValueError(f"CSV 没有数据行：{path}")
    return order, indexed


def text_value(value: Any) -> str:
    return "" if value is None else str(value).strip()


def find_header_row(worksheet: Any, required_headers: set[str]) -> tuple[int, dict[str, int]]:
    for row_number, values in enumerate(worksheet.iter_rows(values_only=True), start=1):
        header_map = {
            text_value(value): index
            for index, value in enumerate(values)
            if text_value(value)
        }
        if required_headers <= set(header_map):
            return row_number, header_map
        if row_number >= 30:
            break
    raise ValueError(f"工作表 {worksheet.title!r} 中未找到表头：{sorted(required_headers)}")


def normalize_human_decision(conclusion: str, issue: str) -> str:
    """把人工填写的自然语言结论归一为 keep、exclude 或 unresolved。"""
    combined = f"{conclusion} {issue}".strip().lower()
    if not combined:
        return "not_reviewed"
    exclude_tokens = ("排除", "异常", "完全不匹配", "无法对应", "不能对应")
    keep_tokens = ("保留", "完整出现", "能对应", "可对应", "无异常")
    if any(token in combined for token in exclude_tokens):
        return "exclude"
    if any(token in combined for token in keep_tokens):
        return "keep"
    if "待定" in combined:
        return "unresolved"
    return "unresolved"


def read_human_reviews(config: QualityConfig) -> dict[str, HumanReview]:
    workbook = load_workbook(config.human_review_xlsx, read_only=True, data_only=True)
    reviews: dict[str, HumanReview] = {}

    if config.human_review_sheet not in workbook.sheetnames:
        raise ValueError(f"缺少人工复核工作表：{config.human_review_sheet}")
    sheet = workbook[config.human_review_sheet]
    header_row, header = find_header_row(sheet, {"sample_id", "人工结论", "问题类型"})
    for values in sheet.iter_rows(min_row=header_row + 1, values_only=True):
        sample_id = text_value(values[header["sample_id"]])
        if not sample_id:
            continue
        conclusion = text_value(values[header["人工结论"]])
        issue = text_value(values[header["问题类型"]])
        note = text_value(values[header["备注"]]) if "备注" in header else ""
        decision = normalize_human_decision(conclusion, issue)
        reviews[sample_id] = HumanReview(
            decision=decision,
            conclusion_raw=conclusion,
            issue_raw=issue,
            note_raw=note,
            source_sheet=config.human_review_sheet,
        )

    if config.confirmed_exclusion_sheet in workbook.sheetnames:
        sheet = workbook[config.confirmed_exclusion_sheet]
        header_row, header = find_header_row(sheet, {"sample_id"})
        for values in sheet.iter_rows(min_row=header_row + 1, values_only=True):
            sample_id = text_value(values[header["sample_id"]])
            if not sample_id:
                continue
            issue = text_value(values[header["排除原因"]]) if "排除原因" in header else ""
            conclusion = text_value(values[header["核验结果"]]) if "核验结果" in header else ""
            reviews[sample_id] = HumanReview(
                decision="exclude",
                conclusion_raw=conclusion,
                issue_raw=issue,
                note_raw="",
                source_sheet=config.confirmed_exclusion_sheet,
            )
    workbook.close()
    return reviews


def read_vision_reviews(path: Path) -> dict[str, VisionReview]:
    """读取由视觉低置信度触发的人工多模态复核结论。"""
    required_fields = {
        "sample_id",
        "review_trigger",
        "visual_usability",
        "sample_decision",
        "issue_type",
        "review_note",
    }
    allowed_usability = {"usable", "limited_usable", "unusable"}
    allowed_decisions = {"keep", "exclude", "unresolved"}
    reviews: dict[str, VisionReview] = {}

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV 缺少表头：{path}")
        missing = sorted(required_fields - set(reader.fieldnames))
        if missing:
            raise ValueError(f"{path.name} 缺少字段：{', '.join(missing)}")

        for row_number, row in enumerate(reader, start=2):
            sample_id = text_value(row.get("sample_id"))
            if not sample_id:
                raise ValueError(f"{path.name} 第 {row_number} 行 sample_id 为空")
            if sample_id in reviews:
                raise ValueError(f"{path.name} 存在重复 sample_id：{sample_id}")

            visual_usability = text_value(row.get("visual_usability")).lower()
            sample_decision = text_value(row.get("sample_decision")).lower()
            if visual_usability not in allowed_usability:
                raise ValueError(
                    f"{path.name} 第 {row_number} 行 visual_usability 无效："
                    f"{visual_usability!r}"
                )
            if sample_decision not in allowed_decisions:
                raise ValueError(
                    f"{path.name} 第 {row_number} 行 sample_decision 无效："
                    f"{sample_decision!r}"
                )

            reviews[sample_id] = VisionReview(
                sample_decision=sample_decision,
                review_trigger=text_value(row.get("review_trigger")),
                visual_usability=visual_usability,
                issue_type=text_value(row.get("issue_type")),
                note_raw=text_value(row.get("review_note")),
            )

    return reviews


def finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def automatic_decision(audio: dict[str, str], asr: dict[str, str]) -> tuple[str, str]:
    if audio.get("status") != "success":
        return "review", "audio_extraction_failed"
    if audio.get("signal_activity_status") == "near_silent":
        return "exclude", "no_speech"
    asr_status = asr.get("text_check_status", "")
    if asr_status == "high_risk":
        return "exclude", "asr_high_risk"
    if asr_status in {"consistent", "manual_review"}:
        return "keep", ""
    return "review", f"asr_status_{asr_status or 'missing'}"


def vision_quality_flag(vision: dict[str, str], low_ratio: float) -> str:
    if vision.get("status") != "success":
        return "extraction_failed"
    valid_ratio = finite_float(vision.get("valid_ratio"))
    if valid_ratio is None:
        return "ratio_missing"
    if valid_ratio == 0.0:
        return "no_valid_face"
    if valid_ratio < low_ratio:
        return "low_valid_ratio"
    return "acceptable"


def corrected_decision(
    auto_decision: str,
    auto_reason: str,
    review: HumanReview | None,
) -> tuple[str, str, str]:
    if review is not None and review.decision in {"keep", "exclude"}:
        if review.decision == "exclude":
            if auto_reason == "no_speech" or "静音" in review.issue_raw or "无有效语音" in review.issue_raw:
                reason = "no_speech"
            elif "希伯来语" in review.issue_raw:
                reason = "language_mismatch"
            else:
                reason = "audio_text_mismatch"
        else:
            reason = ""
        return review.decision, reason, "audio_human_review"
    return auto_decision, auto_reason, "audio_automatic_rule"


def merge_final_decision(
    audio_decision: str,
    audio_reason: str,
    audio_source: str,
    vision_review: VisionReview | None,
) -> tuple[str, str, str]:
    """合并两个独立分支；任一分支确认排除时，样本即被排除。"""
    reasons: list[str] = []
    sources = [audio_source]

    if audio_decision == "exclude" and audio_reason:
        reasons.append(audio_reason)

    if vision_review is not None:
        sources.append("vision_human_review")
        if vision_review.sample_decision == "exclude":
            reason = vision_review.issue_type or "vision_review_exclude"
            if reason not in reasons:
                reasons.append(reason)

    if audio_decision == "exclude" or (
        vision_review is not None and vision_review.sample_decision == "exclude"
    ):
        return "exclude", "|".join(reasons), "|".join(sources)

    if audio_decision not in {"keep", "exclude"} or (
        vision_review is not None and vision_review.sample_decision == "unresolved"
    ):
        return "review", "quality_review_unresolved", "|".join(sources)

    return "keep", "", "|".join(sources)


def comparison_label(auto_decision: str, review: HumanReview | None) -> str:
    if review is None or review.decision not in {"keep", "exclude"}:
        return "not_reviewed"
    return "agree" if auto_decision == review.decision else "disagree"


def binary_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for row in rows:
        predicted = row["audio_auto_decision"]
        actual = row["audio_review_decision"]
        if predicted not in {"keep", "exclude"} or actual not in {"keep", "exclude"}:
            continue
        if predicted == "exclude" and actual == "exclude":
            tp += 1
        elif predicted == "exclude" and actual == "keep":
            fp += 1
        elif predicted == "keep" and actual == "exclude":
            fn += 1
        else:
            tn += 1
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    accuracy = (tp + tn) / total if total else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "reviewed_count": total,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "positive_class": "exclude",
    }


OUTPUT_FIELDS = [
    "sample_id",
    "video_id",
    "clip_id",
    "raw_text",
    "label",
    "annotation",
    "video_path",
    "duration_seconds",
    "fps",
    "audio_path",
    "signal_activity_status",
    "active_frame_ratio",
    "asr_text",
    "wer",
    "cer",
    "word_recall",
    "asr_status",
    "vision_status",
    "vision_valid_ratio",
    "vision_confidence_mean",
    "vision_quality_flag",
    "audio_auto_decision",
    "audio_auto_exclusion_reason",
    "audio_review_decision",
    "audio_review_conclusion",
    "audio_review_issue",
    "audio_review_note",
    "audio_review_source",
    "audio_auto_vs_review",
    "vision_review_decision",
    "vision_review_trigger",
    "vision_review_usability",
    "vision_review_issue",
    "vision_review_note",
    "final_decision",
    "final_exclusion_reason",
    "decision_source",
]


def build_manifest(
    config: QualityConfig,
    order: list[str],
    step1: dict[str, dict[str, str]],
    vision: dict[str, dict[str, str]],
    audio: dict[str, dict[str, str]],
    asr: dict[str, dict[str, str]],
    reviews: dict[str, HumanReview],
    vision_reviews: dict[str, VisionReview],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample_id in order:
        base = step1[sample_id]
        vision_row = vision[sample_id]
        audio_row = audio[sample_id]
        asr_row = asr[sample_id]
        review = reviews.get(sample_id)
        vision_review = vision_reviews.get(sample_id)
        auto, auto_reason = automatic_decision(audio_row, asr_row)
        audio_final, audio_reason, audio_source = corrected_decision(
            auto, auto_reason, review
        )
        final, final_reason, decision_source = merge_final_decision(
            audio_final,
            audio_reason,
            audio_source,
            vision_review,
        )
        rows.append(
            {
                "sample_id": sample_id,
                "video_id": base["video_id"],
                "clip_id": base["clip_id"],
                "raw_text": base["raw_text"],
                "label": base["label"],
                "annotation": base["annotation_raw"],
                "video_path": base["video_path"],
                "duration_seconds": base["duration_seconds"],
                "fps": base["fps"],
                "audio_path": audio_row["audio_path"],
                "signal_activity_status": audio_row["signal_activity_status"],
                "active_frame_ratio": audio_row["active_frame_ratio"],
                "asr_text": asr_row["asr_text_raw"],
                "wer": asr_row["wer"],
                "cer": asr_row["cer"],
                "word_recall": asr_row["word_recall"],
                "asr_status": asr_row["text_check_status"],
                "vision_status": vision_row["status"],
                "vision_valid_ratio": vision_row["valid_ratio"],
                "vision_confidence_mean": vision_row["confidence_mean"],
                "vision_quality_flag": vision_quality_flag(
                    vision_row, config.vision_low_valid_ratio
                ),
                "audio_auto_decision": auto,
                "audio_auto_exclusion_reason": auto_reason,
                "audio_review_decision": review.decision if review else "not_reviewed",
                "audio_review_conclusion": review.conclusion_raw if review else "",
                "audio_review_issue": review.issue_raw if review else "",
                "audio_review_note": review.note_raw if review else "",
                "audio_review_source": review.source_sheet if review else "",
                "audio_auto_vs_review": comparison_label(auto, review),
                "vision_review_decision": (
                    vision_review.sample_decision if vision_review else "not_reviewed"
                ),
                "vision_review_trigger": (
                    vision_review.review_trigger if vision_review else ""
                ),
                "vision_review_usability": (
                    vision_review.visual_usability if vision_review else "not_reviewed"
                ),
                "vision_review_issue": (
                    vision_review.issue_type if vision_review else ""
                ),
                "vision_review_note": vision_review.note_raw if vision_review else "",
                "final_decision": final,
                "final_exclusion_reason": final_reason,
                "decision_source": decision_source,
            }
        )
    return rows


def validate_key_sets(
    order: list[str],
    named_indexes: dict[str, dict[str, dict[str, str]]],
    reviews: dict[str, HumanReview],
    vision_reviews: dict[str, VisionReview],
    vision: dict[str, dict[str, str]],
    low_ratio: float,
) -> None:
    expected = set(order)
    for name, index in named_indexes.items():
        missing = sorted(expected - set(index))
        extra = sorted(set(index) - expected)
        if missing or extra:
            raise ValueError(
                f"{name} 的 sample_id 集合不一致：缺少 {missing[:5]}，多出 {extra[:5]}"
            )
    unknown_reviews = sorted(set(reviews) - expected)
    if unknown_reviews:
        raise ValueError(f"音频人工核验表包含未知 sample_id：{unknown_reviews[:5]}")

    unknown_vision_reviews = sorted(set(vision_reviews) - expected)
    if unknown_vision_reviews:
        raise ValueError(
            f"视觉人工核验表包含未知 sample_id：{unknown_vision_reviews[:5]}"
        )

    flagged = {
        sample_id
        for sample_id, row in vision.items()
        if vision_quality_flag(row, low_ratio) != "acceptable"
    }
    missing_vision_reviews = sorted(flagged - set(vision_reviews))
    if missing_vision_reviews:
        raise ValueError(
            "以下视觉异常样本尚未完成人工核验："
            f"{missing_vision_reviews[:5]}"
        )


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def build_summary(
    config: QualityConfig,
    rows: list[dict[str, Any]],
    run_started_at: str,
    run_finished_at: str,
) -> tuple[dict[str, Any], int]:
    auto_counts = Counter(row["audio_auto_decision"] for row in rows)
    final_counts = Counter(row["final_decision"] for row in rows)
    vision_counts = Counter(row["vision_quality_flag"] for row in rows)
    vision_review_counts = Counter(row["vision_review_decision"] for row in rows)
    vision_usability_counts = Counter(
        row["vision_review_usability"]
        for row in rows
        if row["vision_review_decision"] != "not_reviewed"
    )
    disagreements = [
        row for row in rows if row["audio_auto_vs_review"] == "disagree"
    ]
    unresolved = [
        row for row in rows
        if row["final_decision"] not in {"keep", "exclude"}
        or row["audio_review_decision"] == "unresolved"
        or row["vision_review_decision"] == "unresolved"
    ]
    asr_review_rows = [
        row for row in rows
        if row["audio_review_source"] == config.human_review_sheet
    ]
    all_review_rows = [
        row for row in rows
        if row["audio_review_decision"] in {"keep", "exclude"}
    ]
    audit_complete = not unresolved
    exit_code = 0 if audit_complete else 1
    summary = {
        "run_started_at": run_started_at,
        "run_finished_at": run_finished_at,
        "audit_complete": audit_complete,
        "exit_code": exit_code,
        "input_sample_count": len(rows),
        "audio_automatic_decision_counts": dict(sorted(auto_counts.items())),
        "final_decision_counts": dict(sorted(final_counts.items())),
        "vision_quality_flag_counts": dict(sorted(vision_counts.items())),
        "vision_triggered_review_counts": dict(sorted(vision_review_counts.items())),
        "vision_review_usability_counts": dict(sorted(vision_usability_counts.items())),
        "vision_rule_scope": (
            "vision_low_valid_ratio 触发人工复核，不单独触发样本删除"
        ),
        "vision_low_valid_ratio": config.vision_low_valid_ratio,
        "asr_rule_vs_audio_human_review": binary_metrics(asr_review_rows),
        "audio_gate_vs_all_audio_human_review": binary_metrics(all_review_rows),
        "audio_automatic_human_disagreement_count": len(disagreements),
        "audio_automatic_human_disagreements": [
            {
                "sample_id": row["sample_id"],
                "automatic": row["audio_auto_decision"],
                "human": row["audio_review_decision"],
                "final": row["final_decision"],
            }
            for row in disagreements
        ],
        "audio_automatic_excluded_samples": [
            row["sample_id"]
            for row in rows
            if row["audio_auto_decision"] == "exclude"
        ],
        "final_excluded_samples": [
            row["sample_id"] for row in rows if row["final_decision"] == "exclude"
        ],
        "final_kept_samples": [
            row["sample_id"] for row in rows if row["final_decision"] == "keep"
        ],
        "unresolved_samples": [row["sample_id"] for row in unresolved],
        "paths": {
            "step1_inventory_csv": relative_to_project(config.step1_inventory_csv),
            "step3_vision_inventory_csv": relative_to_project(config.step3_vision_inventory_csv),
            "step4_audio_inventory_csv": relative_to_project(config.step4_audio_inventory_csv),
            "step5_asr_inventory_csv": relative_to_project(config.step5_asr_inventory_csv),
            "human_review_xlsx": relative_to_project(config.human_review_xlsx),
            "vision_review_csv": relative_to_project(config.vision_review_csv),
            "output_manifest_csv": relative_to_project(config.output_manifest_csv),
            "summary_output_json": relative_to_project(config.summary_output_json),
            "log_file": relative_to_project(config.log_file),
        },
    }
    return summary, exit_code


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run(config: QualityConfig) -> int:
    logger = configure_logging(config.log_file)
    started = datetime.now().astimezone().isoformat()
    logger.info("[1/4] 读取阶段一、三、四、五清单")
    order, step1 = read_csv_index(
        config.step1_inventory_csv,
        {"sample_id", "video_id", "clip_id", "raw_text", "label", "annotation_raw", "video_path"},
    )
    _, vision = read_csv_index(
        config.step3_vision_inventory_csv,
        {"sample_id", "status", "valid_ratio", "confidence_mean"},
    )
    _, audio = read_csv_index(
        config.step4_audio_inventory_csv,
        {"sample_id", "status", "audio_path", "signal_activity_status", "active_frame_ratio"},
    )
    _, asr = read_csv_index(
        config.step5_asr_inventory_csv,
        {"sample_id", "asr_text_raw", "wer", "cer", "word_recall", "text_check_status"},
    )

    logger.info("[2/4] 读取音频与视觉人工核验结论")
    reviews = read_human_reviews(config)
    vision_reviews = read_vision_reviews(config.vision_review_csv)
    validate_key_sets(
        order,
        {"视觉清单": vision, "音频清单": audio, "ASR 清单": asr},
        reviews,
        vision_reviews,
        vision,
        config.vision_low_valid_ratio,
    )

    logger.info("[3/4] 合并自动筛查与两类人工核验结论")
    rows = build_manifest(
        config,
        order,
        step1,
        vision,
        audio,
        asr,
        reviews,
        vision_reviews,
    )
    write_manifest(config.output_manifest_csv, rows)

    logger.info("[4/4] 写出汇总报告")
    finished = datetime.now().astimezone().isoformat()
    summary, exit_code = build_summary(config, rows, started, finished)
    write_summary(config.summary_output_json, summary)
    logger.info(
        "完成：自动排除 %d 条，人工校正后排除 %d 条，保留 %d 条，退出码 %d",
        summary["audio_automatic_decision_counts"].get("exclude", 0),
        summary["final_decision_counts"].get("exclude", 0),
        summary["final_decision_counts"].get("keep", 0),
        exit_code,
    )
    return exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总自动质量筛查和人工核验结果")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "step6_quality.yaml",
        help="配置文件路径",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return run(build_config(args.config.resolve()))
    except Exception as exc:
        print(f"阶段六执行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
