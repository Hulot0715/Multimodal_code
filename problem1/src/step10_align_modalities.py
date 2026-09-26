"""阶段十：依据词级时间区间汇聚 BERT、COVAREP 和 OpenFace 特征。

阶段九给出的词时间以提取后的音频起点为零。COVAREP 使用同一音频时间轴，
可直接汇聚；OpenFace 时间戳已位于视频容器时间轴，因此需要加上音频流相对
容器起点的偏移量。输出保持可变词长，不在本阶段补齐到固定长度。
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import logging
import math
import pickle
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from openpyxl import load_workbook


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AlignmentConfig:
    quality_manifest_csv: Path
    excel_path: Path
    excel_sheet: str
    text_feature_pkl: Path
    audio_feature_pkl: Path
    vision_feature_pkl: Path
    alignment_pkl: Path
    output_pkl: Path
    inventory_csv: Path
    summary_json: Path
    log_file: Path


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


def build_config(path: Path) -> AlignmentConfig:
    raw = load_flat_config(path)
    required = {
        "quality_manifest_csv",
        "excel_path",
        "excel_sheet",
        "text_feature_pkl",
        "audio_feature_pkl",
        "vision_feature_pkl",
        "alignment_pkl",
        "output_pkl",
        "inventory_csv",
        "summary_json",
        "log_file",
    }
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"配置缺少字段：{', '.join(missing)}")
    return AlignmentConfig(
        quality_manifest_csv=resolve_project_path(raw["quality_manifest_csv"]),
        excel_path=resolve_project_path(raw["excel_path"]),
        excel_sheet=str(raw["excel_sheet"]),
        text_feature_pkl=resolve_project_path(raw["text_feature_pkl"]),
        audio_feature_pkl=resolve_project_path(raw["audio_feature_pkl"]),
        vision_feature_pkl=resolve_project_path(raw["vision_feature_pkl"]),
        alignment_pkl=resolve_project_path(raw["alignment_pkl"]),
        output_pkl=resolve_project_path(raw["output_pkl"]),
        inventory_csv=resolve_project_path(raw["inventory_csv"]),
        summary_json=resolve_project_path(raw["summary_json"]),
        log_file=resolve_project_path(raw["log_file"]),
    )


def configure_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("step10_align_modalities")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


class SafeNumpyUnpickler(pickle.Unpickler):
    """只允许读取本项目 PKL 使用的 NumPy 数组重建对象。"""

    ALLOWED = {
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"PKL 包含未允许的对象：{module}.{name}")


def load_numpy_pickle(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        value = SafeNumpyUnpickler(handle).load()
    if not isinstance(value, dict) or not isinstance(value.get("samples"), dict):
        raise ValueError(f"PKL 顶层必须包含 samples 字典：{path}")
    return value


def _as_bool(value: str, name: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"{name}不是合法布尔值：{value!r}")


def _read_label_rows(path: Path, sheet_name: str) -> list[dict[str, str]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise ValueError(f"标签文件缺少工作表：{sheet_name}")
        values = workbook[sheet_name].iter_rows(values_only=True)
        headers = [str(value).strip() if value is not None else "" for value in next(values)]
        required = {"video_id", "clip_id", "text", "label", "annotation"}
        missing = required - set(headers)
        if missing:
            raise ValueError(f"标签表缺少字段：{sorted(missing)}")
        rows: list[dict[str, str]] = []
        seen: set[str] = set()
        for values_row in values:
            row = {
                name: str(value).strip() if value is not None else ""
                for name, value in zip(headers, values_row)
            }
            if not any(row.values()):
                continue
            sample_id = f"{row['video_id']}$_${row['clip_id']}"
            if sample_id in seen:
                raise ValueError(f"标签表存在重复样本：{sample_id}")
            seen.add(sample_id)
            row["sample_id"] = sample_id
            row["raw_text"] = row["text"]
            rows.append(row)
        return rows
    finally:
        workbook.close()


def read_kept_manifest(
    path: Path, excel_path: Path, excel_sheet: str
) -> list[dict[str, str]]:
    required = {
        "video_id",
        "clip_id",
        "source_final_decision",
        "alignment_final_status",
        "model_usable",
    }
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("质量清单缺少表头")
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"质量清单缺少字段：{', '.join(missing)}")
        quality_rows = [
            {key: (value or "").strip() for key, value in row.items()}
            for row in reader
        ]
    labels = _read_label_rows(excel_path, excel_sheet)
    label_ids = [row["sample_id"] for row in labels]
    quality_ids = [f"{row['video_id']}$_${row['clip_id']}" for row in quality_rows]
    if quality_ids != label_ids:
        raise ValueError("最终质量总账与标签表的样本ID或顺序不一致")

    rows: list[dict[str, str]] = []
    for quality, label in zip(quality_rows, labels):
        if not _as_bool(quality["model_usable"], "model_usable"):
            continue
        if quality["source_final_decision"] != "keep":
            raise ValueError(f"样本 {label['sample_id']} 状态矛盾：源材料已排除但可建模")
        if quality["alignment_final_status"] not in {"aligned", "aligned_with_warning"}:
            raise ValueError(f"样本 {label['sample_id']} 状态矛盾：对齐不可用但可建模")
        rows.append({**label, **quality, "sample_id": label["sample_id"]})
    ids = [row["sample_id"] for row in rows]
    if not rows:
        raise ValueError("最终质量总账中没有可建模样本")
    if any(not sample_id for sample_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("质量清单中的保留样本存在空或重复 sample_id")
    return rows


def validate_input_sets(
    manifest_rows: list[dict[str, str]],
    text_payload: dict[str, Any],
    audio_payload: dict[str, Any],
    vision_payload: dict[str, Any],
    alignment_payload: dict[str, Any],
) -> None:
    kept_ids = {row["sample_id"] for row in manifest_rows}
    text_ids = set(text_payload["samples"])
    audio_ids = set(audio_payload["samples"])
    alignment_ids = set(alignment_payload["samples"])
    vision_ids = set(vision_payload["samples"])
    if not kept_ids <= text_ids:
        raise ValueError("阶段七文本特征缺少最终可建模样本")
    if not kept_ids <= audio_ids:
        raise ValueError("阶段八语音特征缺少最终可建模样本")
    if not kept_ids <= alignment_ids:
        raise ValueError("阶段九对齐结果缺少最终可建模样本")
    missing_vision = sorted(kept_ids - vision_ids)
    if missing_vision:
        raise ValueError(f"视觉特征缺少 {len(missing_vision)} 个保留样本")


def require_finite_array(value: Any, name: str, ndim: int | None = None) -> np.ndarray:
    array = np.asarray(value)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} 应为 {ndim} 维数组，实际为 {array.ndim} 维")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError(f"{name} 包含非数值或非有限值")
    return array


def frame_intervals_from_timestamps(
    timestamps: np.ndarray, default_period_seconds: float = 1.0 / 30.0
) -> np.ndarray:
    """把帧中心时间转换为连续帧区间，便于按时间重叠进行加权平均。"""
    times = require_finite_array(timestamps, "视觉时间戳", ndim=1).astype(np.float64)
    if times.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if np.any(times < 0.0):
        raise ValueError("视觉时间戳不能为负")
    if times.size == 1:
        half = default_period_seconds / 2.0
        return np.asarray([[max(0.0, times[0] - half), times[0] + half]], dtype=np.float64)
    differences = np.diff(times)
    if np.any(differences <= 0.0):
        raise ValueError("视觉时间戳必须严格递增")
    midpoints = (times[:-1] + times[1:]) / 2.0
    starts = np.concatenate(([max(0.0, times[0] - differences[0] / 2.0)], midpoints))
    ends = np.concatenate((midpoints, [times[-1] + differences[-1] / 2.0]))
    return np.column_stack((starts, ends))


def validate_frame_data(
    features: Any,
    intervals: Any,
    feature_name: str,
    expected_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = require_finite_array(features, f"{feature_name}特征", ndim=2).astype(np.float32)
    frame_intervals = require_finite_array(intervals, f"{feature_name}帧区间", ndim=2).astype(np.float64)
    if matrix.shape[1] != expected_dim:
        raise ValueError(f"{feature_name}特征维度应为 {expected_dim}，实际为 {matrix.shape[1]}")
    if frame_intervals.shape != (matrix.shape[0], 2):
        raise ValueError(f"{feature_name}特征帧数与时间区间数量不一致")
    if matrix.shape[0] == 0:
        raise ValueError(f"{feature_name}没有可用帧")
    if np.any(frame_intervals[:, 0] < 0.0) or np.any(frame_intervals[:, 1] <= frame_intervals[:, 0]):
        raise ValueError(f"{feature_name}帧区间无效")
    if np.any(np.diff(frame_intervals[:, 0]) < 0.0):
        raise ValueError(f"{feature_name}帧区间未按时间排序")
    return matrix, frame_intervals


def overlap_weighted_pool(
    features: np.ndarray,
    frame_intervals: np.ndarray,
    target_intervals: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按帧与词时间窗的重叠时长加权平均。

    返回词级特征、是否有有效帧、有效帧数和有效重叠时长。没有有效帧时
    特征保持为零，同时 mask=False，后续模型不能把该零向量当作真实观测。
    """
    target = require_finite_array(target_intervals, "词时间区间", ndim=2).astype(np.float64)
    if target.shape[1] != 2 or np.any(target[:, 0] < 0.0) or np.any(target[:, 1] <= target[:, 0]):
        raise ValueError("词时间区间无效")
    if valid_mask is None:
        valid = np.ones(features.shape[0], dtype=bool)
    else:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != (features.shape[0],):
            raise ValueError("有效帧掩码长度与特征帧数不一致")

    pooled = np.zeros((target.shape[0], features.shape[1]), dtype=np.float32)
    masks = np.zeros(target.shape[0], dtype=bool)
    frame_counts = np.zeros(target.shape[0], dtype=np.int32)
    overlap_seconds = np.zeros(target.shape[0], dtype=np.float64)
    for index, (start, end) in enumerate(target):
        overlap = np.minimum(frame_intervals[:, 1], end) - np.maximum(frame_intervals[:, 0], start)
        selected = (overlap > 0.0) & valid
        if not np.any(selected):
            continue
        weights = overlap[selected]
        pooled[index] = np.average(features[selected], axis=0, weights=weights).astype(np.float32)
        masks[index] = True
        frame_counts[index] = int(np.count_nonzero(selected))
        overlap_seconds[index] = float(weights.sum())
    return pooled, masks, frame_counts, overlap_seconds


def build_aligned_sample(
    manifest_row: dict[str, str],
    text_sample: dict[str, Any],
    audio_sample: dict[str, Any],
    vision_sample: dict[str, Any],
    alignment_sample: dict[str, Any],
) -> dict[str, Any]:
    sample_id = manifest_row["sample_id"]
    raw_text = manifest_row["raw_text"]
    if str(text_sample.get("raw_text", "")) != raw_text:
        raise ValueError("阶段七原始文本与质量清单不一致")
    if str(alignment_sample.get("raw_text", "")) != raw_text:
        raise ValueError("阶段九原始文本与质量清单不一致")
    if str(vision_sample.get("raw_text", "")) != raw_text:
        raise ValueError("视觉特征原始文本与质量清单不一致")

    spoken_text = str(text_sample.get("spoken_text", text_sample.get("text", "")))
    if spoken_text != str(alignment_sample.get("spoken_text", alignment_sample.get("text", ""))):
        raise ValueError("阶段七与阶段九的口语文本不一致")
    words = list(text_sample.get("words", []))
    if not words or words != list(alignment_sample.get("words", [])):
        raise ValueError("阶段七与阶段九的词序列不一致")

    text_features = require_finite_array(text_sample.get("word_features"), "BERT词特征", ndim=2).astype(np.float32)
    if text_features.shape != (len(words), 768):
        raise ValueError(f"BERT词特征形状应为 ({len(words)}, 768)，实际为 {text_features.shape}")

    word_intervals_audio = require_finite_array(
        alignment_sample.get("word_intervals"), "CTC词时间区间", ndim=2
    ).astype(np.float64)
    if word_intervals_audio.shape != (len(words), 2):
        raise ValueError("CTC词时间区间数量与词数不一致")
    if np.any(word_intervals_audio[:, 0] < 0.0) or np.any(
        word_intervals_audio[:, 1] <= word_intervals_audio[:, 0]
    ):
        raise ValueError("CTC词时间区间无效")
    if np.any(np.diff(word_intervals_audio[:, 0]) < 0.0):
        raise ValueError("CTC词时间区间未按时间排序")

    audio_features, audio_intervals = validate_frame_data(
        audio_sample.get("features"), audio_sample.get("intervals"), "COVAREP", 74
    )
    audio_pooled, audio_mask, audio_counts, audio_overlap = overlap_weighted_pool(
        audio_features, audio_intervals, word_intervals_audio
    )

    vision_features = require_finite_array(
        vision_sample.get("features"), "OpenFace特征", ndim=2
    ).astype(np.float32)
    if vision_features.shape[1] != 49:
        raise ValueError(f"OpenFace特征维度应为49，实际为{vision_features.shape[1]}")
    vision_timestamps = require_finite_array(
        vision_sample.get("timestamps"), "OpenFace时间戳", ndim=1
    ).astype(np.float64)
    if vision_timestamps.shape != (vision_features.shape[0],):
        raise ValueError("OpenFace特征帧数与时间戳数量不一致")
    vision_intervals = frame_intervals_from_timestamps(vision_timestamps)
    vision_valid = np.asarray(vision_sample.get("valid_mask"), dtype=bool)
    if vision_valid.shape != (vision_features.shape[0],):
        raise ValueError("OpenFace有效帧掩码长度不一致")

    stream_timing = vision_sample.get("stream_timing", {})
    audio_offset = float(stream_timing.get("audio_offset_seconds", 0.0))
    if not math.isfinite(audio_offset) or audio_offset < 0.0:
        raise ValueError("音频流时间偏移无效")
    word_intervals_video = word_intervals_audio + audio_offset
    vision_pooled, vision_mask, vision_counts, vision_overlap = overlap_weighted_pool(
        vision_features, vision_intervals, word_intervals_video, vision_valid
    )

    confidence = require_finite_array(
        vision_sample.get("confidence"), "OpenFace置信度", ndim=1
    ).astype(np.float32)
    if confidence.shape != (vision_features.shape[0],):
        raise ValueError("OpenFace置信度长度不一致")
    confidence_pooled, confidence_mask, _, _ = overlap_weighted_pool(
        confidence[:, None], vision_intervals, word_intervals_video, vision_valid
    )
    if not np.array_equal(confidence_mask, vision_mask):
        raise ValueError("视觉特征与置信度的有效词掩码不一致")

    word_confidence = require_finite_array(
        alignment_sample.get("word_confidence"), "CTC词置信度", ndim=1
    ).astype(np.float32)
    if word_confidence.shape != (len(words),):
        raise ValueError("CTC词置信度数量与词数不一致")
    word_to_unit = np.asarray(alignment_sample.get("word_to_alignment_unit"), dtype=np.int32)
    if word_to_unit.shape != (len(words),):
        raise ValueError("词到对齐单元映射长度不一致")

    label = float(manifest_row["label"])
    if not math.isfinite(label):
        raise ValueError("情感标签不是有限数值")
    return {
        "sample_id": sample_id,
        "video_id": manifest_row["video_id"],
        "clip_id": manifest_row["clip_id"],
        "raw_text": raw_text,
        "spoken_text": spoken_text,
        "removed_annotations": list(text_sample.get("removed_annotations", [])),
        # 标签保存为普通 Python 浮点数，避免在 PKL 中引入额外的 NumPy 标量对象。
        "label": float(label),
        "annotation": manifest_row["annotation"],
        "words": words,
        "word_spans": np.asarray(text_sample.get("word_spans"), dtype=np.int32),
        "word_to_alignment_unit": word_to_unit,
        "word_intervals_audio": word_intervals_audio,
        "word_intervals_video": word_intervals_video,
        "alignment_confidence": word_confidence,
        "ctc_review_recommended": bool(alignment_sample.get("review_recommended", False)),
        "ctc_review_reasons": list(alignment_sample.get("review_reasons", [])),
        "text": text_features,
        "audio": audio_pooled,
        "vision": vision_pooled,
        "text_mask": np.ones(len(words), dtype=bool),
        "audio_mask": audio_mask,
        "vision_mask": vision_mask,
        "audio_frame_count": audio_counts,
        "vision_frame_count": vision_counts,
        "audio_overlap_seconds": audio_overlap,
        "vision_overlap_seconds": vision_overlap,
        "vision_confidence_mean": confidence_pooled[:, 0],
        "audio_offset_seconds": audio_offset,
    }


def smoke_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_smoke{path.suffix}")


def write_inventory(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "sample_id",
        "status",
        "word_count",
        "text_dim",
        "audio_dim",
        "vision_dim",
        "audio_covered_word_count",
        "vision_covered_word_count",
        "audio_coverage_ratio",
        "vision_coverage_ratio",
        "ctc_review_recommended",
        "audio_offset_seconds",
        "error_message",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run(config: AlignmentConfig, smoke_test: bool = False) -> int:
    output_pkl = smoke_path(config.output_pkl) if smoke_test else config.output_pkl
    inventory_csv = smoke_path(config.inventory_csv) if smoke_test else config.inventory_csv
    summary_json = smoke_path(config.summary_json) if smoke_test else config.summary_json
    log_file = smoke_path(config.log_file) if smoke_test else config.log_file
    logger = configure_logging(log_file)
    started = datetime.now().astimezone().isoformat()

    logger.info("[1/4] 读取最终质量总账、原始标签和四份阶段性PKL")
    manifest_rows = read_kept_manifest(
        config.quality_manifest_csv, config.excel_path, config.excel_sheet
    )
    text_payload = load_numpy_pickle(config.text_feature_pkl)
    audio_payload = load_numpy_pickle(config.audio_feature_pkl)
    vision_payload = load_numpy_pickle(config.vision_feature_pkl)
    alignment_payload = load_numpy_pickle(config.alignment_pkl)
    validate_input_sets(
        manifest_rows, text_payload, audio_payload, vision_payload, alignment_payload
    )
    if smoke_test:
        manifest_rows = manifest_rows[:1]

    logger.info("[2/4] 按CTC词时间窗汇聚BERT、COVAREP和OpenFace特征")
    output_samples: dict[str, dict[str, Any]] = {}
    inventory: list[dict[str, Any]] = []
    failed: list[str] = []
    for index, row in enumerate(manifest_rows, start=1):
        sample_id = row["sample_id"]
        try:
            sample = build_aligned_sample(
                row,
                text_payload["samples"][sample_id],
                audio_payload["samples"][sample_id],
                vision_payload["samples"][sample_id],
                alignment_payload["samples"][sample_id],
            )
            output_samples[sample_id] = sample
            word_count = len(sample["words"])
            audio_covered = int(np.count_nonzero(sample["audio_mask"]))
            vision_covered = int(np.count_nonzero(sample["vision_mask"]))
            inventory.append(
                {
                    "sample_id": sample_id,
                    "status": "success",
                    "word_count": word_count,
                    "text_dim": sample["text"].shape[1],
                    "audio_dim": sample["audio"].shape[1],
                    "vision_dim": sample["vision"].shape[1],
                    "audio_covered_word_count": audio_covered,
                    "vision_covered_word_count": vision_covered,
                    "audio_coverage_ratio": audio_covered / word_count,
                    "vision_coverage_ratio": vision_covered / word_count,
                    "ctc_review_recommended": sample["ctc_review_recommended"],
                    "audio_offset_seconds": sample["audio_offset_seconds"],
                    "error_message": "",
                }
            )
        except Exception as exc:
            failed.append(sample_id)
            inventory.append(
                {
                    "sample_id": sample_id,
                    "status": "failed",
                    "word_count": "",
                    "text_dim": "",
                    "audio_dim": "",
                    "vision_dim": "",
                    "audio_covered_word_count": "",
                    "vision_covered_word_count": "",
                    "audio_coverage_ratio": "",
                    "vision_coverage_ratio": "",
                    "ctc_review_recommended": "",
                    "audio_offset_seconds": "",
                    "error_message": str(exc),
                }
            )
            logger.error("样本 %s 汇聚失败：%s", sample_id, exc)
        if index == 1 or index % 10 == 0 or index == len(manifest_rows):
            logger.info("汇聚进度：%d/%d", index, len(manifest_rows))

    logger.info("[3/4] 校验输出形状、掩码和数值")
    for sample_id, sample in output_samples.items():
        word_count = len(sample["words"])
        expected_shapes = {
            "text": (word_count, 768),
            "audio": (word_count, 74),
            "vision": (word_count, 49),
        }
        for field, shape in expected_shapes.items():
            if sample[field].shape != shape or not np.isfinite(sample[field]).all():
                raise ValueError(f"输出样本 {sample_id} 的 {field} 无效")
        for field in ("text_mask", "audio_mask", "vision_mask"):
            if sample[field].shape != (word_count,):
                raise ValueError(f"输出样本 {sample_id} 的 {field} 长度无效")

    logger.info("[4/4] 写出词级三模态PKL、清单和汇总")
    total_words = sum(len(sample["words"]) for sample in output_samples.values())
    audio_covered_words = sum(
        int(np.count_nonzero(sample["audio_mask"])) for sample in output_samples.values()
    )
    vision_covered_words = sum(
        int(np.count_nonzero(sample["vision_mask"])) for sample in output_samples.values()
    )
    payload = {
        "metadata": {
            "format_version": "1.0",
            "alignment_level": "word",
            "pooling_method": "temporal_overlap_weighted_mean",
            "padding_rule": "none_variable_length",
            "missing_feature_rule": "zero_vector_with_explicit_mask",
            "feature_dims": {"text": 768, "audio": 74, "vision": 49},
            "sample_count": len(output_samples),
            "total_word_count": total_words,
            "timeline": {
                "audio": "seconds_from_extracted_audio_start",
                "vision": "container_relative_seconds",
                "conversion": "word_intervals_video = word_intervals_audio + audio_offset_seconds",
            },
            "text_feature_names": None,
            "audio_feature_names": audio_payload.get("metadata", {}).get("feature_names"),
            "vision_feature_names": vision_payload.get("feature_names"),
        },
        "samples": output_samples,
    }
    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    with output_pkl.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    write_inventory(inventory_csv, inventory)

    successful_rows = [row for row in inventory if row["status"] == "success"]
    audio_ratios = [float(row["audio_coverage_ratio"]) for row in successful_rows]
    vision_ratios = [float(row["vision_coverage_ratio"]) for row in successful_rows]
    ctc_review_count = sum(
        bool(sample["ctc_review_recommended"]) for sample in output_samples.values()
    )
    exit_code = 0 if not failed else 1
    finished = datetime.now().astimezone().isoformat()
    summary = {
        "run_started_at": started,
        "run_finished_at": finished,
        "run_mode": "smoke_test" if smoke_test else "full",
        "audit_complete": not failed,
        "exit_code": exit_code,
        "input_sample_count": len(manifest_rows),
        "successful_sample_count": len(output_samples),
        "failed_sample_count": len(failed),
        "failed_samples": failed,
        "total_word_count": total_words,
        "feature_dims": {"text": 768, "audio": 74, "vision": 49},
        "audio_covered_word_count": audio_covered_words,
        "vision_covered_word_count": vision_covered_words,
        "audio_missing_word_count": total_words - audio_covered_words,
        "vision_missing_word_count": total_words - vision_covered_words,
        "sample_coverage_ratio": {
            "audio_min": min(audio_ratios) if audio_ratios else None,
            "audio_median": median(audio_ratios) if audio_ratios else None,
            "audio_max": max(audio_ratios) if audio_ratios else None,
            "vision_min": min(vision_ratios) if vision_ratios else None,
            "vision_median": median(vision_ratios) if vision_ratios else None,
            "vision_max": max(vision_ratios) if vision_ratios else None,
        },
        "ctc_review_recommended_count": ctc_review_count,
        "pooling_method": "temporal_overlap_weighted_mean",
        "missing_feature_rule": "zero_vector_with_explicit_mask",
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": package_version("scipy"),
        },
        "paths": {
            "quality_manifest_csv": str(config.quality_manifest_csv),
            "excel_path": str(config.excel_path),
            "text_feature_pkl": str(config.text_feature_pkl),
            "audio_feature_pkl": str(config.audio_feature_pkl),
            "vision_feature_pkl": str(config.vision_feature_pkl),
            "alignment_pkl": str(config.alignment_pkl),
            "output_pkl": str(output_pkl),
            "inventory_csv": str(inventory_csv),
            "summary_json": str(summary_json),
            "log_file": str(log_file),
        },
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "完成：成功 %d 条，失败 %d 条，共 %d 个词，退出码 %d",
        len(output_samples),
        len(failed),
        total_words,
        exit_code,
    )
    return exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按CTC词时间窗汇聚三模态特征")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "step10_word_alignment.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="仅处理第一条样本，并写入带_smoke后缀的结果",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return run(build_config(args.config.resolve()), smoke_test=args.smoke_test)
    except FileNotFoundError as exc:
        print(f"阶段十执行失败：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"阶段十执行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
