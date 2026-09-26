"""批量提取并保存 OpenFace 49 维视觉时序特征。

输入：
    outputs/step1_data_inventory.csv 中记录的原始视频路径。

输出：
    1. OpenFace 原始 CSV；
    2. 统一的 49 维变长视觉序列 Pickle 文件；
    3. 逐样本提取清单、运行汇总和日志。

本程序只处理问题 1 的视觉特征提取与时间信息保存，不进行特征
标准化、序列填充、跨模态对齐或情感建模。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import pickle
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import fmean, median
from typing import Any

import numpy as np
import yaml


# 49 维特征的顺序是文件格式的一部分。读取 OpenFace CSV 时始终按列名
# 重排，不能依赖原始 CSV 中的列号。
VISION_FEATURE_NAMES: tuple[str, ...] = (
    "gaze_0_x", "gaze_0_y", "gaze_0_z",
    "gaze_1_x", "gaze_1_y", "gaze_1_z",
    "gaze_angle_x", "gaze_angle_y",
    "pose_Tx", "pose_Ty", "pose_Tz",
    "pose_Rx", "pose_Ry", "pose_Rz",
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r",
    "AU09_r", "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r",
    "AU20_r", "AU23_r", "AU25_r", "AU26_r", "AU45_r",
    "AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c",
    "AU09_c", "AU10_c", "AU12_c", "AU14_c", "AU15_c", "AU17_c",
    "AU20_c", "AU23_c", "AU25_c", "AU26_c", "AU28_c", "AU45_c",
)

OPENFACE_METADATA_COLUMNS: tuple[str, ...] = (
    "frame", "face_id", "timestamp", "confidence", "success"
)

INVENTORY_OUTPUT_FIELDS: tuple[str, ...] = (
    "sample_id", "video_id", "clip_id", "status", "video_path",
    "raw_csv_path", "source_duration_seconds", "format_start_time_seconds",
    "video_stream_start_time_seconds", "audio_stream_start_time_seconds",
    "timeline_origin_seconds", "video_offset_seconds", "audio_offset_seconds",
    "frame_count", "valid_frame_count", "valid_ratio", "first_timestamp_seconds",
    "last_timestamp_seconds", "feature_dim", "feature_dtype",
    "confidence_min", "confidence_median", "confidence_mean", "confidence_max",
    "raw_csv_reused", "error_message",
)


class Step3Error(RuntimeError):
    """阶段三中可向用户直接说明的处理错误。"""


def now_iso() -> str:
    """返回带本机时区的 ISO 8601 时间。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_config(path: Path) -> dict[str, Any]:
    """读取 YAML 配置，并限制其顶层为键值映射。"""
    try:
        with path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except OSError as exc:
        raise Step3Error(f"无法读取配置文件：{path}") from exc
    except yaml.YAMLError as exc:
        raise Step3Error(f"YAML 配置格式错误：{exc}") from exc

    if not isinstance(config, dict):
        raise Step3Error("配置文件顶层必须是 key: value 映射")
    return config


def require_config(config: dict[str, Any], name: str) -> Any:
    """取得必需配置项。"""
    if name not in config or config[name] in (None, ""):
        raise Step3Error(f"配置文件缺少必需项：{name}")
    return config[name]


def resolve_project_path(project_root: Path, value: Any) -> Path:
    """将配置中的路径解析为项目内绝对路径。"""
    path = Path(str(value))
    return path if path.is_absolute() else project_root / path


def relative_or_absolute(path: Path, project_root: Path) -> str:
    """项目内路径写为相对路径，项目外工具路径保留绝对路径。"""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def configure_logger(log_path: Path) -> logging.Logger:
    """同时向终端和 UTF-8 日志文件输出进度。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("step3_openface")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def parse_bool(value: Any, name: str) -> bool:
    """读取配置中的布尔值。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    raise Step3Error(f"配置项 {name} 必须是布尔值")


def finite_float(value: Any, field_name: str) -> float:
    """把字段转为有限浮点数。"""
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise Step3Error(f"字段 {field_name} 不是有效数字：{value!r}") from exc
    if not math.isfinite(number):
        raise Step3Error(f"字段 {field_name} 不是有限数：{value!r}")
    return number


def optional_float(value: Any) -> float | None:
    """解析 ffprobe 可选时间字段。"""
    if value in (None, "", "N/A"):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def locate_command(command: str) -> str | None:
    """定位命令；允许配置为可执行文件绝对路径。"""
    path = Path(command)
    if path.is_absolute() or path.parent != Path("."):
        return str(path) if path.is_file() else None
    return shutil.which(command)


def get_ffprobe_version(ffprobe: str, timeout_seconds: int) -> str:
    """读取 ffprobe 版本首行。"""
    completed = subprocess.run(
        [ffprobe, "-version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        raise Step3Error(f"ffprobe 无法运行：{completed.stderr.strip()}")
    lines = completed.stdout.splitlines()
    return lines[0].strip() if lines else "unknown"


def probe_stream_timing(
    video_path: Path,
    ffprobe: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    """读取容器、视频流和音频流的起始时间。

    OpenFace 时间从视频帧序列起点计时，而后续 CTC 时间从提取音频起点
    计时。这里保存两条流在容器时间轴上的偏移，供后续对齐使用。
    """
    command = [
        ffprobe,
        "-v", "error",
        "-show_entries", "format=start_time,duration:stream=index,codec_type,start_time,duration",
        "-of", "json",
        str(video_path),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise Step3Error(f"ffprobe 超时：{video_path}") from exc

    if completed.returncode != 0:
        message = completed.stderr.strip() or "未知错误"
        raise Step3Error(f"ffprobe 探测失败：{message}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise Step3Error("ffprobe 返回了无效 JSON") from exc

    return derive_stream_timing(payload)


def derive_stream_timing(payload: dict[str, Any]) -> dict[str, Any]:
    """从 ffprobe JSON 计算音视频流在统一容器时间轴上的偏移。"""
    format_data = payload.get("format") or {}
    streams = payload.get("streams") or []
    video_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "video"), None
    )
    audio_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "audio"), None
    )
    if video_stream is None:
        raise Step3Error("ffprobe 未发现视频流")

    format_start = optional_float(format_data.get("start_time"))
    video_start = optional_float(video_stream.get("start_time"))
    audio_start = optional_float(audio_stream.get("start_time")) if audio_stream else None

    available_starts = [
        value for value in (format_start, video_start, audio_start) if value is not None
    ]
    if format_start is not None:
        timeline_origin = format_start
        origin_source = "format.start_time"
    elif available_starts:
        timeline_origin = min(available_starts)
        origin_source = "minimum_stream_start_time"
    else:
        timeline_origin = 0.0
        origin_source = "assumed_zero"

    effective_video_start = video_start if video_start is not None else timeline_origin
    effective_audio_start = audio_start if audio_start is not None else timeline_origin

    return {
        "format_start_time_seconds": format_start,
        "video_stream_start_time_seconds": video_start,
        "audio_stream_start_time_seconds": audio_start,
        "timeline_origin_seconds": float(timeline_origin),
        "timeline_origin_source": origin_source,
        "video_offset_seconds": float(effective_video_start - timeline_origin),
        "audio_offset_seconds": float(effective_audio_start - timeline_origin),
        "video_start_time_assumed": video_start is None,
        "audio_start_time_assumed": audio_start is None,
        "has_audio_stream": audio_stream is not None,
    }


def load_stage1_inventory(path: Path) -> list[dict[str, str]]:
    """读取第一阶段清单并检查视觉提取所需字段。"""
    required = {
        "sample_id", "video_id", "clip_id", "video_path",
        "video_match_status", "duration_seconds", "raw_text", "label",
        "annotation_raw",
    }
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            missing = sorted(required - fields)
            if missing:
                raise Step3Error(f"第一阶段清单缺少字段：{', '.join(missing)}")
            rows = [dict(row) for row in reader]
    except OSError as exc:
        raise Step3Error(f"无法读取第一阶段清单：{path}") from exc

    sample_ids = [row["sample_id"].strip() for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise Step3Error("第一阶段清单存在重复 sample_id")
    return rows


def safe_output_stem(index: int, video_id: str, clip_id: str) -> str:
    """构造唯一且兼容 Windows 文件名的 OpenFace 输出名称。"""
    raw = f"{index:03d}_{video_id}__{clip_id}"
    cleaned = re.sub(r'[<>:"/\\|?*]', "_", raw).rstrip(". ")
    return cleaned or f"{index:03d}_sample"


def run_openface(
    video_path: Path,
    output_dir: Path,
    output_stem: str,
    openface_executable: Path,
    timeout_seconds: int,
    overwrite: bool,
    logger: logging.Logger,
) -> tuple[Path, bool]:
    """运行 OpenFace，返回原始 CSV 路径及是否复用了已有文件。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{output_stem}.csv"
    if csv_path.is_file() and not overwrite:
        logger.info("复用已有 OpenFace CSV：%s", csv_path.name)
        return csv_path, True

    command = [
        str(openface_executable),
        "-f", str(video_path),
        "-out_dir", str(output_dir),
        "-of", output_stem,
        "-aus", "-pose", "-gaze",
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=openface_executable.parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise Step3Error(f"OpenFace 运行超时：{video_path}") from exc

    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip() or "未知错误"
        raise Step3Error(f"OpenFace 返回码 {completed.returncode}：{message[-1000:]}")
    if not csv_path.is_file():
        raise Step3Error(f"OpenFace 未生成预期 CSV：{csv_path}")
    return csv_path, False


def parse_openface_csv(csv_path: Path, confidence_threshold: float) -> dict[str, np.ndarray]:
    """按固定名称从 OpenFace CSV 中提取 49 维序列和质量字段。"""
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            try:
                raw_header = next(reader)
            except StopIteration as exc:
                raise Step3Error(f"OpenFace CSV 为空：{csv_path}") from exc

            header = [name.strip() for name in raw_header]
            if len(header) != len(set(header)):
                raise Step3Error(f"OpenFace CSV 存在重复列名：{csv_path}")
            required = set(OPENFACE_METADATA_COLUMNS) | set(VISION_FEATURE_NAMES)
            missing = sorted(required - set(header))
            if missing:
                raise Step3Error(f"OpenFace CSV 缺少字段：{', '.join(missing)}")
            column_index = {name: index for index, name in enumerate(header)}

            frames: list[int] = []
            face_ids: list[int] = []
            timestamps: list[float] = []
            confidences: list[float] = []
            successes: list[int] = []
            feature_rows: list[list[float]] = []

            for line_number, raw_row in enumerate(reader, start=2):
                if len(raw_row) != len(header):
                    raise Step3Error(
                        f"OpenFace CSV 第 {line_number} 行列数为 {len(raw_row)}，"
                        f"应为 {len(header)}"
                    )
                row = [value.strip() for value in raw_row]
                frames.append(int(finite_float(row[column_index["frame"]], "frame")))
                face_ids.append(int(finite_float(row[column_index["face_id"]], "face_id")))
                timestamps.append(
                    finite_float(row[column_index["timestamp"]], "timestamp")
                )
                confidences.append(
                    finite_float(row[column_index["confidence"]], "confidence")
                )
                successes.append(
                    int(finite_float(row[column_index["success"]], "success"))
                )
                feature_rows.append([
                    finite_float(row[column_index[name]], name)
                    for name in VISION_FEATURE_NAMES
                ])
    except OSError as exc:
        raise Step3Error(f"无法读取 OpenFace CSV：{csv_path}") from exc

    if not timestamps:
        raise Step3Error(f"OpenFace CSV 没有数据行：{csv_path}")
    if any(current <= previous for previous, current in zip(timestamps, timestamps[1:])):
        raise Step3Error(f"OpenFace 时间戳不是严格递增：{csv_path}")
    if any(current <= previous for previous, current in zip(frames, frames[1:])):
        raise Step3Error(f"OpenFace 帧编号不是严格递增：{csv_path}")

    confidence_array = np.asarray(confidences, dtype=np.float32)
    success_array = np.asarray(successes, dtype=np.uint8)
    valid_mask = (success_array == 1) & (confidence_array >= confidence_threshold)
    return {
        "features": np.asarray(feature_rows, dtype=np.float32),
        "openface_timestamps": np.asarray(timestamps, dtype=np.float64),
        "frame_indices": np.asarray(frames, dtype=np.int32),
        "face_ids": np.asarray(face_ids, dtype=np.int32),
        "confidence": confidence_array,
        "success": success_array,
        "valid_mask": np.asarray(valid_mask, dtype=np.bool_),
    }


def write_pickle_atomic(path: Path, payload: dict[str, Any]) -> None:
    """先写临时文件，再替换正式文件，避免中途中断留下损坏文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def write_inventory_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """写出问题 1 可直接汇总的逐样本视觉提取清单。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INVENTORY_OUTPUT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in INVENTORY_OUTPUT_FIELDS})


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """以 UTF-8 写出可读 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)


def process_sample(
    row: dict[str, str],
    index: int,
    project_root: Path,
    raw_csv_dir: Path,
    openface_executable: Path,
    ffprobe: str,
    confidence_threshold: float,
    openface_timeout_seconds: int,
    ffprobe_timeout_seconds: int,
    overwrite_raw_csv: bool,
    logger: logging.Logger,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """处理一个视频，并返回 Pickle 样本和清单行。"""
    sample_id = row["sample_id"].strip()
    video_id = row["video_id"].strip()
    clip_id = row["clip_id"].strip()
    if row["video_match_status"].strip() != "matched":
        raise Step3Error(f"视频不是唯一匹配状态：{row['video_match_status']}")

    video_path = resolve_project_path(project_root, row["video_path"].strip())
    if not video_path.is_file():
        raise Step3Error(f"视频文件不存在：{video_path}")

    timing = probe_stream_timing(video_path, ffprobe, ffprobe_timeout_seconds)
    output_stem = safe_output_stem(index, video_id, clip_id)
    raw_csv_path, reused = run_openface(
        video_path=video_path,
        output_dir=raw_csv_dir,
        output_stem=output_stem,
        openface_executable=openface_executable,
        timeout_seconds=openface_timeout_seconds,
        overwrite=overwrite_raw_csv,
        logger=logger,
    )
    parsed = parse_openface_csv(raw_csv_path, confidence_threshold)

    # timestamps 使用统一容器时间轴。openface_timestamps 同时保留，便于核验。
    timestamps = (
        parsed["openface_timestamps"] + float(timing["video_offset_seconds"])
    ).astype(np.float64, copy=False)
    frame_count = int(parsed["features"].shape[0])
    valid_frame_count = int(parsed["valid_mask"].sum())
    confidence_values = parsed["confidence"].astype(np.float64).tolist()

    sample_payload: dict[str, Any] = {
        "sample_id": sample_id,
        "video_id": video_id,
        "clip_id": clip_id,
        "video_path": relative_or_absolute(video_path, project_root),
        "raw_text": row.get("raw_text", ""),
        "label": optional_float(row.get("label")),
        "annotation": row.get("annotation_raw", ""),
        "features": parsed["features"],
        "timestamps": timestamps,
        "openface_timestamps": parsed["openface_timestamps"],
        "frame_indices": parsed["frame_indices"],
        "face_ids": parsed["face_ids"],
        "confidence": parsed["confidence"],
        "success": parsed["success"],
        "valid_mask": parsed["valid_mask"],
        "length": frame_count,
        "valid_length": valid_frame_count,
        "stream_timing": timing,
    }

    inventory_row: dict[str, Any] = {
        "sample_id": sample_id,
        "video_id": video_id,
        "clip_id": clip_id,
        "status": "success",
        "video_path": relative_or_absolute(video_path, project_root),
        "raw_csv_path": relative_or_absolute(raw_csv_path, project_root),
        "source_duration_seconds": row.get("duration_seconds", ""),
        "format_start_time_seconds": timing["format_start_time_seconds"],
        "video_stream_start_time_seconds": timing["video_stream_start_time_seconds"],
        "audio_stream_start_time_seconds": timing["audio_stream_start_time_seconds"],
        "timeline_origin_seconds": timing["timeline_origin_seconds"],
        "video_offset_seconds": timing["video_offset_seconds"],
        "audio_offset_seconds": timing["audio_offset_seconds"],
        "frame_count": frame_count,
        "valid_frame_count": valid_frame_count,
        "valid_ratio": valid_frame_count / frame_count,
        "first_timestamp_seconds": float(timestamps[0]),
        "last_timestamp_seconds": float(timestamps[-1]),
        "feature_dim": len(VISION_FEATURE_NAMES),
        "feature_dtype": str(parsed["features"].dtype),
        "confidence_min": min(confidence_values),
        "confidence_median": median(confidence_values),
        "confidence_mean": fmean(confidence_values),
        "confidence_max": max(confidence_values),
        "raw_csv_reused": reused,
        "error_message": "",
    }
    return sample_payload, inventory_row


def build_failed_inventory_row(row: dict[str, str], message: str) -> dict[str, Any]:
    """记录失败样本，不伪造媒体和特征统计。"""
    return {
        "sample_id": row.get("sample_id", ""),
        "video_id": row.get("video_id", ""),
        "clip_id": row.get("clip_id", ""),
        "status": "failed",
        "video_path": row.get("video_path", ""),
        "source_duration_seconds": row.get("duration_seconds", ""),
        "feature_dim": len(VISION_FEATURE_NAMES),
        "feature_dtype": "float32",
        "error_message": message,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="批量提取 OpenFace 49 维视觉特征")
    parser.add_argument(
        "--config",
        default="configs/step3_openface.yaml",
        help="配置文件路径，默认 configs/step3_openface.yaml",
    )
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parents[1]
    config_path = resolve_project_path(project_root, args.config)
    try:
        config = load_config(config_path)
        log_path = resolve_project_path(project_root, require_config(config, "output_log"))
        logger = configure_logger(log_path)

        inventory_path = resolve_project_path(
            project_root, require_config(config, "inventory_csv")
        )
        openface_executable = resolve_project_path(
            project_root, require_config(config, "openface_executable")
        )
        raw_csv_dir = resolve_project_path(
            project_root, require_config(config, "raw_csv_dir")
        )
        output_pickle = resolve_project_path(
            project_root, require_config(config, "output_pickle")
        )
        output_inventory_csv = resolve_project_path(
            project_root, require_config(config, "output_inventory_csv")
        )
        output_summary_json = resolve_project_path(
            project_root, require_config(config, "output_summary_json")
        )

        if not openface_executable.is_file():
            raise Step3Error(f"OpenFace 可执行文件不存在：{openface_executable}")
        ffprobe_config = str(require_config(config, "ffprobe_command"))
        ffprobe = locate_command(ffprobe_config)
        if ffprobe is None:
            raise Step3Error(f"找不到 ffprobe：{ffprobe_config}")

        confidence_threshold = float(require_config(config, "confidence_threshold"))
        if not 0.0 <= confidence_threshold <= 1.0:
            raise Step3Error("confidence_threshold 必须位于 [0, 1]")
        openface_timeout = int(require_config(config, "openface_timeout_seconds"))
        ffprobe_timeout = int(require_config(config, "ffprobe_timeout_seconds"))
        overwrite_raw_csv = parse_bool(
            require_config(config, "overwrite_raw_csv"), "overwrite_raw_csv"
        )
        expected_count = int(config.get("expected_sample_count", 0))
        openface_version = str(config.get("openface_version", "unknown"))
        ffprobe_version = get_ffprobe_version(ffprobe, ffprobe_timeout)
        rows = load_stage1_inventory(inventory_path)
    except (Step3Error, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"阶段三初始化失败：{exc}", file=sys.stderr)
        return 2

    started_at = now_iso()
    logger.info("开始提取 OpenFace 49 维视觉特征，共 %d 条记录", len(rows))
    samples: dict[str, dict[str, Any]] = {}
    inventory_rows: list[dict[str, Any]] = []
    failed_samples: list[dict[str, str]] = []

    for index, row in enumerate(rows, start=1):
        sample_id = row["sample_id"].strip()
        logger.info("[%d/%d] %s", index, len(rows), sample_id)
        try:
            sample_payload, inventory_row = process_sample(
                row=row,
                index=index,
                project_root=project_root,
                raw_csv_dir=raw_csv_dir,
                openface_executable=openface_executable,
                ffprobe=ffprobe,
                confidence_threshold=confidence_threshold,
                openface_timeout_seconds=openface_timeout,
                ffprobe_timeout_seconds=ffprobe_timeout,
                overwrite_raw_csv=overwrite_raw_csv,
                logger=logger,
            )
            samples[sample_id] = sample_payload
            inventory_rows.append(inventory_row)
        except (Step3Error, OSError, ValueError, subprocess.SubprocessError) as exc:
            message = str(exc)
            logger.error("样本 %s 处理失败：%s", sample_id, message)
            inventory_rows.append(build_failed_inventory_row(row, message))
            failed_samples.append({"sample_id": sample_id, "error_message": message})

    finished_at = now_iso()
    successful_count = len(samples)
    complete = successful_count == len(rows) and (
        expected_count <= 0 or len(rows) == expected_count
    )
    pickle_payload: dict[str, Any] = {
        "format_version": "1.0",
        "created_at": finished_at,
        "modality": "vision",
        "extractor": {
            "name": "OpenFace",
            "version": openface_version,
            "arguments": ["-aus", "-pose", "-gaze"],
            "confidence_threshold": confidence_threshold,
        },
        "timeline": {
            "unit": "seconds",
            "timestamps_field": "timestamps",
            "raw_timestamps_field": "openface_timestamps",
            "description": (
                "timestamps 已加 video_offset_seconds，统一到以容器起始时间为零的时间轴；"
                "后续 CTC 词时间应加 audio_offset_seconds 后再比较。"
            ),
        },
        "feature_dim": len(VISION_FEATURE_NAMES),
        "feature_names": list(VISION_FEATURE_NAMES),
        "padding_rule": "none_variable_length",
        "sample_count": successful_count,
        "samples": samples,
    }
    write_pickle_atomic(output_pickle, pickle_payload)
    write_inventory_csv(output_inventory_csv, inventory_rows)

    summary: dict[str, Any] = {
        "run_started_at": started_at,
        "run_finished_at": finished_at,
        "input_record_count": len(rows),
        "expected_sample_count": expected_count,
        "successful_sample_count": successful_count,
        "failed_sample_count": len(failed_samples),
        "audit_complete": complete,
        "feature_dim": len(VISION_FEATURE_NAMES),
        "feature_names": list(VISION_FEATURE_NAMES),
        "feature_dtype": "float32",
        "timestamp_dtype": "float64",
        "confidence_threshold": confidence_threshold,
        "padding_rule": "none_variable_length",
        "openface": {
            "version": openface_version,
            "executable": str(openface_executable),
            "arguments": ["-aus", "-pose", "-gaze"],
        },
        "ffprobe_version": ffprobe_version,
        "paths": {
            "inventory_csv": relative_or_absolute(inventory_path, project_root),
            "raw_csv_dir": relative_or_absolute(raw_csv_dir, project_root),
            "output_pickle": relative_or_absolute(output_pickle, project_root),
            "output_inventory_csv": relative_or_absolute(
                output_inventory_csv, project_root
            ),
        },
        "output_pickle_size_bytes": output_pickle.stat().st_size,
        "failed_samples": failed_samples,
    }
    if expected_count > 0 and len(rows) != expected_count:
        summary["record_count_warning"] = (
            f"第一阶段清单为 {len(rows)} 条，预期为 {expected_count} 条"
        )
    write_json(output_summary_json, summary)

    exit_code = 0 if complete else 1
    logger.info(
        "完成：成功 %d 条，失败 %d 条，49 维特征文件 %.2f MB，退出码 %d",
        successful_count,
        len(failed_samples),
        output_pickle.stat().st_size / (1024 * 1024),
        exit_code,
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
