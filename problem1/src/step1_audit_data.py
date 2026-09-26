"""问题 1 阶段一：原始多模态数据检测与清点。
本程序：
1. 读取并校验 Excel 主表；
2. 按 (video_id, clip_id) 匹配 MP4；
3. 使用 ffprobe 读取媒体元数据；
4. 输出逐样本清单、汇总 JSON 和运行日志。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import openpyxl
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "step1_audit.yaml"
REQUIRED_COLUMNS = ("video_id", "clip_id", "text", "label", "annotation")


class AuditError(RuntimeError):
    """配置、路径或表结构错误；此类错误会使审计无法继续。"""


@dataclass
class ProbeResult:
    status: str
    duration_seconds: float | None = None
    duration_source: str | None = None
    fps: float | None = None
    fps_source: str | None = None
    width: int | None = None
    height: int | None = None
    video_codec: str | None = None
    has_audio: bool | None = None
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    error_message: str | None = None


@dataclass
class AuditResult:
    exit_code: int
    summary: dict[str, Any]
    records: list[dict[str, Any]]


def now_iso() -> str:
    """使用本机时区记录 ISO 8601 时间。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def normalize_header(value: Any) -> str:
    """统一表头格式，例如 Video ID、video-id 均转为 video_id。"""
    text = "" if value is None else str(value).strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)
    return re.sub(r"_+", "_", text)


def normalize_identifier(value: Any) -> str:
    """规范化 ID，同时避免 Excel 将整数 ID 读成 1.0。"""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def normalize_text(value: Any) -> str:
    """去除首尾空白，并把连续空白压缩为一个空格。"""
    if value is None:
        return ""
    return " ".join(str(value).split())


def parse_finite_float(value: Any) -> float | None:
    """把数值解析为有限浮点数；NaN、无穷大和非法文本均返回 None。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def expected_annotation(label_value: float) -> str:
    if label_value > 0:
        return "Positive"
    if label_value < 0:
        return "Negative"
    return "Neutral"


def load_config(config_path: Path) -> dict[str, Any]:
    """读取普通 YAML 配置；本项目已安装 PyYAML，不重复实现 YAML 解析器。"""
    if not config_path.is_file():
        raise AuditError(f"配置文件不存在：{config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except (OSError, yaml.YAMLError) as exc:
        raise AuditError(f"配置文件读取失败：{exc}") from exc

    if not isinstance(config, dict):
        raise AuditError("配置文件顶层必须是键值映射。")

    required = {
        "excel_path",
        "video_root",
        "main_sheet",
        "label_min",
        "label_max",
        "ffprobe_executable",
        "ffprobe_timeout_seconds",
        "inventory_csv",
        "summary_json",
        "log_file",
    }
    missing = sorted(required - set(config))
    if missing:
        raise AuditError(f"配置缺少字段：{', '.join(missing)}")

    try:
        config["label_min"] = float(config["label_min"])
        config["label_max"] = float(config["label_max"])
        config["ffprobe_timeout_seconds"] = int(config["ffprobe_timeout_seconds"])
        if config.get("expected_record_count") is not None:
            config["expected_record_count"] = int(config["expected_record_count"])
    except (TypeError, ValueError) as exc:
        raise AuditError(f"配置中的数值字段格式错误：{exc}") from exc

    if config["label_min"] > config["label_max"]:
        raise AuditError("label_min 不能大于 label_max。")
    if config["ffprobe_timeout_seconds"] <= 0:
        raise AuditError("ffprobe_timeout_seconds 必须大于 0。")
    return config


def resolve_project_path(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def relative_to_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def validate_paths(config: dict[str, Any]) -> dict[str, Path]:
    """仅检查必需路径；不自动创建目录，便于用户手动控制项目结构。"""
    paths = {
        "excel": resolve_project_path(config["excel_path"]),
        "video_root": resolve_project_path(config["video_root"]),
        "inventory": resolve_project_path(config["inventory_csv"]),
        "summary": resolve_project_path(config["summary_json"]),
        "log": resolve_project_path(config["log_file"]),
    }
    if not paths["excel"].is_file():
        raise AuditError(f"Excel 文件不存在：{paths['excel']}")
    if not paths["video_root"].is_dir():
        raise AuditError(f"视频目录不存在：{paths['video_root']}")

    for name in ("inventory", "summary", "log"):
        parent = paths[name].parent
        if not parent.is_dir():
            raise AuditError(f"输出目录不存在，请手动创建：{parent}")
    return paths


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("step1_audit")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def read_excel(
    excel_path: Path, main_sheet: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读取主表，并保留 Excel 物理行号；全空行只计数，不进入样本清单。"""
    try:
        workbook = openpyxl.load_workbook(
            excel_path, read_only=True, data_only=True
        )
    except Exception as exc:
        raise AuditError(f"Excel 无法打开：{exc}") from exc

    try:
        sheet_names = list(workbook.sheetnames)
        if main_sheet not in sheet_names:
            raise AuditError(
                f"找不到主工作表 {main_sheet!r}；现有工作表：{sheet_names}"
            )

        # 其他工作表只记录结构，不读取其全部内容，也不作为异常来源。
        sheet_structure = {
            name: {
                "max_row": workbook[name].max_row,
                "max_column": workbook[name].max_column,
            }
            for name in sheet_names
        }

        sheet = workbook[main_sheet]
        rows = sheet.iter_rows(values_only=True)
        try:
            raw_headers = list(next(rows))
        except StopIteration as exc:
            raise AuditError("主工作表为空。") from exc

        normalized_headers = [normalize_header(value) for value in raw_headers]
        duplicate_headers = sorted(
            header
            for header, count in Counter(normalized_headers).items()
            if header and count > 1
        )
        if duplicate_headers:
            raise AuditError(f"规范化后出现重复表头：{duplicate_headers}")

        header_to_index = {
            header: index for index, header in enumerate(normalized_headers) if header
        }
        missing_columns = [
            column for column in REQUIRED_COLUMNS if column not in header_to_index
        ]
        if missing_columns:
            raise AuditError(f"主表缺少必需字段：{missing_columns}")

        records: list[dict[str, Any]] = []
        blank_row_count = 0
        for excel_row, values_tuple in enumerate(rows, start=2):
            values = list(values_tuple)
            if all(value is None or str(value).strip() == "" for value in values):
                blank_row_count += 1
                continue

            def cell(column: str) -> Any:
                index = header_to_index[column]
                return values[index] if index < len(values) else None

            records.append(
                {
                    "excel_row": excel_row,
                    "video_id_raw": cell("video_id"),
                    "clip_id_raw": cell("clip_id"),
                    "raw_text": cell("text"),
                    "label_raw": cell("label"),
                    "annotation_raw": cell("annotation"),
                }
            )

        metadata = {
            "sheet_names": sheet_names,
            "sheet_structure": sheet_structure,
            "main_sheet": main_sheet,
            "raw_headers": ["" if item is None else str(item) for item in raw_headers],
            "normalized_headers": normalized_headers,
            "header_mapping": {
                str(raw): normalized
                for raw, normalized in zip(raw_headers, normalized_headers)
                if normalized
            },
            "blank_row_count": blank_row_count,
        }
        return records, metadata
    finally:
        workbook.close()


def build_video_index(
    video_root: Path,
) -> tuple[dict[tuple[str, str], list[Path]], list[Path]]:
    """父目录名视为 video_id，文件主干视为 clip_id。"""
    index: dict[tuple[str, str], list[Path]] = defaultdict(list)
    all_videos = sorted(
        (path for path in video_root.rglob("*") if path.is_file() and path.suffix.lower() == ".mp4"),
        key=lambda path: path.as_posix().lower(),
    )
    for path in all_videos:
        key = (normalize_identifier(path.parent.name), normalize_identifier(path.stem))
        index[key].append(path)
    return dict(index), all_videos


def parse_fraction(value: Any) -> float | None:
    if value in (None, "", "0/0", "N/A"):
        return None
    try:
        result = float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def stream_duration(stream: dict[str, Any]) -> tuple[float | None, str | None]:
    value = parse_finite_float(stream.get("duration"))
    if value is not None and value >= 0:
        return value, "stream.duration"

    duration_ts = parse_finite_float(stream.get("duration_ts"))
    time_base = parse_fraction(stream.get("time_base"))
    if duration_ts is not None and time_base is not None:
        value = duration_ts * time_base
        if math.isfinite(value) and value >= 0:
            return value, "stream.duration_ts*time_base"
    return None, None


def probe_media(
    video_path: Path, ffprobe_executable: str, timeout_seconds: int
) -> ProbeResult:
    """读取容器和流元数据；这不是逐帧完整解码。"""
    command = [
        ffprobe_executable,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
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
    except subprocess.TimeoutExpired:
        return ProbeResult("probe_failed", error_message="ffprobe 探测超时")
    except OSError as exc:
        return ProbeResult("probe_failed", error_message=f"ffprobe 启动失败：{exc}")

    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"退出码 {completed.returncode}"
        return ProbeResult("probe_failed", error_message=f"ffprobe 失败：{detail}")

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return ProbeResult("probe_failed", error_message=f"ffprobe JSON 无效：{exc}")

    streams = payload.get("streams")
    if not isinstance(streams, list):
        return ProbeResult("probe_failed", error_message="ffprobe 未返回 streams 列表")
    video_stream = next(
        (item for item in streams if item.get("codec_type") == "video"), None
    )
    if not isinstance(video_stream, dict):
        return ProbeResult("probe_failed", error_message="未发现有效视频流")

    audio_stream = next(
        (item for item in streams if item.get("codec_type") == "audio"), None
    )
    format_info = payload.get("format")
    if not isinstance(format_info, dict):
        format_info = {}

    duration = parse_finite_float(format_info.get("duration"))
    duration_source: str | None = None
    if duration is not None and duration >= 0:
        duration_source = "format.duration"
    else:
        duration, duration_source = stream_duration(video_stream)

    fps = parse_fraction(video_stream.get("avg_frame_rate"))
    fps_source: str | None = "avg_frame_rate" if fps is not None else None
    if fps is None:
        fps = parse_fraction(video_stream.get("r_frame_rate"))
        if fps is not None:
            fps_source = "r_frame_rate"

    def positive_int(value: Any) -> int | None:
        try:
            result = int(value)
        except (TypeError, ValueError):
            return None
        return result if result > 0 else None

    return ProbeResult(
        status="probe_ok",
        duration_seconds=duration,
        duration_source=duration_source,
        fps=fps,
        fps_source=fps_source,
        width=positive_int(video_stream.get("width")),
        height=positive_int(video_stream.get("height")),
        video_codec=video_stream.get("codec_name"),
        has_audio=audio_stream is not None,
        audio_sample_rate=(
            positive_int(audio_stream.get("sample_rate")) if audio_stream else None
        ),
        audio_channels=(positive_int(audio_stream.get("channels")) if audio_stream else None),
    )


def ffprobe_version(executable: str) -> str | None:
    try:
        completed = subprocess.run(
            [executable, "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    first_line = completed.stdout.splitlines()
    return first_line[0].strip() if first_line else None


def describe_numbers(values: Iterable[float | int]) -> dict[str, float | int | None]:
    data = list(values)
    if not data:
        return {"min": None, "max": None, "median": None}
    return {
        "min": min(data),
        "max": max(data),
        "median": statistics.median(data),
    }


def write_inventory(path: Path, records: list[dict[str, Any]]) -> None:
    fieldnames = [
        "excel_row",
        "sample_id",
        "video_id",
        "clip_id",
        "raw_text",
        "normalized_text",
        "word_count",
        "label_raw",
        "label",
        "label_valid",
        "annotation_raw",
        "expected_annotation",
        "annotation_consistent",
        "video_match_status",
        "video_path",
        "matched_video_paths",
        "probe_status",
        "duration_seconds",
        "duration_source",
        "fps",
        "fps_source",
        "width",
        "height",
        "video_codec",
        "has_audio",
        "audio_sample_rate",
        "audio_channels",
        "error_type",
        "error_message",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
        file.write("\n")


def run_audit(config_path: Path = DEFAULT_CONFIG) -> AuditResult:
    run_started_at = now_iso()
    config = load_config(config_path)
    paths = validate_paths(config)
    logger = setup_logger(paths["log"])

    try:
        logger.info("[1/4] 读取并校验 Excel 主表")
        excel_records, workbook_metadata = read_excel(
            paths["excel"], str(config["main_sheet"])
        )

        logger.info("[2/4] 扫描 MP4，并按 (video_id, clip_id) 建立对应关系")
        video_index, all_videos = build_video_index(paths["video_root"])

        # 先规范化 Excel 行，以二元组作为内部主键，避免字符串拼接后再拆分。
        normalized_rows: list[dict[str, Any]] = []
        key_counts: Counter[tuple[str, str]] = Counter()
        for source in excel_records:
            video_id = normalize_identifier(source["video_id_raw"])
            clip_id = normalize_identifier(source["clip_id_raw"])
            key = (video_id, clip_id)
            key_counts[key] += 1
            normalized_rows.append({**source, "video_id": video_id, "clip_id": clip_id, "key": key})

        excel_keys = set(key_counts)
        video_keys = set(video_index)
        extra_video_keys = video_keys - excel_keys
        duplicate_key_count = sum(count > 1 for count in key_counts.values())
        duplicate_row_count = sum(max(0, count - 1) for count in key_counts.values())

        ffprobe_executable = str(config["ffprobe_executable"])
        ffprobe_path = shutil.which(ffprobe_executable)
        ffprobe_available = ffprobe_path is not None
        version = ffprobe_version(ffprobe_path) if ffprobe_path else None

        logger.info("[3/4] 使用 ffprobe 探测唯一匹配的视频")
        if not ffprobe_available:
            logger.warning("未找到 ffprobe；媒体字段将留空，审计结果标记为不完整")

        probe_cache: dict[tuple[str, str], ProbeResult] = {}
        if ffprobe_available:
            for key in sorted(excel_keys):
                matches = video_index.get(key, [])
                if len(matches) == 1:
                    probe_cache[key] = probe_media(
                        matches[0],
                        ffprobe_path,
                        int(config["ffprobe_timeout_seconds"]),
                    )

        output_records: list[dict[str, Any]] = []
        for row in normalized_rows:
            key = row["key"]
            video_id, clip_id = key
            matches = video_index.get(key, [])
            errors: dict[str, str] = {}

            if not video_id or not clip_id:
                errors["missing_identifier"] = "video_id 或 clip_id 为空"
            if key_counts[key] > 1:
                errors["duplicate_excel_key"] = "Excel 中存在重复的 (video_id, clip_id)"

            normalized = normalize_text(row["raw_text"])
            word_count = len(normalized.split()) if normalized else 0
            if not normalized:
                errors["empty_text"] = "文本为空"

            parsed_label = parse_finite_float(row["label_raw"])
            label_valid = (
                parsed_label is not None
                and config["label_min"] <= parsed_label <= config["label_max"]
            )
            if parsed_label is None:
                errors["invalid_label"] = "label 不能解析为有限数值"
            elif not label_valid:
                errors["label_out_of_range"] = (
                    f"label={parsed_label} 超出 [{config['label_min']}, {config['label_max']}]"
                )

            # 标签本身无效时不再判断 annotation，避免同一根因被重复计数。
            expected = expected_annotation(parsed_label) if label_valid else None
            annotation_normalized = normalize_text(row["annotation_raw"]).lower()
            annotation_consistent = (
                annotation_normalized == expected.lower() if expected is not None else None
            )
            if annotation_consistent is False:
                errors["annotation_mismatch"] = (
                    f"annotation 应为 {expected}，实际为 {row['annotation_raw']}"
                )

            if len(matches) == 0:
                match_status = "missing"
                errors["missing_video"] = "没有匹配到 MP4"
            elif len(matches) == 1:
                match_status = "matched"
            else:
                match_status = "multiple"
                errors["multiple_videos"] = f"同一键匹配到 {len(matches)} 个 MP4"

            if not ffprobe_available or len(matches) != 1:
                probe = ProbeResult("not_checked")
                if not ffprobe_available and len(matches) == 1:
                    errors["ffprobe_unavailable"] = "系统未找到 ffprobe"
            else:
                probe = probe_cache[key]
                if probe.status == "probe_failed":
                    errors["probe_failed"] = probe.error_message or "ffprobe 探测失败"
                elif probe.has_audio is False:
                    errors["no_audio"] = "视频中未发现音频流"

            output_records.append(
                {
                    "excel_row": row["excel_row"],
                    "sample_id": f"{video_id}$_${clip_id}",
                    "video_id": video_id,
                    "clip_id": clip_id,
                    "raw_text": "" if row["raw_text"] is None else str(row["raw_text"]),
                    "normalized_text": normalized,
                    "word_count": word_count,
                    "label_raw": "" if row["label_raw"] is None else row["label_raw"],
                    "label": parsed_label,
                    "label_valid": label_valid,
                    "annotation_raw": "" if row["annotation_raw"] is None else str(row["annotation_raw"]),
                    "expected_annotation": expected,
                    "annotation_consistent": annotation_consistent,
                    "video_match_status": match_status,
                    "video_path": relative_to_project(matches[0]) if len(matches) == 1 else "",
                    "matched_video_paths": json.dumps(
                        [relative_to_project(path) for path in matches],
                        ensure_ascii=False,
                    ),
                    "probe_status": probe.status,
                    "duration_seconds": probe.duration_seconds,
                    "duration_source": probe.duration_source,
                    "fps": probe.fps,
                    "fps_source": probe.fps_source,
                    "width": probe.width,
                    "height": probe.height,
                    "video_codec": probe.video_codec,
                    "has_audio": probe.has_audio,
                    "audio_sample_rate": probe.audio_sample_rate,
                    "audio_channels": probe.audio_channels,
                    "error_type": "|".join(sorted(errors)),
                    "error_message": "；".join(errors[code] for code in sorted(errors)),
                }
            )

        unique_probe_results = list(probe_cache.values())
        probe_ok_count = sum(item.status == "probe_ok" for item in unique_probe_results)
        probe_failed_count = sum(item.status == "probe_failed" for item in unique_probe_results)
        no_audio_count = sum(
            item.status == "probe_ok" and item.has_audio is False
            for item in unique_probe_results
        )
        uniquely_matched_keys = {key for key in excel_keys if len(video_index.get(key, [])) == 1}
        # missing、multiple 以及全局缺少 ffprobe 都属于未检查；按唯一键统计。
        probe_not_checked_count = len(excel_keys) - probe_ok_count - probe_failed_count

        empty_text_count = sum(record["word_count"] == 0 for record in output_records)
        invalid_label_count = sum(
            "invalid_label" in record["error_type"].split("|") for record in output_records
        )
        out_of_range_label_count = sum(
            "label_out_of_range" in record["error_type"].split("|") for record in output_records
        )
        annotation_mismatch_count = sum(
            record["annotation_consistent"] is False for record in output_records
        )

        expected_record_count = config.get("expected_record_count")
        expected_count_mismatch = (
            expected_record_count is not None
            and len(output_records) != expected_record_count
        )

        # audit_complete 只表示所有计划媒体探测是否可执行，不表示数据没有异常。
        audit_complete = ffprobe_available
        anomaly_exists = any(record["error_type"] for record in output_records)
        anomaly_exists = anomaly_exists or bool(extra_video_keys) or expected_count_mismatch
        exit_code = 2 if not audit_complete else (1 if anomaly_exists else 0)

        summary = {
            "run_started_at": run_started_at,
            "run_finished_at": now_iso(),
            "audit_complete": audit_complete,
            "exit_code": exit_code,
            "inputs": {
                "config": relative_to_project(config_path),
                "excel": relative_to_project(paths["excel"]),
                "video_root": relative_to_project(paths["video_root"]),
            },
            "outputs": {
                "inventory_csv": relative_to_project(paths["inventory"]),
                "summary_json": relative_to_project(paths["summary"]),
                "log_file": relative_to_project(paths["log"]),
            },
            "workbook": workbook_metadata,
            "counts": {
                "excel_data_row_count": len(output_records),
                "expected_record_count": expected_record_count,
                "expected_record_count_mismatch": expected_count_mismatch,
                "unique_sample_count": len(excel_keys),
                "duplicate_sample_key_count": duplicate_key_count,
                "duplicate_excel_row_count": duplicate_row_count,
                "blank_row_count": workbook_metadata["blank_row_count"],
                "mp4_file_count": len(all_videos),
                "matched_video_key_count": len(uniquely_matched_keys),
                "matched_video_file_count": len(uniquely_matched_keys),
                "missing_video_key_count": sum(
                    len(video_index.get(key, [])) == 0 for key in excel_keys
                ),
                "multiple_video_key_count": sum(
                    len(video_index.get(key, [])) > 1 for key in excel_keys
                ),
                "multiple_video_file_count": sum(
                    len(video_index.get(key, []))
                    for key in excel_keys
                    if len(video_index.get(key, [])) > 1
                ),
                "extra_video_key_count": len(extra_video_keys),
                "extra_video_file_count": sum(
                    len(video_index[key]) for key in extra_video_keys
                ),
                "empty_text_count": empty_text_count,
                "invalid_label_count": invalid_label_count,
                "out_of_range_label_count": out_of_range_label_count,
                "annotation_mismatch_count": annotation_mismatch_count,
                "probe_ok_count": probe_ok_count,
                "probe_failed_count": probe_failed_count,
                "probe_not_checked_count": probe_not_checked_count,
                "no_audio_count": no_audio_count,
            },
            "statistics": {
                "word_count": describe_numbers(
                    record["word_count"] for record in output_records
                ),
                "duration_seconds": describe_numbers(
                    item.duration_seconds
                    for item in unique_probe_results
                    if item.status == "probe_ok" and item.duration_seconds is not None
                ),
            },
            "ffprobe": {
                "available": ffprobe_available,
                "configured_command": ffprobe_executable,
                "resolved_path": ffprobe_path,
                "version": version,
                "probe_ok_means": "容器及有效视频流可被 ffprobe 解析，不代表逐帧完整解码成功",
            },
            "extra_video_paths": sorted(
                relative_to_project(path)
                for key in extra_video_keys
                for path in video_index[key]
            ),
            "error_samples": [
                {
                    "excel_row": record["excel_row"],
                    "sample_id": record["sample_id"],
                    "error_type": record["error_type"],
                    "error_message": record["error_message"],
                }
                for record in output_records
                if record["error_type"]
            ],
            "counting_notes": {
                "internal_key": "(video_id, clip_id) 二元组",
                "duplicate_sample_key_count": "出现重复的键种类数",
                "duplicate_excel_row_count": "每个重复键除首行外的额外行数之和",
                "media_counts": "媒体探测相关数量按唯一键统计，不按重复 Excel 行统计",
                "invalid_label_annotation": "标签无效或越界时不判断 annotation 一致性",
            },
        }

        logger.info("[4/4] 写出逐样本清单和汇总报告")
        write_inventory(paths["inventory"], output_records)
        write_summary(paths["summary"], summary)
        logger.info(
            "完成：Excel %d 行，MP4 %d 个，唯一匹配 %d 个，退出码 %d",
            len(output_records),
            len(all_videos),
            len(uniquely_matched_keys),
            exit_code,
        )
        return AuditResult(exit_code, summary, output_records)
    finally:
        close_logger(logger)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="问题 1 阶段一：原始数据检测与清点")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="配置文件路径；不传参数时使用 configs/step1_audit.yaml",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    try:
        result = run_audit(config_path)
    except AuditError as exc:
        print(f"阶段一审计无法继续：{exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"文件读写失败：{exc}", file=sys.stderr)
        return 2
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
