"""问题一阶段二：生成单个多模态样本的预处理示例。

程序从阶段一数据清单中选择一个有效样本，完成以下处理：
1. 使用 ffmpeg 从原始视频中提取 16 kHz、单声道、16 位 PCM 音频；
2. 从完整视频时间范围内均匀取帧，生成视频预览拼图；
3. 使用 ffprobe 校验输出音频；
4. 保存样本文本、标签、媒体信息及输出路径。

本阶段不提取 BERT、COVAREP 或 OpenFace 特征，也不修改原始数据。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "step2_sample.yaml"


class SamplePreparationError(RuntimeError):
    """单样本预处理无法继续时抛出的异常。"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_config(config_path: Path) -> dict[str, Any]:
    """读取并校验阶段二配置。"""
    if not config_path.is_file():
        raise SamplePreparationError(f"配置文件不存在：{config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except (OSError, yaml.YAMLError) as exc:
        raise SamplePreparationError(f"配置文件读取失败：{exc}") from exc

    if not isinstance(config, dict):
        raise SamplePreparationError("配置文件顶层必须是键值映射。")

    required = {
        "inventory_csv",
        "ffmpeg_executable",
        "ffprobe_executable",
        "command_timeout_seconds",
        "contact_sheet_frames",
        "contact_sheet_columns",
        "contact_sheet_frame_width",
        "output_audio",
        "output_contact_sheet",
        "output_metadata",
    }
    missing = sorted(required - set(config))
    if missing:
        raise SamplePreparationError(f"配置缺少字段：{', '.join(missing)}")

    try:
        config["command_timeout_seconds"] = int(config["command_timeout_seconds"])
        config["contact_sheet_frames"] = int(config["contact_sheet_frames"])
        config["contact_sheet_columns"] = int(config["contact_sheet_columns"])
        config["contact_sheet_frame_width"] = int(config["contact_sheet_frame_width"])
    except (TypeError, ValueError) as exc:
        raise SamplePreparationError(f"配置中的整数参数格式错误：{exc}") from exc

    if config["command_timeout_seconds"] <= 0:
        raise SamplePreparationError("command_timeout_seconds 必须大于 0。")
    if not 1 <= config["contact_sheet_frames"] <= 20:
        raise SamplePreparationError("contact_sheet_frames 必须位于 1 到 20 之间。")
    if config["contact_sheet_columns"] <= 0:
        raise SamplePreparationError("contact_sheet_columns 必须大于 0。")
    if config["contact_sheet_frame_width"] <= 0:
        raise SamplePreparationError("contact_sheet_frame_width 必须大于 0。")

    sample_id = config.get("sample_id")
    config["sample_id"] = None if sample_id in (None, "") else str(sample_id).strip()
    return config


def resolve_project_path(value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def validate_paths(config: dict[str, Any]) -> dict[str, Path]:
    """检查输入文件和既有输出目录，不创建目录。"""
    paths = {
        "inventory": resolve_project_path(config["inventory_csv"]),
        "audio": resolve_project_path(config["output_audio"]),
        "contact_sheet": resolve_project_path(config["output_contact_sheet"]),
        "metadata": resolve_project_path(config["output_metadata"]),
    }

    if not paths["inventory"].is_file():
        raise SamplePreparationError(f"阶段一数据清单不存在：{paths['inventory']}")

    for name in ("audio", "contact_sheet", "metadata"):
        if not paths[name].parent.is_dir():
            raise SamplePreparationError(f"输出目录不存在：{paths[name].parent}")

    return paths


def locate_executable(command: str, display_name: str) -> str:
    """解析外部程序路径。"""
    resolved = shutil.which(command)
    if resolved is None:
        raise SamplePreparationError(f"系统未找到 {display_name}：{command}")
    return resolved


def read_inventory(inventory_path: Path) -> list[dict[str, str]]:
    """读取阶段一逐样本清单并检查阶段二需要的字段。"""
    try:
        with inventory_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {
                "sample_id",
                "video_id",
                "clip_id",
                "raw_text",
                "normalized_text",
                "word_count",
                "label",
                "annotation_raw",
                "video_match_status",
                "video_path",
                "probe_status",
                "duration_seconds",
                "fps",
                "width",
                "height",
                "video_codec",
                "has_audio",
                "audio_sample_rate",
                "audio_channels",
                "error_type",
            }
            headers = set(reader.fieldnames or [])
            missing = sorted(required - headers)
            if missing:
                raise SamplePreparationError(
                    f"阶段一数据清单缺少字段：{', '.join(missing)}"
                )
            rows = list(reader)
    except OSError as exc:
        raise SamplePreparationError(f"阶段一数据清单读取失败：{exc}") from exc

    if not rows:
        raise SamplePreparationError("阶段一数据清单没有样本记录。")
    return rows


def parse_positive_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def eligible_samples(rows: list[dict[str, str]]) -> list[tuple[dict[str, str], float]]:
    """筛选视频唯一匹配、媒体探测成功、存在音轨且无阶段一错误的样本。"""
    eligible: list[tuple[dict[str, str], float]] = []
    for row in rows:
        duration = parse_positive_float(row.get("duration_seconds"))
        if (
            row.get("video_match_status") == "matched"
            and row.get("probe_status") == "probe_ok"
            and row.get("has_audio", "").strip().lower() == "true"
            and not row.get("error_type", "").strip()
            and row.get("video_path", "").strip()
            and duration is not None
        ):
            eligible.append((row, duration))
    return eligible


def select_sample(
    rows: list[dict[str, str]], requested_sample_id: str | None
) -> tuple[dict[str, str], float, str]:
    """选择指定样本；未指定时选择时长最接近合格样本中位数的记录。"""
    eligible = eligible_samples(rows)
    if not eligible:
        raise SamplePreparationError("数据清单中没有满足阶段二条件的样本。")

    if requested_sample_id is not None:
        matches = [item for item in eligible if item[0]["sample_id"] == requested_sample_id]
        if not matches:
            raise SamplePreparationError(
                f"指定 sample_id 不存在或不满足处理条件：{requested_sample_id}"
            )
        row, duration = matches[0]
        return row, duration, "configured_sample_id"

    median_duration = statistics.median(duration for _, duration in eligible)
    row, duration = min(
        eligible,
        key=lambda item: (abs(item[1] - median_duration), item[0]["sample_id"]),
    )
    return row, duration, "closest_to_median_duration"


def run_command(command: list[str], timeout_seconds: int, task_name: str) -> None:
    """执行 ffmpeg 命令，并将失败信息转换为明确的阶段错误。"""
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
        raise SamplePreparationError(f"{task_name}超时。") from exc
    except OSError as exc:
        raise SamplePreparationError(f"{task_name}无法启动：{exc}") from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"退出码 {completed.returncode}"
        raise SamplePreparationError(f"{task_name}失败：{detail}")


def extract_audio(
    ffmpeg: str,
    video_path: Path,
    output_path: Path,
    timeout_seconds: int,
) -> None:
    """提取适合后续语音特征和强制对齐的标准 PCM 音频。"""
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    run_command(command, timeout_seconds, "音频提取")


def create_contact_sheet(
    ffmpeg: str,
    video_path: Path,
    output_path: Path,
    duration_seconds: float,
    frame_count: int,
    columns: int,
    frame_width: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    """从完整视频时间范围均匀取帧并生成一张预览拼图。"""
    rows = math.ceil(frame_count / columns)
    sampling_rate = frame_count / duration_seconds
    filter_expression = (
        f"fps={sampling_rate:.12f},"
        f"scale={frame_width}:-2,"
        f"tile={columns}x{rows}:nb_frames={frame_count}:padding=6:margin=6"
    )
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        filter_expression,
        "-frames:v",
        "1",
        "-update",
        "1",
        str(output_path),
    ]
    run_command(command, timeout_seconds, "视频预览图生成")

    approximate_timestamps = [
        round(index * duration_seconds / frame_count, 6)
        for index in range(frame_count)
    ]
    return {
        "frame_count": frame_count,
        "columns": columns,
        "rows": rows,
        "frame_width": frame_width,
        "sampling_rate_fps": sampling_rate,
        "approximate_timestamps_seconds": approximate_timestamps,
    }


def probe_audio(
    ffprobe: str, audio_path: Path, timeout_seconds: int
) -> dict[str, Any]:
    """读取输出 WAV 的媒体信息，并验证格式是否符合阶段二约定。"""
    command = [
        ffprobe,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(audio_path),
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
        raise SamplePreparationError("输出音频校验超时。") from exc
    except OSError as exc:
        raise SamplePreparationError(f"输出音频校验无法启动：{exc}") from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"退出码 {completed.returncode}"
        raise SamplePreparationError(f"输出音频校验失败：{detail}")

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise SamplePreparationError(f"输出音频校验返回无效 JSON：{exc}") from exc

    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise SamplePreparationError("输出音频校验未返回 streams 列表。")
    audio_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "audio"), None
    )
    if not isinstance(audio_stream, dict):
        raise SamplePreparationError("输出 WAV 中未发现音频流。")

    try:
        sample_rate = int(audio_stream.get("sample_rate"))
        channels = int(audio_stream.get("channels"))
    except (TypeError, ValueError) as exc:
        raise SamplePreparationError("无法解析输出音频的采样率或声道数。") from exc

    sample_format = audio_stream.get("sample_fmt")
    codec_name = audio_stream.get("codec_name")
    if sample_rate != 16000 or channels != 1 or codec_name != "pcm_s16le":
        raise SamplePreparationError(
            "输出音频格式不符合 16 kHz、单声道、pcm_s16le 约定。"
        )

    format_info = payload.get("format")
    if not isinstance(format_info, dict):
        format_info = {}
    duration = parse_positive_float(format_info.get("duration"))

    return {
        "codec_name": codec_name,
        "sample_format": sample_format,
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "duration_seconds": duration,
        "format_name": format_info.get("format_name"),
        "file_size_bytes": audio_path.stat().st_size,
    }


def write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
        file.write("\n")


def prepare_sample(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """执行单样本预处理并返回元数据。"""
    started_at = now_iso()
    config = load_config(config_path)
    paths = validate_paths(config)
    ffmpeg = locate_executable(str(config["ffmpeg_executable"]), "ffmpeg")
    ffprobe = locate_executable(str(config["ffprobe_executable"]), "ffprobe")

    rows = read_inventory(paths["inventory"])
    sample, duration, selection_method = select_sample(rows, config["sample_id"])
    video_path = resolve_project_path(sample["video_path"])
    if not video_path.is_file():
        raise SamplePreparationError(f"样本视频不存在：{video_path}")

    timeout = config["command_timeout_seconds"]
    extract_audio(ffmpeg, video_path, paths["audio"], timeout)
    contact_sheet = create_contact_sheet(
        ffmpeg=ffmpeg,
        video_path=video_path,
        output_path=paths["contact_sheet"],
        duration_seconds=duration,
        frame_count=config["contact_sheet_frames"],
        columns=config["contact_sheet_columns"],
        frame_width=config["contact_sheet_frame_width"],
        timeout_seconds=timeout,
    )
    audio_probe = probe_audio(ffprobe, paths["audio"], timeout)

    metadata = {
        "run_started_at": started_at,
        "run_finished_at": now_iso(),
        "selection": {
            "method": selection_method,
            "configured_sample_id": config["sample_id"],
            "eligible_sample_count": len(eligible_samples(rows)),
        },
        "sample": {
            "sample_id": sample["sample_id"],
            "video_id": sample["video_id"],
            "clip_id": sample["clip_id"],
            "raw_text": sample["raw_text"],
            "normalized_text": sample["normalized_text"],
            "word_count": int(sample["word_count"]),
            "label": float(sample["label"]),
            "annotation": sample["annotation_raw"],
        },
        "source_media": {
            "video_path": project_display_path(video_path),
            "duration_seconds": duration,
            "fps": float(sample["fps"]),
            "width": int(sample["width"]),
            "height": int(sample["height"]),
            "video_codec": sample["video_codec"],
            "has_audio": sample["has_audio"].strip().lower() == "true",
            "audio_sample_rate_hz": int(sample["audio_sample_rate"]),
            "audio_channels": int(sample["audio_channels"]),
        },
        "outputs": {
            "audio_path": project_display_path(paths["audio"]),
            "contact_sheet_path": project_display_path(paths["contact_sheet"]),
            "metadata_path": project_display_path(paths["metadata"]),
            "audio": audio_probe,
            "contact_sheet": contact_sheet,
        },
        "processing": {
            "audio_target": "16000 Hz, mono, pcm_s16le WAV",
            "contact_sheet_purpose": "样例展示，不作为视觉特征输入或时序对齐依据",
        },
    }
    write_metadata(paths["metadata"], metadata)
    return metadata


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="问题一阶段二：单样本预处理示例")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="配置文件路径；默认使用 configs/step2_sample.yaml",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    try:
        metadata = prepare_sample(config_path)
    except SamplePreparationError as exc:
        print(f"单样本预处理失败：{exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"文件读写失败：{exc}", file=sys.stderr)
        return 1

    sample = metadata["sample"]
    source = metadata["source_media"]
    outputs = metadata["outputs"]
    print("单样本预处理完成")
    print(f"sample_id：{sample['sample_id']}")
    print(f"原始时长：{source['duration_seconds']:.3f} 秒")
    print(f"标准音频：{outputs['audio_path']}")
    print(f"视频预览：{outputs['contact_sheet_path']}")
    print(f"样本信息：{outputs['metadata_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
