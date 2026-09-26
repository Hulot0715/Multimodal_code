"""阶段四：从已通过结构审计的视频中批量提取标准化音频。

本程序完成以下工作：
1. 读取阶段一生成的逐样本清单；
2. 使用 FFmpeg 将每个视频转换为 16 kHz、单声道、PCM 16-bit WAV；
3. 使用 ffprobe 验证输出音频的编码、采样率和声道数；
4. 计算音频时长、峰值、RMS 以及非静音帧比例；
5. 输出逐样本音频清单和汇总报告。

非静音帧比例只用于发现静音或近静音文件，不能替代后续的语音活动检测、
ASR 转写或文本—语音一致性检查。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import shutil
import subprocess
import sys
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AudioConfig:
    inventory_csv: Path
    audio_output_dir: Path
    inventory_output_csv: Path
    summary_output_json: Path
    log_file: Path
    ffmpeg_command: str
    ffprobe_command: str
    timeout_seconds: int
    sample_rate: int
    channels: int
    sample_width_bytes: int
    frame_ms: int
    silence_dbfs_threshold: float
    min_active_frame_ratio: float


def parse_scalar(value: str) -> Any:
    """解析本项目配置文件使用的扁平 YAML 标量。"""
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
    """读取简单的 key: value 配置，不实现通用 YAML 语法。"""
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


def build_config(config_path: Path) -> AudioConfig:
    raw = load_flat_config(config_path)
    required = {
        "inventory_csv",
        "audio_output_dir",
        "inventory_output_csv",
        "summary_output_json",
        "log_file",
        "ffmpeg_command",
        "ffprobe_command",
        "timeout_seconds",
        "sample_rate",
        "channels",
        "sample_width_bytes",
        "frame_ms",
        "silence_dbfs_threshold",
        "min_active_frame_ratio",
    }
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"配置缺少字段：{', '.join(missing)}")

    config = AudioConfig(
        inventory_csv=resolve_project_path(raw["inventory_csv"]),
        audio_output_dir=resolve_project_path(raw["audio_output_dir"]),
        inventory_output_csv=resolve_project_path(raw["inventory_output_csv"]),
        summary_output_json=resolve_project_path(raw["summary_output_json"]),
        log_file=resolve_project_path(raw["log_file"]),
        ffmpeg_command=str(raw["ffmpeg_command"]),
        ffprobe_command=str(raw["ffprobe_command"]),
        timeout_seconds=int(raw["timeout_seconds"]),
        sample_rate=int(raw["sample_rate"]),
        channels=int(raw["channels"]),
        sample_width_bytes=int(raw["sample_width_bytes"]),
        frame_ms=int(raw["frame_ms"]),
        silence_dbfs_threshold=float(raw["silence_dbfs_threshold"]),
        min_active_frame_ratio=float(raw["min_active_frame_ratio"]),
    )
    if config.sample_rate <= 0 or config.channels <= 0:
        raise ValueError("sample_rate 和 channels 必须为正整数")
    if config.sample_width_bytes != 2:
        raise ValueError("当前信号统计仅支持 PCM 16-bit，即 sample_width_bytes=2")
    if config.frame_ms <= 0 or config.timeout_seconds <= 0:
        raise ValueError("frame_ms 和 timeout_seconds 必须为正整数")
    if not 0.0 <= config.min_active_frame_ratio <= 1.0:
        raise ValueError("min_active_frame_ratio 必须位于 [0, 1]")
    return config


def relative_to_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def configure_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("step4_prepare_audio")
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


def read_input_inventory(path: Path) -> list[dict[str, str]]:
    required = {"sample_id", "video_id", "clip_id", "raw_text", "video_match_status", "video_path"}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("阶段一清单缺少表头")
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"阶段一清单缺少字段：{', '.join(missing)}")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError("阶段一清单没有数据行")
    return rows


def safe_audio_name(sample_id: str) -> str:
    """生成可在 Windows 中稳定使用的 WAV 文件名。"""
    return sample_id.replace("$_$", "__") + ".wav"


def resolve_command(command: str) -> str | None:
    candidate = Path(command)
    if candidate.is_file():
        return str(candidate.resolve())
    return shutil.which(command)


def run_ffmpeg(video_path: Path, wav_path: Path, config: AudioConfig) -> None:
    command = [
        config.ffmpeg_command,
        "-v",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        str(config.channels),
        "-ar",
        str(config.sample_rate),
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=config.timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        message = completed.stderr.strip() or f"FFmpeg 返回码 {completed.returncode}"
        raise RuntimeError(message)


def probe_audio(wav_path: Path, config: AudioConfig) -> dict[str, Any]:
    command = [
        config.ffprobe_command,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,duration:format=duration",
        "-of",
        "json",
        str(wav_path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=config.timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        message = completed.stderr.strip() or f"ffprobe 返回码 {completed.returncode}"
        raise RuntimeError(message)
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("ffprobe 输出不是有效 JSON") from exc
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError("输出 WAV 中没有有效音频流")
    stream = streams[0]
    format_info = payload.get("format") or {}
    duration_raw = stream.get("duration") or format_info.get("duration")
    return {
        "codec_name": stream.get("codec_name"),
        "sample_rate": int(stream["sample_rate"]) if stream.get("sample_rate") else None,
        "channels": int(stream["channels"]) if stream.get("channels") else None,
        "duration_seconds": float(duration_raw) if duration_raw is not None else None,
    }


def amplitude_to_dbfs(value: float, full_scale: float = 32768.0) -> float | None:
    if value <= 0.0:
        return None
    return 20.0 * math.log10(value / full_scale)


def analyse_pcm16_wave(
    wav_path: Path,
    frame_ms: int,
    silence_dbfs_threshold: float,
) -> dict[str, Any]:
    """计算基础信号强度；这里的 active 不等同于 speech。"""
    with wave.open(str(wav_path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        raw = wav_file.readframes(frame_count)

    if channels != 1 or sample_width != 2:
        raise ValueError("基础信号统计要求单声道 PCM 16-bit WAV")

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    duration = frame_count / sample_rate if sample_rate else 0.0
    if samples.size == 0:
        return {
            "wave_duration_seconds": duration,
            "wave_frame_count": frame_count,
            "peak_abs": 0,
            "peak_dbfs": None,
            "rms": 0.0,
            "rms_dbfs": None,
            "analysis_frame_count": 0,
            "active_frame_count": 0,
            "active_frame_ratio": 0.0,
        }

    peak_abs = int(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    samples_per_frame = max(1, round(sample_rate * frame_ms / 1000.0))
    analysis_frame_count = math.ceil(samples.size / samples_per_frame)
    active_frame_count = 0
    for start in range(0, samples.size, samples_per_frame):
        frame = samples[start : start + samples_per_frame]
        frame_rms = float(np.sqrt(np.mean(frame * frame))) if frame.size else 0.0
        frame_dbfs = amplitude_to_dbfs(frame_rms)
        if frame_dbfs is not None and frame_dbfs >= silence_dbfs_threshold:
            active_frame_count += 1

    return {
        "wave_duration_seconds": duration,
        "wave_frame_count": frame_count,
        "peak_abs": peak_abs,
        "peak_dbfs": amplitude_to_dbfs(float(peak_abs)),
        "rms": rms,
        "rms_dbfs": amplitude_to_dbfs(rms),
        "analysis_frame_count": analysis_frame_count,
        "active_frame_count": active_frame_count,
        "active_frame_ratio": active_frame_count / analysis_frame_count,
    }


OUTPUT_FIELDS = [
    "sample_id",
    "video_id",
    "clip_id",
    "raw_text",
    "video_path",
    "audio_path",
    "status",
    "codec_name",
    "sample_rate",
    "channels",
    "duration_seconds",
    "duration_difference_seconds",
    "peak_abs",
    "peak_dbfs",
    "rms",
    "rms_dbfs",
    "analysis_frame_count",
    "active_frame_count",
    "active_frame_ratio",
    "signal_activity_status",
    "error_message",
]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def process_all(config: AudioConfig, logger: logging.Logger) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    started_at = datetime.now().astimezone()
    input_rows = read_input_inventory(config.inventory_csv)
    config.audio_output_dir.mkdir(parents=True, exist_ok=True)

    output_rows: list[dict[str, Any]] = []
    logger.info("开始批量提取标准化音频，共 %d 条记录", len(input_rows))

    for index, source in enumerate(input_rows, start=1):
        sample_id = source["sample_id"].strip()
        video_path = resolve_project_path(source["video_path"])
        wav_path = config.audio_output_dir / safe_audio_name(sample_id)
        result: dict[str, Any] = {
            "sample_id": sample_id,
            "video_id": source["video_id"].strip(),
            "clip_id": source["clip_id"].strip(),
            "raw_text": source["raw_text"],
            "video_path": relative_to_project(video_path),
            "audio_path": relative_to_project(wav_path),
            "status": "failed",
            "signal_activity_status": "not_checked",
            "error_message": "",
        }

        try:
            if source["video_match_status"].strip() != "matched":
                raise ValueError("视频不是唯一匹配状态")
            if not video_path.is_file():
                raise FileNotFoundError(f"视频不存在：{video_path}")

            run_ffmpeg(video_path, wav_path, config)
            probe = probe_audio(wav_path, config)
            if probe["codec_name"] != "pcm_s16le":
                raise ValueError(f"输出编码不是 pcm_s16le：{probe['codec_name']}")
            if probe["sample_rate"] != config.sample_rate:
                raise ValueError(f"输出采样率不是 {config.sample_rate} Hz")
            if probe["channels"] != config.channels:
                raise ValueError(f"输出声道数不是 {config.channels}")

            signal = analyse_pcm16_wave(
                wav_path,
                frame_ms=config.frame_ms,
                silence_dbfs_threshold=config.silence_dbfs_threshold,
            )
            duration = probe["duration_seconds"]
            wave_duration = signal["wave_duration_seconds"]
            duration_difference = abs(duration - wave_duration) if duration is not None else None
            activity_status = (
                "active_candidate"
                if signal["active_frame_ratio"] >= config.min_active_frame_ratio
                else "near_silent"
            )
            result.update(
                {
                    "status": "success",
                    "codec_name": probe["codec_name"],
                    "sample_rate": probe["sample_rate"],
                    "channels": probe["channels"],
                    "duration_seconds": duration,
                    "duration_difference_seconds": duration_difference,
                    "signal_activity_status": activity_status,
                    **{key: value for key, value in signal.items() if key != "wave_duration_seconds" and key != "wave_frame_count"},
                }
            )
        except subprocess.TimeoutExpired:
            result["error_message"] = f"处理超时（>{config.timeout_seconds} 秒）"
        except Exception as exc:  # 单个样本失败不终止整批处理
            result["error_message"] = str(exc)

        output_rows.append(result)
        logger.info(
            "[%d/%d] %s | %s | %s",
            index,
            len(input_rows),
            sample_id,
            result["status"],
            result["signal_activity_status"],
        )

    success_count = sum(row["status"] == "success" for row in output_rows)
    failed_count = len(output_rows) - success_count
    near_silent_count = sum(row["signal_activity_status"] == "near_silent" for row in output_rows)
    active_ratios = [
        float(row["active_frame_ratio"])
        for row in output_rows
        if row["status"] == "success" and row.get("active_frame_ratio") not in {None, ""}
    ]
    finished_at = datetime.now().astimezone()
    exit_code = 0 if failed_count == 0 and near_silent_count == 0 else 1
    summary = {
        "run_started_at": started_at.isoformat(),
        "run_finished_at": finished_at.isoformat(),
        "audit_complete": failed_count == 0,
        "exit_code": exit_code,
        "input_record_count": len(input_rows),
        "successful_sample_count": success_count,
        "failed_sample_count": failed_count,
        "near_silent_sample_count": near_silent_count,
        "active_candidate_count": sum(
            row["signal_activity_status"] == "active_candidate" for row in output_rows
        ),
        "audio_format": {
            "codec": "pcm_s16le",
            "sample_rate": config.sample_rate,
            "channels": config.channels,
            "sample_width_bytes": config.sample_width_bytes,
        },
        "signal_check": {
            "frame_ms": config.frame_ms,
            "silence_dbfs_threshold": config.silence_dbfs_threshold,
            "min_active_frame_ratio": config.min_active_frame_ratio,
            "scope": "仅检查近静音，不等同于语音活动检测或文本—语音一致性检查",
        },
        "active_frame_ratio_statistics": {
            "min": min(active_ratios) if active_ratios else None,
            "max": max(active_ratios) if active_ratios else None,
            "median": float(np.median(active_ratios)) if active_ratios else None,
        },
        "paths": {
            "input_inventory": relative_to_project(config.inventory_csv),
            "audio_output_dir": relative_to_project(config.audio_output_dir),
            "inventory_output_csv": relative_to_project(config.inventory_output_csv),
            "summary_output_json": relative_to_project(config.summary_output_json),
            "log_file": relative_to_project(config.log_file),
        },
        "failed_samples": [
            {"sample_id": row["sample_id"], "error_message": row["error_message"]}
            for row in output_rows
            if row["status"] != "success"
        ],
        "near_silent_samples": [
            row["sample_id"]
            for row in output_rows
            if row["signal_activity_status"] == "near_silent"
        ],
    }
    return output_rows, summary, exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="批量提取 16 kHz 单声道 PCM WAV 并检查基础信号")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "step4_audio.yaml"),
        help="阶段四配置文件路径",
    )
    args = parser.parse_args(argv)

    try:
        config = build_config(Path(args.config).resolve())
        logger = configure_logging(config.log_file)
        if resolve_command(config.ffmpeg_command) is None:
            raise RuntimeError(f"未找到 FFmpeg：{config.ffmpeg_command}")
        if resolve_command(config.ffprobe_command) is None:
            raise RuntimeError(f"未找到 ffprobe：{config.ffprobe_command}")

        rows, summary, exit_code = process_all(config, logger)
        write_csv(config.inventory_output_csv, rows)
        write_json(config.summary_output_json, summary)
        logger.info(
            "完成：成功 %d 条，失败 %d 条，近静音 %d 条，退出码 %d",
            summary["successful_sample_count"],
            summary["failed_sample_count"],
            summary["near_silent_sample_count"],
            exit_code,
        )
        return exit_code
    except Exception as exc:
        print(f"阶段四执行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
