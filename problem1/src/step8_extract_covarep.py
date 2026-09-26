"""阶段八：调用官方 COVAREP 并封装帧级74维声学特征。"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import locale
import logging
import math
import pickle
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CovarepConfig:
    source_manifest_csv: Path
    audio_inventory_csv: Path
    covarep_root: Path
    matlab_command: str
    sample_period_seconds: float
    expected_feature_dim: int
    matlab_timeout_seconds: int
    work_dir: Path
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


def build_config(path: Path) -> CovarepConfig:
    raw = load_flat_config(path)
    required = {
        "source_manifest_csv",
        "audio_inventory_csv",
        "covarep_root",
        "matlab_command",
        "sample_period_seconds",
        "expected_feature_dim",
        "matlab_timeout_seconds",
        "work_dir",
        "output_pkl",
        "inventory_csv",
        "summary_json",
        "log_file",
    }
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"配置缺少字段：{', '.join(missing)}")

    config = CovarepConfig(
        source_manifest_csv=resolve_project_path(raw["source_manifest_csv"]),
        audio_inventory_csv=resolve_project_path(raw["audio_inventory_csv"]),
        covarep_root=Path(str(raw["covarep_root"])),
        matlab_command=str(raw["matlab_command"]),
        sample_period_seconds=float(raw["sample_period_seconds"]),
        expected_feature_dim=int(raw["expected_feature_dim"]),
        matlab_timeout_seconds=int(raw["matlab_timeout_seconds"]),
        work_dir=resolve_project_path(raw["work_dir"]),
        output_pkl=resolve_project_path(raw["output_pkl"]),
        inventory_csv=resolve_project_path(raw["inventory_csv"]),
        summary_json=resolve_project_path(raw["summary_json"]),
        log_file=resolve_project_path(raw["log_file"]),
    )
    if config.sample_period_seconds <= 0:
        raise ValueError("sample_period_seconds 必须为正数")
    if config.expected_feature_dim <= 0:
        raise ValueError("expected_feature_dim 必须为正整数")
    if config.matlab_timeout_seconds <= 0:
        raise ValueError("matlab_timeout_seconds 必须为正整数")
    return config


def configure_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("step8_extract_covarep")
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


def read_csv_index(path: Path, required: set[str]) -> tuple[list[str], dict[str, dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV 缺少表头：{path}")
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"{path.name} 缺少字段：{', '.join(missing)}")
        order: list[str] = []
        index: dict[str, dict[str, str]] = {}
        for row in reader:
            sample_id = (row.get("sample_id") or "").strip()
            if not sample_id:
                video_id = (row.get("video_id") or "").strip()
                clip_id = (row.get("clip_id") or "").strip()
                if video_id and clip_id:
                    sample_id = f"{video_id}$_${clip_id}"
            if not sample_id:
                raise ValueError(
                    f"{path.name} 必须包含sample_id，或同时包含video_id和clip_id"
                )
            if sample_id in index:
                raise ValueError(f"{path.name} 存在重复 sample_id：{sample_id}")
            order.append(sample_id)
            index[sample_id] = dict(row)
    return order, index


def select_audio_samples(config: CovarepConfig) -> list[dict[str, Any]]:
    order, quality = read_csv_index(
        config.source_manifest_csv,
        {"video_id", "clip_id", "source_final_decision"},
    )
    _, audio = read_csv_index(
        config.audio_inventory_csv,
        {"sample_id", "audio_path", "status", "sample_rate", "channels", "duration_seconds"},
    )
    missing = sorted(set(order) - set(audio))
    if missing:
        raise ValueError(f"音频清单缺少样本：{missing[:5]}")

    selected: list[dict[str, Any]] = []
    for sample_id in order:
        if quality[sample_id]["source_final_decision"] != "keep":
            continue
        row = audio[sample_id]
        if row["status"] != "success":
            raise ValueError(f"保留样本 {sample_id} 的音频状态不是 success")
        if int(row["sample_rate"]) != 16000 or int(row["channels"]) != 1:
            raise ValueError(f"保留样本 {sample_id} 不是16 kHz单声道音频")
        audio_path = resolve_project_path(row["audio_path"])
        if not audio_path.is_file():
            raise FileNotFoundError(f"找不到音频文件：{audio_path}")
        duration = float(row["duration_seconds"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"样本 {sample_id} 的音频时长无效")
        selected.append(
            {"sample_id": sample_id, "audio_path": audio_path, "duration_seconds": duration}
        )
    if not selected:
        raise ValueError("源材料质量清单中没有保留样本")
    return selected


def matlab_quote(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def smoke_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_smoke{path.suffix}")


def build_matlab_command(command: str, expression: str, platform: str | None = None) -> list[str]:
    """构造 MATLAB 非交互命令；Windows 使用 -wait 获取可靠退出码。"""
    current_platform = sys.platform if platform is None else platform
    arguments = [command]
    if current_platform.startswith("win"):
        arguments.append("-wait")
    arguments.extend(["-batch", expression])
    return arguments


def stage_wavs(samples: list[dict[str, Any]], work_dir: Path) -> list[dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    staged: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, start=1):
        stem = f"sample_{index:04d}"
        wav_path = work_dir / f"{stem}.wav"
        mat_path = work_dir / f"{stem}.mat"
        if mat_path.exists():
            mat_path.unlink()
        shutil.copy2(sample["audio_path"], wav_path)
        staged.append({**sample, "staged_stem": stem, "staged_wav": wav_path, "mat_path": mat_path})
    return staged


def run_matlab(config: CovarepConfig, work_dir: Path) -> subprocess.CompletedProcess[str]:
    wrapper_dir = PROJECT_ROOT / "src"
    expression = (
        f"addpath('{matlab_quote(wrapper_dir)}'); "
        f"step8_run_covarep('{matlab_quote(config.covarep_root)}',"
        f"'{matlab_quote(work_dir)}',{config.sample_period_seconds:.12g});"
    )
    return subprocess.run(
        build_matlab_command(config.matlab_command, expression),
        capture_output=True,
        text=True,
        encoding=locale.getpreferredencoding(False),
        errors="replace",
        timeout=config.matlab_timeout_seconds,
        check=False,
    )


def matlab_strings(value: Any) -> list[str]:
    names: list[str] = []
    for item in np.asarray(value, dtype=object).reshape(-1):
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, np.ndarray):
            flattened = item.reshape(-1).tolist()
            names.append("".join(str(part) for part in flattened))
        else:
            names.append(str(item))
    return names


def read_covarep_mat(path: Path, expected_dim: int) -> tuple[np.ndarray, list[str]]:
    data = loadmat(path, squeeze_me=True)
    if "features" not in data or "names" not in data:
        raise ValueError("MAT文件缺少 features 或 names")
    features = np.asarray(data["features"], dtype=np.float32)
    if features.ndim == 1:
        features = features.reshape(1, -1)
    if features.ndim != 2 or features.shape[1] != expected_dim:
        raise ValueError(f"特征形状应为 (帧数, {expected_dim})，实际为 {features.shape}")
    if features.shape[0] == 0:
        raise ValueError("特征帧数为0")
    if not np.isfinite(features).all():
        raise ValueError("特征中存在 NaN 或 Inf")
    names = matlab_strings(data["names"])
    if len(names) != expected_dim or any(not name for name in names):
        raise ValueError(f"特征名称数量应为 {expected_dim}，实际为 {len(names)}")
    return features, names


def frame_times(frame_count: int, period: float, duration: float) -> tuple[np.ndarray, np.ndarray]:
    centers = period / 2.0 + np.arange(frame_count, dtype=np.float64) * period
    starts = np.maximum(0.0, centers - period / 2.0)
    ends = np.minimum(duration, centers + period / 2.0)
    intervals = np.column_stack((starts, ends))
    return centers, intervals


INVENTORY_FIELDS = [
    "sample_id",
    "status",
    "audio_path",
    "frame_count",
    "feature_dim",
    "sample_period_seconds",
    "first_timestamp_seconds",
    "last_timestamp_seconds",
    "error_message",
]


def write_inventory(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INVENTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run(config: CovarepConfig, smoke_test: bool = False) -> int:
    output_pkl = smoke_path(config.output_pkl) if smoke_test else config.output_pkl
    inventory_csv = smoke_path(config.inventory_csv) if smoke_test else config.inventory_csv
    summary_json = smoke_path(config.summary_json) if smoke_test else config.summary_json
    log_file = smoke_path(config.log_file) if smoke_test else config.log_file
    work_dir = smoke_path(config.work_dir) if smoke_test else config.work_dir
    logger = configure_logging(log_file)
    started = datetime.now().astimezone().isoformat()

    extractor = config.covarep_root / "feature_extraction" / "COVAREP_feature_extraction.m"
    if not extractor.is_file():
        raise FileNotFoundError(f"找不到官方COVAREP提取器：{extractor}")

    logger.info("[1/4] 读取对齐前源材料清单和16 kHz单声道音频清单")
    samples = select_audio_samples(config)
    if smoke_test:
        samples = samples[:1]

    logger.info("[2/4] 准备 %d 条待处理音频", len(samples))
    staged = stage_wavs(samples, work_dir)

    logger.info("[3/4] 调用MATLAB运行官方COVAREP")
    completed = run_matlab(config, work_dir)
    matlab_tail = "\n".join((completed.stdout + "\n" + completed.stderr).splitlines()[-30:])
    if matlab_tail:
        logger.info("MATLAB输出末尾：\n%s", matlab_tail)
    if completed.returncode != 0:
        raise RuntimeError(f"MATLAB退出码为 {completed.returncode}")

    logger.info("[4/4] 校验并封装帧级声学特征")
    features_by_sample: dict[str, dict[str, Any]] = {}
    inventory: list[dict[str, Any]] = []
    failed: list[str] = []
    reference_names: list[str] | None = None

    for item in staged:
        sample_id = item["sample_id"]
        try:
            if not item["mat_path"].is_file():
                raise FileNotFoundError("COVAREP未生成对应MAT文件")
            features, names = read_covarep_mat(item["mat_path"], config.expected_feature_dim)
            if reference_names is None:
                reference_names = names
            elif names != reference_names:
                raise ValueError("特征名称或顺序与首个样本不一致")
            timestamps, intervals = frame_times(
                features.shape[0],
                config.sample_period_seconds,
                item["duration_seconds"],
            )
            features_by_sample[sample_id] = {
                "features": features,
                "timestamps": timestamps,
                "intervals": intervals,
                "audio_duration_seconds": item["duration_seconds"],
            }
            inventory.append(
                {
                    "sample_id": sample_id,
                    "status": "success",
                    "audio_path": str(item["audio_path"]),
                    "frame_count": features.shape[0],
                    "feature_dim": features.shape[1],
                    "sample_period_seconds": config.sample_period_seconds,
                    "first_timestamp_seconds": float(timestamps[0]),
                    "last_timestamp_seconds": float(timestamps[-1]),
                    "error_message": "",
                }
            )
        except Exception as exc:
            failed.append(sample_id)
            inventory.append(
                {
                    "sample_id": sample_id,
                    "status": "failed",
                    "audio_path": str(item["audio_path"]),
                    "frame_count": "",
                    "feature_dim": config.expected_feature_dim,
                    "sample_period_seconds": config.sample_period_seconds,
                    "first_timestamp_seconds": "",
                    "last_timestamp_seconds": "",
                    "error_message": str(exc),
                }
            )
            logger.error("样本 %s 处理失败：%s", sample_id, exc)

    payload = {
        "metadata": {
            "extractor": "COVAREP_feature_extraction.m",
            "feature_dim": config.expected_feature_dim,
            "feature_names": reference_names or [],
            "sample_period_seconds": config.sample_period_seconds,
            "sample_count": len(features_by_sample),
        },
        "samples": features_by_sample,
    }
    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    with output_pkl.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    write_inventory(inventory_csv, inventory)

    frame_counts = [row["frame_count"] for row in inventory if row["status"] == "success"]
    exit_code = 0 if not failed else 1
    finished = datetime.now().astimezone().isoformat()
    summary = {
        "run_started_at": started,
        "run_finished_at": finished,
        "run_mode": "smoke_test" if smoke_test else "full",
        "audit_complete": not failed,
        "exit_code": exit_code,
        "input_sample_count": len(samples),
        "successful_sample_count": len(features_by_sample),
        "failed_sample_count": len(failed),
        "failed_samples": failed,
        "feature_dim": config.expected_feature_dim,
        "feature_names": reference_names or [],
        "sample_period_seconds": config.sample_period_seconds,
        "frame_count": {
            "min": min(frame_counts) if frame_counts else None,
            "max": max(frame_counts) if frame_counts else None,
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": package_version("scipy"),
        },
        "paths": {
            "source_manifest_csv": str(config.source_manifest_csv),
            "audio_inventory_csv": str(config.audio_inventory_csv),
            "covarep_root": str(config.covarep_root),
            "work_dir": str(work_dir),
            "output_pkl": str(output_pkl),
            "inventory_csv": str(inventory_csv),
            "summary_json": str(summary_json),
            "log_file": str(log_file),
        },
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "完成：成功 %d 条，失败 %d 条，退出码 %d",
        len(features_by_sample),
        len(failed),
        exit_code,
    )
    return exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="调用官方COVAREP提取帧级声学特征")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "step8_covarep.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="仅处理第一条保留样本，并写入带_smoke后缀的输出",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return run(build_config(args.config.resolve()), smoke_test=args.smoke_test)
    except subprocess.TimeoutExpired:
        print("阶段八执行失败：MATLAB运行超时", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"阶段八执行失败：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"阶段八执行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
