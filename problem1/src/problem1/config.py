"""问题一统一配置的读取、合并与启动前校验。

公共配置保存实验参数和项目相对路径；本机配置只允许覆盖 ``tools`` 段。
本模块不创建目录，也不运行外部程序。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping

import yaml


CONFIG_FORMAT_VERSION = "1.0"

REQUIRED_TOP_LEVEL = {
    "format_version",
    "project",
    "runtime",
    "data",
    "tools",
    "audit",
    "preview",
    "audio",
    "asr",
    "vision",
    "quality",
    "review",
    "artifacts",
    "text",
    "acoustic",
    "alignment",
    "output",
}

REQUIRED_KEYS = {
    "project": {"expected_sample_count", "random_seed"},
    "runtime": {"device"},
    "data": {"dataset_root", "excel_path", "main_sheet"},
    "tools": {"ffmpeg", "ffprobe", "matlab", "openface_executable", "covarep_root"},
    "audit": {"label_min", "label_max", "ffprobe_timeout_seconds"},
    "preview": {
        "enabled",
        "sample_id",
        "contact_sheet_frames",
        "contact_sheet_columns",
        "contact_sheet_frame_width",
        "command_timeout_seconds",
    },
    "audio": {
        "sample_rate",
        "channels",
        "sample_width_bytes",
        "frame_ms",
        "silence_dbfs_threshold",
        "min_active_frame_ratio",
        "command_timeout_seconds",
    },
    "asr": {
        "model_name",
        "max_new_tokens",
        "consistent_max_wer",
        "consistent_max_cer",
        "high_risk_min_wer",
        "high_risk_min_cer",
        "high_risk_max_word_recall",
        "min_reference_words_for_high_risk",
    },
    "vision": {
        "openface_version",
        "feature_dim",
        "confidence_threshold",
        "low_valid_ratio",
        "openface_timeout_seconds",
        "ffprobe_timeout_seconds",
        "overwrite_raw_csv",
    },
    "quality": {
        "audio_review_xlsx",
        "audio_review_sheet",
        "confirmed_exclusion_sheet",
        "vision_review_csv",
    },
    "review": {
        "default_mode",
        "source_review_csv",
        "source_auto_pass_csv",
        "source_auto_fail_csv",
        "alignment_review_csv",
    },
    "artifacts": {
        "audit_inventory_csv",
        "vision_inventory_csv",
        "audio_inventory_csv",
        "asr_inventory_csv",
        "alignment_inventory_csv",
        "text_features_pkl",
        "acoustic_features_pkl",
        "vision_features_pkl",
        "word_alignment_pkl",
        "aligned_features_pkl",
    },
    "text": {"model_name", "feature_dim", "batch_size", "max_length", "process_all_samples"},
    "acoustic": {
        "feature_dim",
        "sample_period_seconds",
        "matlab_timeout_seconds",
        "extract_invalid_source_cache",
    },
    "alignment": {
        "model_name",
        "sample_rate",
        "max_transcript_variants",
        "low_word_confidence_threshold",
        "mean_confidence_review_threshold",
        "min_confidence_review_threshold",
        "max_low_word_ratio",
        "pooling_method",
        "playback_padding_seconds",
    },
    "output": {
        "root",
        "source_manifest_csv",
        "review_checkpoint_json",
        "quality_manifest_csv",
        "final_pkl",
        "final_inventory_csv",
        "final_summary_json",
        "pipeline_log",
    },
}

PROJECT_PATH_FIELDS = {
    ("data", "dataset_root"),
    ("data", "excel_path"),
    ("quality", "audio_review_xlsx"),
    ("quality", "vision_review_csv"),
    ("review", "source_review_csv"),
    ("review", "source_auto_pass_csv"),
    ("review", "source_auto_fail_csv"),
    ("review", "alignment_review_csv"),
    ("artifacts", "audit_inventory_csv"),
    ("artifacts", "vision_inventory_csv"),
    ("artifacts", "audio_inventory_csv"),
    ("artifacts", "asr_inventory_csv"),
    ("artifacts", "alignment_inventory_csv"),
    ("artifacts", "text_features_pkl"),
    ("artifacts", "acoustic_features_pkl"),
    ("artifacts", "vision_features_pkl"),
    ("artifacts", "word_alignment_pkl"),
    ("artifacts", "aligned_features_pkl"),
    ("output", "root"),
}


class ConfigurationError(ValueError):
    """配置结构、类型、范围或外部工具不满足要求。"""


@dataclass(frozen=True)
class PipelineConfig:
    """完成合并和校验后的统一配置。"""

    project_root: Path
    values: dict[str, Any]
    public_config_path: Path
    local_config_path: Path | None

    def section(self, name: str) -> Mapping[str, Any]:
        value = self.values.get(name)
        if not isinstance(value, dict):
            raise ConfigurationError(f"配置段 {name!r} 不存在或不是映射")
        return value

    def value(self, section: str, key: str) -> Any:
        values = self.section(section)
        if key not in values:
            raise ConfigurationError(f"配置缺少 {section}.{key}")
        return values[key]

    def project_path(self, section: str, key: str) -> Path:
        """把配置中的项目相对路径解析为绝对路径，不检查是否存在。"""
        raw = self.value(section, key)
        if not isinstance(raw, str) or not raw.strip():
            raise ConfigurationError(f"{section}.{key} 必须是非空路径字符串")
        path = Path(raw)
        return path if path.is_absolute() else (self.project_root / path).resolve()

    def output_path(self, key: str) -> Path:
        root = self.project_path("output", "root")
        raw = self.value("output", key)
        if not isinstance(raw, str) or not raw.strip():
            raise ConfigurationError(f"output.{key} 必须是非空文件名")
        return (root / raw).resolve()

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.values)


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = yaml.safe_load(handle)
    except OSError as exc:
        raise ConfigurationError(f"无法读取配置文件 {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"YAML语法错误 {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigurationError(f"配置文件 {path} 的顶层必须是映射")
    return payload


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _require_number(value: Any, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} 必须是数值")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigurationError(f"{name} 必须是有限数值")
    if minimum is not None and number < minimum:
        raise ConfigurationError(f"{name} 必须不小于 {minimum}")
    return number


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"{name} 必须是正整数")
    return value


def _validate_relative_path(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{name} 必须是非空路径字符串")
    if "\\" in value:
        raise ConfigurationError(f"{name} 必须统一使用 / 作为分隔符")
    if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
        raise ConfigurationError(f"{name} 必须是项目相对路径，不能写入本机绝对路径")
    if ".." in Path(value).parts:
        raise ConfigurationError(f"{name} 不能跳出项目根目录")


def _validate_output_filename(value: Any, name: str) -> None:
    _validate_relative_path(value, name)
    path = Path(str(value))
    if len(path.parts) != 1:
        raise ConfigurationError(f"{name} 只能填写文件名，输出目录由 output.root 统一指定")


def _validate_structure(values: dict[str, Any]) -> None:
    missing_top = sorted(REQUIRED_TOP_LEVEL - set(values))
    extra_top = sorted(set(values) - REQUIRED_TOP_LEVEL)
    if missing_top:
        raise ConfigurationError(f"公共配置缺少顶层段：{missing_top}")
    if extra_top:
        raise ConfigurationError(f"公共配置包含未知顶层段：{extra_top}")
    if values.get("format_version") != CONFIG_FORMAT_VERSION:
        raise ConfigurationError(f"format_version 必须为 {CONFIG_FORMAT_VERSION!r}")
    for section_name, required in REQUIRED_KEYS.items():
        section = values.get(section_name)
        if not isinstance(section, dict):
            raise ConfigurationError(f"{section_name} 必须是映射")
        missing = sorted(required - set(section))
        extra = sorted(set(section) - required)
        if missing:
            raise ConfigurationError(f"{section_name} 缺少字段：{missing}")
        if extra:
            raise ConfigurationError(f"{section_name} 包含未知字段：{extra}")


def _validate_values(values: dict[str, Any]) -> None:
    project = values["project"]
    runtime = values["runtime"]
    audit = values["audit"]
    preview = values["preview"]
    audio = values["audio"]
    asr = values["asr"]
    vision = values["vision"]
    review = values["review"]
    text = values["text"]
    acoustic = values["acoustic"]
    alignment = values["alignment"]

    _require_positive_int(project["expected_sample_count"], "project.expected_sample_count")
    if isinstance(project["random_seed"], bool) or not isinstance(project["random_seed"], int):
        raise ConfigurationError("project.random_seed 必须是整数")
    if runtime["device"] not in {"cpu", "cuda", "auto"}:
        raise ConfigurationError("runtime.device 只允许 cpu、cuda 或 auto")
    if review["default_mode"] not in {"automatic", "optional", "required"}:
        raise ConfigurationError(
            "review.default_mode 只允许 automatic、optional 或 required"
        )

    label_min = _require_number(audit["label_min"], "audit.label_min")
    label_max = _require_number(audit["label_max"], "audit.label_max")
    if label_min >= label_max:
        raise ConfigurationError("audit.label_min 必须小于 audit.label_max")
    _require_positive_int(audit["ffprobe_timeout_seconds"], "audit.ffprobe_timeout_seconds")

    for name in ("enabled",):
        if not isinstance(preview[name], bool):
            raise ConfigurationError(f"preview.{name} 必须是布尔值")
    for name in ("contact_sheet_frames", "contact_sheet_columns", "contact_sheet_frame_width", "command_timeout_seconds"):
        _require_positive_int(preview[name], f"preview.{name}")

    for name in ("sample_rate", "channels", "sample_width_bytes", "frame_ms", "command_timeout_seconds"):
        _require_positive_int(audio[name], f"audio.{name}")
    _require_number(audio["silence_dbfs_threshold"], "audio.silence_dbfs_threshold")
    active_ratio = _require_number(audio["min_active_frame_ratio"], "audio.min_active_frame_ratio", minimum=0.0)
    if active_ratio > 1.0:
        raise ConfigurationError("audio.min_active_frame_ratio 必须位于 [0,1]")

    for section_name, section, names in (
        ("asr", asr, ("consistent_max_wer", "consistent_max_cer", "high_risk_min_wer", "high_risk_min_cer", "high_risk_max_word_recall")),
        ("vision", vision, ("confidence_threshold", "low_valid_ratio")),
        ("alignment", alignment, ("low_word_confidence_threshold", "mean_confidence_review_threshold", "min_confidence_review_threshold", "max_low_word_ratio")),
    ):
        for name in names:
            number = _require_number(section[name], f"{section_name}.{name}", minimum=0.0)
            if number > 1.0:
                raise ConfigurationError(f"{section_name}.{name} 必须位于 [0,1]")

    for name in ("max_new_tokens", "min_reference_words_for_high_risk"):
        _require_positive_int(asr[name], f"asr.{name}")
    for name in ("feature_dim", "openface_timeout_seconds", "ffprobe_timeout_seconds"):
        _require_positive_int(vision[name], f"vision.{name}")
    if not isinstance(vision["overwrite_raw_csv"], bool):
        raise ConfigurationError("vision.overwrite_raw_csv 必须是布尔值")
    for name in ("feature_dim", "batch_size", "max_length"):
        _require_positive_int(text[name], f"text.{name}")
    if not isinstance(text["process_all_samples"], bool) or not text["process_all_samples"]:
        raise ConfigurationError("text.process_all_samples 必须为 true，以保留全部100条文本模态")
    _require_positive_int(acoustic["feature_dim"], "acoustic.feature_dim")
    _require_number(acoustic["sample_period_seconds"], "acoustic.sample_period_seconds", minimum=1e-12)
    _require_positive_int(acoustic["matlab_timeout_seconds"], "acoustic.matlab_timeout_seconds")
    if not isinstance(acoustic["extract_invalid_source_cache"], bool):
        raise ConfigurationError("acoustic.extract_invalid_source_cache 必须是布尔值")
    for name in ("sample_rate", "max_transcript_variants"):
        _require_positive_int(alignment[name], f"alignment.{name}")
    _require_number(alignment["playback_padding_seconds"], "alignment.playback_padding_seconds", minimum=0.0)

    if text["feature_dim"] != 768 or acoustic["feature_dim"] != 74 or vision["feature_dim"] != 49:
        raise ConfigurationError("当前固定接口要求文本/语音/视觉维度分别为 768/74/49")
    if audio["sample_rate"] != alignment["sample_rate"]:
        raise ConfigurationError("audio.sample_rate 必须与 alignment.sample_rate 一致")

    for section_name, key in PROJECT_PATH_FIELDS:
        _validate_relative_path(values[section_name][key], f"{section_name}.{key}")
    for key in (
        "source_manifest_csv",
        "review_checkpoint_json",
        "quality_manifest_csv",
        "final_pkl",
        "final_inventory_csv",
        "final_summary_json",
        "pipeline_log",
    ):
        _validate_output_filename(values["output"][key], f"output.{key}")

    for section_name, key in (
        ("data", "main_sheet"),
        ("asr", "model_name"),
        ("vision", "openface_version"),
        ("text", "model_name"),
        ("alignment", "model_name"),
        ("alignment", "pooling_method"),
    ):
        value = values[section_name][key]
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(f"{section_name}.{key} 必须是非空字符串")


def load_pipeline_config(
    public_config_path: Path,
    local_config_path: Path | None = None,
    *,
    project_root: Path | None = None,
) -> PipelineConfig:
    """读取公共配置，并用只含tools段的本机配置覆盖。"""
    public_path = public_config_path.resolve()
    public_values = _load_yaml_mapping(public_path)
    values = public_values
    local_path: Path | None = None
    if local_config_path is not None:
        local_path = local_config_path.resolve()
        local_values = _load_yaml_mapping(local_path)
        if set(local_values) != {"tools"} or not isinstance(local_values.get("tools"), dict):
            raise ConfigurationError("本机配置只能包含一个 tools 顶层段")
        unknown_tools = set(local_values["tools"]) - REQUIRED_KEYS["tools"]
        if unknown_tools:
            raise ConfigurationError(f"本机配置包含未知工具字段：{sorted(unknown_tools)}")
        values = _deep_merge(public_values, local_values)

    _validate_structure(values)
    _validate_values(values)
    root = (project_root or public_path.parent.parent).resolve()
    return PipelineConfig(root, values, public_path, local_path)


def _resolve_command(command: Any) -> str | None:
    if not isinstance(command, str) or not command.strip():
        return None
    path = Path(command)
    if path.is_absolute() or path.parent != Path("."):
        return str(path.resolve()) if path.exists() else None
    return shutil.which(command)


def validate_external_tools(config: PipelineConfig) -> dict[str, str]:
    """检查外部命令和安装目录；不执行程序，也不修改系统。"""
    tools = config.section("tools")
    resolved: dict[str, str] = {}
    for name in ("ffmpeg", "ffprobe", "matlab"):
        location = _resolve_command(tools[name])
        if location is None:
            raise ConfigurationError(f"未找到外部命令 tools.{name}: {tools[name]!r}")
        resolved[name] = location

    openface_value = tools["openface_executable"]
    if not isinstance(openface_value, str) or not openface_value.strip():
        raise ConfigurationError("本机配置必须填写 tools.openface_executable")
    openface = Path(openface_value)
    if not openface.is_file():
        raise ConfigurationError(f"OpenFace可执行文件不存在：{openface}")
    resolved["openface_executable"] = str(openface.resolve())

    covarep_value = tools["covarep_root"]
    if not isinstance(covarep_value, str) or not covarep_value.strip():
        raise ConfigurationError("本机配置必须填写 tools.covarep_root")
    covarep = Path(covarep_value)
    entry = covarep / "feature_extraction" / "COVAREP_feature_extraction.m"
    if not entry.is_file():
        raise ConfigurationError(f"COVAREP入口文件不存在：{entry}")
    resolved["covarep_root"] = str(covarep.resolve())
    return resolved


def validate_project_inputs(config: PipelineConfig) -> dict[str, str]:
    """检查原始数据输入；输出和人工复核文件由相应阶段按需检查。"""
    dataset_root = config.project_path("data", "dataset_root")
    excel_path = config.project_path("data", "excel_path")
    if not dataset_root.is_dir():
        raise ConfigurationError(f"输入数据不存在：数据集目录 {dataset_root}")
    if not excel_path.is_file():
        raise ConfigurationError(f"输入数据不存在：标签文件 {excel_path}")
    return {"dataset_root": str(dataset_root), "excel_path": str(excel_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查问题一统一配置")
    parser.add_argument("--config", type=Path, default=Path("configs/problem1.yaml"))
    parser.add_argument("--local-config", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--check-tools", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_pipeline_config(args.config, args.local_config, project_root=args.project_root)
        result: dict[str, Any] = {
            "ok": True,
            "format_version": config.values["format_version"],
            "project_root": str(config.project_root),
            "expected_sample_count": config.value("project", "expected_sample_count"),
            "device": config.value("runtime", "device"),
            "final_pkl": str(config.output_path("final_pkl")),
        }
        if args.check_inputs:
            result["inputs"] = validate_project_inputs(config)
        if args.check_tools:
            result["tools"] = validate_external_tools(config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except ConfigurationError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
