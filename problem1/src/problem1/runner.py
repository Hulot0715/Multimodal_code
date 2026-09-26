"""问题一完整处理流程的阶段注册表与统一执行器。"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from .config import PipelineConfig
from .manifest import (
    build_quality_manifest_from_config,
    build_source_manifest_from_config,
)
from .package import build_final_package_from_config


class StageExecutionError(RuntimeError):
    """阶段配置无效或外部程序执行失败。"""


@dataclass(frozen=True)
class StageSpec:
    """一个可由统一入口调用的处理阶段。"""

    name: str
    description: str
    script: str | None = None
    config: str | None = None
    supports_smoke_test: bool = False
    accepted_return_codes: tuple[int, ...] = (0,)

    @property
    def is_internal(self) -> bool:
        return self.script is None


@dataclass(frozen=True)
class StageResult:
    """单个阶段的可序列化执行结果。"""

    name: str
    status: str
    return_code: int
    command: list[str] | None = None
    summary: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


STAGES: tuple[StageSpec, ...] = (
    StageSpec("audit", "原始Excel、视频对应关系和媒体属性审计", "step1_audit_data.py", "step1_audit.yaml", False, (0, 1)),
    StageSpec("preview", "生成单样本音频和视频帧展示", "step2_prepare_sample.py", "step2_sample.yaml"),
    StageSpec("vision", "提取OpenFace帧级视觉特征", "step3_extract_openface.py", "step3_openface.yaml", False, (0, 1)),
    StageSpec("audio", "提取16 kHz单声道音频并检查信号", "step4_prepare_audio.py", "step4_audio.yaml", False, (0, 1)),
    StageSpec("asr", "ASR转写与题目文本一致性检查", "step5_asr_text_check.py", "step5_asr.yaml", True, (0, 1)),
    StageSpec("source", "生成CTC之前的源材料质量清单"),
    StageSpec("text", "提取全部样本的BERT词级文本特征", "step7_extract_bert.py", "step7_text_bert.yaml", True),
    StageSpec("acoustic", "提取COVAREP帧级声学特征", "step8_extract_covarep.py", "step8_covarep.yaml", True),
    StageSpec("ctc", "执行Wav2Vec2-CTC词级强制对齐", "step9_ctc_forced_alignment.py", "step9_ctc_alignment.yaml", True, (0, 1)),
    StageSpec("quality", "合并源材料结论和对齐质量结论"),
    StageSpec("align", "按词时间区间汇聚三模态特征", "step10_align_modalities.py", "step10_word_alignment.yaml", True),
    StageSpec("package", "封装并校验最终100条PKL"),
)

STAGE_BY_NAME = {stage.name: stage for stage in STAGES}
STAGE_NAMES = tuple(STAGE_BY_NAME)
GROUPS: dict[str, tuple[str, ...]] = {
    "detect": STAGE_NAMES[:5],
    "preprocess": STAGE_NAMES[:5],
    "process": STAGE_NAMES[5:],
    "finalize": ("quality", "align", "package"),
    "all": STAGE_NAMES,
}


def resolve_stage_names(selection: str) -> tuple[str, ...]:
    """把单阶段或阶段组解析为固定且可复现的执行顺序。"""
    if selection in GROUPS:
        return GROUPS[selection]
    if selection in STAGE_BY_NAME:
        return (selection,)
    choices = ", ".join((*STAGE_NAMES, *GROUPS))
    raise StageExecutionError(f"未知阶段 {selection!r}；可选值：{choices}")


def build_stage_command(
    stage: StageSpec,
    *,
    project_root: Path,
    python_executable: str,
    smoke_test: bool,
    config_path: Path | None = None,
) -> list[str]:
    """为脚本阶段构造命令；所有路径都由项目根目录确定。"""
    if stage.is_internal or stage.script is None or stage.config is None:
        raise StageExecutionError(f"内部阶段 {stage.name} 没有外部命令")
    if smoke_test and not stage.supports_smoke_test:
        raise StageExecutionError(f"阶段 {stage.name} 不支持smoke-test")
    command = [
        python_executable,
        str(project_root / "src" / stage.script),
        "--config",
        str(config_path or project_root / "configs" / stage.config),
    ]
    if smoke_test:
        command.append("--smoke-test")
    return command


def _path(value: Path) -> str:
    return str(value.resolve())


def runtime_config_payloads(config: PipelineConfig) -> dict[str, dict[str, Any]]:
    """从统一配置生成各旧阶段能够直接读取的扁平参数。"""
    output_root = config.project_path("output", "root")
    dataset_root = config.project_path("data", "dataset_root")
    excel_path = config.project_path("data", "excel_path")
    audit_inventory = config.project_path("artifacts", "audit_inventory_csv")
    vision_inventory = config.project_path("artifacts", "vision_inventory_csv")
    audio_inventory = config.project_path("artifacts", "audio_inventory_csv")
    asr_inventory = config.project_path("artifacts", "asr_inventory_csv")
    alignment_inventory = config.project_path("artifacts", "alignment_inventory_csv")
    text_features = config.project_path("artifacts", "text_features_pkl")
    acoustic_features = config.project_path("artifacts", "acoustic_features_pkl")
    vision_features = config.project_path("artifacts", "vision_features_pkl")
    word_alignment = config.project_path("artifacts", "word_alignment_pkl")
    aligned_features = config.project_path("artifacts", "aligned_features_pkl")
    source_manifest = config.output_path("source_manifest_csv")
    quality_manifest = config.output_path("quality_manifest_csv")

    return {
        "audit": {
            "excel_path": _path(excel_path),
            "video_root": _path(dataset_root),
            "main_sheet": config.value("data", "main_sheet"),
            "expected_record_count": config.value("project", "expected_sample_count"),
            "label_min": config.value("audit", "label_min"),
            "label_max": config.value("audit", "label_max"),
            "ffprobe_executable": config.value("tools", "ffprobe"),
            "ffprobe_timeout_seconds": config.value("audit", "ffprobe_timeout_seconds"),
            "inventory_csv": _path(audit_inventory),
            "summary_json": _path(output_root / "step1_audit_summary.json"),
            "log_file": _path(output_root / "step1_audit.log"),
        },
        "preview": {
            "inventory_csv": _path(audit_inventory),
            "sample_id": config.value("preview", "sample_id"),
            "ffmpeg_executable": config.value("tools", "ffmpeg"),
            "ffprobe_executable": config.value("tools", "ffprobe"),
            "command_timeout_seconds": config.value("preview", "command_timeout_seconds"),
            "contact_sheet_frames": config.value("preview", "contact_sheet_frames"),
            "contact_sheet_columns": config.value("preview", "contact_sheet_columns"),
            "contact_sheet_frame_width": config.value("preview", "contact_sheet_frame_width"),
            "output_audio": _path(output_root / "step2_sample_audio_16k_mono.wav"),
            "output_contact_sheet": _path(output_root / "step2_sample_contact_sheet.jpg"),
            "output_metadata": _path(output_root / "step2_sample_metadata.json"),
        },
        "vision": {
            "inventory_csv": _path(audit_inventory),
            "openface_executable": config.value("tools", "openface_executable"),
            "openface_version": config.value("vision", "openface_version"),
            "ffprobe_command": config.value("tools", "ffprobe"),
            "raw_csv_dir": _path(output_root / "openface_raw"),
            "output_pickle": _path(vision_features),
            "output_inventory_csv": _path(vision_inventory),
            "output_summary_json": _path(output_root / "step3_openface_summary.json"),
            "output_log": _path(output_root / "step3_openface.log"),
            "confidence_threshold": config.value("vision", "confidence_threshold"),
            "openface_timeout_seconds": config.value("vision", "openface_timeout_seconds"),
            "ffprobe_timeout_seconds": config.value("vision", "ffprobe_timeout_seconds"),
            "overwrite_raw_csv": config.value("vision", "overwrite_raw_csv"),
            "expected_sample_count": config.value("project", "expected_sample_count"),
        },
        "audio": {
            "inventory_csv": _path(audit_inventory),
            "audio_output_dir": _path(output_root / "audio_16k_mono"),
            "inventory_output_csv": _path(audio_inventory),
            "summary_output_json": _path(output_root / "step4_audio_summary.json"),
            "log_file": _path(output_root / "step4_audio.log"),
            "ffmpeg_command": config.value("tools", "ffmpeg"),
            "ffprobe_command": config.value("tools", "ffprobe"),
            "timeout_seconds": config.value("audio", "command_timeout_seconds"),
            "sample_rate": config.value("audio", "sample_rate"),
            "channels": config.value("audio", "channels"),
            "sample_width_bytes": config.value("audio", "sample_width_bytes"),
            "frame_ms": config.value("audio", "frame_ms"),
            "silence_dbfs_threshold": config.value("audio", "silence_dbfs_threshold"),
            "min_active_frame_ratio": config.value("audio", "min_active_frame_ratio"),
        },
        "asr": {
            "input_inventory_csv": _path(audio_inventory),
            "output_inventory_csv": _path(asr_inventory),
            "summary_output_json": _path(output_root / "step5_asr_summary.json"),
            "log_file": _path(output_root / "step5_asr.log"),
            "model_name": config.value("asr", "model_name"),
            "expected_sample_rate": config.value("audio", "sample_rate"),
            "max_new_tokens": config.value("asr", "max_new_tokens"),
            "consistent_max_wer": config.value("asr", "consistent_max_wer"),
            "consistent_max_cer": config.value("asr", "consistent_max_cer"),
            "high_risk_min_wer": config.value("asr", "high_risk_min_wer"),
            "high_risk_min_cer": config.value("asr", "high_risk_min_cer"),
            "high_risk_max_word_recall": config.value("asr", "high_risk_max_word_recall"),
            "min_reference_words_for_high_risk": config.value("asr", "min_reference_words_for_high_risk"),
        },
        "text": {
            "quality_manifest_csv": _path(source_manifest),
            "excel_path": _path(excel_path),
            "excel_sheet": config.value("data", "main_sheet"),
            "process_all_samples": config.value("text", "process_all_samples"),
            "model_name": config.value("text", "model_name"),
            "device": config.value("runtime", "device"),
            "batch_size": config.value("text", "batch_size"),
            "max_length": config.value("text", "max_length"),
            "output_pkl": _path(text_features),
            "inventory_csv": _path(output_root / "step7_text_inventory.csv"),
            "summary_json": _path(output_root / "step7_text_summary.json"),
            "log_file": _path(output_root / "step7_text.log"),
        },
        "acoustic": {
            "source_manifest_csv": _path(source_manifest),
            "audio_inventory_csv": _path(audio_inventory),
            "covarep_root": config.value("tools", "covarep_root"),
            "matlab_command": config.value("tools", "matlab"),
            "sample_period_seconds": config.value("acoustic", "sample_period_seconds"),
            "expected_feature_dim": config.value("acoustic", "feature_dim"),
            "matlab_timeout_seconds": config.value("acoustic", "matlab_timeout_seconds"),
            "work_dir": _path(output_root / "covarep_work"),
            "output_pkl": _path(acoustic_features),
            "inventory_csv": _path(output_root / "step8_audio_inventory.csv"),
            "summary_json": _path(output_root / "step8_audio_summary.json"),
            "log_file": _path(output_root / "step8_audio.log"),
        },
        "ctc": {
            "source_manifest_csv": _path(source_manifest),
            "audio_inventory_csv": _path(audio_inventory),
            "excel_path": _path(excel_path),
            "excel_sheet": config.value("data", "main_sheet"),
            "text_feature_pkl": _path(text_features),
            "audio_feature_pkl": _path(acoustic_features),
            "model_name": config.value("alignment", "model_name"),
            "device": config.value("runtime", "device"),
            "sample_rate": config.value("alignment", "sample_rate"),
            "max_transcript_variants": config.value("alignment", "max_transcript_variants"),
            "low_word_confidence_threshold": config.value("alignment", "low_word_confidence_threshold"),
            "mean_confidence_review_threshold": config.value("alignment", "mean_confidence_review_threshold"),
            "min_confidence_review_threshold": config.value("alignment", "min_confidence_review_threshold"),
            "max_low_word_ratio": config.value("alignment", "max_low_word_ratio"),
            "output_pkl": _path(word_alignment),
            "inventory_csv": _path(alignment_inventory),
            "summary_json": _path(output_root / "step9_alignment_summary.json"),
            "log_file": _path(output_root / "step9_alignment.log"),
        },
        "align": {
            "quality_manifest_csv": _path(quality_manifest),
            "excel_path": _path(excel_path),
            "excel_sheet": config.value("data", "main_sheet"),
            "text_feature_pkl": _path(text_features),
            "audio_feature_pkl": _path(acoustic_features),
            "vision_feature_pkl": _path(vision_features),
            "alignment_pkl": _path(word_alignment),
            "output_pkl": _path(aligned_features),
            "inventory_csv": _path(output_root / "step10_alignment_inventory.csv"),
            "summary_json": _path(output_root / "step10_alignment_summary.json"),
            "log_file": _path(output_root / "step10_alignment.log"),
        },
    }


def write_runtime_stage_configs(config: PipelineConfig) -> dict[str, Path]:
    """写入不提交Git的运行期配置，避免各阶段保存本机绝对路径。"""
    directory = config.project_path("output", "root") / "runtime_configs"
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for stage_name, payload in runtime_config_payloads(config).items():
        path = directory / f"{stage_name}.yaml"
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
        paths[stage_name] = path
    return paths


def ensure_output_directories(config: PipelineConfig) -> tuple[Path, ...]:
    """创建不纳入版本控制的运行输出根目录，不触碰输入目录。"""
    directories = (config.project_path("output", "root"),)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def _run_internal(stage_name: str, config: PipelineConfig) -> dict[str, object]:
    callbacks: dict[str, Callable[[PipelineConfig], object]] = {
        "source": build_source_manifest_from_config,
        "quality": build_quality_manifest_from_config,
        "package": build_final_package_from_config,
    }
    try:
        result = callbacks[stage_name](config)
    except KeyError as exc:
        raise StageExecutionError(f"阶段 {stage_name} 不是内部阶段") from exc
    summary = getattr(result, "summary", None)
    if not isinstance(summary, dict):
        raise StageExecutionError(f"内部阶段 {stage_name} 未返回汇总信息")
    return summary


def run_pipeline(
    config: PipelineConfig,
    *,
    selection: str,
    project_root: Path,
    python_executable: str = sys.executable,
    smoke_test: bool = False,
    dry_run: bool = False,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[StageResult]:
    """按注册顺序执行阶段；返回码1代表完成但发现质量异常。"""
    names = resolve_stage_names(selection)
    if smoke_test and len(names) != 1:
        raise StageExecutionError("smoke-test只能用于单个支持该选项的阶段")

    if dry_run:
        runtime_paths = {
            name: config.project_path("output", "root") / "runtime_configs" / f"{name}.yaml"
            for name in runtime_config_payloads(config)
        }
    else:
        ensure_output_directories(config)
        runtime_paths = write_runtime_stage_configs(config)

    results: list[StageResult] = []
    for name in names:
        stage = STAGE_BY_NAME[name]
        if name == "preview" and not bool(config.value("preview", "enabled")):
            results.append(StageResult(name, "skipped", 0))
            continue
        if stage.is_internal:
            if dry_run:
                results.append(StageResult(name, "planned", 0))
                continue
            summary = _run_internal(name, config)
            results.append(StageResult(name, "success", 0, summary=summary))
            continue

        command = build_stage_command(
            stage,
            project_root=project_root,
            python_executable=python_executable,
            smoke_test=smoke_test,
            config_path=runtime_paths.get(name),
        )
        if dry_run:
            results.append(StageResult(name, "planned", 0, command=command))
            continue
        completed = subprocess_runner(command, cwd=project_root, text=True)
        if completed.returncode not in stage.accepted_return_codes:
            raise StageExecutionError(
                f"阶段 {name} 执行失败，返回码 {completed.returncode}"
            )
        status = "success" if completed.returncode == 0 else "completed_with_warnings"
        results.append(StageResult(name, status, completed.returncode, command=command))
    return results
