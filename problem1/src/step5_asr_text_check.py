"""阶段五：使用 ASR 转写检查语音与原始文本的一致性。

处理范围：
1. 读取阶段四音频清单；
2. 跳过已经判定为近静音的样本；
3. 使用英文 Whisper 模型转写有效音频；
4. 计算转写文本与原始文本之间的 WER、CER 和词覆盖率；
5. 将样本分为 consistent、manual_review 和 high_risk。

本程序只完成质量筛查。任何样本都不会被自动删除，high_risk 仍需人工复核。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
import unicodedata
import wave
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AsrConfig:
    input_inventory_csv: Path
    output_inventory_csv: Path
    summary_output_json: Path
    log_file: Path
    model_name: str
    expected_sample_rate: int
    max_new_tokens: int
    consistent_max_wer: float
    consistent_max_cer: float
    high_risk_min_wer: float
    high_risk_min_cer: float
    high_risk_max_word_recall: float
    min_reference_words_for_high_risk: int


@dataclass(frozen=True)
class TextMetrics:
    wer: float
    cer: float
    word_recall: float
    reference_word_count: int
    asr_word_count: int


def parse_scalar(value: str) -> Any:
    """解析本项目配置文件采用的扁平 YAML 标量。"""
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


def build_config(config_path: Path) -> AsrConfig:
    raw = load_flat_config(config_path)
    required = {
        "input_inventory_csv",
        "output_inventory_csv",
        "summary_output_json",
        "log_file",
        "model_name",
        "expected_sample_rate",
        "max_new_tokens",
        "consistent_max_wer",
        "consistent_max_cer",
        "high_risk_min_wer",
        "high_risk_min_cer",
        "high_risk_max_word_recall",
        "min_reference_words_for_high_risk",
    }
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"配置缺少字段：{', '.join(missing)}")

    config = AsrConfig(
        input_inventory_csv=resolve_project_path(raw["input_inventory_csv"]),
        output_inventory_csv=resolve_project_path(raw["output_inventory_csv"]),
        summary_output_json=resolve_project_path(raw["summary_output_json"]),
        log_file=resolve_project_path(raw["log_file"]),
        model_name=str(raw["model_name"]),
        expected_sample_rate=int(raw["expected_sample_rate"]),
        max_new_tokens=int(raw["max_new_tokens"]),
        consistent_max_wer=float(raw["consistent_max_wer"]),
        consistent_max_cer=float(raw["consistent_max_cer"]),
        high_risk_min_wer=float(raw["high_risk_min_wer"]),
        high_risk_min_cer=float(raw["high_risk_min_cer"]),
        high_risk_max_word_recall=float(raw["high_risk_max_word_recall"]),
        min_reference_words_for_high_risk=int(raw["min_reference_words_for_high_risk"]),
    )
    if config.expected_sample_rate <= 0 or config.max_new_tokens <= 0:
        raise ValueError("expected_sample_rate 和 max_new_tokens 必须为正整数")
    for name in (
        "consistent_max_wer",
        "consistent_max_cer",
        "high_risk_min_wer",
        "high_risk_min_cer",
        "high_risk_max_word_recall",
    ):
        if not 0.0 <= getattr(config, name) <= 1.0:
            raise ValueError(f"{name} 必须位于 [0, 1]")
    if config.min_reference_words_for_high_risk < 1:
        raise ValueError("min_reference_words_for_high_risk 必须至少为 1")
    return config


def relative_to_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def configure_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("step5_asr_text_check")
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


def read_inventory(path: Path) -> list[dict[str, str]]:
    required = {
        "sample_id",
        "video_id",
        "clip_id",
        "raw_text",
        "audio_path",
        "status",
        "signal_activity_status",
    }
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("阶段四清单缺少表头")
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"阶段四清单缺少字段：{', '.join(missing)}")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError("阶段四清单没有数据行")
    return rows


def normalize_text(text: str) -> str:
    """统一大小写、撇号和标点，保留字母与数字用于一致性比较。"""
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = text.replace("’", "'").replace("`", "'")
    text = re.sub(r"(?<=\w)'(?=\w)", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _edit_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    """计算 Levenshtein 编辑距离，作为 JiWER 不可用时的后备实现。"""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            substitution = previous[j - 1] + (ref_item != hyp_item)
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            current.append(min(substitution, insertion, deletion))
        previous = current
    return previous[-1]


def _fallback_error_rate(reference: str, hypothesis: str, characters: bool) -> float:
    if characters:
        ref_units: Sequence[str] = list(reference.replace(" ", ""))
        hyp_units: Sequence[str] = list(hypothesis.replace(" ", ""))
    else:
        ref_units = reference.split()
        hyp_units = hypothesis.split()
    if not ref_units:
        return 0.0 if not hyp_units else 1.0
    return _edit_distance(ref_units, hyp_units) / len(ref_units)


def calculate_metrics(reference: str, hypothesis: str) -> TextMetrics:
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    try:
        from jiwer import cer as jiwer_cer
        from jiwer import wer as jiwer_wer

        word_error_rate = float(jiwer_wer(reference, hypothesis))
        character_error_rate = float(jiwer_cer(reference, hypothesis))
    except ImportError:
        word_error_rate = _fallback_error_rate(reference, hypothesis, characters=False)
        character_error_rate = _fallback_error_rate(reference, hypothesis, characters=True)

    ref_counter = Counter(ref_words)
    hyp_counter = Counter(hyp_words)
    matched_words = sum((ref_counter & hyp_counter).values())
    word_recall = matched_words / len(ref_words) if ref_words else 0.0
    return TextMetrics(
        wer=word_error_rate,
        cer=character_error_rate,
        word_recall=word_recall,
        reference_word_count=len(ref_words),
        asr_word_count=len(hyp_words),
    )


def classify_text_match(metrics: TextMetrics, config: AsrConfig) -> tuple[str, str]:
    """使用保守阈值分流；high_risk 也必须人工确认后才能排除。"""
    if metrics.reference_word_count == 0:
        return "invalid_reference", "manual_review"
    if metrics.asr_word_count == 0:
        return "high_risk", "manual_review"
    if (
        metrics.wer <= config.consistent_max_wer
        and metrics.cer <= config.consistent_max_cer
    ):
        return "consistent", "keep_candidate"
    if (
        metrics.reference_word_count >= config.min_reference_words_for_high_risk
        and metrics.wer >= config.high_risk_min_wer
        and metrics.cer >= config.high_risk_min_cer
        and metrics.word_recall <= config.high_risk_max_word_recall
    ):
        return "high_risk", "manual_review"
    return "manual_review", "manual_review"


def read_pcm16_mono_wav(path: Path, expected_sample_rate: int) -> np.ndarray:
    """读取阶段四生成的 16-bit 单声道 WAV，并转换到 [-1, 1)。"""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        frames = wav_file.readframes(frame_count)
    if channels != 1:
        raise ValueError(f"音频不是单声道：channels={channels}")
    if sample_width != 2:
        raise ValueError(f"音频不是 PCM 16-bit：sample_width={sample_width}")
    if sample_rate != expected_sample_rate:
        raise ValueError(
            f"音频采样率不符：实际 {sample_rate} Hz，要求 {expected_sample_rate} Hz"
        )
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    return samples / 32768.0


class WhisperTranscriber:
    """延迟加载模型，使单元测试不触发模型下载。"""

    def __init__(self, model_name: str, max_new_tokens: int) -> None:
        try:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except ImportError as exc:
            raise RuntimeError("缺少 torch 或 transformers，请先完成环境安装") from exc

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_name,
            use_safetensors=True,
        )
        self.model.to("cpu")
        self.model.eval()

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        inputs = self.processor(
            audio,
            sampling_rate=sample_rate,
            return_tensors="pt",
            return_attention_mask=True,
        )
        generation_inputs = {
            key: value.to("cpu")
            for key, value in inputs.items()
            if hasattr(value, "to")
        }
        with self.torch.inference_mode():
            predicted_ids = self.model.generate(
                **generation_inputs,
                max_new_tokens=self.max_new_tokens,
            )
        return self.processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True,
        )[0].strip()


OUTPUT_FIELDS = [
    "sample_id",
    "video_id",
    "clip_id",
    "audio_path",
    "signal_activity_status",
    "reference_text_raw",
    "reference_text_normalized",
    "asr_text_raw",
    "asr_text_normalized",
    "reference_word_count",
    "asr_word_count",
    "wer",
    "cer",
    "word_recall",
    "text_check_status",
    "recommended_action",
    "processing_seconds",
    "error_message",
]


def base_result(row: dict[str, str]) -> dict[str, Any]:
    return {
        "sample_id": row["sample_id"],
        "video_id": row["video_id"],
        "clip_id": row["clip_id"],
        "audio_path": row["audio_path"],
        "signal_activity_status": row["signal_activity_status"],
        "reference_text_raw": row["raw_text"],
        "reference_text_normalized": normalize_text(row["raw_text"]),
        "asr_text_raw": "",
        "asr_text_normalized": "",
        "reference_word_count": "",
        "asr_word_count": "",
        "wer": "",
        "cer": "",
        "word_recall": "",
        "text_check_status": "",
        "recommended_action": "",
        "processing_seconds": "",
        "error_message": "",
    }


def process_rows(
    rows: list[dict[str, str]],
    config: AsrConfig,
    transcriber: WhisperTranscriber,
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    total = len(rows)
    for index, row in enumerate(rows, start=1):
        result = base_result(row)
        if row["status"] != "success":
            result["text_check_status"] = "not_checked_audio_failed"
            result["recommended_action"] = "manual_review"
            result["error_message"] = "阶段四音频提取未成功"
            results.append(result)
            continue
        if row["signal_activity_status"] == "near_silent":
            result["text_check_status"] = "skipped_no_speech"
            result["recommended_action"] = "exclude_no_speech"
            results.append(result)
            logger.info("[%d/%d] %s：跳过已确认的近静音样本", index, total, row["sample_id"])
            continue

        started = time.perf_counter()
        try:
            audio_path = resolve_project_path(row["audio_path"])
            audio = read_pcm16_mono_wav(audio_path, config.expected_sample_rate)
            asr_text = transcriber.transcribe(audio, config.expected_sample_rate)
            reference_normalized = result["reference_text_normalized"]
            asr_normalized = normalize_text(asr_text)
            metrics = calculate_metrics(reference_normalized, asr_normalized)
            status, action = classify_text_match(metrics, config)

            result.update(
                {
                    "asr_text_raw": asr_text,
                    "asr_text_normalized": asr_normalized,
                    **asdict(metrics),
                    "text_check_status": status,
                    "recommended_action": action,
                    "processing_seconds": round(time.perf_counter() - started, 3),
                }
            )
            logger.info(
                "[%d/%d] %s：%s，WER=%.3f，CER=%.3f，词覆盖率=%.3f",
                index,
                total,
                row["sample_id"],
                status,
                metrics.wer,
                metrics.cer,
                metrics.word_recall,
            )
        except Exception as exc:  # 单个样本失败不终止整批处理
            result["text_check_status"] = "asr_failed"
            result["recommended_action"] = "manual_review"
            result["processing_seconds"] = round(time.perf_counter() - started, 3)
            result["error_message"] = str(exc)
            logger.exception("[%d/%d] %s：ASR 处理失败", index, total, row["sample_id"])
        results.append(result)
    return results


def write_inventory(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def build_summary(
    config: AsrConfig,
    results: list[dict[str, Any]],
    run_started_at: str,
    run_finished_at: str,
) -> tuple[dict[str, Any], int]:
    status_counts = Counter(str(row["text_check_status"]) for row in results)
    checked_statuses = {"consistent", "manual_review", "high_risk"}
    checked_count = sum(status_counts[name] for name in checked_statuses)
    incomplete_count = status_counts["asr_failed"] + status_counts["not_checked_audio_failed"]
    needs_review_count = (
        status_counts["manual_review"]
        + status_counts["high_risk"]
        + incomplete_count
    )
    audit_complete = incomplete_count == 0
    exit_code = 0 if audit_complete and needs_review_count == 0 else 1

    summary = {
        "run_started_at": run_started_at,
        "run_finished_at": run_finished_at,
        "audit_complete": audit_complete,
        "exit_code": exit_code,
        "model_name": config.model_name,
        "device": "cpu",
        "input_record_count": len(results),
        "asr_checked_count": checked_count,
        "status_counts": dict(sorted(status_counts.items())),
        "needs_manual_review_count": needs_review_count,
        "thresholds": {
            "consistent_max_wer": config.consistent_max_wer,
            "consistent_max_cer": config.consistent_max_cer,
            "high_risk_min_wer": config.high_risk_min_wer,
            "high_risk_min_cer": config.high_risk_min_cer,
            "high_risk_max_word_recall": config.high_risk_max_word_recall,
            "min_reference_words_for_high_risk": config.min_reference_words_for_high_risk,
        },
        "decision_scope": (
            "阈值仅用于一致性筛查和人工复核分流；程序不会自动删除样本"
        ),
        "paths": {
            "input_inventory_csv": relative_to_project(config.input_inventory_csv),
            "output_inventory_csv": relative_to_project(config.output_inventory_csv),
            "summary_output_json": relative_to_project(config.summary_output_json),
            "log_file": relative_to_project(config.log_file),
        },
        "high_risk_samples": [
            row["sample_id"] for row in results if row["text_check_status"] == "high_risk"
        ],
        "manual_review_samples": [
            row["sample_id"]
            for row in results
            if row["recommended_action"] == "manual_review"
        ],
    }
    return summary, exit_code


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def select_smoke_test_row(rows: list[dict[str, str]]) -> dict[str, str]:
    for row in rows:
        if row["status"] == "success" and row["signal_activity_status"] == "active_candidate":
            return row
    raise ValueError("没有可用于单样本测试的 active_candidate 音频")


def run(config: AsrConfig, smoke_test: bool = False) -> int:
    logger = configure_logging(config.log_file)
    run_started_at = datetime.now().astimezone().isoformat()
    logger.info("读取阶段四音频清单：%s", relative_to_project(config.input_inventory_csv))
    rows = read_inventory(config.input_inventory_csv)

    if smoke_test:
        row = select_smoke_test_row(rows)
        logger.info("加载 ASR 模型：%s（首次运行将下载模型）", config.model_name)
        transcriber = WhisperTranscriber(config.model_name, config.max_new_tokens)
        audio = read_pcm16_mono_wav(
            resolve_project_path(row["audio_path"]),
            config.expected_sample_rate,
        )
        asr_text = transcriber.transcribe(audio, config.expected_sample_rate)
        reference = normalize_text(row["raw_text"])
        hypothesis = normalize_text(asr_text)
        metrics = calculate_metrics(reference, hypothesis)
        status, _ = classify_text_match(metrics, config)
        print("\n单样本测试结果")
        print(f"sample_id: {row['sample_id']}")
        print(f"原始文本: {row['raw_text']}")
        print(f"ASR文本: {asr_text}")
        print(f"WER: {metrics.wer:.3f}")
        print(f"CER: {metrics.cer:.3f}")
        print(f"词覆盖率: {metrics.word_recall:.3f}")
        print(f"筛查状态: {status}")
        logger.info("单样本测试完成")
        return 0

    logger.info("加载 ASR 模型：%s", config.model_name)
    transcriber = WhisperTranscriber(config.model_name, config.max_new_tokens)
    logger.info("开始批量转写，共 %d 条记录", len(rows))
    results = process_rows(rows, config, transcriber, logger)
    write_inventory(config.output_inventory_csv, results)
    run_finished_at = datetime.now().astimezone().isoformat()
    summary, exit_code = build_summary(
        config,
        results,
        run_started_at,
        run_finished_at,
    )
    write_summary(config.summary_output_json, summary)
    logger.info(
        "完成：ASR 检查 %d 条，需人工复核 %d 条，退出码 %d",
        summary["asr_checked_count"],
        summary["needs_manual_review_count"],
        exit_code,
    )
    return exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ASR 转写与原始文本一致性检查")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "step5_asr.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="只转写首个有效样本，不生成正式 CSV 和 JSON",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = build_config(args.config.resolve())
        return run(config, smoke_test=args.smoke_test)
    except Exception as exc:
        print(f"阶段五执行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
