"""阶段七：对质量筛查后保留的原始文本提取 BERT 特征。

输出同时保留子词级特征、词级聚合特征、字符区间和子词到词的映射，
供后续将强制对齐得到的词级时间区间映射到文本特征序列。
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import logging
import pickle
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import load_workbook


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")
SPEAKER_ANNOTATION_PATTERN = re.compile(r"\[\s*[^\[\]]{1,120}:\s*\]")


@dataclass(frozen=True)
class TextConfig:
    quality_manifest_csv: Path
    excel_path: Path
    excel_sheet: str
    process_all_samples: bool
    model_name: str
    device: str
    batch_size: int
    max_length: int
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


def build_config(path: Path) -> TextConfig:
    raw = load_flat_config(path)
    required = {
        "quality_manifest_csv",
        "excel_path",
        "excel_sheet",
        "process_all_samples",
        "model_name",
        "device",
        "batch_size",
        "max_length",
        "output_pkl",
        "inventory_csv",
        "summary_json",
        "log_file",
    }
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"配置缺少字段：{', '.join(missing)}")

    config = TextConfig(
        quality_manifest_csv=resolve_project_path(raw["quality_manifest_csv"]),
        excel_path=resolve_project_path(raw["excel_path"]),
        excel_sheet=str(raw["excel_sheet"]),
        process_all_samples=bool(raw["process_all_samples"]),
        model_name=str(raw["model_name"]),
        device=str(raw["device"]).lower(),
        batch_size=int(raw["batch_size"]),
        max_length=int(raw["max_length"]),
        output_pkl=resolve_project_path(raw["output_pkl"]),
        inventory_csv=resolve_project_path(raw["inventory_csv"]),
        summary_json=resolve_project_path(raw["summary_json"]),
        log_file=resolve_project_path(raw["log_file"]),
    )
    if config.batch_size <= 0:
        raise ValueError("batch_size 必须为正整数")
    if config.max_length < 4:
        raise ValueError("max_length 必须不小于 4")
    if config.device not in {"cpu", "cuda", "auto"}:
        raise ValueError("device 仅支持 cpu、cuda 或 auto")
    if not config.excel_sheet.strip():
        raise ValueError("excel_sheet 不能为空")
    return config


def configure_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("step7_extract_bert")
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


def prepare_spoken_text(raw_text: str) -> tuple[str, list[str]]:
    """移除明确不参与发音的转写标记，并保留被移除内容用于审计。

    当前只处理两类已在数据中确认的非语音信息：
    1. 方括号包围且以冒号结尾的说话人标注；
    2. 词前的脱字符转写标记 ``^``。

    其他标点不在此处删除，以免改变正常文本语义。
    """
    annotations = [match.group(0) for match in SPEAKER_ANNOTATION_PATTERN.finditer(raw_text)]
    spoken_text = SPEAKER_ANNOTATION_PATTERN.sub(" ", raw_text)
    spoken_text = spoken_text.replace("^", "")
    spoken_text = re.sub(r"\s+", " ", spoken_text).strip()
    spoken_text = spoken_text.strip("\"'“”‘’ ")
    if not spoken_text:
        raise ValueError("文本清理后没有可用于特征提取的口语内容")
    return spoken_text, annotations


def read_kept_samples(path: Path) -> list[dict[str, str]]:
    required = {"sample_id", "raw_text", "final_decision"}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV 缺少表头：{path}")
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"{path.name} 缺少字段：{', '.join(missing)}")

        kept: list[dict[str, str]] = []
        seen: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            sample_id = (row.get("sample_id") or "").strip()
            if not sample_id:
                raise ValueError(f"{path.name} 第 {row_number} 行 sample_id 为空")
            if sample_id in seen:
                raise ValueError(f"{path.name} 存在重复 sample_id：{sample_id}")
            seen.add(sample_id)
            if (row.get("final_decision") or "").strip() == "keep":
                raw_text = (row.get("raw_text") or "").strip()
                if not raw_text:
                    raise ValueError(f"保留样本 {sample_id} 的 raw_text 为空")
                spoken_text, removed_annotations = prepare_spoken_text(raw_text)
                kept.append(
                    {
                        "sample_id": sample_id,
                        "raw_text": raw_text,
                        "spoken_text": spoken_text,
                        "removed_annotations": removed_annotations,
                    }
                )

    if not kept:
        raise ValueError("质量清单中没有 final_decision=keep 的样本")
    return kept


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _sample_id(video_id: Any, clip_id: Any) -> str:
    left, right = _clean(video_id), _clean(clip_id)
    if not left or not right:
        raise ValueError("video_id或clip_id为空")
    return f"{left}$_${right}"


def read_text_samples(
    quality_manifest_csv: Path,
    excel_path: Path,
    excel_sheet: str,
    *,
    process_all_samples: bool,
) -> list[dict[str, Any]]:
    """按质量总账顺序回查Excel，并选择全部或最终保留样本。

    质量总账只保存索引与决策，不复制原始文本。这里以联合索引回查题目Excel，
    从而保证BERT输入始终来自固定的原始文本模态。
    """
    with quality_manifest_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"video_id", "clip_id", "source_final_decision"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{quality_manifest_csv.name} 缺少字段：{', '.join(sorted(missing))}"
            )
        decisions: list[tuple[str, str]] = []
        seen: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            sample_id = _sample_id(row.get("video_id"), row.get("clip_id"))
            if sample_id in seen:
                raise ValueError(f"质量总账存在重复索引：{sample_id}")
            seen.add(sample_id)
            decision = _clean(row.get("source_final_decision")).lower()
            if decision not in {"keep", "exclude"}:
                raise ValueError(
                    f"质量总账第{row_number}行source_final_decision无效：{decision!r}"
                )
            decisions.append((sample_id, decision))

    workbook = load_workbook(excel_path, read_only=True, data_only=True)
    try:
        if excel_sheet not in workbook.sheetnames:
            raise ValueError(f"标签文件缺少工作表：{excel_sheet}")
        values = workbook[excel_sheet].iter_rows(values_only=True)
        try:
            headers = [_clean(value) for value in next(values)]
        except StopIteration as exc:
            raise ValueError("标签工作表为空") from exc
        required_excel = {"video_id", "clip_id", "text"}
        missing_excel = required_excel - set(headers)
        if missing_excel:
            raise ValueError(f"标签工作表缺少字段：{', '.join(sorted(missing_excel))}")
        texts: dict[str, str] = {}
        for row_number, values_row in enumerate(values, start=2):
            row = {name: _clean(value) for name, value in zip(headers, values_row)}
            if not any(row.values()):
                continue
            sample_id = _sample_id(row.get("video_id"), row.get("clip_id"))
            if sample_id in texts:
                raise ValueError(f"标签工作表存在重复索引：{sample_id}")
            raw_text = row.get("text", "")
            if not raw_text:
                raise ValueError(f"标签工作表第{row_number}行text为空")
            texts[sample_id] = raw_text
    finally:
        workbook.close()

    decision_ids = {sample_id for sample_id, _ in decisions}
    text_ids = set(texts)
    if decision_ids != text_ids:
        raise ValueError(
            "质量总账与标签表索引不一致："
            f"总账缺失{len(text_ids - decision_ids)}条，"
            f"总账多余{len(decision_ids - text_ids)}条"
        )

    samples: list[dict[str, Any]] = []
    for sample_id, decision in decisions:
        if not process_all_samples and decision != "keep":
            continue
        raw_text = texts[sample_id]
        spoken_text, removed_annotations = prepare_spoken_text(raw_text)
        samples.append(
            {
                "sample_id": sample_id,
                "raw_text": raw_text,
                "spoken_text": spoken_text,
                "removed_annotations": removed_annotations,
                "source_final_decision": decision,
            }
        )
    if not samples:
        raise ValueError("没有可用于BERT提取的文本样本")
    return samples


def extract_word_spans(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    matches = list(WORD_PATTERN.finditer(text))
    return [match.group(0) for match in matches], [match.span() for match in matches]


def map_tokens_to_words(
    offsets: list[tuple[int, int]],
    special_tokens_mask: list[int],
    word_spans: list[tuple[int, int]],
) -> list[int]:
    mapping: list[int] = []
    for (token_start, token_end), is_special in zip(offsets, special_tokens_mask):
        if is_special or token_end <= token_start:
            mapping.append(-1)
            continue

        best_word = -1
        best_overlap = 0
        for word_index, (word_start, word_end) in enumerate(word_spans):
            overlap = max(0, min(token_end, word_end) - max(token_start, word_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_word = word_index
        mapping.append(best_word)
    return mapping


def aggregate_word_features(
    token_features: np.ndarray,
    token_to_word: list[int],
    word_count: int,
) -> tuple[np.ndarray, list[int]]:
    if token_features.ndim != 2:
        raise ValueError("token_features 必须为二维数组")
    feature_dim = token_features.shape[1]
    word_features = np.zeros((word_count, feature_dim), dtype=np.float32)
    unmapped: list[int] = []

    for word_index in range(word_count):
        token_indices = [
            token_index
            for token_index, mapped_word in enumerate(token_to_word)
            if mapped_word == word_index
        ]
        if not token_indices:
            unmapped.append(word_index)
            continue
        word_features[word_index] = token_features[token_indices].mean(axis=0)
    return word_features, unmapped


def resolve_device(requested: str, torch_module: Any) -> str:
    if requested == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("配置要求使用 CUDA，但当前 PyTorch 未检测到可用 CUDA")
    return requested


def smoke_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_smoke{path.suffix}")


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


INVENTORY_FIELDS = [
    "sample_id",
    "status",
    "text_changed",
    "removed_annotation_count",
    "token_count",
    "word_count",
    "unmapped_word_count",
    "feature_dim",
    "truncated",
    "error_message",
]


def write_inventory(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INVENTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run(config: TextConfig, smoke_test: bool = False) -> int:
    import torch
    from transformers import AutoModel, AutoTokenizer

    output_pkl = smoke_path(config.output_pkl) if smoke_test else config.output_pkl
    inventory_csv = smoke_path(config.inventory_csv) if smoke_test else config.inventory_csv
    summary_json = smoke_path(config.summary_json) if smoke_test else config.summary_json
    log_file = smoke_path(config.log_file) if smoke_test else config.log_file
    logger = configure_logging(log_file)
    started = datetime.now().astimezone().isoformat()

    logger.info("[1/4] 读取质量总账并按索引回查原始标签文本")
    samples = read_text_samples(
        config.quality_manifest_csv,
        config.excel_path,
        config.excel_sheet,
        process_all_samples=config.process_all_samples,
    )
    if smoke_test:
        samples = samples[:1]

    logger.info("[2/4] 加载 BERT 分词器和模型：%s", config.model_name)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("当前分词器不是 Fast Tokenizer，无法返回字符区间")
    model = AutoModel.from_pretrained(config.model_name)
    device = resolve_device(config.device, torch)
    model.to(device)
    model.eval()
    hidden_size = int(model.config.hidden_size)

    logger.info("[3/4] 提取 %d 条文本的上下文特征", len(samples))
    features: dict[str, dict[str, Any]] = {}
    inventory: list[dict[str, Any]] = []
    failed_samples: list[str] = []

    for batch_start in range(0, len(samples), config.batch_size):
        batch = samples[batch_start : batch_start + config.batch_size]
        texts = [row["spoken_text"] for row in batch]

        lengths = tokenizer(
            texts,
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_length=True,
        )["length"]
        too_long = [
            row["sample_id"]
            for row, length in zip(batch, lengths)
            if int(length) > config.max_length
        ]
        if too_long:
            raise ValueError(
                f"以下文本超过 max_length={config.max_length}，程序未进行静默截断："
                f"{too_long[:5]}"
            )

        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            padding=True,
            truncation=False,
            return_tensors="pt",
            return_attention_mask=True,
            return_special_tokens_mask=True,
            return_offsets_mapping=True,
        )
        offsets_tensor = encoded["offset_mapping"]
        special_tensor = encoded["special_tokens_mask"]
        model_inputs = {
            key: value.to(device)
            for key, value in encoded.items()
            if key in tokenizer.model_input_names
        }
        with torch.inference_mode():
            hidden = model(**model_inputs).last_hidden_state.detach().cpu().numpy()

        for batch_index, row in enumerate(batch):
            sample_id = row["sample_id"]
            try:
                valid_length = int(encoded["attention_mask"][batch_index].sum().item())
                token_features = hidden[batch_index, :valid_length].astype(
                    np.float32, copy=False
                )
                input_ids = encoded["input_ids"][batch_index, :valid_length].tolist()
                tokens = tokenizer.convert_ids_to_tokens(input_ids)
                offsets = [
                    tuple(map(int, pair))
                    for pair in offsets_tensor[batch_index, :valid_length].tolist()
                ]
                special_mask = [
                    int(value)
                    for value in special_tensor[batch_index, :valid_length].tolist()
                ]
                words, word_spans = extract_word_spans(row["spoken_text"])
                token_to_word = map_tokens_to_words(offsets, special_mask, word_spans)
                word_features, unmapped_words = aggregate_word_features(
                    token_features, token_to_word, len(words)
                )

                features[sample_id] = {
                    "raw_text": row["raw_text"],
                    "text": row["spoken_text"],
                    "spoken_text": row["spoken_text"],
                    "removed_annotations": list(row["removed_annotations"]),
                    "tokens": tokens,
                    "input_ids": np.asarray(input_ids, dtype=np.int64),
                    "attention_mask": np.ones(valid_length, dtype=np.int8),
                    "special_tokens_mask": np.asarray(special_mask, dtype=np.int8),
                    "offset_mapping": np.asarray(offsets, dtype=np.int32),
                    "token_to_word": np.asarray(token_to_word, dtype=np.int32),
                    "token_features": token_features,
                    "words": words,
                    "word_spans": np.asarray(word_spans, dtype=np.int32),
                    "word_features": word_features,
                    "cls_feature": token_features[0].copy(),
                }
                status = "success" if not unmapped_words else "mapping_incomplete"
                if unmapped_words:
                    failed_samples.append(sample_id)
                inventory.append(
                    {
                        "sample_id": sample_id,
                        "status": status,
                        "text_changed": row["raw_text"] != row["spoken_text"],
                        "removed_annotation_count": len(row["removed_annotations"]),
                        "token_count": valid_length,
                        "word_count": len(words),
                        "unmapped_word_count": len(unmapped_words),
                        "feature_dim": hidden_size,
                        "truncated": False,
                        "error_message": (
                            f"未映射词索引：{unmapped_words}" if unmapped_words else ""
                        ),
                    }
                )
            except Exception as exc:
                failed_samples.append(sample_id)
                inventory.append(
                    {
                        "sample_id": sample_id,
                        "status": "failed",
                        "text_changed": row["raw_text"] != row["spoken_text"],
                        "removed_annotation_count": len(row["removed_annotations"]),
                        "token_count": "",
                        "word_count": "",
                        "unmapped_word_count": "",
                        "feature_dim": hidden_size,
                        "truncated": False,
                        "error_message": str(exc),
                    }
                )
                logger.exception("样本 %s 特征提取失败", sample_id)

    logger.info("[4/4] 写出文本特征、清单和汇总")
    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "model_name": config.model_name,
            "feature_level": ["token", "word", "cls"],
            "feature_dim": hidden_size,
            "max_length": config.max_length,
            "device": device,
            "sample_count": len(features),
            "word_pattern": WORD_PATTERN.pattern,
            "speaker_annotation_pattern": SPEAKER_ANNOTATION_PATTERN.pattern,
            "text_field": "spoken_text",
        },
        "samples": features,
    }
    with output_pkl.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    write_inventory(inventory_csv, inventory)

    successful = sum(row["status"] == "success" for row in inventory)
    token_counts = [int(row["token_count"]) for row in inventory if row["token_count"] != ""]
    word_counts = [int(row["word_count"]) for row in inventory if row["word_count"] != ""]
    changed_text_samples = [
        row["sample_id"] for row in inventory if bool(row["text_changed"])
    ]
    exit_code = 0 if not failed_samples else 1
    finished = datetime.now().astimezone().isoformat()
    summary = {
        "run_started_at": started,
        "run_finished_at": finished,
        "run_mode": "smoke_test" if smoke_test else "full",
        "audit_complete": not failed_samples,
        "exit_code": exit_code,
        "input_sample_count": len(samples),
        "process_all_samples": config.process_all_samples,
        "successful_sample_count": successful,
        "failed_or_incomplete_sample_count": len(set(failed_samples)),
        "failed_or_incomplete_samples": sorted(set(failed_samples)),
        "model_name": config.model_name,
        "feature_dim": hidden_size,
        "token_count": {
            "min": min(token_counts) if token_counts else None,
            "max": max(token_counts) if token_counts else None,
        },
        "word_count": {
            "min": min(word_counts) if word_counts else None,
            "max": max(word_counts) if word_counts else None,
        },
        "text_screening": {
            "changed_sample_count": len(changed_text_samples),
            "changed_samples": changed_text_samples,
            "rule": "remove bracketed speaker annotations and caret transcription markers",
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
        },
        "paths": {
            "quality_manifest_csv": str(config.quality_manifest_csv),
            "output_pkl": str(output_pkl),
            "inventory_csv": str(inventory_csv),
            "summary_json": str(summary_json),
            "log_file": str(log_file),
        },
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "完成：成功 %d 条，失败或映射不完整 %d 条，退出码 %d",
        successful,
        len(set(failed_samples)),
        exit_code,
    )
    return exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按质量总账索引提取BERT文本特征")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "step7_text_bert.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="仅处理第一条保留样本，并写入带 _smoke 后缀的输出文件",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return run(build_config(args.config.resolve()), smoke_test=args.smoke_test)
    except Exception as exc:
        print(f"阶段七执行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
