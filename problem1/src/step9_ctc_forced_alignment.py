"""阶段九：使用 Wav2Vec2-CTC 将固定文本强制对齐到语音。"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import itertools
import json
import logging
import math
import pickle
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import load_workbook
from scipy.io import wavfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AlignmentConfig:
    source_manifest_csv: Path
    audio_inventory_csv: Path
    excel_path: Path
    excel_sheet: str
    text_feature_pkl: Path
    audio_feature_pkl: Path
    model_name: str
    device: str
    sample_rate: int
    max_transcript_variants: int
    low_word_confidence_threshold: float
    mean_confidence_review_threshold: float
    min_confidence_review_threshold: float
    max_low_word_ratio: float
    output_pkl: Path
    inventory_csv: Path
    summary_json: Path
    log_file: Path


@dataclass(frozen=True)
class AlignmentUnit:
    original_indices: tuple[int, ...]
    source_text: str
    pronunciations: tuple[str, ...]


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
        "source_manifest_csv",
        "audio_inventory_csv",
        "excel_path",
        "excel_sheet",
        "text_feature_pkl",
        "audio_feature_pkl",
        "model_name",
        "device",
        "sample_rate",
        "max_transcript_variants",
        "low_word_confidence_threshold",
        "mean_confidence_review_threshold",
        "min_confidence_review_threshold",
        "max_low_word_ratio",
        "output_pkl",
        "inventory_csv",
        "summary_json",
        "log_file",
    }
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"配置缺少字段：{', '.join(missing)}")
    config = AlignmentConfig(
        source_manifest_csv=resolve_project_path(raw["source_manifest_csv"]),
        audio_inventory_csv=resolve_project_path(raw["audio_inventory_csv"]),
        excel_path=resolve_project_path(raw["excel_path"]),
        excel_sheet=str(raw["excel_sheet"]),
        text_feature_pkl=resolve_project_path(raw["text_feature_pkl"]),
        audio_feature_pkl=resolve_project_path(raw["audio_feature_pkl"]),
        model_name=str(raw["model_name"]),
        device=str(raw["device"]),
        sample_rate=int(raw["sample_rate"]),
        max_transcript_variants=int(raw["max_transcript_variants"]),
        low_word_confidence_threshold=float(raw["low_word_confidence_threshold"]),
        mean_confidence_review_threshold=float(raw["mean_confidence_review_threshold"]),
        min_confidence_review_threshold=float(raw["min_confidence_review_threshold"]),
        max_low_word_ratio=float(raw["max_low_word_ratio"]),
        output_pkl=resolve_project_path(raw["output_pkl"]),
        inventory_csv=resolve_project_path(raw["inventory_csv"]),
        summary_json=resolve_project_path(raw["summary_json"]),
        log_file=resolve_project_path(raw["log_file"]),
    )
    if config.sample_rate <= 0 or config.max_transcript_variants <= 0:
        raise ValueError("sample_rate 和 max_transcript_variants 必须为正整数")
    for name in (
        "low_word_confidence_threshold",
        "mean_confidence_review_threshold",
        "min_confidence_review_threshold",
        "max_low_word_ratio",
    ):
        value = getattr(config, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} 必须位于 [0,1]")
    return config


def configure_logging(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("step9_ctc_forced_alignment")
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
    """只允许读取本项目PKL中使用的NumPy数组重建函数。"""

    ALLOWED = {
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"PKL包含未允许的对象：{module}.{name}")


def load_numpy_pickle(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        value = SafeNumpyUnpickler(handle).load()
    if not isinstance(value, dict):
        raise ValueError(f"PKL顶层必须为字典：{path}")
    return value


def _row_sample_id(row: dict[str, str], source_name: str) -> str:
    sample_id = (row.get("sample_id") or "").strip()
    if sample_id:
        return sample_id
    video_id = (row.get("video_id") or "").strip()
    clip_id = (row.get("clip_id") or "").strip()
    if video_id and clip_id:
        return f"{video_id}$_${clip_id}"
    raise ValueError(f"{source_name}存在无法构造主键的记录")


def _read_csv_index(path: Path, required: set[str]) -> tuple[list[str], dict[str, dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path.name}缺少表头")
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"{path.name}缺少字段：{', '.join(missing)}")
        order: list[str] = []
        index: dict[str, dict[str, str]] = {}
        for source in reader:
            row = {key: (value or "").strip() for key, value in source.items()}
            sample_id = _row_sample_id(row, path.name)
            if sample_id in index:
                raise ValueError(f"{path.name}存在重复样本：{sample_id}")
            row["sample_id"] = sample_id
            order.append(sample_id)
            index[sample_id] = row
    return order, index


def _read_excel_text(path: Path, sheet_name: str) -> tuple[list[str], dict[str, str]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet_name not in workbook.sheetnames:
            raise ValueError(f"标签文件缺少工作表：{sheet_name}")
        values = workbook[sheet_name].iter_rows(values_only=True)
        headers = [str(value).strip() if value is not None else "" for value in next(values)]
        required = {"video_id", "clip_id", "text"}
        if not required <= set(headers):
            raise ValueError(f"标签表缺少字段：{sorted(required - set(headers))}")
        order: list[str] = []
        texts: dict[str, str] = {}
        for values_row in values:
            row = {
                name: str(value).strip() if value is not None else ""
                for name, value in zip(headers, values_row)
            }
            if not any(row.values()):
                continue
            sample_id = f"{row['video_id']}$_${row['clip_id']}"
            if sample_id in texts:
                raise ValueError(f"标签表存在重复样本：{sample_id}")
            order.append(sample_id)
            texts[sample_id] = row["text"]
        return order, texts
    finally:
        workbook.close()


def read_alignment_inputs(config: AlignmentConfig) -> list[dict[str, str]]:
    source_order, source = _read_csv_index(
        config.source_manifest_csv,
        {"video_id", "clip_id", "source_final_decision"},
    )
    _, audio = _read_csv_index(
        config.audio_inventory_csv,
        {"sample_id", "audio_path", "status"},
    )
    label_order, texts = _read_excel_text(config.excel_path, config.excel_sheet)
    if source_order != label_order:
        raise ValueError("源材料清单与标签表的样本ID或顺序不一致")
    if set(audio) != set(source_order):
        raise ValueError("阶段四音频清单与源材料清单的样本集合不一致")

    rows: list[dict[str, str]] = []
    for sample_id in source_order:
        if source[sample_id]["source_final_decision"] != "keep":
            continue
        if audio[sample_id]["status"] != "success":
            raise ValueError(f"保留样本 {sample_id} 的音频状态不是success")
        rows.append(
            {
                **source[sample_id],
                "raw_text": texts[sample_id],
                "audio_path": audio[sample_id]["audio_path"],
            }
        )
    if not rows:
        raise ValueError("源材料清单中没有保留样本")
    return rows


def resolve_alignment_text(
    text_sample: dict[str, Any], manifest_raw_text: str
) -> tuple[str, str]:
    """核对原始文本，并返回阶段七确定的口语文本。

    ``raw_text`` 用于审计追溯，``spoken_text`` 用于 BERT 和 CTC。
    对旧版阶段七 PKL 保持兼容：缺少新字段时回退到 ``text``。
    """
    legacy_text = str(text_sample.get("text", ""))
    raw_text = str(text_sample.get("raw_text", legacy_text))
    spoken_text = str(text_sample.get("spoken_text", legacy_text)).strip()
    if raw_text != manifest_raw_text:
        raise ValueError("阶段七原始文本与质量清单原文不一致")
    if not spoken_text:
        raise ValueError("阶段七口语文本为空")
    return raw_text, spoken_text


ONES = (
    "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE",
    "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN",
    "SEVENTEEN", "EIGHTEEN", "NINETEEN",
)
TENS = ("", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY")


def integer_to_words(value: int) -> str:
    if value < 0 or value >= 1_000_000_000:
        raise ValueError(f"暂不支持的整数：{value}")
    if value < 20:
        return ONES[value]
    if value < 100:
        return TENS[value // 10] + (f" {ONES[value % 10]}" if value % 10 else "")
    if value < 1000:
        result = f"{ONES[value // 100]} HUNDRED"
        return result + (f" {integer_to_words(value % 100)}" if value % 100 else "")
    for scale_value, scale_name in ((1_000_000, "MILLION"), (1000, "THOUSAND")):
        if value >= scale_value:
            left, remainder = divmod(value, scale_value)
            result = f"{integer_to_words(left)} {scale_name}"
            return result + (f" {integer_to_words(remainder)}" if remainder else "")
    raise AssertionError("无法转换整数")


ORDINAL_LAST = {
    "ONE": "FIRST", "TWO": "SECOND", "THREE": "THIRD", "FOUR": "FOURTH",
    "FIVE": "FIFTH", "SIX": "SIXTH", "SEVEN": "SEVENTH", "EIGHT": "EIGHTH",
    "NINE": "NINTH", "TEN": "TENTH", "ELEVEN": "ELEVENTH", "TWELVE": "TWELFTH",
    "THIRTEEN": "THIRTEENTH", "FOURTEEN": "FOURTEENTH", "FIFTEEN": "FIFTEENTH",
    "SIXTEEN": "SIXTEENTH", "SEVENTEEN": "SEVENTEENTH", "EIGHTEEN": "EIGHTEENTH",
    "NINETEEN": "NINETEENTH", "TWENTY": "TWENTIETH", "THIRTY": "THIRTIETH",
    "FORTY": "FORTIETH", "FIFTY": "FIFTIETH", "SIXTY": "SIXTIETH",
    "SEVENTY": "SEVENTIETH", "EIGHTY": "EIGHTIETH", "NINETY": "NINETIETH",
    "HUNDRED": "HUNDREDTH", "THOUSAND": "THOUSANDTH", "MILLION": "MILLIONTH",
}


def integer_to_ordinal_words(value: int) -> str:
    words = integer_to_words(value).split()
    words[-1] = ORDINAL_LAST.get(words[-1], words[-1] + "TH")
    return " ".join(words)


def number_pronunciations(digits: str) -> tuple[str, ...]:
    if not digits or not digits.isdigit():
        raise ValueError(f"不是十进制数字：{digits!r}")
    value = int(digits)
    candidates = [integer_to_words(value)]
    if len(digits) == 4 and 1000 <= value <= 1999:
        first, last = divmod(value, 100)
        candidates.append(
            f"{integer_to_words(first)} HUNDRED"
            + (f" {integer_to_words(last)}" if last else "")
        )
        if last:
            candidates.append(f"{integer_to_words(first)} {integer_to_words(last)}")
    elif 2000 <= value <= 2009:
        candidates.append("TWO THOUSAND" + (f" {integer_to_words(value - 2000)}" if value > 2000 else ""))
    elif 2010 <= value <= 2099:
        candidates.append(f"TWENTY {integer_to_words(value - 2000)}")
    if value == 0 and len(digits) > 1:
        candidates.append(" ".join("ZERO" for _ in digits))
    return tuple(dict.fromkeys(candidates))


def word_pronunciations(word: str) -> tuple[str, ...]:
    normalized = word.replace("’", "'").upper()
    ordinal = re.fullmatch(r"(\d+)(ST|ND|RD|TH)", normalized)
    if ordinal:
        return (integer_to_ordinal_words(int(ordinal.group(1))),)
    if normalized.isdigit():
        return number_pronunciations(normalized)
    normalized = re.sub(r"[^A-Z']+", "", normalized)
    if not normalized:
        raise ValueError(f"词元无法转换为CTC字母：{word!r}")
    return (normalized,)


def build_alignment_units(text: str, words: list[str], spans: np.ndarray) -> list[AlignmentUnit]:
    spans = np.asarray(spans, dtype=np.int64)
    if spans.shape != (len(words), 2):
        raise ValueError("word_spans 与 words 数量不一致")
    units: list[AlignmentUnit] = []
    index = 0
    while index < len(words):
        end = index
        if words[index].isdigit():
            while end + 1 < len(words) and words[end + 1].isdigit():
                between = text[int(spans[end, 1]): int(spans[end + 1, 0])]
                if not re.fullmatch(r",+", between):
                    break
                end += 1
        indices = tuple(range(index, end + 1))
        source_start = int(spans[index, 0])
        source_end = int(spans[end, 1])
        source = text[source_start:source_end]
        if end > index:
            digits = "".join(words[position] for position in indices)
            pronunciations = number_pronunciations(digits)
        else:
            pronunciations = word_pronunciations(words[index])
        units.append(AlignmentUnit(indices, source, pronunciations))
        index = end + 1
    return units


def transcript_variants(
    units: list[AlignmentUnit],
    max_variants: int,
) -> list[tuple[str, list[str], np.ndarray, tuple[str, ...]]]:
    delimiter = "|"
    variants: list[tuple[str, list[str], np.ndarray, tuple[str, ...]]] = []
    for choices in itertools.product(*(unit.pronunciations for unit in units)):
        symbols: list[str] = []
        token_to_unit: list[int] = []
        for unit_index, phrase in enumerate(choices):
            if unit_index:
                symbols.append(delimiter)
                token_to_unit.append(-1)
            for character in phrase:
                symbols.append(delimiter if character == " " else character)
                token_to_unit.append(-1 if character == " " else unit_index)
        text = " ".join(choices)
        variants.append((text, symbols, np.asarray(token_to_unit, dtype=np.int32), choices))
        if len(variants) >= max_variants:
            break
    if not variants:
        raise ValueError("没有可用的CTC文本变体")
    return variants


def encode_symbols(tokenizer: Any, symbols: list[str]) -> np.ndarray:
    delimiter = getattr(tokenizer, "word_delimiter_token", None) or "|"
    converted = [delimiter if symbol == "|" else symbol for symbol in symbols]
    ids = tokenizer.convert_tokens_to_ids(converted)
    if isinstance(ids, int):
        ids = [ids]
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if len(ids) != len(symbols) or any(value is None or value == unk_id for value in ids):
        raise ValueError("CTC文本包含模型词表不支持的字符")
    return np.asarray(ids, dtype=np.int64)


def ctc_viterbi_align(log_probs: np.ndarray, token_ids: np.ndarray, blank_id: int) -> dict[str, Any]:
    """在包含blank状态的标准CTC图上执行Viterbi强制对齐。"""
    log_probs = np.asarray(log_probs, dtype=np.float64)
    token_ids = np.asarray(token_ids, dtype=np.int64)
    if log_probs.ndim != 2 or token_ids.ndim != 1 or token_ids.size == 0:
        raise ValueError("CTC输入形状无效")
    time_steps, vocab_size = log_probs.shape
    if blank_id < 0 or blank_id >= vocab_size or np.any((token_ids < 0) | (token_ids >= vocab_size)):
        raise ValueError("CTC token id 超出词表")
    state_count = 2 * token_ids.size + 1
    if time_steps < token_ids.size:
        raise ValueError("声学帧数少于文本token数，无法强制对齐")

    state_labels = np.full(state_count, blank_id, dtype=np.int64)
    state_labels[1::2] = token_ids
    negative_inf = -np.inf
    previous = np.full(state_count, negative_inf, dtype=np.float64)
    previous[0] = log_probs[0, blank_id]
    if state_count > 1:
        previous[1] = log_probs[0, token_ids[0]]
    back = np.full((time_steps, state_count), -1, dtype=np.int8)

    for time_index in range(1, time_steps):
        stay = previous.copy()
        advance_one = np.full(state_count, negative_inf)
        advance_one[1:] = previous[:-1]
        advance_two = np.full(state_count, negative_inf)
        for state in range(3, state_count, 2):
            if state_labels[state] != state_labels[state - 2]:
                advance_two[state] = previous[state - 2]
        candidates = np.vstack((stay, advance_one, advance_two))
        move = np.argmax(candidates, axis=0).astype(np.int8)
        best = candidates[move, np.arange(state_count)]
        current = best + log_probs[time_index, state_labels]
        unreachable = ~np.isfinite(best)
        move[unreachable] = -1
        back[time_index] = move
        previous = current

    terminal_states = [state_count - 1]
    if state_count > 1:
        terminal_states.append(state_count - 2)
    terminal_scores = [previous[state] for state in terminal_states]
    best_terminal = int(np.argmax(terminal_scores))
    state = terminal_states[best_terminal]
    score = terminal_scores[best_terminal]
    if not math.isfinite(score):
        raise ValueError("未找到可行的CTC对齐路径")

    state_path = np.empty(time_steps, dtype=np.int32)
    state_path[-1] = state
    for time_index in range(time_steps - 1, 0, -1):
        move = int(back[time_index, state])
        if move < 0:
            raise ValueError("CTC回溯遇到不可达状态")
        state -= move
        state_path[time_index - 1] = state
    if state not in {0, 1}:
        raise ValueError("CTC回溯没有到达合法初始状态")

    starts = np.empty(token_ids.size, dtype=np.int32)
    ends = np.empty(token_ids.size, dtype=np.int32)
    confidence = np.empty(token_ids.size, dtype=np.float32)
    token_log_values: list[float] = []
    for token_index, token_id in enumerate(token_ids):
        frames = np.flatnonzero(state_path == 2 * token_index + 1)
        if frames.size == 0:
            raise ValueError(f"CTC token {token_index} 没有分配声学帧")
        starts[token_index] = int(frames[0])
        ends[token_index] = int(frames[-1] + 1)
        values = log_probs[frames, token_id]
        confidence[token_index] = float(np.exp(values).mean())
        token_log_values.extend(values.tolist())
    return {
        "token_start_frames": starts,
        "token_end_frames": ends,
        "token_confidence": confidence,
        "token_mean_log_probability": float(np.mean(token_log_values)),
        "path_mean_log_probability": float(score / time_steps),
    }


def align_variants(
    log_probs: np.ndarray,
    tokenizer: Any,
    blank_id: int,
    variants: list[tuple[str, list[str], np.ndarray, tuple[str, ...]]],
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    errors: list[str] = []
    for transcript, symbols, token_to_unit, choices in variants:
        try:
            token_ids = encode_symbols(tokenizer, symbols)
            result = ctc_viterbi_align(log_probs, token_ids, blank_id)
            candidate = {
                **result,
                "ctc_transcript": transcript,
                "ctc_symbols": symbols,
                "ctc_token_ids": token_ids,
                "token_to_unit": token_to_unit,
                "chosen_pronunciations": choices,
            }
            if best is None or candidate["token_mean_log_probability"] > best["token_mean_log_probability"]:
                best = candidate
        except Exception as exc:
            errors.append(f"{transcript}: {exc}")
    if best is None:
        raise ValueError("所有CTC文本变体均对齐失败：" + " | ".join(errors[:3]))
    return best


def aggregate_word_alignment(
    result: dict[str, Any],
    units: list[AlignmentUnit],
    word_count: int,
    frame_seconds: float,
) -> dict[str, Any]:
    starts = np.asarray(result["token_start_frames"])
    ends = np.asarray(result["token_end_frames"])
    confidence = np.asarray(result["token_confidence"])
    token_to_unit = np.asarray(result["token_to_unit"])
    word_intervals = np.full((word_count, 2), np.nan, dtype=np.float64)
    word_confidence = np.full(word_count, np.nan, dtype=np.float32)
    word_to_unit = np.full(word_count, -1, dtype=np.int32)
    serialized_units: list[dict[str, Any]] = []
    for unit_index, unit in enumerate(units):
        token_positions = np.flatnonzero(token_to_unit == unit_index)
        if token_positions.size == 0:
            raise ValueError(f"对齐单元 {unit_index} 没有字母token")
        start = float(starts[token_positions].min() * frame_seconds)
        end = float(ends[token_positions].max() * frame_seconds)
        score = float(confidence[token_positions].mean())
        for word_index in unit.original_indices:
            word_intervals[word_index] = (start, end)
            word_confidence[word_index] = score
            word_to_unit[word_index] = unit_index
        serialized_units.append(
            {
                "original_word_indices": list(unit.original_indices),
                "source_text": unit.source_text,
                "spoken_form": result["chosen_pronunciations"][unit_index],
                "start_seconds": start,
                "end_seconds": end,
                "confidence": score,
            }
        )
    if np.isnan(word_intervals).any() or np.isnan(word_confidence).any() or np.any(word_to_unit < 0):
        raise ValueError("存在未映射的原始词")
    if np.any(word_intervals[:, 1] < word_intervals[:, 0]):
        raise ValueError("词级时间区间顺序无效")
    return {
        "word_intervals": word_intervals,
        "word_confidence": word_confidence,
        "word_to_alignment_unit": word_to_unit,
        "alignment_units": serialized_units,
    }


def review_metrics(confidence: np.ndarray, config: AlignmentConfig) -> dict[str, Any]:
    confidence = np.asarray(confidence, dtype=np.float64)
    low_count = int(np.sum(confidence < config.low_word_confidence_threshold))
    low_ratio = float(low_count / confidence.size)
    mean_value = float(confidence.mean())
    min_value = float(confidence.min())
    reasons: list[str] = []
    if mean_value < config.mean_confidence_review_threshold:
        reasons.append("low_mean_confidence")
    if min_value < config.min_confidence_review_threshold:
        reasons.append("very_low_word_confidence")
    if low_ratio > config.max_low_word_ratio:
        reasons.append("high_low_confidence_word_ratio")
    return {
        "mean_word_confidence": mean_value,
        "min_word_confidence": min_value,
        "low_confidence_word_count": low_count,
        "low_confidence_word_ratio": low_ratio,
        "review_recommended": bool(reasons),
        "review_reasons": reasons,
    }


def read_audio(path: Path, expected_sample_rate: int) -> tuple[np.ndarray, int]:
    sample_rate, audio = wavfile.read(path)
    if sample_rate != expected_sample_rate:
        raise ValueError(f"采样率应为 {expected_sample_rate} Hz，实际为 {sample_rate}")
    if audio.ndim != 1:
        raise ValueError("强制对齐输入必须为单声道")
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        scale = max(abs(info.min), info.max)
        audio = audio.astype(np.float32) / float(scale)
    else:
        audio = audio.astype(np.float32)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("音频为空或包含非有限值")
    return audio, sample_rate


def infer_log_probs(processor: Any, model: Any, audio: np.ndarray, sample_rate: int, device: str) -> np.ndarray:
    import torch

    inputs = processor(audio, sampling_rate=sample_rate, return_tensors="pt")
    model_inputs = {key: value.to(device) for key, value in inputs.items() if hasattr(value, "to")}
    with torch.inference_mode():
        logits = model(**model_inputs).logits
        log_probs = torch.log_softmax(logits, dim=-1)[0].cpu().numpy()
    if log_probs.ndim != 2 or not np.isfinite(log_probs).all():
        raise ValueError("模型输出的CTC对数概率无效")
    return log_probs


def smoke_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_smoke{path.suffix}")


INVENTORY_FIELDS = [
    "sample_id", "status", "word_count", "alignment_unit_count", "audio_duration_seconds",
    "emission_frame_count", "emission_frame_seconds", "mean_word_confidence",
    "min_word_confidence", "low_confidence_word_count", "low_confidence_word_ratio",
    "review_recommended", "review_reasons", "ctc_transcript", "error_message",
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


def validate_input_sets(
    source_rows: list[dict[str, str]],
    text_payload: dict[str, Any],
    audio_payload: dict[str, Any],
) -> list[str]:
    source_ids = [row["sample_id"] for row in source_rows]
    text_samples = text_payload.get("samples")
    audio_samples = audio_payload.get("samples")
    if not isinstance(text_samples, dict) or not isinstance(audio_samples, dict):
        raise ValueError("阶段七或阶段八PKL缺少 samples 字典")
    if not set(source_ids) <= set(text_samples):
        raise ValueError("阶段七文本特征缺少源材料保留样本")
    if set(source_ids) != set(audio_samples):
        raise ValueError("阶段八音频特征与源材料保留样本集合不一致")
    return source_ids


def run(config: AlignmentConfig, smoke_test: bool = False) -> int:
    output_pkl = smoke_path(config.output_pkl) if smoke_test else config.output_pkl
    inventory_csv = smoke_path(config.inventory_csv) if smoke_test else config.inventory_csv
    summary_json = smoke_path(config.summary_json) if smoke_test else config.summary_json
    log_file = smoke_path(config.log_file) if smoke_test else config.log_file
    logger = configure_logging(log_file)
    started = datetime.now().astimezone().isoformat()

    logger.info("[1/4] 读取源材料清单、原始文本、标准音频和阶段七/八特征")
    quality_rows = read_alignment_inputs(config)
    text_payload = load_numpy_pickle(config.text_feature_pkl)
    audio_payload = load_numpy_pickle(config.audio_feature_pkl)
    validate_input_sets(quality_rows, text_payload, audio_payload)
    if smoke_test:
        quality_rows = quality_rows[:1]

    logger.info("[2/4] 加载CTC模型：%s", config.model_name)
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("配置要求CUDA，但当前PyTorch无法使用CUDA")
    processor = AutoProcessor.from_pretrained(config.model_name)
    model = AutoModelForCTC.from_pretrained(config.model_name).to(config.device)
    model.eval()
    tokenizer = processor.tokenizer
    blank_id = model.config.pad_token_id
    if blank_id is None:
        blank_id = tokenizer.pad_token_id
    if blank_id is None:
        raise ValueError("无法确定CTC blank token id")

    logger.info("[3/4] 对 %d 条固定文本执行CTC强制对齐", len(quality_rows))
    output_samples: dict[str, dict[str, Any]] = {}
    inventory: list[dict[str, Any]] = []
    failed: list[str] = []
    review_ids: list[str] = []
    for index, row in enumerate(quality_rows, start=1):
        sample_id = row["sample_id"]
        try:
            text_sample = text_payload["samples"][sample_id]
            words = list(text_sample["words"])
            spans = np.asarray(text_sample["word_spans"], dtype=np.int64)
            raw_text, text = resolve_alignment_text(text_sample, row["raw_text"])
            units = build_alignment_units(text, words, spans)
            variants = transcript_variants(units, config.max_transcript_variants)
            audio_path = resolve_project_path(row["audio_path"])
            if not audio_path.is_file():
                raise FileNotFoundError(f"找不到音频：{audio_path}")
            audio, sample_rate = read_audio(audio_path, config.sample_rate)
            duration = float(audio.size / sample_rate)
            log_probs = infer_log_probs(processor, model, audio, sample_rate, config.device)
            alignment = align_variants(log_probs, tokenizer, int(blank_id), variants)
            frame_seconds = duration / log_probs.shape[0]
            word_alignment = aggregate_word_alignment(alignment, units, len(words), frame_seconds)
            metrics = review_metrics(word_alignment["word_confidence"], config)
            if word_alignment["word_intervals"][-1, 1] > duration + 1e-9:
                raise ValueError("末词对齐时间超过音频时长")
            if metrics["review_recommended"]:
                review_ids.append(sample_id)
            output_samples[sample_id] = {
                "raw_text": raw_text,
                "text": text,
                "spoken_text": text,
                "removed_annotations": list(text_sample.get("removed_annotations", [])),
                "words": words,
                "word_spans": spans,
                **word_alignment,
                "ctc_transcript": alignment["ctc_transcript"],
                "ctc_symbols": alignment["ctc_symbols"],
                "ctc_token_ids": alignment["ctc_token_ids"],
                "token_start_frames": alignment["token_start_frames"],
                "token_end_frames": alignment["token_end_frames"],
                "token_confidence": alignment["token_confidence"],
                "token_mean_log_probability": alignment["token_mean_log_probability"],
                "path_mean_log_probability": alignment["path_mean_log_probability"],
                "audio_duration_seconds": duration,
                "emission_frame_count": int(log_probs.shape[0]),
                "emission_frame_seconds": frame_seconds,
                "pronunciation_variant_count": len(variants),
                **metrics,
            }
            inventory.append(
                {
                    "sample_id": sample_id,
                    "status": "success",
                    "word_count": len(words),
                    "alignment_unit_count": len(units),
                    "audio_duration_seconds": duration,
                    "emission_frame_count": log_probs.shape[0],
                    "emission_frame_seconds": frame_seconds,
                    "mean_word_confidence": metrics["mean_word_confidence"],
                    "min_word_confidence": metrics["min_word_confidence"],
                    "low_confidence_word_count": metrics["low_confidence_word_count"],
                    "low_confidence_word_ratio": metrics["low_confidence_word_ratio"],
                    "review_recommended": metrics["review_recommended"],
                    "review_reasons": "|".join(metrics["review_reasons"]),
                    "ctc_transcript": alignment["ctc_transcript"],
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
                    "alignment_unit_count": "",
                    "audio_duration_seconds": "",
                    "emission_frame_count": "",
                    "emission_frame_seconds": "",
                    "mean_word_confidence": "",
                    "min_word_confidence": "",
                    "low_confidence_word_count": "",
                    "low_confidence_word_ratio": "",
                    "review_recommended": True,
                    "review_reasons": "alignment_failed",
                    "ctc_transcript": "",
                    "error_message": str(exc),
                }
            )
            logger.error("样本 %s 对齐失败：%s", sample_id, exc)
        if index == 1 or index % 10 == 0 or index == len(quality_rows):
            logger.info("对齐进度：%d/%d", index, len(quality_rows))

    logger.info("[4/4] 写出词级时间戳、置信度和汇总报告")
    payload = {
        "metadata": {
            "model_name": config.model_name,
            "method": "wav2vec2_ctc_viterbi_forced_alignment",
            "sample_rate": config.sample_rate,
            "blank_token_id": int(blank_id),
            "sample_count": len(output_samples),
            "text_field": "spoken_text",
            "confidence_note": "CTC后验仅用于相对质量筛查，不是校准概率，也不直接决定样本删除。",
        },
        "samples": output_samples,
    }
    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    with output_pkl.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    write_inventory(inventory_csv, inventory)

    successful_rows = [row for row in inventory if row["status"] == "success"]
    mean_scores = [float(row["mean_word_confidence"]) for row in successful_rows]
    min_scores = [float(row["min_word_confidence"]) for row in successful_rows]
    exit_code = 0 if not failed else 1
    finished = datetime.now().astimezone().isoformat()
    summary = {
        "run_started_at": started,
        "run_finished_at": finished,
        "run_mode": "smoke_test" if smoke_test else "full",
        "audit_complete": not failed,
        "exit_code": exit_code,
        "input_sample_count": len(quality_rows),
        "successful_sample_count": len(output_samples),
        "failed_sample_count": len(failed),
        "failed_samples": failed,
        "review_recommended_count": len(review_ids),
        "review_recommended_samples": review_ids,
        "word_confidence": {
            "mean_min": min(mean_scores) if mean_scores else None,
            "mean_max": max(mean_scores) if mean_scores else None,
            "minimum": min(min_scores) if min_scores else None,
        },
        "thresholds": {
            "low_word_confidence_threshold": config.low_word_confidence_threshold,
            "mean_confidence_review_threshold": config.mean_confidence_review_threshold,
            "min_confidence_review_threshold": config.min_confidence_review_threshold,
            "max_low_word_ratio": config.max_low_word_ratio,
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": package_version("scipy"),
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
        },
        "paths": {
            "source_manifest_csv": str(config.source_manifest_csv),
            "audio_inventory_csv": str(config.audio_inventory_csv),
            "excel_path": str(config.excel_path),
            "text_feature_pkl": str(config.text_feature_pkl),
            "audio_feature_pkl": str(config.audio_feature_pkl),
            "output_pkl": str(output_pkl),
            "inventory_csv": str(inventory_csv),
            "summary_json": str(summary_json),
            "log_file": str(log_file),
        },
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "完成：成功 %d 条，失败 %d 条，建议复核 %d 条，退出码 %d",
        len(output_samples), len(failed), len(review_ids), exit_code,
    )
    return exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用Wav2Vec2-CTC生成词级强制对齐时间戳")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "step9_ctc_alignment.yaml",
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
        print(f"阶段九执行失败：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"阶段九执行失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
