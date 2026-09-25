"""为 aligned_50.pkl 各数据划分生成可复现的局部模态缺失副本。

默认处理 train、valid、test：对每个有效样本随机选择 1--3 个模态，并在这些
模态的共同连续时间区间内将特征置零。各划分使用相互独立且可复现的随机流。
脚本同时输出逐样本掩码记录，支持按缺失模态、缺失率和缺失位置做分析。
"""

from __future__ import annotations

import argparse
import csv
import pickle
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np


MODALITIES = ("text", "audio", "vision")
DEFAULT_SEED = 42
DEFAULT_MIN_MISSING_RATE = 0.10
DEFAULT_MAX_MISSING_RATE = 0.50


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="为 aligned_50.pkl 生成局部连续模态缺失副本。"
    )
    parser.add_argument("--input", type=Path, default=base_dir / "aligned_50.pkl")
    parser.add_argument(
        "--output-pkl",
        type=Path,
        default=base_dir / "aligned_50_static_shared_mask.pkl",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=base_dir / "static_shared_mask_records.csv",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "valid", "test"),
        default=("train", "valid", "test"),
        help="需要生成掩码的划分；默认同时处理 train valid test。",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--min-missing-rate", type=float, default=DEFAULT_MIN_MISSING_RATE
    )
    parser.add_argument(
        "--max-missing-rate", type=float, default=DEFAULT_MAX_MISSING_RATE
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input.is_file():
        raise FileNotFoundError(f"输入文件不存在：{args.input}")
    if not 0 < args.min_missing_rate <= args.max_missing_rate <= 1:
        raise ValueError("缺失率必须满足 0 < min <= max <= 1。")
    if args.output_pkl.resolve() == args.input.resolve():
        raise ValueError("输出路径不能覆盖原始 aligned_50.pkl。")
    if len(set(args.splits)) != len(args.splits):
        raise ValueError("--splits 中不能重复指定同一划分。")


def validate_split(split_data: dict[str, Any], split_name: str) -> int:
    missing_fields = [name for name in MODALITIES if name not in split_data]
    if missing_fields:
        raise KeyError(f"{split_name} 缺少字段：{missing_fields}")

    arrays = [np.asarray(split_data[name]) for name in MODALITIES]
    if any(array.ndim != 3 for array in arrays):
        raise ValueError("text/audio/vision 均应为 (N, T, D) 三维数组。")
    sample_counts = {array.shape[0] for array in arrays}
    time_steps = {array.shape[1] for array in arrays}
    if len(sample_counts) != 1 or len(time_steps) != 1:
        raise ValueError("aligned_50 三模态的样本数与时序长度必须一致。")

    sample_count = arrays[0].shape[0]
    if "id" in split_data and len(split_data["id"]) != sample_count:
        raise ValueError("id 数量与特征样本数不一致。")
    return sample_count


def get_valid_length(*sample_modalities: np.ndarray) -> int:
    """以三模态非全零位置的并集确定有效序列末端。"""
    valid = np.zeros(sample_modalities[0].shape[0], dtype=bool)
    for modality in sample_modalities:
        valid |= np.any(modality != 0, axis=1)
    indices = np.flatnonzero(valid)
    return int(indices[-1] + 1) if indices.size else 0


def choose_modalities(rng: np.random.Generator) -> tuple[str, ...]:
    """先等概率选择缺失模态数，再均匀选择该规模下的组合。"""
    count = int(rng.integers(1, len(MODALITIES) + 1))
    candidates = tuple(combinations(MODALITIES, count))
    return candidates[int(rng.integers(0, len(candidates)))]


def position_category(start: int, end: int, valid_len: int) -> str:
    center = ((start + end) / 2) / valid_len
    if center < 1 / 3:
        return "front"
    if center < 2 / 3:
        return "middle"
    return "back"


def create_masked_split(
    split_data: dict[str, Any],
    split_name: str,
    rng: np.random.Generator,
    min_rate: float,
    max_rate: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sample_count = validate_split(split_data, split_name)
    original = {name: np.asarray(split_data[name]) for name in MODALITIES}
    masked = {name: original[name].copy() for name in MODALITIES}
    records: list[dict[str, Any]] = []

    for index in range(sample_count):
        valid_len = get_valid_length(*(original[name][index] for name in MODALITIES))
        if valid_len == 0:
            continue

        missing_modalities = choose_modalities(rng)
        target_rate = float(rng.uniform(min_rate, max_rate))
        missing_len = min(valid_len, max(1, int(round(valid_len * target_rate))))
        start = int(rng.integers(0, valid_len - missing_len + 1))
        end = start + missing_len

        for name in missing_modalities:
            masked[name][index, start:end, :] = 0

        records.append(
            {
                "split": split_name,
                "sample_index": index,
                "id": split_data.get("id", [""] * sample_count)[index],
                "valid_len": valid_len,
                "missing_modalities": "+".join(missing_modalities),
                "num_missing_modalities": len(missing_modalities),
                "start": start,
                "end_exclusive": end,
                "end_inclusive": end - 1,
                "missing_len": missing_len,
                "missing_rate": missing_len / valid_len,
                "start_ratio": start / valid_len,
                "end_ratio": end / valid_len,
                "position_category": position_category(start, end, valid_len),
            }
        )

    output_split = split_data.copy()
    output_split.update(masked)
    return output_split, records


def verify_result(
    source_data: dict[str, Any],
    masked_data: dict[str, Any],
    records: Iterable[dict[str, Any]],
    processed_splits: Iterable[str],
) -> None:
    """验证所有已处理划分及未处理划分均符合约定。"""
    processed = set(processed_splits)
    records_by_split: dict[str, dict[int, dict[str, Any]]] = {
        split: {} for split in processed
    }
    for row in records:
        records_by_split[str(row["split"])][int(row["sample_index"])] = row

    for split_name in processed:
        source_split = source_data[split_name]
        output_split = masked_data[split_name]
        record_by_index = records_by_split[split_name]

        for name in MODALITIES:
            source = np.asarray(source_split[name])
            output = np.asarray(output_split[name])
            if source.shape != output.shape or source.dtype != output.dtype:
                raise AssertionError(f"{split_name}.{name} 的形状或 dtype 被改变。")

            for index, row in record_by_index.items():
                start, end = int(row["start"]), int(row["end_exclusive"])
                selected = name in str(row["missing_modalities"]).split("+")
                if selected and not np.all(output[index, start:end] == 0):
                    raise AssertionError(
                        f"{split_name} 样本 {index} 的 {name} 掩码区间未完全置零。"
                    )
                if not np.array_equal(output[index, :start], source[index, :start]):
                    raise AssertionError(
                        f"{split_name} 样本 {index} 的 {name} 掩码前区域被改动。"
                    )
                if not np.array_equal(output[index, end:], source[index, end:]):
                    raise AssertionError(
                        f"{split_name} 样本 {index} 的 {name} 掩码后区域被改动。"
                    )
                if not selected and not np.array_equal(output[index], source[index]):
                    raise AssertionError(
                        f"{split_name} 样本 {index} 的未选模态 {name} 被改动。"
                    )

        for key, value in source_split.items():
            if key in MODALITIES:
                continue
            output_value = output_split[key]
            if isinstance(value, np.ndarray):
                unchanged = np.array_equal(value, output_value)
            else:
                unchanged = value == output_value
            if not unchanged:
                raise AssertionError(f"标签或元数据 {split_name}.{key} 被改动。")

    for split_name in source_data:
        if split_name in processed:
            continue
        for key, value in source_data[split_name].items():
            output_value = masked_data[split_name][key]
            unchanged = (
                np.array_equal(value, output_value)
                if isinstance(value, np.ndarray)
                else value == output_value
            )
            if not unchanged:
                raise AssertionError(f"未处理的 {split_name}.{key} 被改动。")


def write_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError("没有可写出的掩码记录。")
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def print_summary(records: list[dict[str, Any]], split_name: str) -> None:
    modality_counts = Counter(row["missing_modalities"] for row in records)
    number_counts = Counter(int(row["num_missing_modalities"]) for row in records)
    position_counts = Counter(row["position_category"] for row in records)
    rates = np.asarray([float(row["missing_rate"]) for row in records])

    print(f"\n[{split_name}] 成功掩码样本数：{len(records)}")
    print("缺失模态数分布：", dict(sorted(number_counts.items())))
    print("具体模态组合分布：", dict(sorted(modality_counts.items())))
    print("缺失位置分布：", dict(sorted(position_counts.items())))
    print(
        "实际缺失率："
        f"min={rates.min():.4f}, mean={rates.mean():.4f}, max={rates.max():.4f}"
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    print(f"读取：{args.input}")
    with args.input.open("rb") as file:
        source_data = pickle.load(file)
    missing_splits = [split for split in args.splits if split not in source_data]
    if missing_splits:
        raise KeyError(f"数据中不存在划分：{missing_splits}")

    masked_data = source_data.copy()
    all_records: list[dict[str, Any]] = []
    split_order = {"train": 0, "valid": 1, "test": 2}
    for split_name in args.splits:
        split_rng = np.random.default_rng(
            np.random.SeedSequence([args.seed, split_order[split_name]])
        )
        masked_split, split_records = create_masked_split(
            source_data[split_name],
            split_name,
            split_rng,
            args.min_missing_rate,
            args.max_missing_rate,
        )
        masked_split["mask_config"] = {
            "base_seed": args.seed,
            "split_seed_index": split_order[split_name],
            "mask_type": "static_shared_contiguous_interval",
            "modality_count_sampling": "uniform_over_1_2_3",
            "combination_sampling": "uniform_within_modality_count",
            "min_missing_rate": args.min_missing_rate,
            "max_missing_rate": args.max_missing_rate,
            "zero_value": 0.0,
        }
        masked_data[split_name] = masked_split
        all_records.extend(split_records)

    verify_result(source_data, masked_data, all_records, args.splits)
    args.output_pkl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_pkl.open("wb") as file:
        pickle.dump(masked_data, file, protocol=pickle.HIGHEST_PROTOCOL)
    write_records(args.output_csv, all_records)

    for split_name in args.splits:
        print_summary(
            [row for row in all_records if row["split"] == split_name], split_name
        )
    print(f"输出 PKL：{args.output_pkl}")
    print(f"输出记录：{args.output_csv}")
    print("自动质量检查：通过")


if __name__ == "__main__":
    main()
