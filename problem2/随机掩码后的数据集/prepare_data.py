"""为 aligned_50.pkl 各数据划分生成可复现的局部模态缺失副本。

默认处理 train、valid、test：对每个有效样本随机选择 1--3 个模态，并在这些
模态的共同连续时间区间内将特征置零。各划分使用相互独立且可复现的随机流。
脚本同时输出逐样本掩码记录，支持按缺失模态、缺失率和缺失位置做分析。

**v2 口径（2026-09-26 冻结，此后不再改动）——逐模态支撑区间**

- 逐模态真实支撑长度在 **clean 原始 pkl** 上计算（不使用掩码副本）：

  ``L_text`` = ``text_bert[:, 1]``（attention_mask，取值 0/1）的非零个数；
  ``L_audio`` = 音频最后一个非零帧 + 1；``L_vision`` 同理；
  ``L_hat = max(L_text, L_audio, L_vision)`` 仅作记录/分析用。

- 共享区间基准 ``L_shared = min{L_m : m ∈ S}``（``S`` 为本次抽中的缺失模态集合），
  区间长度 ``L = min(L_shared, max(1, round(r·L_shared)))``、起点
  ``s ∈ [0, L_shared - L]`` 均匀、终点 ``e = s + L``，故区间**完整落在每个被选模态的
  真实内容内**，同时保持"多模态共享同一区间、模拟同一物理时段中断"的原语义。

- 支撑长度为 0 的模态（无内容的空模态，本数据集中仅 vision 偶见）不参与 ``S`` 的抽取，
  否则区间无法落在其真实内容内；若抽中的 ``K`` 超过可用模态数，则按可用模态数取组合，
  因此 CSV 的 ``num_missing_modalities`` 记录的是实际被置零的模态个数。

- ``missing_rate`` 的语义 = **区间长度 ÷ 本次基准长度**，即 ``L / L_shared``
  （``start_ratio``/``end_ratio``/``position_category`` 同样以 ``L_shared`` 归一化，
  因此 ``end_ratio ≤ 1``）。注意 ``L_shared ≤ L_hat``，故对较长模态而言其相对缺失率
  会小于记录的 ``missing_rate``。

- 与 v1 的差异：v1 以"三模态非全零的并集"作为 ``valid_len``，而本数据集文本特征在
  padding 位置非零，该并集恒为 50，掩码区间实际在 ``[0, 50)`` 上抽取。v1 副本保留为
  ``aligned_50_static_shared_mask_v1_validlen50.pkl`` 与
  ``static_shared_mask_records_v1_validlen50.csv``，不删除、不再更新。

- CSV 前 14 列的名称与顺序与 v1 完全一致（``valid_len`` 现记 ``L_shared``），
  末尾追加 5 列审计字段 ``L_text, L_audio, L_vision, L_hat, L_shared``。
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
    parser.add_argument(
        "--input",
        type=Path,
        default=base_dir.parent / "data" / "train" / "aligned_50.pkl",
        help="原始（clean）aligned_50.pkl；逐模态支撑长度只在此文件上计算。",
    )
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
    if "text_bert" not in split_data:
        raise KeyError(f"{split_name} 缺少 text_bert：L_text 依赖其中的 attention_mask。")

    arrays = [np.asarray(split_data[name]) for name in MODALITIES]
    if any(array.ndim != 3 for array in arrays):
        raise ValueError("text/audio/vision 均应为 (N, T, D) 三维数组。")
    sample_counts = {array.shape[0] for array in arrays}
    time_steps = {array.shape[1] for array in arrays}
    if len(sample_counts) != 1 or len(time_steps) != 1:
        raise ValueError("aligned_50 三模态的样本数与时序长度必须一致。")

    sample_count = arrays[0].shape[0]
    if np.asarray(split_data["text_bert"]).shape[0] != sample_count:
        raise ValueError("text_bert 的样本数与特征样本数不一致。")
    if "id" in split_data and len(split_data["id"]) != sample_count:
        raise ValueError("id 数量与特征样本数不一致。")
    return sample_count


def text_support_length(text_bert: np.ndarray) -> int:
    """``L_text`` = ``text_bert[1]``（attention_mask）的非零个数。

    attention_mask 取值为 0/1，故等价于 ``text_bert[:, 1].sum()``，也与
    ``src/masks.attention_length`` 同口径。
    """
    return int(np.count_nonzero(text_bert[1]))


def last_nonzero_length(feature: np.ndarray) -> int:
    """``L_m`` = 最后一个非零帧的位置 + 1（全零则为 0）。"""
    nonzero = np.any(feature != 0, axis=-1)
    indices = np.flatnonzero(nonzero)
    return int(indices[-1] + 1) if indices.size else 0


def modality_support_lengths(
    text_bert: np.ndarray, audio: np.ndarray, vision: np.ndarray
) -> dict[str, int]:
    """逐模态真实支撑长度（必须在 **clean** 视图上调用）。"""
    return {
        "text": text_support_length(text_bert),
        "audio": last_nonzero_length(audio),
        "vision": last_nonzero_length(vision),
    }


def choose_modalities(
    rng: np.random.Generator, supports: dict[str, int]
) -> tuple[str, ...]:
    """先等概率选择缺失模态数 K∈{1,2,3}，再均匀选择该规模下的组合。

    支撑长度为 0 的空模态不参与抽取（区间无法落在其真实内容内）；若 K 超过可用模态数，
    则退回可用模态数下的组合。可用模态为 3 个时（本数据集的绝大多数样本）抽取结果与
    v1 完全一致。
    """
    count = int(rng.integers(1, len(MODALITIES) + 1))
    usable = tuple(name for name in MODALITIES if supports[name] > 0)
    if not usable:
        raise RuntimeError("该样本三模态支撑长度全为 0，无法构造共享缺失区间。")
    candidates = tuple(combinations(usable, min(count, len(usable))))
    return candidates[int(rng.integers(0, len(candidates)))]


def position_category(start: int, end: int, baseline_len: int) -> str:
    """按区间中点相对 ``L_shared``（本次基准长度）的归一化位置划分前/中/后。"""
    center = ((start + end) / 2) / baseline_len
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
    text_bert = np.asarray(split_data["text_bert"])
    masked = {name: original[name].copy() for name in MODALITIES}
    records: list[dict[str, Any]] = []

    for index in range(sample_count):
        supports = modality_support_lengths(
            text_bert[index], original["audio"][index], original["vision"][index]
        )
        l_hat = max(supports.values())
        if l_hat == 0:
            raise RuntimeError(
                f"{split_name} 样本 {index} 的三模态支撑长度全为 0，"
                "records 行数与样本数的一致性无法维持。"
            )

        missing_modalities = choose_modalities(rng, supports)
        l_shared = min(supports[name] for name in missing_modalities)
        target_rate = float(rng.uniform(min_rate, max_rate))
        missing_len = min(l_shared, max(1, int(round(l_shared * target_rate))))
        start = int(rng.integers(0, l_shared - missing_len + 1))
        end = start + missing_len

        assert start >= 0, f"{split_name} 样本 {index} 起点为负：{start}"
        assert end <= l_shared, (
            f"{split_name} 样本 {index} 区间末端 {end} 超出 L_shared={l_shared}"
        )
        for name in missing_modalities:
            assert end <= supports[name], (
                f"{split_name} 样本 {index} 区间末端 {end} 超出 {name} 的支撑 "
                f"L_{name}={supports[name]}"
            )

        for name in missing_modalities:
            masked[name][index, start:end, :] = 0

        records.append(
            {
                "split": split_name,
                "sample_index": index,
                "id": split_data.get("id", [""] * sample_count)[index],
                "valid_len": l_shared,
                "missing_modalities": "+".join(missing_modalities),
                "num_missing_modalities": len(missing_modalities),
                "start": start,
                "end_exclusive": end,
                "end_inclusive": end - 1,
                "missing_len": missing_len,
                "missing_rate": missing_len / l_shared,
                "start_ratio": start / l_shared,
                "end_ratio": end / l_shared,
                "position_category": position_category(start, end, l_shared),
                "L_text": supports["text"],
                "L_audio": supports["audio"],
                "L_vision": supports["vision"],
                "L_hat": l_hat,
                "L_shared": l_shared,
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

        source_text_bert = np.asarray(source_split["text_bert"])
        for index, row in record_by_index.items():
            start, end = int(row["start"]), int(row["end_exclusive"])
            l_shared, l_hat = int(row["L_shared"]), int(row["L_hat"])
            selected = str(row["missing_modalities"]).split("+")
            supports = {
                "text": int(row["L_text"]),
                "audio": int(row["L_audio"]),
                "vision": int(row["L_vision"]),
            }
            recomputed = modality_support_lengths(
                source_text_bert[index],
                np.asarray(source_split["audio"])[index],
                np.asarray(source_split["vision"])[index],
            )
            if recomputed != supports:
                raise AssertionError(
                    f"{split_name} 样本 {index} 记录的五列审计字段与 clean 数据不符："
                    f"{supports} vs {recomputed}。"
                )
            if l_hat != max(supports.values()):
                raise AssertionError(f"{split_name} 样本 {index} 的 L_hat 不等于逐模态支撑最大值。")
            if l_shared != min(supports[name] for name in selected):
                raise AssertionError(
                    f"{split_name} 样本 {index} 的 L_shared 不等于被选模态支撑的最小值。"
                )
            if start < 0:
                raise AssertionError(f"{split_name} 样本 {index} 的起点为负：{start}")
            if end > l_shared:
                raise AssertionError(
                    f"{split_name} 样本 {index} 的区间末端 {end} 超出 L_shared={l_shared}。"
                )
            for name in selected:
                if end > supports[name]:
                    raise AssertionError(
                        f"{split_name} 样本 {index} 的区间末端 {end} 超出 "
                        f"L_{name}={supports[name]}。"
                    )
            if int(row["missing_len"]) != end - start or int(row["end_inclusive"]) != end - 1:
                raise AssertionError(f"{split_name} 样本 {index} 的区间长度字段自相矛盾。")
            if int(row["valid_len"]) != l_shared:
                raise AssertionError(f"{split_name} 样本 {index} 的 valid_len 不等于 L_shared。")
            if abs(float(row["missing_rate"]) - (end - start) / l_shared) > 1e-12:
                raise AssertionError(
                    f"{split_name} 样本 {index} 的 missing_rate 不等于 区间长度 / L_shared。"
                )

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
    l_shared = np.asarray([int(row["L_shared"]) for row in records])
    l_hat = np.asarray([int(row["L_hat"]) for row in records])
    n_empty_interval = sum(
        1 for row in records if int(row["start"]) >= int(row["L_hat"])
    )

    print(f"\n[{split_name}] 成功掩码样本数：{len(records)}")
    print("缺失模态数分布（实际置零的模态个数）：", dict(sorted(number_counts.items())))
    print("具体模态组合分布：", dict(sorted(modality_counts.items())))
    print("缺失位置分布（以 L_shared 归一化）：", dict(sorted(position_counts.items())))
    print(
        "实际缺失率（区间长度 / L_shared）："
        f"min={rates.min():.4f}, mean={rates.mean():.4f}, max={rates.max():.4f}"
    )
    print(
        "区间基准 L_shared："
        f"min={l_shared.min()}, mean={l_shared.mean():.2f}, max={l_shared.max()}；"
        f"L_hat：min={l_hat.min()}, mean={l_hat.mean():.2f}, max={l_hat.max()}"
    )
    print(f"区间完全落在 [0, L_hat) 之外的样本数：{n_empty_interval}")


def update_mask_config(
    masked_split: dict[str, Any], seed: int, split_index: int, args: argparse.Namespace
) -> None:
    masked_split["mask_config"] = {
        "base_seed": seed,
        "split_seed_index": split_index,
        "mask_type": "static_shared_contiguous_interval",
        "modality_count_sampling": "uniform_over_1_2_3",
        "combination_sampling": "uniform_within_modality_count",
        "min_missing_rate": args.min_missing_rate,
        "max_missing_rate": args.max_missing_rate,
        "zero_value": 0.0,
        "generator_version": "v2_validlen_per_modality_support",
        "valid_length_mode": "per_modality_support",
        "interval_baseline": "L_shared = min{L_m : m in S}",
        "missing_rate_denominator": "L_shared",
        "text_support_definition": "attention_mask 非零个数",
        "audio_vision_support_definition": "最后一个非零帧 + 1",
        "records_extra_columns": ["L_text", "L_audio", "L_vision", "L_hat", "L_shared"],
    }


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
        update_mask_config(
            masked_split, args.seed, split_order[split_name], args
        )
        masked_data[split_name] = masked_split
        all_records.extend(split_records)

    verify_result(source_data, masked_data, all_records, args.splits)
    expected_records = sum(len(source_data[split]["id"]) for split in args.splits)
    if len(all_records) != expected_records:
        raise AssertionError(
            f"records 行数 {len(all_records)} 与样本数 {expected_records} 不一致。"
        )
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
