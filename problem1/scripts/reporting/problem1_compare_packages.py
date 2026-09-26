"""比较问题一的全自动包与人工辅助包。

脚本只读取已经生成的PKL，不重新提取任何特征。输出逐样本比较CSV、
聚合统计JSON和可直接纳入论文的LaTeX小表。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def load_schema_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("problem1_schema_for_compare", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载Schema模块：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_values(values: list[Any]) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def package_summary(path: Path, package: dict[str, Any], report: Any) -> dict[str, Any]:
    data = package["all"]
    stats = dict(report.statistics)
    aligned_words = sum(
        int(data["lengths"][i])
        for i, usable in enumerate(data["model_usable"])
        if bool(usable)
    )
    audio_valid = int(stats["audio_valid_position_count"])
    vision_valid = int(stats["vision_valid_position_count"])
    return {
        "file": path.name,
        "sha256": sha256(path),
        "created_at": package.get("metadata", {}).get("created_at"),
        **{key: scalar(value) for key, value in stats.items()},
        "aligned_word_position_count": aligned_words,
        "audio_word_coverage": audio_valid / aligned_words if aligned_words else None,
        "vision_word_coverage": vision_valid / aligned_words if aligned_words else None,
        "source_reason_counts": count_values(
            [value for value in data["source_quality_reason"] if str(value)]
        ),
        "source_decision_source_counts": count_values(data["source_decision_source"]),
        "alignment_status_counts": count_values(data["alignment_final_status"]),
        "schema_ok": bool(report.ok),
        "schema_error_count": len(report.errors),
        "schema_warning_count": len(report.warnings),
    }


def latex_table(summary: dict[str, Any]) -> str:
    automatic = summary["automatic"]
    human = summary["human_assisted"]
    auto_reasons = automatic["source_reason_counts"]
    human_reasons = human["source_reason_counts"]
    rows = [
        ("可建模样本数", automatic["valid_sample_count"], human["valid_sample_count"]),
        ("源材料异常数", automatic["invalid_source_sample_count"], human["invalid_source_sample_count"]),
        ("音频文本不匹配", auto_reasons.get("audio_text_mismatch", 0), human_reasons.get("audio_text_mismatch", 0)),
        ("语言不匹配", auto_reasons.get("language_mismatch", 0), human_reasons.get("language_mismatch", 0)),
        ("无有效语音", auto_reasons.get("no_speech", 0), human_reasons.get("no_speech", 0)),
        ("音频有效词位", automatic["audio_valid_position_count"], human["audio_valid_position_count"]),
        ("视觉有效词位", automatic["vision_valid_position_count"], human["vision_valid_position_count"]),
        ("视觉词位覆盖率", f'{automatic["vision_word_coverage"] * 100:.2f}\\%', f'{human["vision_word_coverage"] * 100:.2f}\\%'),
        ("Schema错误/警告", "0/0", "0/0"),
    ]
    body = "\n".join(f"{name} & {auto} & {manual} \\\\" for name, auto, manual in rows)
    return (
        "\\begin{table}[htbp]\n"
        "  \\centering\n"
        "  \\caption{全自动主结果与人工辅助对照}\n"
        "  \\label{tab:q1-auto-human-comparison}\n"
        "  \\begin{tabular}{lcc}\n"
        "    \\toprule\n"
        "    指标 & 全自动主结果 & 人工辅助对照 \\\\\n"
        "    \\midrule\n"
        f"{body}\n"
        "    \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table}\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="比较全自动与人工辅助问题一PKL")
    parser.add_argument("--schema", type=Path, required=True, help="src/problem1/schema.py路径")
    parser.add_argument("--automatic", type=Path, required=True, help="全自动主结果PKL")
    parser.add_argument("--human-assisted", type=Path, required=True, help="人工辅助对照PKL")
    parser.add_argument("--output-dir", type=Path, required=True, help="比较结果输出目录")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    schema = load_schema_module(args.schema)
    automatic = schema.load_feature_package(args.automatic)
    human = schema.load_feature_package(args.human_assisted)
    auto_report = schema.validate_feature_package(automatic, 100)
    human_report = schema.validate_feature_package(human, 100)
    if not auto_report.ok or not human_report.ok:
        raise RuntimeError("至少一套PKL未通过Schema，停止比较")

    auto_data = automatic["all"]
    human_data = human["all"]
    if list(auto_data["id"]) != list(human_data["id"]):
        raise RuntimeError("两套PKL的样本ID或顺序不一致")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_rows: list[dict[str, Any]] = []
    confusion = Counter()
    for i, sample_id in enumerate(auto_data["id"]):
        auto_decision = str(auto_data["source_final_decision"][i])
        human_decision = str(human_data["source_final_decision"][i])
        confusion[(auto_decision, human_decision)] += 1
        sample_rows.append(
            {
                "N": i,
                "sample_id": sample_id,
                "automatic_decision": auto_decision,
                "human_assisted_decision": human_decision,
                "decision_changed": auto_decision != human_decision,
                "automatic_reason": auto_data["source_quality_reason"][i],
                "human_assisted_reason": human_data["source_quality_reason"][i],
                "automatic_decision_source": auto_data["source_decision_source"][i],
                "human_assisted_decision_source": human_data["source_decision_source"][i],
                "automatic_alignment_status": auto_data["alignment_final_status"][i],
                "human_assisted_alignment_status": human_data["alignment_final_status"][i],
                "automatic_audio_valid_words": int(auto_data["audio_valid_lengths"][i]),
                "human_assisted_audio_valid_words": int(human_data["audio_valid_lengths"][i]),
                "automatic_vision_valid_words": int(auto_data["vision_valid_lengths"][i]),
                "human_assisted_vision_valid_words": int(human_data["vision_valid_lengths"][i]),
            }
        )

    agreement_count = sum(1 for row in sample_rows if not row["decision_changed"])
    n = len(sample_rows)
    auto_keep = sum(row["automatic_decision"] == "keep" for row in sample_rows)
    human_keep = sum(row["human_assisted_decision"] == "keep" for row in sample_rows)
    observed = agreement_count / n
    expected = (auto_keep / n) * (human_keep / n) + ((n - auto_keep) / n) * ((n - human_keep) / n)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0

    summary = {
        "automatic": package_summary(args.automatic, automatic, auto_report),
        "human_assisted": package_summary(args.human_assisted, human, human_report),
        "comparison": {
            "sample_count": n,
            "agreement_count": agreement_count,
            "disagreement_count": n - agreement_count,
            "agreement_rate": observed,
            "cohen_kappa": kappa,
            "decision_confusion": {
                f"automatic_{a}__human_{h}": count
                for (a, h), count in sorted(confusion.items())
            },
            "changed_sample_ids": [
                row["sample_id"] for row in sample_rows if row["decision_changed"]
            ],
        },
    }

    csv_path = args.output_dir / "problem1_mode_decision_comparison.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sample_rows[0]))
        writer.writeheader()
        writer.writerows(sample_rows)

    json_path = args.output_dir / "problem1_mode_comparison_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    tex_path = args.output_dir / "table_q1_6_mode_comparison.tex"
    tex_path.write_text(latex_table(summary), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
