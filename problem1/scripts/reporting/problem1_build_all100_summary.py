"""生成问题一全自动主结果的 100 条论文汇总表。

本脚本只读取已经归档的全自动 PKL、同次最终清单/摘要与阶段一审计清单，
不会运行任何特征提取、筛查、对齐或封装步骤。
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


CSV_FIELDS = [
    "N",
    "video_id",
    "clip_id",
    "sample_id",
    "duration_seconds",
    "text_word_count",
    "text_modality_status",
    "audio_modality_status",
    "vision_modality_status",
    "text_feature_dim",
    "audio_feature_dim",
    "vision_feature_dim",
    "alignment_granularity",
    "audio_valid_word_count",
    "vision_valid_word_count",
    "source_material_status",
    "exception_reason",
    "alignment_status",
    "model_usable",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从既有全自动结果生成问题一 100 条论文汇总表"
    )
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--audit-inventory", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--csv-output", type=Path, required=True)
    parser.add_argument("--tex-output", type=Path, required=True)
    return parser.parse_args()


def load_schema_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("problem1_schema_for_paper_table", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 Schema 模块：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_csv_index(path: Path, key_field: str) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    index: dict[str, dict[str, str]] = {}
    for row in rows:
        key = row[key_field]
        if key in index:
            raise RuntimeError(f"{path} 中存在重复键：{key}")
        index[key] = row
    return rows, index


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ValueError(f"无法解释为布尔值：{value!r}")


def modality_status(valid_count: int, total_count: int) -> str:
    if valid_count == total_count:
        return "available"
    if valid_count == 0:
        return "unavailable"
    return "partial"


def format_number(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def translate_status(value: str, mapping: dict[str, str]) -> str:
    if value not in mapping:
        raise RuntimeError(f"未定义的状态值：{value}")
    return mapping[value]


def build_latex(rows: Iterable[dict[str, Any]]) -> str:
    modality_zh = {
        "available": "可用",
        "partial": "局部缺失",
        "unavailable": "不可用",
    }
    source_zh = {"valid": "正常", "invalid_source": "源材料异常"}
    reason_zh = {
        "": "--",
        "audio_text_mismatch": "音频文本不匹配",
        "no_speech": "无语音",
        "language_mismatch": "语言不匹配",
        "media_decode_failed": "媒体解析失败",
    }
    alignment_zh = {
        "aligned": "已对齐",
        "aligned_with_warning": "已对齐（警告）",
        "alignment_failed": "对齐失败",
        "not_applicable": "不适用",
    }

    body_identity: list[str] = []
    body_quality: list[str] = []
    for row in rows:
        modality = r"\makecell[l]{文本：%s\\语音：%s\\视觉：%s}" % (
            translate_status(str(row["text_modality_status"]), modality_zh),
            translate_status(str(row["audio_modality_status"]), modality_zh),
            translate_status(str(row["vision_modality_status"]), modality_zh),
        )
        dimensions = r"\makecell[c]{%s\\%s\\%s}" % (
            row["text_feature_dim"],
            row["audio_feature_dim"],
            row["vision_feature_dim"],
        )
        sample_id = r"\makecell[l]{%s\\%s}" % (
            rf"{{\tiny\texttt{{{latex_escape(row['video_id'])}}}}}",
            rf"{{\tiny\texttt{{\$\_\${latex_escape(row['clip_id'])}}}}}",
        )
        identity_values = [
            row["N"],
            rf"{{\tiny\texttt{{{latex_escape(row['video_id'])}}}}}",
            rf"\texttt{{{latex_escape(row['clip_id'])}}}",
            sample_id,
            rf"{{\tiny {row['duration_seconds']}}}",
            row["text_word_count"],
            modality,
            dimensions,
            "词级",
        ]
        quality_values = [
            row["N"],
            sample_id,
            row["audio_valid_word_count"],
            row["vision_valid_word_count"],
            translate_status(str(row["source_material_status"]), source_zh),
            translate_status(str(row["exception_reason"]), reason_zh),
            translate_status(str(row["alignment_status"]), alignment_zh),
            "是" if as_bool(row["model_usable"]) else "否",
        ]
        body_identity.append(" & ".join(map(str, identity_values)) + r" \\")
        body_quality.append(" & ".join(map(str, quality_values)) + r" \\")

    identity_header = (
        r"\makecell{序号\\N} & \makecell{视频\\ID} & \makecell{片段\\ID} & "
        r"\makecell{联合样本ID} & \makecell{原视频\\时长/s} & \makecell{文本\\词数} & "
        r"\makecell{模态状态} & \makecell{特征维数\\文/语/视} & \makecell{对齐\\粒度} \\"
    )
    quality_header = (
        r"\makecell{序号\\N} & \makecell{联合样本ID} & \makecell{语音有效\\词位} & "
        r"\makecell{视觉有效\\词位} & \makecell{源材料\\状态} & \makecell{异常原因} & "
        r"\makecell{对齐状态} & \makecell{可建模} \\"
    )
    return "\n".join(
        [
            r"\begingroup",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{1.8pt}",
            r"\renewcommand{\arraystretch}{1.12}",
            r"\begin{longtable}{@{}>{\centering\arraybackslash}p{0.040\textwidth}"
            r">{\raggedright\arraybackslash}p{0.140\textwidth}"
            r">{\centering\arraybackslash}p{0.050\textwidth}"
            r">{\raggedright\arraybackslash}p{0.180\textwidth}"
            r">{\raggedright\arraybackslash}p{0.100\textwidth}"
            r">{\raggedright\arraybackslash}p{0.060\textwidth}"
            r">{\raggedright\arraybackslash}p{0.150\textwidth}"
            r">{\centering\arraybackslash}p{0.090\textwidth}"
            r">{\centering\arraybackslash}p{0.070\textwidth}@{}}",
            r"\caption{问题一全自动主结果的100条样本汇总}\label{tab:q1-all100-summary}\\",
            r"\toprule",
            identity_header,
            r"\midrule",
            r"\endfirsthead",
            r"\multicolumn{9}{c}{表\thetable\ （续）}\\",
            r"\toprule",
            identity_header,
            r"\midrule",
            r"\endhead",
            r"\midrule",
            r"\multicolumn{9}{r}{续下页}\\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
            *body_identity,
            r"\end{longtable}",
            r"\begin{longtable}{@{}>{\centering\arraybackslash}p{0.040\textwidth}"
            r">{\raggedright\arraybackslash}p{0.200\textwidth}"
            r">{\centering\arraybackslash}p{0.080\textwidth}"
            r">{\centering\arraybackslash}p{0.080\textwidth}"
            r">{\raggedright\arraybackslash}p{0.120\textwidth}"
            r">{\raggedright\arraybackslash}p{0.160\textwidth}"
            r">{\raggedright\arraybackslash}p{0.140\textwidth}"
            r">{\centering\arraybackslash}p{0.060\textwidth}@{}}",
            r"\multicolumn{8}{c}{\textbf{表\ref{tab:q1-all100-summary}（续）：质量状态与有效词位}}\\",
            r"\toprule",
            quality_header,
            r"\midrule",
            r"\endfirsthead",
            r"\multicolumn{8}{c}{表\ref{tab:q1-all100-summary}（续）：质量状态与有效词位}\\",
            r"\toprule",
            quality_header,
            r"\midrule",
            r"\endhead",
            r"\midrule",
            r"\multicolumn{8}{r}{续下页}\\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
            *body_quality,
            r"\end{longtable}",
            r"\noindent\footnotesize 注：特征维数按文本/语音/视觉顺序列示；“已对齐（警告）”表示对齐成功但触发复核建议，不等同于对齐失败。",
            r"\endgroup",
            "",
        ]
    )


def main() -> int:
    args = parse_args()
    schema = load_schema_module(args.schema)
    package = schema.load_feature_package(args.package)
    report = schema.validate_feature_package(package, 100)
    if not report.ok:
        raise RuntimeError(f"全自动 PKL 未通过 Schema：{report.errors}")

    data = package["all"]
    metadata = package["metadata"]
    package_ids = [str(value) for value in data["id"]]
    if len(package_ids) != 100 or len(set(package_ids)) != 100:
        raise RuntimeError("全自动 PKL 的样本数或 sample_id 唯一性不符合预期")

    inventory_rows, inventory_by_id = read_csv_index(args.inventory, "N")
    inventory_by_sample_id = {
        f"{row['video_id']}$_${row['clip_id']}": row for row in inventory_rows
    }
    if len(inventory_by_sample_id) != len(inventory_rows):
        raise RuntimeError("最终清单中的联合 sample_id 不唯一")
    _, audit_by_id = read_csv_index(args.audit_inventory, "sample_id")
    with args.summary.open("r", encoding="utf-8") as handle:
        archived_summary = json.load(handle)

    if set(package_ids) != set(inventory_by_sample_id) or set(package_ids) != set(audit_by_id):
        raise RuntimeError("PKL、最终清单与审计清单的 sample_id 集合不一致")

    feature_dims = metadata["feature_dims"]
    alignment_level = str(metadata["alignment_level"])
    if alignment_level != "word":
        raise RuntimeError(f"对齐粒度不是 word：{alignment_level}")

    output_rows: list[dict[str, Any]] = []
    for index, sample_id in enumerate(package_ids):
        inventory = inventory_by_sample_id[sample_id]
        audit = audit_by_id[sample_id]
        video_id = str(data["video_id"][index])
        clip_id = str(data["clip_id"][index])
        if video_id != inventory["video_id"] or clip_id != inventory["clip_id"]:
            raise RuntimeError(f"PKL 与最终清单的联合键不一致：{sample_id}")

        word_count = int(data["lengths"][index])
        text_valid = int(data["text_valid_lengths"][index])
        audio_valid = int(data["audio_valid_lengths"][index])
        vision_valid = int(data["vision_valid_lengths"][index])
        duration = float(audit["duration_seconds"])
        package_duration = float(data["duration_seconds"][index])
        if not math.isclose(duration, package_duration, rel_tol=0.0, abs_tol=1e-6):
            raise RuntimeError(f"PKL 与审计清单的时长不一致：{sample_id}")
        if word_count != int(inventory["word_count"]):
            raise RuntimeError(f"PKL 与最终清单的最终词数不一致：{sample_id}")
        if audio_valid != int(inventory["audio_valid_word_count"]):
            raise RuntimeError(f"PKL 与最终清单的音频有效词位不一致：{sample_id}")
        if vision_valid != int(inventory["vision_valid_word_count"]):
            raise RuntimeError(f"PKL 与最终清单的视觉有效词位不一致：{sample_id}")

        output_rows.append(
            {
                "N": index + 1,
                "video_id": video_id,
                "clip_id": clip_id,
                "sample_id": sample_id,
                "duration_seconds": format_number(duration),
                "text_word_count": word_count,
                "text_modality_status": modality_status(text_valid, word_count),
                "audio_modality_status": modality_status(audio_valid, word_count),
                "vision_modality_status": modality_status(vision_valid, word_count),
                "text_feature_dim": int(feature_dims["text"]),
                "audio_feature_dim": int(feature_dims["audio"]),
                "vision_feature_dim": int(feature_dims["vision"]),
                "alignment_granularity": "word-level",
                "audio_valid_word_count": audio_valid,
                "vision_valid_word_count": vision_valid,
                "source_material_status": str(data["source_quality_status"][index]),
                "exception_reason": str(data["source_quality_reason"][index]),
                "alignment_status": str(data["alignment_final_status"][index]),
                "model_usable": as_bool(data["model_usable"][index]),
            }
        )

    derived = {
        "sample_count": len(output_rows),
        "valid_sample_count": sum(row["model_usable"] for row in output_rows),
        "invalid_source_sample_count": sum(
            row["source_material_status"] == "invalid_source" for row in output_rows
        ),
        "total_word_count": sum(row["text_word_count"] for row in output_rows),
        "audio_valid_position_count": sum(
            row["audio_valid_word_count"] for row in output_rows
        ),
        "vision_valid_position_count": sum(
            row["vision_valid_word_count"] for row in output_rows
        ),
    }
    for key, value in derived.items():
        if int(archived_summary[key]) != int(value):
            raise RuntimeError(
                f"逐样本汇总与归档摘要不一致：{key}={value}，摘要={archived_summary[key]}"
            )

    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)

    args.tex_output.parent.mkdir(parents=True, exist_ok=True)
    args.tex_output.write_text(build_latex(output_rows), encoding="utf-8")

    diagnostics = {
        **derived,
        "source_reason_counts": dict(
            sorted(Counter(row["exception_reason"] for row in output_rows if row["exception_reason"]).items())
        ),
        "alignment_status_counts": dict(
            sorted(Counter(row["alignment_status"] for row in output_rows).items())
        ),
        "text_modality_status_counts": dict(
            sorted(Counter(row["text_modality_status"] for row in output_rows).items())
        ),
        "audio_modality_status_counts": dict(
            sorted(Counter(row["audio_modality_status"] for row in output_rows).items())
        ),
        "vision_modality_status_counts": dict(
            sorted(Counter(row["vision_modality_status"] for row in output_rows).items())
        ),
        "duration_seconds": {
            "min": min(float(row["duration_seconds"]) for row in output_rows),
            "max": max(float(row["duration_seconds"]) for row in output_rows),
        },
        "schema_ok": bool(report.ok),
        "schema_error_count": len(report.errors),
        "schema_warning_count": len(report.warnings),
        "csv_output": str(args.csv_output),
        "tex_output": str(args.tex_output),
    }
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
