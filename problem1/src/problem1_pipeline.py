"""问题一统一命令入口。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from problem1.config import (
    ConfigurationError,
    PipelineConfig,
    load_pipeline_config,
    validate_project_inputs,
)
from problem1.manifest import ManifestResult, build_source_manifest_from_config
from problem1.review import (
    SOURCE_DECISIONS,
    SOURCE_REVIEW_FIELDS,
    ReviewDataError,
    read_review_csv,
)
from problem1.runner import GROUPS, STAGE_NAMES, StageExecutionError, run_pipeline


def _sample_id(row: Mapping[str, Any]) -> str:
    video_id = str(row.get("video_id", "")).strip()
    clip_id = str(row.get("clip_id", "")).strip()
    if not video_id or not clip_id:
        raise ReviewDataError("自动筛选清单存在空video_id或clip_id")
    return f"{video_id}$_${clip_id}"


def _config_with_review_mode(
    config: PipelineConfig, review_mode: str
) -> PipelineConfig:
    """复制统一配置，并覆盖质量筛选的人工复核模式。"""
    values = config.to_dict()
    values["review"]["default_mode"] = review_mode
    return PipelineConfig(
        project_root=config.project_root,
        values=values,
        public_config_path=config.public_config_path,
        local_config_path=config.local_config_path,
    )


def _automatic_config(config: PipelineConfig) -> PipelineConfig:
    """复制统一配置，并强制全部质量阶段只使用自动规则。"""
    return _config_with_review_mode(config, "automatic")


def _load_preserved_source_reviews(config: PipelineConfig) -> dict[str, dict[str, str]]:
    """读取旧总表和两张分流表，优先保留已经填写的人工结论。"""
    paths = [
        config.project_path("review", "source_review_csv"),
        config.project_path("review", "source_auto_pass_csv"),
        config.project_path("review", "source_auto_fail_csv"),
    ]
    preserved: dict[str, dict[str, str]] = {}
    for path in paths:
        rows = read_review_csv(
            path, allowed_decisions=SOURCE_DECISIONS, missing_ok=True
        )
        for sample_id, row in rows.items():
            decision = row.get("human_decision", "").strip()
            if sample_id not in preserved or decision:
                preserved[sample_id] = row
    return preserved


def _write_split_review_table(
    path: Path,
    rows: list[Mapping[str, Any]],
    *,
    automatic_decision: str,
    preserved: Mapping[str, Mapping[str, str]],
) -> int:
    """写自动通过或不通过表，同时保留原有人工列。"""
    records: list[dict[str, str]] = []
    for row in rows:
        if row["source_auto_decision"] != automatic_decision:
            continue
        sample_id = _sample_id(row)
        previous = preserved.get(sample_id, {})
        records.append(
            {
                "video_id": str(row["video_id"]),
                "clip_id": str(row["clip_id"]),
                "human_decision": str(previous.get("human_decision", "")).strip(),
                "human_reason": str(previous.get("human_reason", "")).strip(),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOURCE_REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return len(records)


def _merge_split_review_tables(config: PipelineConfig) -> int:
    """把两张人工表合并成后续质量模块的标准输入。"""
    combined: dict[str, dict[str, str]] = {}
    for key in ("source_auto_pass_csv", "source_auto_fail_csv"):
        path = config.project_path("review", key)
        rows = read_review_csv(path, allowed_decisions=SOURCE_DECISIONS)
        duplicate = set(combined) & set(rows)
        if duplicate:
            raise ReviewDataError(f"自动分流表存在重复样本：{sorted(duplicate)[:3]}")
        combined.update(rows)

    output = config.project_path("review", "source_review_csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOURCE_REVIEW_FIELDS)
        writer.writeheader()
        for row in combined.values():
            writer.writerow({name: row.get(name, "") for name in SOURCE_REVIEW_FIELDS})
    return sum(bool(row.get("human_decision", "").strip()) for row in combined.values())


def prepare_source_review_checkpoint(
    config: PipelineConfig,
) -> tuple[bool, ManifestResult, dict[str, int]]:
    """生成两张分流表；自动结果未变化时第二次运行才越过检查点。"""
    pass_path = config.project_path("review", "source_auto_pass_csv")
    fail_path = config.project_path("review", "source_auto_fail_csv")
    preserved = _load_preserved_source_reviews(config)
    automatic = build_source_manifest_from_config(_automatic_config(config))
    fingerprint_input = [
        {
            "video_id": row["video_id"],
            "clip_id": row["clip_id"],
            "decision": row["source_auto_decision"],
            "reason": row["source_auto_reason"],
        }
        for row in automatic.rows
    ]
    fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_input, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    checkpoint_path = config.output_path("review_checkpoint_json")
    previous_fingerprint = ""
    if checkpoint_path.exists():
        try:
            previous = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            previous_fingerprint = str(previous.get("automatic_fingerprint", ""))
        except (OSError, json.JSONDecodeError, AttributeError):
            previous_fingerprint = ""
    checkpoint_existed = (
        pass_path.exists()
        and fail_path.exists()
        and previous_fingerprint == fingerprint
    )
    pass_count = _write_split_review_table(
        pass_path,
        automatic.rows,
        automatic_decision="keep",
        preserved=preserved,
    )
    fail_count = _write_split_review_table(
        fail_path,
        automatic.rows,
        automatic_decision="exclude",
        preserved=preserved,
    )
    reviewed_count = _merge_split_review_tables(config)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        json.dumps(
            {
                "format_version": "1.0",
                "automatic_fingerprint": fingerprint,
                "sample_count": len(automatic.rows),
                "automatic_pass_count": pass_count,
                "automatic_fail_count": fail_count,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return checkpoint_existed, automatic, {
        "automatic_pass_count": pass_count,
        "automatic_fail_count": fail_count,
        "human_decision_count": reviewed_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="问题一多模态数据统一处理程序")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/problem1.yaml"),
        help="公共配置文件，默认configs/problem1.yaml",
    )
    parser.add_argument("--local-config", type=Path, help="本机工具路径配置")
    parser.add_argument(
        "--test",
        action="store_true",
        help="运行全部单元测试后退出，不执行数据处理",
    )
    parser.add_argument(
        "--stage",
        choices=(*STAGE_NAMES, *GROUPS),
        default="all",
        help=(
            "指定一个阶段；preprocess运行自动检测并生成两张人工表；"
            "all首次运行到人工检查点停止，再次运行后继续完整流程"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("automatic", "human-assisted"),
        default="automatic",
        help=(
            "automatic为不依赖人工文件的主流程；human-assisted为带可选人工"
            "检查点的对比流程"
        ),
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="仅用于支持该选项的单个特征提取阶段",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只显示计划执行的阶段和命令，不运行程序",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    if args.test:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-p",
                "test_*.py",
                "-v",
            ],
            cwd=project_root,
            check=False,
        )
        return completed.returncode

    config_path = args.config
    if not config_path.is_absolute():
        config_path = project_root / config_path
    local_config = args.local_config
    if local_config is None:
        default_local = project_root / "configs" / "problem1.local.yaml"
        local_config = default_local if default_local.exists() else None
    elif not local_config.is_absolute():
        local_config = project_root / local_config
    config = load_pipeline_config(
        config_path,
        local_config,
        project_root=project_root,
    )
    config = _config_with_review_mode(
        config,
        "automatic" if args.mode == "automatic" else "optional",
    )
    try:
        if not args.dry_run:
            validate_project_inputs(config)
        if (
            args.mode == "automatic"
            or args.dry_run
            or args.stage not in {"preprocess", "all"}
        ):
            results = run_pipeline(
                config,
                selection=args.stage,
                project_root=project_root,
                smoke_test=args.smoke_test,
                dry_run=args.dry_run,
            )
            output = {
                "mode": args.mode,
                "selection": args.stage,
                "status": "planned" if args.dry_run else "completed",
                "stages": [item.to_dict() for item in results],
            }
        else:
            detection = run_pipeline(
                config,
                selection="detect",
                project_root=project_root,
            )
            existed, automatic, checkpoint = prepare_source_review_checkpoint(config)
            output = {
                "mode": args.mode,
                "selection": args.stage,
                "automatic_source": automatic.summary,
                "review_checkpoint": checkpoint,
                "stages": [item.to_dict() for item in detection],
            }
            if args.stage == "preprocess" or not existed:
                output["status"] = "awaiting_optional_human_review"
            else:
                remaining = run_pipeline(
                    config,
                    selection="process",
                    project_root=project_root,
                )
                output["status"] = "completed"
                output["stages"].extend(item.to_dict() for item in remaining)
    except (ConfigurationError, StageExecutionError, ReviewDataError) as exc:
        print(f"统一流程执行失败：{exc}")
        return 2
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
