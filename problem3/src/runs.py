"""管理训练目录、评测记录和权重配置。"""
import csv
import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path


def _check_name(name: str) -> None:
    if not name.strip() or name in (".", "..") or any(c in name for c in "/\\:"):
        raise ValueError(f"实验名应是单个目录名: {name!r}")


def training_dir(outputs: Path, name: str) -> Path:
    """通过 mkdir 原子创建训练目录，防止并发任务写入同一路径。"""
    _check_name(name)
    path = outputs / name
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"已保留原实验 {path}，请用 --run-name 指定新名称") from exc
    return path


def new_run(outputs: Path, name: str, task: str, checkpoint: Path, cfg) -> Path:
    """创建评测目录，记录权重文件的 SHA-256 和运行配置。"""
    _check_name(name)
    _check_name(task)
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    meta = {"checkpoint": str(checkpoint.resolve()), "sha256": digest.hexdigest(),
            "task": task, "name": name, "config": asdict(cfg)}
    root = outputs / "runs"
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"{name}_{task}_s{cfg.seed}_{digest.hexdigest()[:10]}_"
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    (path / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"本次产物目录 {path}")
    return path


def write_leaderboard(run_dir: Path, rows: list[dict]) -> None:
    """将本次评测结果写入运行目录。"""
    with (run_dir / "leaderboard.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run_id", *rows[0]])
        writer.writeheader()
        for row in rows:
            writer.writerow({"run_id": run_dir.name, **row})


def check_model_config(checkpoint: dict, model_cfg) -> None:
    """检查模型配置。旧权重缺少配置快照时跳过检查。"""
    saved = checkpoint.get("config_snapshot", {}).get("model")
    if saved is None:
        return
    current = asdict(model_cfg)
    for key in current:
        expected, actual = saved[key], current[key]
        if key == "modalities":
            expected, actual = tuple(expected), tuple(actual)
        if expected != actual:
            raise ValueError(f"checkpoint 与配置不一致: model.{key}={expected!r} / {actual!r}")
