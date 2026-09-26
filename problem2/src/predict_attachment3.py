"""附件 3（官方局部缺失专项测试集，30 条无标签）全量推理与提交 CSV。

用法（在 ``problem2/`` 下、conda ``multimodal`` 环境）::

    python -m src.predict_attachment3 --config configs/default.yaml --run-name f0

前置：先用 **scholarflow** 环境跑 :mod:`src.precompute_attachment3_text`，把附件 3 的
``text_bert`` 用**阶段 0 已验证配方**重算为 ``data/cache_attachment3/text.npy``
（``(30,50,768) float32``）。本脚本**不 import transformers**（multimodal 环境未安装）。

产物：

=========================================  ==========================================
``results/problem2_attachment3_predictions.csv``  提交 CSV：id / classification_prediction
                                           / regression_prediction（强度 clip 到 [-3,3]）
``outputs/<run>/attachment3_predictions_detailed.csv``  附路由权重 w 与 raw 强度的明细
``outputs/<run>/attachment3_stats.json``   all-missing 计数、类别/强度分布
=========================================  ==========================================

口径（方案设计.md §4.5）：
- 附件 3 **不得**再施加任何脚本掩码：缺失只由 ``Attachment3Dataset`` 的零游程推断给出
  （``L_min=2`` 主口径，文本取 ``attention_mask``）；
- 文本特征由 BERT 缓存提供（ROUTE_A），在 ``a_text=0`` 的位置强制置 0，与训练侧
  ``normalize_with_avail`` 的第 (5) 步一致；
- 情感强度输出 clip 到 ``[-3,3]``；极性取分类头 argmax（0=Negative / 1=Neutral / 2=Positive，
  与赛题标签约定一致）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

try:  # Windows 上 Git Bash 管道默认用 GBK 编码，中文输出会乱码；强制 UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

try:  # python -m src.predict_attachment3
    from .config import load_config
    from .dataset import Attachment3Dataset, build_train_stats
    from .models.model import MRNet, MRNetConfig, clip_predictions
except ImportError:  # python src/predict_attachment3.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.config import load_config
    from src.dataset import Attachment3Dataset, build_train_stats
    from src.models.model import MRNet, MRNetConfig, clip_predictions

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
for _p in (str(PROJECT_ROOT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from problem3.src.utils import get_logger, set_seed  # noqa: E402

MODALITIES = ("text", "audio", "vision")
CLS_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}
DEFAULT_CACHE = ROOT / "data" / "cache_attachment3"


def load_text_cache(cache_dir: Path, ids: list[str], logger) -> np.ndarray:
    """读 ``{text.npy, ids.json}`` 缓存并校验与 Attachment3Dataset 的 id 顺序一致。"""
    text_path, ids_path = cache_dir / "text.npy", cache_dir / "ids.json"
    if not text_path.exists() or not ids_path.exists():
        raise FileNotFoundError(
            f"缺少附件3文本缓存 {text_path} / {ids_path}；请先用 scholarflow 环境运行\n"
            f"  /d/Anaconda3/envs/scholarflow/python.exe -m src.precompute_attachment3_text")
    text = np.load(text_path)
    with open(ids_path, encoding="utf-8") as fh:
        cached_ids = [str(x) for x in json.load(fh)]
    if cached_ids != list(ids):
        raise AssertionError(f"缓存 id 顺序与数据不一致：cache={cached_ids[:3]}... "
                             f"data={list(ids)[:3]}...（共 {len(cached_ids)} vs {len(ids)}）")
    if text.shape != (len(ids), 50, 768):
        raise AssertionError(f"缓存 text 形状应为 {(len(ids), 50, 768)}，实际 {text.shape}")
    logger.info("文本缓存 %s：shape=%s dtype=%s（阶段 0 ROUTE_A 配方，last_hidden_state）",
                text_path, tuple(text.shape), text.dtype)
    return np.asarray(text, dtype=np.float32)


def batch_tensors(items: list[dict], text: np.ndarray) -> dict:
    """把一批 Attachment3Dataset 样本组装成模型输入（文本来自缓存并按 a_text 置零）。"""
    xs = {m: [] for m in MODALITIES}
    a, support, bids = [], [], []
    for it in items:
        a_i = np.asarray(it["a"], dtype=bool)                 # (3,50)
        text_i = np.array(text[int(it["index"])], dtype=np.float32)
        text_i[~a_i[0]] = 0.0                                  # 第 (5) 步：不可用位置置 0
        xs["text"].append(text_i)
        xs["audio"].append(np.asarray(it["masked_x"]["audio"], dtype=np.float32))
        xs["vision"].append(np.asarray(it["masked_x"]["vision"], dtype=np.float32))
        a.append(a_i)
        support.append(np.asarray(it["support"], dtype=bool))
        bids.append(str(it["id"]))
    return {
        "x": {m: torch.from_numpy(np.stack(xs[m])).float() for m in MODALITIES},
        "a": torch.from_numpy(np.stack(a)),
        "support": torch.from_numpy(np.stack(support)),
        "ids": bids,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Problem 2 Stage 2: attachment-3 inference")
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--run-name", default="f0")
    p.add_argument("--checkpoint", default=None,
                   help="默认 outputs/<run_name>/checkpoints/best.pt")
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    p.add_argument("--out-csv", default=str(ROOT / "results" / "problem2_attachment3_predictions.csv"))
    p.add_argument("--device", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (Path.cwd() / cfg_path) if cfg_path.exists() else (ROOT / cfg_path)
    os.chdir(ROOT)
    cfg = load_config(cfg_path.resolve())
    set_seed(cfg.seed)
    run_dir = ROOT / "outputs" / args.run_name
    ckpt_path = Path(args.checkpoint) if args.checkpoint else \
        run_dir / "checkpoints" / "best.pt"
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    logger = get_logger("predict_attachment3", str(run_dir / "logs" / "predict_attachment3.log"))
    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = dict(ckpt["model_config"])
    mc["modalities"] = tuple(mc.get("modalities", MODALITIES))
    model = MRNet(MRNetConfig(**mc)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    logger.info("checkpoint=%s (epoch %s)", ckpt_path, ckpt["epoch"])

    stats = build_train_stats(cfg.data.pkl_path, cfg.data.stats_split, cfg.normalize.std_eps)
    ds = Attachment3Dataset(cfg.data.attachment3_dir, stats, cfg=cfg.mask, l_min=cfg.mask.l_min,
                            standardize_text=cfg.normalize.standardize_text)
    text = load_text_cache(Path(args.cache_dir), ds.ids, logger)
    logger.info("附件3 样本 %d 条，L_min=%d，device=%s", len(ds), cfg.mask.l_min, device)

    rows: list[dict] = []
    with torch.no_grad():
        for start in range(0, len(ds), int(cfg.train.batch_size)):
            items = [ds[i] for i in range(start, min(len(ds), start + int(cfg.train.batch_size)))]
            b = batch_tensors(items, text)
            fwd = model({m: t.to(device) for m, t in b["x"].items()},
                        b["a"].to(device), b["support"].to(device), compute_recon=False)
            raw = fwd["pred"].float().cpu().numpy()
            pred = clip_predictions(raw)
            logits = fwd["cls_logits"].float().cpu().numpy()
            w = fwd["w"].float().cpu().numpy()
            safe = (~fwd["safeguard"]).cpu().numpy().astype(bool)
            am = fwd["all_missing"].cpu().numpy().astype(bool)
            for j, sid in enumerate(b["ids"]):
                cls_idx = int(np.argmax(logits[j]))
                rows.append({
                    "id": sid,
                    "classification_prediction": cls_idx,
                    "regression_prediction": round(float(pred[j]), 4),
                    "_raw": round(float(raw[j]), 4),
                    "_cls_name": CLS_NAMES[cls_idx],
                    "_w_text": round(float(w[j, 0]), 4),
                    "_w_audio": round(float(w[j, 1]), 4),
                    "_w_vision": round(float(w[j, 2]), 4),
                    "_safeguard": int(not safe[j]),
                    "_all_missing_text": int(am[j, 0]),
                    "_all_missing_audio": int(am[j, 1]),
                    "_all_missing_vision": int(am[j, 2]),
                    "_l_hat": int(items[j]["l_hat"]),
                    "_l_text": int(items[j]["lengths"]["text"]),
                    "_l_audio": int(items[j]["lengths"]["audio"]),
                    "_l_vision": int(items[j]["lengths"]["vision"]),
                })

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=["id", "classification_prediction",
                                            "regression_prediction"])
        wtr.writeheader()
        for r in rows:
            wtr.writerow({k: r[k] for k in wtr.fieldnames})
    detail_csv = run_dir / "attachment3_predictions_detailed.csv"
    with open(detail_csv, "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    preds = np.asarray([r["regression_prediction"] for r in rows])
    cls = np.asarray([r["classification_prediction"] for r in rows])
    n_all_missing = {m: int(sum(r[f"_all_missing_{m}"] for r in rows)) for m in MODALITIES}
    n_all3 = int(sum(r["_safeguard"] for r in rows))
    cls_counts = {CLS_NAMES[c]: int(np.sum(cls == c)) for c in (0, 1, 2)}
    strength_bins = {
        "[-3,-2)": int(np.sum(preds < -2)), "[-2,-1)": int(np.sum((preds >= -2) & (preds < -1))),
        "[-1,0)": int(np.sum((preds >= -1) & (preds < 0))), "[0,1)": int(np.sum((preds >= 0) & (preds < 1))),
        "[1,2)": int(np.sum((preds >= 1) & (preds < 2))), "[2,3]": int(np.sum(preds >= 2)),
    }
    stats_out = {
        "n_samples": len(rows), "n_unique_ids": len({r['id'] for r in rows}),
        "n_all_missing": n_all_missing,
        "n_all_modalities_missing": n_all3,
        "class_counts": cls_counts,
        "strength_min": float(preds.min()), "strength_max": float(preds.max()),
        "strength_mean": float(preds.mean()), "strength_bins": strength_bins,
        "checkpoint": str(ckpt_path), "checkpoint_epoch": int(ckpt["epoch"]),
        "l_min": int(cfg.mask.l_min), "cache_dir": str(args.cache_dir),
    }
    with open(run_dir / "attachment3_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats_out, fh, ensure_ascii=False, indent=2)

    logger.info("[attachment3] 行数=%d，id 唯一数=%d，CSV=%s", len(rows),
                stats_out["n_unique_ids"], out_csv)
    logger.info("[attachment3] n_all_missing: text=%d, audio=%d, vision=%d；三模态全缺失=%d",
                n_all_missing["text"], n_all_missing["audio"], n_all_missing["vision"], n_all3)
    logger.info("[attachment3] 类别分布: %s", cls_counts)
    logger.info("[attachment3] 强度 min/mean/max = %.4f / %.4f / %.4f，分箱 %s",
                stats_out["strength_min"], stats_out["strength_mean"],
                stats_out["strength_max"], strength_bins)
    logger.info("[attachment3] 明细 %s，统计 %s", detail_csv, run_dir / "attachment3_stats.json")
    print(json.dumps(stats_out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
