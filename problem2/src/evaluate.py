"""阶段 2 评测入口：clean/masked × valid/test 四组四项指标 + leaderboard。

用法（在 ``problem2/`` 下、conda ``multimodal`` 环境）::

    python -m src.evaluate --config configs/default.yaml --run-name f0                      # 默认 static
    python -m src.evaluate --config configs/default.yaml --run-name f0 --mask-source online

产物：

============================  =====================================================
``outputs/<run>/valid_metrics.json``  valid 两组（clean / masked）全量指标
``outputs/<run>/test_metrics.json``   test 两组（clean / masked）全量指标
``outputs/<run>/predictions.csv``     四组逐样本预测（raw / clip / 类别 / 标签）
``outputs/<run>/logs/evaluate.log``   评测日志
``results/leaderboard.csv``           追加（同 ``exp_name+split+view`` 则原位覆盖）
============================  =====================================================

口径（方案设计.md §5.3）：
- 回归指标用 **evaluation-clipped** 预测（clip 到 [-3,3]），分类指标用分类头 argmax；
- 四项指标全部由 ``problem3/src/metrics.py``（``compute_all``）计算，禁止另写；
- **掩码来源由 ``--mask-source`` 指定**（默认 ``static``）：
  ``static`` = 冻结 benchmark（``随机掩码后的数据集/aligned_50_static_shared_mask.pkl`` +
  ``static_shared_mask_records.csv`` 重建的 ``q`` 真值，跨模型完全一致的评测集）；
  ``online`` = 固定在线掩码（``mask_prob=1.0`` + 固定 ``EVAL_MASK_EPOCH``），保留用于对照。
  两者的差别是**协议级**的：在线协议含整模态缺失分支（``r=1, s=0``，``q`` 覆盖整个
  ``[0, L_hat)``），在 ``K=3`` 时会把三个模态同时整段置零；该分支由 ``mask.p_lomo`` 控制，
  **主协议已置 0**（题面只要求"部分连续时段不可用"，整模态缺失降级为 §6.4 的单独 stress
  test），故当前 online 口径不产生三模态全空；旧 F0（``outputs/f0``）的 ``p_lomo=0.05`` 口径
  含 12 条三模态全空样本，仅作历史对照；
  static 协议的区间恒为共享区间 ``[s, s+L) ⊆ [0, L_shared)`` 且 ``r ≤ r_max``，
  不产生三模态同时全空。clean 视图两组共用（``mask_prob=0.0``，不含任何人工遮蔽）；
- 实际使用的来源与 ``q`` 指纹（``md5(q.tobytes())`` 前 8 位）写入日志与 metrics JSON。
- 额外报告 ``Agreement``（回归–分类一致率）与 ``S_val``（四项归一化联合分数，仅 valid）。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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

try:  # python -m src.evaluate
    from .config import load_config
    from .dataset import (MissingDataset, StaticBenchmarkDatasetWithClean, build_train_stats,
                          collate_missing)
    from .models.model import MRNet, MRNetConfig
    from .train import EVAL_MASK_EPOCH, METRIC_KEYS, joint_score, run_epoch
except ImportError:  # python src/evaluate.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.config import load_config
    from src.dataset import (MissingDataset, StaticBenchmarkDatasetWithClean, build_train_stats,
                             collate_missing)
    from src.models.model import MRNet, MRNetConfig
    from src.train import EVAL_MASK_EPOCH, METRIC_KEYS, joint_score, run_epoch

ROOT = Path(__file__).resolve().parents[1]          # problem2/
PROJECT_ROOT = ROOT.parent
for _p in (str(PROJECT_ROOT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from problem3.src.utils import get_logger, set_seed  # noqa: E402

LEADERBOARD_FIELDS = ["exp_name", "split", "view", "n", "epoch", "seed",
                      "MAE", "Corr", "Acc3", "F1_macro",
                      "MSE", "F1_weighted", "Acc2", "F1_2",
                      "Agreement", "S_val", "corr_nan", "raw_absmax"]


def upsert_leaderboard(lb_path: Path, rows: list[dict], logger) -> None:
    """按 ``(exp_name, split, view)`` 原位覆盖写入 leaderboard（重跑不膨胀）。"""
    keys = {(r["exp_name"], r["split"], r["view"]) for r in rows}
    old: list[dict] = []
    if lb_path.exists():
        with open(lb_path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if (r.get("exp_name"), r.get("split"), r.get("view")) in keys:
                    continue
                old.append({k: r.get(k, "") for k in LEADERBOARD_FIELDS})
    lb_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lb_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LEADERBOARD_FIELDS)
        w.writeheader()
        w.writerows(old + rows)
    logger.info("leaderboard 已更新: %s（%d 行，其中本次 %d 行）",
                lb_path, len(old) + len(rows), len(rows))


def build_eval_dataset(cfg, split: str, view: str, stats: dict, mask_source: str):
    """构造某 (split, view) 的评测数据集。``view ∈ {clean, masked}``。

    ``clean`` 视图与 ``mask_source`` 无关（``mask_prob=0.0``，``q≡0``）。
    ``masked`` 视图按 ``mask_source`` 分两路：

    - ``static``：``StaticBenchmarkDatasetWithClean``（冻结 benchmark pkl + records.csv 真值 q）；
    - ``online``：``MissingDataset(mask_prob=1.0)`` + ``set_epoch(EVAL_MASK_EPOCH)``
      （固定在线增广，同一 ``(seed, epoch, index)`` 派生同一 ``q``；整模态缺失分支由
      ``mask.p_lomo`` 控制，主协议为 0）。
    """
    if view == "clean":
        return MissingDataset(cfg.data.pkl_path, split, stats, cfg=cfg.mask, seed=cfg.seed,
                              mask_prob=0.0, standardize_text=cfg.normalize.standardize_text)
    if mask_source == "static":
        return StaticBenchmarkDatasetWithClean(
            cfg.data.static_mask_pkl, cfg.data.pkl_path, cfg.data.static_mask_csv, split, stats,
            cfg=cfg.mask, standardize_text=cfg.normalize.standardize_text, verify=True)
    ds = MissingDataset(cfg.data.pkl_path, split, stats, cfg=cfg.mask, seed=cfg.seed,
                        mask_prob=1.0, standardize_text=cfg.normalize.standardize_text)
    ds.set_epoch(EVAL_MASK_EPOCH)
    return ds


def mask_fingerprint(ds, t_len: int) -> dict:
    """``md5(q.tobytes())[:8]`` + 每模态命中位置数（``q`` 取自 dataset **实际返回**的 ``q``）。

    逐样本调用 ``ds[i]["q"]``，因此指纹覆盖真实评测路径上的掩码（在线掩码与访问顺序无关，
    每样本由 ``(seed, epoch, i)`` 决定，故可安全地先行采样）。
    """
    qs = [np.asarray(ds[i]["q"], dtype=bool) for i in range(len(ds))]
    q = np.stack(qs) if qs else np.zeros((0, 3, int(t_len)), dtype=bool)
    return {"q_md5": hashlib.md5(q.tobytes()).hexdigest()[:8],
            "q_pos": [int(q[:, i].sum()) for i in range(q.shape[1])] if q.shape[0] else [0, 0, 0],
            "q_n": int(q.shape[0])}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Problem 2 Stage 2: evaluate MR-Net")
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--run-name", default="f0", help="产物目录名（outputs/<run_name>/）")
    p.add_argument("--checkpoint", default=None, help="默认 outputs/<run_name>/checkpoints/best.pt")
    p.add_argument("--exp-name", default=None, help="leaderboard 中的实验名（默认等于 run-name）")
    p.add_argument("--splits", default="valid,test", help="逗号分隔，可选 valid/test")
    p.add_argument("--mask-source", default="static", choices=("static", "online"),
                   help="masked 视图的掩码来源：static=冻结 benchmark 的 records.csv 真值 q（默认）；"
                        "online=固定在线增广（mask_prob=1.0 + EVAL_MASK_EPOCH，整模态缺失分支由 "
                        "mask.p_lomo 控制，主协议为 0）")
    p.add_argument("--dump-arrays", action="store_true",
                   help="额外写 <run>/arrays_<split>_<view>.npy（float64，列顺序 pred_raw, pred_clip, "
                        "label, cls_label, logits[0..2], safeguard, w[0..2]），供确定性逐位比对")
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
    ckpt_path = Path(args.checkpoint) if args.checkpoint \
        else run_dir / "checkpoints" / "best.pt"
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    logger = get_logger("evaluate", str(run_dir / "logs" / "evaluate.log"))
    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = dict(ckpt["model_config"])
    mc["modalities"] = tuple(mc.get("modalities", ("text", "audio", "vision")))
    model_cfg = MRNetConfig(**mc)
    model = MRNet(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    logger.info("checkpoint=%s (epoch %s, S_val^masked=%.5f, valid_masked MAE=%.4f)",
                ckpt_path, ckpt["epoch"], ckpt.get("s_val_masked", float("nan")),
                ckpt["valid_metrics"]["MAE"])
    logger.info("模型口径：d=%d h=%d enc=%d cross=%d fusion_query=%s cross=%s | device=%s",
                model_cfg.d_model, model_cfg.nhead, model_cfg.enc_layers, model_cfg.cross_layers,
                model_cfg.use_fusion_query, model_cfg.use_cross, device)

    stats = build_train_stats(cfg.data.pkl_path, cfg.data.stats_split, cfg.normalize.std_eps)
    loader_kw = dict(batch_size=int(cfg.train.batch_size), num_workers=int(cfg.train.num_workers),
                     pin_memory=True, collate_fn=collate_missing)
    exp_name = args.exp_name or args.run_name
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    mask_source = str(args.mask_source)
    logger.info("masked 视图掩码来源 mask_source=%s（%s）", mask_source,
                "冻结 benchmark 的 records.csv 真值 q，默认口径" if mask_source == "static"
                else "固定在线增广 mask_prob=1.0 + EVAL_MASK_EPOCH（对照口径，"
                     f"p_lomo={cfg.mask.p_lomo}）")
    out: dict[str, dict] = {}
    lb_rows: list[dict] = []
    pred_rows: list[dict] = []
    for split in splits:
        fp = {}
        if mask_source == "online":
            fp = mask_fingerprint(build_eval_dataset(cfg, split, "masked", stats, mask_source),
                                  int(cfg.mask.t_len))
            logger.info("[%s] masked q 指纹 %s | q 命中位置数 text/audio/vision=%s",
                        split, fp["q_md5"], fp["q_pos"])
        for view in ("clean", "masked"):
            ds = build_eval_dataset(cfg, split, view, stats, mask_source)
            if view == "masked" and mask_source == "static":
                fp = mask_fingerprint(ds, int(ds.t_len))
                logger.info("[%s] masked q 指纹 %s（static records 真值）| "
                            "q 命中位置数 text/audio/vision=%s",
                            split, fp["q_md5"], fp["q_pos"])
            ld = DataLoader(ds, shuffle=False, **loader_kw)
            metrics = run_epoch(model, ld, None, cfg, device, train=False)
            arrays = metrics.pop("arrays")
            s_val, corr_nan = joint_score(metrics)
            # 全精度预测指纹（列序见 --dump-arrays 帮助文本）：用于跨 run 的确定性逐位比对
            pred_mat = np.column_stack([
                np.asarray(arrays["pred_raw"], dtype=np.float64),
                np.asarray(arrays["pred_clip"], dtype=np.float64),
                np.asarray(arrays["label"], dtype=np.float64),
                np.asarray(arrays["cls_label"], dtype=np.float64),
                np.asarray(arrays["logits"], dtype=np.float64),
                np.asarray(arrays["safeguard"], dtype=np.float64).reshape(-1, 1),
                np.asarray(arrays["w"], dtype=np.float64),
            ])
            pred_md5 = hashlib.md5(pred_mat.tobytes()).hexdigest()
            if args.dump_arrays:
                np.save(run_dir / f"arrays_{split}_{view}.npy", pred_mat)
                logger.info("[%s/%s] arrays 已写出 (shape=%s, float64) pred_md5=%s",
                            split, view, pred_mat.shape, pred_md5)
            view_source = mask_source if view == "masked" else "none(clean)"
            view_qmd5 = fp.get("q_md5", "-") if view == "masked" else "clean"
            logger.info("%s/%s (n=%d, mask_source=%s, q_md5=%s) | "
                        "主口径 MAE %.4f Corr %.4f Acc3 %.4f F1_macro %.4f | "
                        "附注 MSE %.4f F1_weighted %.4f Acc2 %.4f F1_2 %.4f | Agreement %.4f%s",
                        split, view, len(arrays["label"]),
                        view_source, view_qmd5,
                        metrics["MAE"], metrics["Corr"],
                        metrics["Acc3"], metrics["F1_macro"], metrics["MSE"],
                        metrics["F1_weighted"], metrics["Acc2"], metrics["F1_2"],
                        metrics["Agreement"], " (Corr=NaN→0 用于 S_val)" if corr_nan else "")
            logger.info("          loss %.4f（reg %.4f / cls %.4f / rec %.4f）| raw |pred|max %.4f "
                        "| 三模态全缺失 %d | all-missing 模态和 %d",
                        metrics["loss"], metrics["loss_reg"], metrics["loss_cls"],
                        metrics["loss_rec"], metrics["raw_absmax"],
                        metrics["n_all_modalities_missing"],
                        metrics["n_all_missing_text"] + metrics["n_all_missing_audio"]
                        + metrics["n_all_missing_vision"])
            rec = {"n": int(len(arrays["label"])), "epoch": int(ckpt["epoch"]),
                   "mask_source": view_source,
                   "q_md5": view_qmd5,
                   "q_pos": fp.get("q_pos", [0, 0, 0]) if view == "masked" else [0, 0, 0],
                   "pred_md5": pred_md5,
                   "S_val": round(s_val, 6), "corr_nan": bool(corr_nan),
                   "raw_absmax": round(float(metrics["raw_absmax"]), 6),
                   "n_all_missing_text": metrics["n_all_missing_text"],
                   "n_all_missing_audio": metrics["n_all_missing_audio"],
                   "n_all_missing_vision": metrics["n_all_missing_vision"],
                   "n_all_modalities_missing": metrics["n_all_modalities_missing"],
                   "loss": round(float(metrics["loss"]), 6),
                   "loss_reg": round(float(metrics["loss_reg"]), 6),
                   "loss_cls": round(float(metrics["loss_cls"]), 6),
                   "loss_rec": round(float(metrics["loss_rec"]), 6),
                   "Agreement": round(float(metrics["Agreement"]), 6)}
            rec.update({k: round(float(metrics[k]), 6) for k in METRIC_KEYS})
            out[f"{split}/{view}"] = rec

            for i, sid in enumerate(arrays["ids"]):
                pred_rows.append({
                    "split": split, "view": view, "id": sid,
                    "regression_raw": round(float(arrays["pred_raw"][i]), 4),
                    "regression_prediction": round(float(arrays["pred_clip"][i]), 4),
                    "classification_prediction": int(np.argmax(arrays["logits"][i])),
                    "regression_label": float(arrays["label"][i]),
                    "classification_label": int(arrays["cls_label"][i]),
                    "safeguard": int(bool(arrays["safeguard"][i])),
                    "w_text": round(float(arrays["w"][i, 0]), 4),
                    "w_audio": round(float(arrays["w"][i, 1]), 4),
                    "w_vision": round(float(arrays["w"][i, 2]), 4),
                })
            lb_rows.append({
                "exp_name": exp_name, "split": split, "view": view, "n": rec["n"],
                "epoch": rec["epoch"], "seed": cfg.seed,
                **{k: rec[k] for k in METRIC_KEYS},
                "Agreement": rec["Agreement"], "S_val": rec["S_val"],
                "corr_nan": rec["corr_nan"], "raw_absmax": rec["raw_absmax"],
            })
            with open(run_dir / f"{split}_metrics.json", "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=2)

    with open(run_dir / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
        w.writeheader()
        w.writerows(pred_rows)
    logger.info("predictions.csv 写出 %d 行（%s）", len(pred_rows), run_dir / "predictions.csv")
    upsert_leaderboard(ROOT / "results" / "leaderboard.csv", lb_rows, logger)
    logger.info("评测完成")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
