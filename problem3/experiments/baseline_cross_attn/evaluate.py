"""评测入口：test split 指标计算 + 附件4无标签推理 + leaderboard 追加。

用法（在 problem3/ 目录下，multimodal 环境）：
    python experiments/baseline_cross_attn/evaluate.py \
        --config experiments/baseline_cross_attn/configs/default.yaml \
        [--checkpoint experiments/baseline_cross_attn/outputs/default/checkpoints/best.pt]

产物：
    outputs/<配置名>/test_metrics.json    test split 全量指标
    outputs/<配置名>/predictions.csv      附件4（无标签测试集）逐样本预测
    ../../../results/leaderboard.csv      追加（同 exp_name+seed 则覆盖）一行
"""
import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# 允许以脚本方式运行时找到 src 包（problem3/ 为项目根）
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.dataset import MOSEIDataset, load_unlabeled_sample
from src.metrics import compute_all
from src.utils import get_logger, set_seed

from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet

CLS_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}


def summarize_config(cfg) -> str:
    """配置摘要（写入 leaderboard，便于横向对比）。"""
    m = cfg.model
    mods = "".join(x[0] for x in m.modalities)  # 如 "tav"
    return (f"d{m.d_model}_h{m.nhead}_L{m.enc_layers}_x{m.cross_layers}"
            f"_m{mods}_cross{int(m.use_cross)}_{m.fusion_mode}"
            f"_rev{int(m.use_reverse_cross)}_tm{int(m.use_text_mask)}")


@torch.no_grad()
def predict_split(model, loader, device):
    """有标签 split 推理，返回 (pred, label, cls_logits, cls_label) 的 numpy 数组。"""
    model.eval()
    preds, labels, cls_logits, cls_labels = [], [], [], []
    for batch in tqdm(loader, desc="test", leave=False):
        pred, logits, _ = model(
            batch["text"].to(device), batch["audio"].to(device), batch["vision"].to(device),
            batch["audio_mask"].to(device), batch["vision_mask"].to(device),
            text_mask=batch["text_mask"].to(device))
        preds.append(pred.float().cpu())
        labels.append(batch["label"])
        cls_logits.append(logits.float().cpu())
        cls_labels.append(batch["cls_label"])
    return (torch.cat(preds).numpy(), torch.cat(labels).numpy(),
            torch.cat(cls_logits).numpy(), torch.cat(cls_labels).numpy())


@torch.no_grad()
def predict_unlabeled(model, cfg, device):
    """附件4（data/test/未对齐版本）逐样本推理。"""
    model.eval()
    stats_path = Path(cfg.data.cache_dir) / "stats.npz"
    rows = []
    files = sorted(glob.glob(str(Path(cfg.data.test_dir) / "*.pkl")))
    for f in tqdm(files, desc="infer", leave=False):
        s = load_unlabeled_sample(f, stats_path)
        pred, logits, _ = model(
            s["text"].unsqueeze(0).to(device), s["audio"].unsqueeze(0).to(device),
            s["vision"].unsqueeze(0).to(device), s["audio_mask"].unsqueeze(0).to(device),
            s["vision_mask"].unsqueeze(0).to(device),
            text_mask=s["text_mask"].unsqueeze(0).to(device))
        pred = float(pred[0])
        cls_idx = int(logits.argmax(dim=1)[0])
        rows.append({"id": s["id"], "pred": round(pred, 4),
                     "cls_pred_idx": cls_idx, "cls_pred": CLS_NAMES[cls_idx]})
    return rows


def upsert_leaderboard(lb_path: Path, row: dict, logger) -> None:
    """追加结果行；同 exp_name+seed 已存在则原位覆盖（重跑不膨胀）。

    列序：前 4 列为主口径之外的元信息，随后为赛题四项主指标，最后为附注指标。
    """
    fieldnames = ["exp_name", "config", "seed", "epoch",
                  # 赛题主指标：回归 MAE/Corr，分类 Accuracy/F1
                  "MAE", "Corr", "Acc3", "F1_macro",
                  # 附注指标（非赛题要求）
                  "MSE", "F1_weighted", "Acc2", "F1_2"]
    rows = []
    if lb_path.exists():
        with open(lb_path, newline="", encoding="utf-8") as f:
            # 旧行按当前列结构裁剪/补空，兼容口径变更前的历史文件；
            # seed 须按字符串比较（CSV 读出为 str，内存中为 int）
            for r in csv.DictReader(f):
                if r.get("exp_name") == row["exp_name"] and str(r.get("seed")) == str(row["seed"]):
                    continue
                rows.append({k: r.get(k, "") for k in fieldnames})
    rows.append(row)
    lb_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lb_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    logger.info("leaderboard 已更新: %s（%d 行）", lb_path, len(rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="默认 outputs/<配置名>/checkpoints/best.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    exp_dir = Path(__file__).resolve().parent
    run_dir = exp_dir / "outputs" / Path(args.config).stem
    ckpt_path = Path(args.checkpoint) if args.checkpoint \
        else run_dir / "checkpoints" / "best.pt"
    logger = get_logger("evaluate", str(run_dir / "logs" / "evaluate.log"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MultimodalEmotionNet(cfg.model).to(device)
    model.load_state_dict(ckpt["model_state"])
    logger.info("checkpoint=%s (epoch %s, valid MAE %.4f)", ckpt_path, ckpt["epoch"],
                ckpt["valid_metrics"]["MAE"])

    # 1) test split（727 条，有标签）：全部指标，必须调用 src.metrics
    test_ds = MOSEIDataset(cfg.data.cache_dir, "test")
    if cfg.model.use_text_mask and test_ds.text_masks is None:
        raise FileNotFoundError(
            "cfg.model.use_text_mask=True 但 data/cache/test/text_mask.npy 不存在；"
            "请先运行 experiments/baseline_cross_attn/make_text_mask.py")
    test_ld = DataLoader(test_ds, batch_size=cfg.train.batch_size, shuffle=False,
                         num_workers=cfg.train.num_workers)
    pred, label, cls_logits, cls_label = predict_split(model, test_ld, device)
    metrics = compute_all(pred, label, cls_logits, cls_label)
    logger.info("test n=%d | 主口径 MAE %.4f Corr %.4f Acc3 %.4f F1_macro %.4f | "
                "附注 MSE %.4f F1_weighted %.4f Acc2 %.4f F1_2 %.4f",
                len(label), metrics["MAE"], metrics["Corr"],
                metrics["Acc3"], metrics["F1_macro"], metrics["MSE"],
                metrics["F1_weighted"], metrics["Acc2"], metrics["F1_2"])
    with open(run_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"epoch": ckpt["epoch"], **{k: round(v, 6) for k, v in metrics.items()}},
                  f, ensure_ascii=False, indent=2)

    # 2) 附件4 无标签样本推理 → predictions.csv
    rows = predict_unlabeled(model, cfg, device)
    with open(run_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "pred", "cls_pred_idx", "cls_pred"])
        w.writeheader()
        w.writerows(rows)
    lo, hi = min(r["pred"] for r in rows), max(r["pred"] for r in rows)
    logger.info("predictions.csv %d 行, pred 范围 [%.4f, %.4f]", len(rows), lo, hi)

    # 3) leaderboard（problem3/results/）
    lb_path = Path(__file__).resolve().parents[2] / "results" / "leaderboard.csv"
    upsert_leaderboard(lb_path, {
        "exp_name": Path(args.config).stem, "config": summarize_config(cfg),
        "seed": cfg.seed, "epoch": ckpt["epoch"],
        **{k: round(metrics[k], 4)
           for k in ("MAE", "Corr", "Acc3", "F1_macro",
                     "MSE", "F1_weighted", "Acc2", "F1_2")},
    }, logger)
    logger.info("评测完成")


if __name__ == "__main__":
    main()
