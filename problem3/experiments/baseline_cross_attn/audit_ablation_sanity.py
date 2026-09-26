r"""Phase G-A 补充：只读 sanity audit（不重训、不改任何 checkpoint、不碰附件 4）。

回答三个问题（用户 2026-09-26 要求）：

  A. 数据管线是否异常？——音频/视觉**有效帧**的特征方差、非零率、长度分布；
     并单独核验填充帧是否严格为 0（unaligned 缓存由 standardize() 置零）。
  B. `ABL_AUDIO` / `ABL_VISION` 的预测是否"塌向某一类"？——逐臂的预测类别分布 + 混淆矩阵。
  C. 多任务选模冲突诊断——每个臂的「MAE-best epoch」与「valid-F1-best epoch」并列，
     **不改变任何 checkpoint**（现有 checkpoint 仍为 MAE-best，协议未变）。

产物（outputs/ablation/）：
  ablation_sanity.json              A/B/C 全部原始数值
  ablation_selection_conflict.csv   C 的表格（最常用）
  ablation_sanity.log

工程边界：只读 data/cache、outputs/ablation_*/checkpoints、outputs/ablation_*/logs/history.csv；
不写任何既有冻结产物。
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.metrics import confusion_matrix

from src.config import load_config
from src.dataset import MOSEIDataset
from src.utils import get_logger

from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet
from experiments.baseline_cross_attn.run_ablation import ARMS, BATCH, EXP, load_model

OUT = EXP / "outputs" / "ablation"
CLS_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}
MODS = ("audio", "vision")
SPLITS = ("train", "valid", "test")


# ── A. 有效帧特征统计（流式，避免整表载入内存）────────────────────────────
def feature_stats(split: str) -> dict:
    ds = MOSEIDataset("data/cache", split)
    ids = list(ds.ids)
    out = {}
    for m in MODS:
        L = ds.seq_len[m]
        n_par = 0
        v_valid = v_zero = v_nonzero = 0
        p_absmax = 0.0
        lens = []
        s = s2 = None
        for a in range(0, len(ds), BATCH):
            idx = list(range(a, min(a + BATCH, len(ds))))
            x = np.stack([np.asarray(ds[i][m], dtype=np.float64) for i in idx])   # (b, L, D)
            mk = np.stack([np.asarray(ds[i][f"{m}_mask"]) for i in idx]).astype(bool)
            d_dim = x.shape[2]
            if s is None:
                s, s2 = np.zeros(d_dim), np.zeros(d_dim)
            xv = x[mk]                                    # 有效帧 (n, D)
            v_valid += xv.shape[0]
            v_zero += int((xv == 0).all(axis=1).sum())    # 整行为 0 的有效帧
            v_nonzero += int((xv != 0).any(axis=1).sum())
            s += xv.sum(axis=0); s2 += (xv ** 2).sum(axis=0)
            if (~mk).any():
                p_absmax = max(p_absmax, float(np.abs(x[~mk]).max()))
            lens.append(mk.sum(axis=1))
        lens = np.concatenate(lens)
        mean = s / v_valid
        var = np.maximum(s2 / v_valid - mean ** 2, 0.0)
        out[m] = {
            "seq_len": int(L), "n_frames_all": int(len(ids) * L),
            "n_valid_frames": int(v_valid), "valid_ratio": float(v_valid / (len(ids) * L)),
            "valid_len": {"min": int(lens.min()), "median": float(np.median(lens)),
                          "mean": float(lens.mean()), "max": int(lens.max())},
            "valid_frames_all_zero_rows": int(v_zero),
            "valid_all_zero_row_ratio": float(v_zero / v_valid),
            "valid_nonzero_row_ratio": float(v_nonzero / v_valid),
            "per_dim_var_valid": {"mean": float(var.mean()), "min": float(var.min()),
                                  "max": float(var.max())},
            "padding_abs_max": float(p_absmax),      # unaligned 应为 0；aligned 无填充帧则为 0
            "n_padding_frames": int(len(ids) * L - v_valid),
        }
    return out


# ── B. 逐臂预测分布 + 混淆矩阵（只推理）────────────────────────────────────
def predict(model, cfg, split: str, device):
    ds = MOSEIDataset(cfg.data.cache_dir, split)
    lg, lb = [], []
    with torch.no_grad():
        for a in range(0, len(ds), BATCH):
            idx = list(range(a, min(a + BATCH, len(ds))))
            b = {k: torch.stack([ds[i][k] for i in idx]) for k in
                 ("text", "audio", "vision", "audio_mask", "vision_mask", "text_mask")}
            _, o, _ = model(b["text"].to(device), b["audio"].to(device), b["vision"].to(device),
                            b["audio_mask"].to(device), b["vision_mask"].to(device),
                            text_mask=b["text_mask"].to(device))
            lg.append(o.float().cpu().numpy())
            lb.append(np.array([int(ds[i]["cls_label"]) for i in idx]))
    logits, label = np.concatenate(lg), np.concatenate(lb)
    pred = logits.argmax(1)
    return {
        "n": int(len(label)),
        "pred_counts": {CLS_NAMES[k]: int((pred == k).sum()) for k in (0, 1, 2)},
        "pred_ratio": {CLS_NAMES[k]: round(float((pred == k).mean()), 6) for k in (0, 1, 2)},
        "true_counts": {CLS_NAMES[k]: int((label == k).sum()) for k in (0, 1, 2)},
        "confusion_rows_true_cols_pred": confusion_matrix(label, pred, labels=[0, 1, 2]).tolist(),
        "accuracy": round(float((pred == label).mean()), 6),
    }


# ── C. 多任务选模冲突诊断（只读 history.csv）────────────────────────────────
def selection_conflict() -> list[dict]:
    rows = []
    for aid, stem, _note in ARMS:
        p = EXP / "outputs" / stem / "logs" / "history.csv"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            h = list(csv.DictReader(f))
        ep = [int(r["epoch"]) for r in h]
        mae = [float(r["valid_MAE"]) for r in h]
        f1 = [float(r["valid_F1_macro"]) for r in h]
        acc = [float(r["valid_Acc3"]) for r in h]
        i_mae, i_f1 = int(np.argmin(mae)), int(np.argmax(f1))
        rows.append({
            "arm": aid, "n_epochs": len(h),
            "mae_best_epoch": ep[i_mae], "mae_best_valid_MAE": round(mae[i_mae], 6),
            "mae_best_valid_F1_macro": round(f1[i_mae], 6), "mae_best_valid_Acc3": round(acc[i_mae], 6),
            "f1_best_epoch": ep[i_f1], "f1_best_valid_F1_macro": round(f1[i_f1], 6),
            "f1_best_valid_MAE": round(mae[i_f1], 6), "f1_best_valid_Acc3": round(acc[i_f1], 6),
            "epoch_gap": ep[i_f1] - ep[i_mae],
            "f1_gain_pp_if_f1_best": round(100 * (f1[i_f1] - f1[i_mae]), 4),
            "mae_cost_if_f1_best": round(mae[i_f1] - mae[i_mae], 6),
            "conflict": bool(i_f1 != i_mae),
        })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log = get_logger("G-A-audit", str(OUT / "ablation_sanity.log"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # A
    feats = {}
    for s in SPLITS:
        feats[s] = feature_stats(s)
        for m in MODS:
            f = feats[s][m]
            log.info("[A][%s/%s] L=%d 有效帧占比 %.1f%% | valid_len min/med/max=%d/%.0f/%d | "
                     "有效帧非零率 %.4f（全零行占比 %.4f）| 逐维方差 mean=%.4f min=%.4f | 填充帧 max|v|=%.3g",
                     s, m, f["seq_len"], 100 * f["valid_ratio"], f["valid_len"]["min"],
                     f["valid_len"]["median"], f["valid_len"]["max"],
                     f["valid_nonzero_row_ratio"], f["valid_all_zero_row_ratio"],
                     f["per_dim_var_valid"]["mean"], f["per_dim_var_valid"]["min"],
                     f["padding_abs_max"])

    # B
    preds = {}
    for aid, stem, _note in ARMS:
        ck = EXP / "outputs" / stem / "checkpoints" / "best.pt"
        if not ck.exists():
            continue
        cfg = load_config(EXP / "configs" / f"{stem}.yaml")
        model, _ = load_model(cfg, ck, device)
        preds[aid] = {s: predict(model, cfg, s, device) for s in ("valid", "test")}
        t = preds[aid]["test"]
        log.info("[B][%s] test 预测分布 %s | Acc=%.4f | 混淆(行=真,列=预) %s",
                 aid, t["pred_ratio"], t["accuracy"], t["confusion_rows_true_cols_pred"])

    # C
    conflict = selection_conflict()
    for r in conflict:
        log.info("[C][%s] MAE-best=ep%d(F1=%.4f) | F1-best=ep%d(F1=%.4f, MAE=%.4f) | "
                 "冲突=%s F1 可提升 %.2fpp @ MAE 代价 %+.4f",
                 r["arm"], r["mae_best_epoch"], r["mae_best_valid_F1_macro"],
                 r["f1_best_epoch"], r["f1_best_valid_F1_macro"], r["f1_best_valid_MAE"],
                 r["conflict"], r["f1_gain_pp_if_f1_best"], r["mae_cost_if_f1_best"])

    with open(OUT / "ablation_selection_conflict.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(conflict[0].keys()))
        w.writeheader(); w.writerows(conflict)

    (OUT / "ablation_sanity.json").write_text(json.dumps({
        "note": "只读 sanity audit：不重训、不改 checkpoint（现有 best.pt 仍为 MAE-best）、不碰附件 4",
        "A_feature_stats": feats, "B_prediction_distribution": preds, "C_selection_conflict": conflict,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("完成 → %s；选模冲突 %d/%d 个臂",
             OUT / "ablation_sanity.json", sum(r["conflict"] for r in conflict), len(conflict))


if __name__ == "__main__":
    main()
