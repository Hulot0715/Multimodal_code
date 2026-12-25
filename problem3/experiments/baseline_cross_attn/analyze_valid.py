"""Phase B：Validation 专项分析（docs/problem3_agent_execution_plan.md §3）。

不改模型、不重新训练：只读加载 E0 checkpoint（outputs/default/checkpoints/best.pt），
在 valid split（728 条）上输出：

  B2  四项主指标（统一走 src/metrics.py）+ 逐类 Precision/Recall/F1/Support
      （类别顺序固定 Negative/Neutral/Positive，不依赖 sklearn 默认排序）
      → valid_metrics.json / valid_class_metrics.csv
  B3  混淆矩阵（row = ground truth，column = prediction）
      → valid_confusion_matrix.csv / .png
  B4  回归误差 e_i = |ŷ_i - y_i| 全样本明细与分布分析
      → valid_error_analysis.csv / valid_error_analysis.png
      （abs_error vs label / audio_len / vision_len + 按类别分组 boxplot）
  B5  固定规则自动提取典型错误（禁止人工挑选"好看"的样本）
      → top20_regression_errors.csv
        top20_high_confidence_classification_errors.csv（p_max = max softmax(o) 降序）
        neutral_to_positive_errors.csv / neutral_to_negative_errors.csv
  B+  误差定量统计（论文错误归因的定量支撑，无需重新推理）：
      逐类回归 MAE / 预测均值 / 真值均值 / 极值收缩比，
      |e| 与 audio_len / vision_len / |label| 的 Pearson + Spearman
      → valid_error_statistics.json（并并入 valid_metrics.json 的 error_statistics 字段）

口径说明：与 evaluate.py 完全同一推理路径（fp32 / eval / shuffle=False / seed=42）。
与 checkpoint 内记录的 valid_metrics 可能存在 <1e-5 量级的微小差异，可能来自数值
计算后端/TF32 设置差异（未做 ON/OFF 对照实验，不作因果归因），以本评测口径为准。

用法（problem3/ 目录下，multimodal 环境）：
    python experiments/baseline_cross_attn/analyze_valid.py \
        --config experiments/baseline_cross_attn/configs/default.yaml
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# 允许以脚本方式运行时找到 src 包（problem3/ 为项目根）
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from scipy.stats import spearmanr

from src.config import load_config
from src.runs import check_model_config, new_run
from src.dataset import MOSEIDataset
from src.metrics import compute_all
from src.utils import get_logger, set_seed

# 复用 evaluate.py 的推理函数，保证与正式评测/冻结基准同一代码路径
from experiments.baseline_cross_attn.evaluate import CLS_NAMES, predict_split
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet

CLASS_ORDER = [0, 1, 2]   # B2 硬约束：固定 Negative/Neutral/Positive 顺序
TOP_N = 20                # B5：Top-N 典型错误


def write_csv(path: Path, fieldnames, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in fieldnames} for r in rows])


def error_row(ids, raw_texts, i, label, pred, abs_err, cls_label, cls_pred,
              audio_len, vision_len):
    """B4/B5 共用的逐样本行结构。"""
    return {
        "id": ids[i],
        "label": round(float(label[i]), 4),
        "pred": round(float(pred[i]), 4),
        "abs_error": round(float(abs_err[i]), 4),
        "true_class": CLS_NAMES[int(cls_label[i])],
        "pred_class": CLS_NAMES[int(cls_pred[i])],
        "raw_text": raw_texts[i] if raw_texts is not None else "",
        "audio_len": int(audio_len[i]),
        "vision_len": int(vision_len[i]),
    }


def plot_confusion(cm: np.ndarray, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [CLS_NAMES[c] for c in CLASS_ORDER]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("prediction")
    ax.set_ylabel("ground truth")
    ax.set_title("Validation confusion matrix (n=728)")
    thresh = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_analysis(label, abs_err, audio_len, vision_len, cls_label,
                        out_path: Path) -> None:
    """B4 四联图：abs_error vs label / audio_len / vision_len + 按类别 boxplot。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [CLS_NAMES[c] for c in CLASS_ORDER]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].scatter(label, abs_err, s=8, alpha=0.5, color="#4C78A8")
    ax[0, 0].set_xlabel("label (regression)")
    ax[0, 0].set_ylabel("abs error")
    ax[0, 0].set_title("abs_error vs label")

    ax[0, 1].scatter(audio_len, abs_err, s=8, alpha=0.5, color="#F58518")
    ax[0, 1].set_xlabel("audio valid length")
    ax[0, 1].set_ylabel("abs error")
    ax[0, 1].set_title("abs_error vs audio_len")

    ax[1, 0].scatter(vision_len, abs_err, s=8, alpha=0.5, color="#54A24B")
    ax[1, 0].set_xlabel("vision valid length")
    ax[1, 0].set_ylabel("abs error")
    ax[1, 0].set_title("abs_error vs vision_len")

    data = [abs_err[cls_label == c] for c in CLASS_ORDER]
    ax[1, 1].boxplot(data, tick_labels=names, showfliers=True)
    ax[1, 1].set_ylabel("abs error")
    ax[1, 1].set_title("abs_error by true class")

    fig.suptitle("Validation regression error analysis (n=728)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="默认只读使用 outputs/default/checkpoints/best.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    exp_dir = Path(__file__).resolve().parent
    default_dir = exp_dir / "outputs" / "default"
    ckpt_path = Path(args.checkpoint) if args.checkpoint \
        else default_dir / "checkpoints" / "best.pt"
    out_dir = new_run(exp_dir / "outputs", "valid", "analysis", ckpt_path, cfg)
    logger = get_logger("analyze_valid", str(out_dir / "analyze_valid.log"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    check_model_config(ckpt, cfg.model)
    model = MultimodalEmotionNet(cfg.model).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    logger.info("checkpoint=%s (epoch %s) [只读] | 输出目录=%s",
                ckpt_path, ckpt["epoch"], out_dir)

    # ---------- 推理：valid split（728 条），与 evaluate.py 同一 fp32 路径 ---------- #
    ds = MOSEIDataset(cfg.data.cache_dir, "valid", require_text_mask=cfg.model.use_text_mask)
    if len(ds) != 728:
        logger.error("数据完整性失败：valid n=%d（应为 728），STOP", len(ds))
        sys.exit(2)
    ld = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                    num_workers=cfg.train.num_workers)
    pred, label, cls_logits, cls_label = predict_split(model, ld, device)
    cls_pred = cls_logits.argmax(axis=1)
    probs = torch.softmax(torch.from_numpy(cls_logits), dim=1).numpy()
    p_max = probs.max(axis=1)
    metrics = compute_all(pred, label, cls_logits, cls_label)
    logger.info("valid n=%d | MAE %.6f Corr %.6f Acc3 %.6f F1_macro %.6f",
                len(label), metrics["MAE"], metrics["Corr"],
                metrics["Acc3"], metrics["F1_macro"])

    # 与 checkpoint 记录的选模指标交叉核对（差异量级 <1e-5，不影响复现结论）
    ck_va = ckpt.get("valid_metrics", {})
    cross_check = {k: {"ckpt": round(ck_va[k], 6) if k in ck_va else None,
                       "now": round(metrics[k], 6),
                       "abs_diff": round(abs(metrics[k] - ck_va[k]), 6) if k in ck_va else None}
                   for k in ("MAE", "Corr", "Acc3", "F1_macro") if k in ck_va}

    # ---------- B2：逐类 P/R/F1/Support（顺序固定 0/1/2） ---------- #
    prec, rec, f1s, sup = precision_recall_fscore_support(
        cls_label, cls_pred, labels=CLASS_ORDER, zero_division=0)
    class_rows = [{"class_idx": c, "class": CLS_NAMES[c],
                   "precision": round(float(prec[i]), 6),
                   "recall": round(float(rec[i]), 6),
                   "f1": round(float(f1s[i]), 6),
                   "support": int(sup[i])} for i, c in enumerate(CLASS_ORDER)]
    write_csv(out_dir / "valid_class_metrics.csv",
              ["class_idx", "class", "precision", "recall", "f1", "support"], class_rows)
    for r in class_rows:
        logger.info("  %-8s P=%.4f R=%.4f F1=%.4f support=%d",
                    r["class"], r["precision"], r["recall"], r["f1"], r["support"])

    # ---------- B3：混淆矩阵（row=ground truth, column=prediction） ---------- #
    cm = confusion_matrix(cls_label, cls_pred, labels=CLASS_ORDER)
    with open(out_dir / "valid_confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + [f"pred_{CLS_NAMES[c]}" for c in CLASS_ORDER])
        for i, c in enumerate(CLASS_ORDER):
            w.writerow([f"true_{CLS_NAMES[c]}"] + [int(x) for x in cm[i]])
    plot_confusion(cm, out_dir / "valid_confusion_matrix.png")
    logger.info("混淆矩阵（行=真值，列=预测）：\n%s", np.array2string(cm))

    # ---------- B4：回归误差分析 ---------- #
    abs_err = np.abs(pred - label)
    ids, raw_texts = ds.ids, ds.raw_texts
    audio_len = ds.audio_masks.sum(axis=1)
    vision_len = ds.vision_masks.sum(axis=1)
    err_fields = ["id", "label", "pred", "abs_error", "true_class", "pred_class",
                  "raw_text", "audio_len", "vision_len"]
    err_rows = [error_row(ids, raw_texts, i, label, pred, abs_err, cls_label, cls_pred,
                          audio_len, vision_len) for i in range(len(ids))]
    write_csv(out_dir / "valid_error_analysis.csv", err_fields, err_rows)
    plot_error_analysis(label, abs_err, audio_len, vision_len, cls_label,
                        out_dir / "valid_error_analysis.png")
    logger.info("abs_error：mean=%.4f median=%.4f p90=%.4f max=%.4f",
                float(abs_err.mean()), float(np.median(abs_err)),
                float(np.percentile(abs_err, 90)), float(abs_err.max()))

    # ---------- B+：误差定量统计（论文错误归因的定量支撑） ---------- #
    # 直接来自同一批推理数组，与 valid_error_analysis.csv 同源；无需重新推理。
    def _pearson(x, y) -> float:
        return float(np.corrcoef(np.asarray(x, dtype=np.float64),
                                 np.asarray(y, dtype=np.float64))[0, 1])

    err_stats = {
        "phase": "B+",
        "n": int(len(label)),
        "MAE_by_true_class": {CLS_NAMES[c]: round(float(abs_err[cls_label == c].mean()), 6)
                              for c in CLASS_ORDER},
        "pred_mean_by_true_class": {CLS_NAMES[c]: round(float(pred[cls_label == c].mean()), 6)
                                    for c in CLASS_ORDER},
        "label_mean_by_true_class": {CLS_NAMES[c]: round(float(label[cls_label == c].mean()), 6)
                                     for c in CLASS_ORDER},
        # 极值收缩比 = |预测均值|/|真值均值|（Neutral 真值均值为 0，不定义，记 null）
        "abs_shrinkage_ratio_by_true_class": {
            CLS_NAMES[c]: (round(abs(float(pred[cls_label == c].mean()))
                                 / abs(float(label[cls_label == c].mean())), 4)
                           if abs(float(label[cls_label == c].mean())) > 1e-9 else None)
            for c in CLASS_ORDER},
        "correlations_with_abs_error": {
            "audio_len": {"pearson": round(_pearson(audio_len, abs_err), 6),
                          "spearman": round(float(spearmanr(audio_len, abs_err).statistic), 6)},
            "vision_len": {"pearson": round(_pearson(vision_len, abs_err), 6),
                           "spearman": round(float(spearmanr(vision_len, abs_err).statistic), 6)},
            "abs_label": {"pearson": round(_pearson(np.abs(label), abs_err), 6),
                          "spearman": round(float(spearmanr(np.abs(label), abs_err).statistic), 6)},
        },
    }
    with open(out_dir / "valid_error_statistics.json", "w", encoding="utf-8") as f:
        json.dump(err_stats, f, ensure_ascii=False, indent=2)
    logger.info("[B+] 误差定量统计：MAE_by_true_class=%s | corr(|e|,audio)=%.4f "
                "corr(|e|,vision)=%.4f corr(|e|,|y|)=%.4f → valid_error_statistics.json",
                err_stats["MAE_by_true_class"],
                err_stats["correlations_with_abs_error"]["audio_len"]["pearson"],
                err_stats["correlations_with_abs_error"]["vision_len"]["pearson"],
                err_stats["correlations_with_abs_error"]["abs_label"]["pearson"])

    # ---------- B5：固定规则提取典型错误 ---------- #
    # (1) 回归 Top-20 绝对误差（降序）
    top_reg = sorted(err_rows, key=lambda r: -r["abs_error"])[:TOP_N]
    for k, r in enumerate(top_reg, 1):
        r["rank"] = k
    write_csv(out_dir / "top20_regression_errors.csv", ["rank"] + err_fields, top_reg)

    # (2) 高置信分类错误：仅预测错误样本，按 p_max 降序前 20
    wrong = [i for i in range(len(ids)) if cls_pred[i] != cls_label[i]]
    hc_fields = ["rank", "id", "raw_text", "label", "pred", "abs_error",
                 "true_class", "pred_class", "p_max",
                 "logit_negative", "logit_neutral", "logit_positive",
                 "audio_len", "vision_len"]
    hc_rows = []
    for i in sorted(wrong, key=lambda i: -p_max[i])[:TOP_N]:
        hc_rows.append({
            "id": ids[i], "raw_text": raw_texts[i] if raw_texts else "",
            "label": round(float(label[i]), 4), "pred": round(float(pred[i]), 4),
            "abs_error": round(float(abs_err[i]), 4),
            "true_class": CLS_NAMES[int(cls_label[i])],
            "pred_class": CLS_NAMES[int(cls_pred[i])],
            "p_max": round(float(p_max[i]), 4),
            "logit_negative": round(float(cls_logits[i][0]), 4),
            "logit_neutral": round(float(cls_logits[i][1]), 4),
            "logit_positive": round(float(cls_logits[i][2]), 4),
            "audio_len": int(audio_len[i]), "vision_len": int(vision_len[i]),
        })
    for k, r in enumerate(hc_rows, 1):
        r["rank"] = k
    write_csv(out_dir / "top20_high_confidence_classification_errors.csv", hc_fields, hc_rows)

    # (3) Neutral 混淆方向专项
    n2p = [r for r in err_rows if r["true_class"] == "Neutral" and r["pred_class"] == "Positive"]
    n2n = [r for r in err_rows if r["true_class"] == "Neutral" and r["pred_class"] == "Negative"]
    write_csv(out_dir / "neutral_to_positive_errors.csv", err_fields, n2p)
    write_csv(out_dir / "neutral_to_negative_errors.csv", err_fields, n2n)
    logger.info("错误归因：分类错误 %d/%d | Neutral→Positive %d 条 | Neutral→Negative %d 条 | "
                "高置信错误 Top1 p_max=%.4f",
                len(wrong), len(ids), len(n2p), len(n2n),
                hc_rows[0]["p_max"] if hc_rows else float("nan"))

    # ---------- 汇总 JSON ---------- #
    result = {
        "phase": "B",
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt["epoch"],
        "n_valid": int(len(label)),
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
        "cross_check_vs_ckpt_valid_metrics": cross_check,
        "cross_check_note": "差异量级 <1e-5，可能来自数值计算后端/TF32 设置差异"
                            "（未做 ON/OFF 对照实验，不作因果归因），不影响复现结论",
        "error_statistics": err_stats,
        "per_class": class_rows,
        "confusion_matrix": {"rows": "ground_truth", "cols": "prediction",
                             "labels": [CLS_NAMES[c] for c in CLASS_ORDER],
                             "values": cm.astype(int).tolist()},
        "abs_error_stats": {"mean": round(float(abs_err.mean()), 6),
                            "median": round(float(np.median(abs_err)), 6),
                            "p90": round(float(np.percentile(abs_err, 90)), 6),
                            "max": round(float(abs_err.max()), 6)},
        "error_attribution": {
            "classification_errors": len(wrong),
            "neutral_to_positive": len(n2p),
            "neutral_to_negative": len(n2n),
            "top_regression_error": top_reg[0] if top_reg else None,
        },
        "outputs": ["valid_metrics.json", "valid_class_metrics.csv",
                    "valid_confusion_matrix.csv", "valid_confusion_matrix.png",
                    "valid_error_analysis.csv", "valid_error_analysis.png",
                    "valid_error_statistics.json",
                    "top20_regression_errors.csv",
                    "top20_high_confidence_classification_errors.csv",
                    "neutral_to_positive_errors.csv", "neutral_to_negative_errors.csv"],
    }
    with open(out_dir / "valid_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info("Phase B 完成，全部产物已写入 %s", out_dir)


if __name__ == "__main__":
    main()
