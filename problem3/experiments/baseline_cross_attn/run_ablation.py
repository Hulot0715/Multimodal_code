r"""Phase G-A：Stage-6 性能消融汇总（BASE + 6 臂）。

只做**评测与汇总**，不训练、不碰附件 4、不写任何既有冻结产物。
训练由 `train.py` 逐臂完成，产物隔离在 `outputs/<config stem>/`。

═══ 冻结方案（运行前确定，不因结果调整）═══

消融臂统一使用**语义 ID**（不再使用数字编号，避免与「赛题复核问题 E1–E4」（报告 §9.3）
及旧「消融开关 E1–E5」（报告 §6.3/§9.5、src/config.py 注释）混淆）：

| ID            | config                        | 唯一变量 |
|---------------|-------------------------------|----------|
| ABL_BASE      | configs/default.yaml（冻结，**不重训**） | —（对照锚点） |
| ABL_TEXT      | ablation_text.yaml            | modalities=[text] |
| ABL_AUDIO     | ablation_audio.yaml           | modalities=[audio] |
| ABL_VISION    | ablation_vision.yaml          | modalities=[vision] |
| ABL_MEAN      | ablation_mean.yaml            | fusion_mode=mean |
| ABL_NOCROSS   | ablation_nocross.yaml         | use_cross=false |
| ABL_ALIGNED   | ablation_aligned.yaml         | cache_dir=cache_aligned + len 50 |

结构后果（论文须写明）：ABL_TEXT 的 use_cross 仍为 True 但 `cross_kv=[]` →
**cross-attention 分支集合为空**；ABL_AUDIO / ABL_VISION 因缺文本锚点 →
**cross-attention 整体禁用**。

协议：同 seed 42 / 同超参；选模 = min valid MAE；test 每臂只跑一次且不用于臂间选择；
附件 4 全程不参与；每臂输出参数量。

Step 0（任一不符即 ABORT，不进入汇总）：
  0a harness 口径自检：用本脚本的评测路径跑**冻结 E0** 的 valid + test，
     分类指标必须与冻结值逐项一致（valid Acc3 0.612637 / F1_macro 0.570517；
     test Acc3 0.683631 / F1_macro 0.616336），以证明所有臂与 ABL_BASE 同一口径。
  0b ABL_ALIGNED 可比性自检：aligned 与 unaligned 的 train/valid/test 三 split 必须
     **ids 逐位置一致、回归标签一致、分类标签一致**；否则不是「输入时序表示消融」。

产物（outputs/ablation/）：ablation_performance.{csv,json}、ablation_performance.png（图 8）、run_ablation.log
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.metrics import f1_score

from src.config import load_config
from src.dataset import MOSEIDataset
from src.metrics import compute_all
from src.utils import get_logger

from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet

EXP = Path(__file__).parent
OUT = EXP / "outputs" / "ablation"
CLS_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}
BATCH = 256
TOL = 1.0e-6

# ── 冻结参考（ABL_BASE = E0，epoch 5）──────────────────────────────────────
# valid 取自 outputs/default/logs/history.csv 第 5 轮；test 取自 outputs/default/test_metrics.json
BASE_MEAN_ACC3 = 0.6126373626373627
BASE_MEAN_F1 = 0.5705169918603487
BASE_TEST_ACC3 = 0.683631
BASE_TEST_F1 = 0.616336

ARMS = [
    ("ABL_BASE", "default", "frozen E0（不重训）"),
    ("ABL_TEXT", "ablation_text", "modalities=[text]（cross-attn 分支集合为空）"),
    ("ABL_AUDIO", "ablation_audio", "modalities=[audio]（cross-attn 因缺文本锚点禁用）"),
    ("ABL_VISION", "ablation_vision", "modalities=[vision]（同上）"),
    ("ABL_MEAN", "ablation_mean", "fusion_mode=mean"),
    ("ABL_NOCROSS", "ablation_nocross", "use_cross=false"),
    ("ABL_ALIGNED", "ablation_aligned", "aligned 输入（cache_aligned + len 50）"),
]
SPLITS_CHECK = ("train", "valid", "test")

# 需证明未被写入的冻结产物
GUARD_FILES = {
    "outputs/default/test_metrics.json": EXP / "outputs" / "default" / "test_metrics.json",
    "outputs/default/predictions.csv": EXP / "outputs" / "default" / "predictions.csv",
    "outputs/explain_phaseD/predictions_with_explanation.csv":
        EXP / "outputs" / "explain_phaseD" / "predictions_with_explanation.csv",
}


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def evaluate_split(model, cfg, split: str, device) -> dict:
    """fp32 评测一个 split，返回与 compute_all 同口径的指标 + 逐类 F1。"""
    ds = MOSEIDataset(cfg.data.cache_dir, split)
    preds, labels, logits, cls_labels = [], [], [], []
    with torch.no_grad():
        for a in range(0, len(ds), BATCH):
            idx = list(range(a, min(a + BATCH, len(ds))))
            batch = {k: torch.stack([ds[i][k] for i in idx]) for k in
                     ("text", "audio", "vision", "audio_mask", "vision_mask", "text_mask")}
            p, o, _ = model(batch["text"].to(device), batch["audio"].to(device),
                            batch["vision"].to(device), batch["audio_mask"].to(device),
                            batch["vision_mask"].to(device),
                            text_mask=batch["text_mask"].to(device))
            preds.append(p.float().cpu().numpy().reshape(-1))
            logits.append(o.float().cpu().numpy())
            labels.append(np.array([float(ds[i]["label"]) for i in idx]))
            cls_labels.append(np.array([int(ds[i]["cls_label"]) for i in idx]))
    pred, logit = np.concatenate(preds), np.concatenate(logits)
    label, clab = np.concatenate(labels), np.concatenate(cls_labels)
    m = compute_all(pred, label, logit, clab)
    f1 = f1_score(clab, logit.argmax(1), average=None, labels=[0, 1, 2], zero_division=0)
    return {"n": int(len(label)), **{k: float(v) for k, v in m.items()},
            "F1_Neutral": float(f1[1])}


def load_model(cfg, ckpt_path: Path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MultimodalEmotionNet(cfg.model).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def step0a_harness_selfcheck(device, log) -> dict:
    """用本 harness 的评测路径复现冻结 E0，证明与所有臂口径一致。"""
    cfg = load_config(EXP / "configs" / "default.yaml")
    model, ckpt = load_model(cfg, EXP / "outputs" / "default" / "checkpoints" / "best.pt", device)
    v = evaluate_split(model, cfg, "valid", device)
    t = evaluate_split(model, cfg, "test", device)
    d = {"valid_Acc3": abs(v["Acc3"] - BASE_MEAN_ACC3), "valid_F1_macro": abs(v["F1_macro"] - BASE_MEAN_F1),
         "test_Acc3": abs(t["Acc3"] - BASE_TEST_ACC3), "test_F1_macro": abs(t["F1_macro"] - BASE_TEST_F1)}
    bad = {k: x for k, x in d.items() if x > TOL}
    if bad:
        log.error("[Step0a] ABORT：harness 口径与冻结 E0 不一致 | 偏差=%s", bad)
        log.error("[Step0a] 实测 valid Acc3=%.6f F1=%.6f | test Acc3=%.6f F1=%.6f",
                  v["Acc3"], v["F1_macro"], t["Acc3"], t["F1_macro"])
        sys.exit(3)
    log.info("[Step0a] PASS：harness 复现冻结 E0（epoch %s）| valid Acc3=%.6f F1_macro=%.6f | "
             "test Acc3=%.6f F1_macro=%.6f | max|Δ|=%.2e",
             ckpt["epoch"], v["Acc3"], v["F1_macro"], t["Acc3"], t["F1_macro"], max(d.values()))
    return {"pass": True, "max_abs_diff": max(d.values()), "valid_Acc3": v["Acc3"],
            "valid_F1_macro": v["F1_macro"], "test_Acc3": t["Acc3"], "test_F1_macro": t["F1_macro"]}


def step0b_aligned_selfcheck(log) -> dict:
    """aligned 与 unaligned 必须同 id 同标签，否则 ABL_ALIGNED 不可比。"""
    rep, ok = {}, True
    for s in SPLITS_CHECK:
        with np.load(EXP.parents[1] / "data" / "cache" / s / "meta.npz", allow_pickle=False) as a, \
             np.load(EXP.parents[1] / "data" / "cache_aligned" / s / "meta.npz", allow_pickle=False) as b:
            r = {"n_unaligned": int(len(a["ids"])), "n_aligned": int(len(b["ids"])),
                 "ids_exact": bool(np.array_equal(np.asarray(a["ids"]), np.asarray(b["ids"]))),
                 "reg_labels_exact": bool(np.array_equal(a["labels"], b["labels"])),
                 "cls_labels_exact": bool(np.array_equal(a["cls_labels"], b["cls_labels"]))}
        r["pass"] = all(r[k] for k in ("ids_exact", "reg_labels_exact", "cls_labels_exact"))
        ok &= r["pass"]
        rep[s] = r
        log.info("[Step0b] %s：ids=%s（%d/%d）reg_labels=%s cls_labels=%s",
                 s, r["ids_exact"], r["n_aligned"], r["n_unaligned"],
                 r["reg_labels_exact"], r["cls_labels_exact"])
    if not ok:
        log.error("[Step0b] ABORT：aligned 与 unaligned 的 ids/labels 不一致，ABL_ALIGNED 不可比")
        sys.exit(3)
    log.info("[Step0b] PASS：三 split 的 ids / 回归标签 / 分类标签与 unaligned 完全一致")
    return {"pass": True, "splits": rep}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="", help="逗号分隔的臂 ID；默认全部")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = get_logger("PhaseG-A", str(OUT / "run_ablation.log"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    guard_before = {k: sha256_of(p) for k, p in GUARD_FILES.items() if p.exists()}

    selfcheck = {"step0a_harness": step0a_harness_selfcheck(device, log),
                 "step0b_aligned": step0b_aligned_selfcheck(log)}

    wanted = [a.strip() for a in args.arms.split(",") if a.strip()] or [a[0] for a in ARMS]
    rows, detail = [], {}
    for aid, stem, note in ARMS:
        if aid not in wanted:
            continue
        cfg = load_config(EXP / "configs" / f"{stem}.yaml")
        ckpt_path = EXP / "outputs" / stem / "checkpoints" / "best.pt"
        if not ckpt_path.exists():
            log.warning("[%s] 缺 %s，跳过", aid, ckpt_path)
            continue
        model, ckpt = load_model(cfg, ckpt_path, device)
        # 架构规模（总参数量），与 train.py 日志口径一致；注意不能对冻结后的模型用
        # count_params（其只统计 requires_grad 的参数，冻结后恒为 0）
        n_par = sum(p.numel() for p in model.parameters())
        v = evaluate_split(model, cfg, "valid", device)
        t = evaluate_split(model, cfg, "test", device)
        detail[aid] = {"config": f"configs/{stem}.yaml", "note": note, "epoch": int(ckpt["epoch"]),
                       "params_M": round(n_par / 1e6, 4), "valid": v, "test": t}
        rows.append({
            "arm": aid, "config": f"configs/{stem}.yaml", "note": note,
            "params_M": round(n_par / 1e6, 4), "best_epoch": int(ckpt["epoch"]),
            **{f"valid_{k}": round(v[k], 6) for k in ("MAE", "Corr", "Acc3", "F1_macro", "F1_Neutral")},
            **{f"test_{k}": round(t[k], 6) for k in ("MAE", "Corr", "Acc3", "F1_macro", "F1_Neutral")},
            "valid_F1_weighted": round(v["F1_weighted"], 6), "valid_Acc2": round(v["Acc2"], 6),
            "valid_F1_2": round(v["F1_2"], 6), "valid_MSE": round(v["MSE"], 6),
            "test_F1_weighted": round(t["F1_weighted"], 6), "test_Acc2": round(t["Acc2"], 6),
            "test_F1_2": round(t["F1_2"], 6), "test_MSE": round(t["MSE"], 6),
        })
        log.info("[%s] params=%.2fM epoch=%d | valid MAE=%.4f Corr=%.4f Acc3=%.4f F1=%.4f F1neu=%.4f "
                 "| test MAE=%.4f Corr=%.4f Acc3=%.4f F1=%.4f F1neu=%.4f",
                 aid, n_par / 1e6, ckpt["epoch"], v["MAE"], v["Corr"], v["Acc3"], v["F1_macro"],
                 v["F1_Neutral"], t["MAE"], t["Corr"], t["Acc3"], t["F1_macro"], t["F1_Neutral"])

    # Δ vs ABL_BASE（回归：ΔMAE 负值为好；分类：ΔF1_macro 正值为好）
    if not rows:
        log.error("没有任何臂的 checkpoint 可用（先运行 train.py 逐臂训练），退出")
        sys.exit(4)
    base = next((r for r in rows if r["arm"] == "ABL_BASE"), None)
    if base is not None:
        for r in rows:
            r["d_valid_MAE"] = round(r["valid_MAE"] - base["valid_MAE"], 6)
            r["d_valid_F1_macro"] = round(r["valid_F1_macro"] - base["valid_F1_macro"], 6)
            r["d_valid_F1_Neutral"] = round(r["valid_F1_Neutral"] - base["valid_F1_Neutral"], 6)
            r["d_test_MAE"] = round(r["test_MAE"] - base["test_MAE"], 6)
            r["d_test_F1_macro"] = round(r["test_F1_macro"] - base["test_F1_macro"], 6)
            r["d_test_F1_Neutral"] = round(r["test_F1_Neutral"] - base["test_F1_Neutral"], 6)

    with open(OUT / "ablation_performance.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    guard_after = {k: sha256_of(p) for k, p in GUARD_FILES.items() if p.exists()}
    guard = {k: {"before": guard_before.get(k), "after": guard_after.get(k),
                 "unchanged": guard_before.get(k) == guard_after.get(k)} for k in guard_before}
    assert all(g["unchanged"] for g in guard.values()), "冻结产物被写入！"

    (OUT / "ablation_performance.json").write_text(json.dumps(
        {"phase": "G-A（性能消融）", "protocol": {
            "seed": 42, "select": "min valid MAE", "test": "每臂一次、不用于臂间选择",
            "attachment4": "不参与", "arms": [a[0] for a in ARMS]},
         "selfcheck": selfcheck, "rows": rows, "detail": detail,
         "frozen_guard_sha256": guard}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 图 8
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids = [r["arm"] for r in rows]
    x = np.arange(len(ids))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    w = 0.38
    for ax, key, ylab, better in ((axes[0], "MAE", "MAE (lower better)", "min"),
                                  (axes[1], "F1_macro", "F1_macro (higher better)", "max")):
        axes_v = [r[f"valid_{key}"] for r in rows]
        axes_t = [r[f"test_{key}"] for r in rows]
        ax.bar(x - w / 2, axes_v, w, label="valid", color="#4C78A8")
        ax.bar(x + w / 2, axes_t, w, label="test", color="#F58518")
        ax.set_xticks(x); ax.set_xticklabels(ids, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylab); ax.legend(fontsize=8)
        if key == "MAE":
            ax.set_ylim(0, max(max(axes_v), max(axes_t)) * 1.18)
        else:
            ax.set_ylim(0, max(max(axes_v), max(axes_t)) * 1.18)
    fig.suptitle("Phase G-A: Stage-6 performance ablation (BASE + 6 arms)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "ablation_performance.png", dpi=150)
    plt.close(fig)

    log.info("汇总完成：%d 行 → %s；冻结产物 SHA256 未变=%s",
             len(rows), OUT / "ablation_performance.csv", all(g["unchanged"] for g in guard.values()))


if __name__ == "__main__":
    main()
