r"""Phase F-A：Neutral Boundary Audit（valid-only；只审计决策规则，不改模型参数）。

背景：E0 的分类输出为纯 argmax，Neutral 处于结构性劣势（Phase B：valid Neutral F1 仅
0.357367，是 macro-F1 被拉低的主因）。本阶段只审计"共享标量中性偏置"能改善多少：

    o' = (o_neg, o_neu + b, o_pos),   ĉ = argmax_c o'_c,   b ∈ [-2, 2]

不重训、不动 checkpoint、不改任何模型参数；**F-A 只跑 valid，不读 biased test**。

═══ 运行前冻结的接口（不因结果调整）═══

| 项 | 冻结值 |
|---|---|
| 搜索空间 | b ∈ [-2.0, 2.0]，step 0.02 → 201 点 |
| 主目标 | argmax_b F1_macro^valid |
| tie-break | ① \|F1(b) − F1_max\| ≤ 1e-12 视为并列 → ② 取 \|b\| 最小 → ③ 取 b 最小 |
| boundary rule | \|b*\| ≥ 1.98 → `boundary_hit`：**本轮不采纳、不跑 biased test**（禁止事后扩大区间，如需另立 F-A2 重新预注册范围） |
| G1 | ΔF1_macro = F1(b*) − F1(0) ≥ +0.005（**engineering effect-size gate**，不称"显著性阈值"） |
| G2 | ΔAcc3 = Acc3(b*) − Acc3(0) ≥ −0.01 |
| G3 | ΔF1_Neutral = F1_neu(b*) − F1_neu(0) > 0 |
| 判定 | 三者全过 → `candidate_for_adoption`；否则 → `keep_argmax`；boundary_hit 优先覆盖 |

Step 0（运行前 abort 自检，任一不符即 ABORT，不进入搜索）：
  1. b=0 必须严格恢复原决策：ĉ_i(0) = argmax o_i（逐样本断言）；
  2. b=0 的 valid Acc3 / F1_macro / 逐类 F1 / 混淆矩阵必须与 Phase B 基准逐位一致；
  3. 分类头类别顺序断言 == {0: Negative, 1: Neutral, 2: Positive}（与 evaluate.py 交叉核对），
     确保 bias 加在正确的 logit 上。

产物（outputs/runs/ 下的新目录）：
  neutral_bias_curve.csv          201 行搜索曲线（b, F1_macro, Acc3, F1_neg/neu/pos）
  neutral_bias_valid_changes.csv  逐样本 b=0 → b* 的改判明细
  neutral_bias_decision.json      b*、门槛判定、迁移矩阵、tie-break 与自检记录
  neutral_bias_curve.png          b vs F1_macro / Acc3（图 7）
  neutral_bias.log
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.metrics import confusion_matrix, f1_score

from src.config import load_config
from src.runs import check_model_config, new_run
from src.dataset import MOSEIDataset
from src.metrics import classification_metrics
from src.utils import get_logger

from experiments.baseline_cross_attn.evaluate import CLS_NAMES as EVAL_CLS_NAMES
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet

EXP = Path(__file__).parent

# ── 冻结接口 ────────────────────────────────────────────────────────────────
B_MIN, B_MAX, B_STEP = -2.0, 2.0, 0.02
TIE_EPS = 1.0e-12
BOUNDARY_THRESH = B_MAX - B_STEP           # |b*| >= 1.98 → boundary_hit
G1_DELTA_F1_MACRO = 0.005
G2_DELTA_ACC3 = -0.01
NEU_IDX = 1
CLS_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}

# Phase B valid 基准（outputs/valid_analysis/valid_metrics.json，epoch 5）
VALID_BASELINE = {
    "Acc3": 0.612637,
    "F1_macro": 0.570517,
    "per_class_f1": {0: 0.649289, 1: 0.357367, 2: 0.704895},
    "confusion": [[137, 31, 38], [40, 57, 87], [39, 47, 252]],
}
BASELINE_TOL = 1.0e-6
BATCH = 256


def per_class_and_cm(pred: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f1 = f1_score(label, pred, average=None, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(label, pred, labels=[0, 1, 2])
    return f1, cm


def metrics_at(logits: np.ndarray, label: np.ndarray, b: float) -> dict:
    """给定偏置 b 的分类指标（b=0 时退化为原 argmax）与逐类 F1。"""
    o = logits.copy()
    o[:, NEU_IDX] += b
    pred = o.argmax(axis=1)
    m = classification_metrics(pred, label)
    f1, _ = per_class_and_cm(pred, label)
    return {"Acc3": m["Acc3"], "F1_macro": m["F1_macro"],
            "F1_neg": float(f1[0]), "F1_neu": float(f1[1]), "F1_pos": float(f1[2]),
            "pred": pred}


def step0_selfcheck(logits: np.ndarray, label: np.ndarray, log) -> dict:
    """运行前 abort 自检：类别顺序 + b=0 严格复现 E0 决策 + 与 Phase B 基准逐位一致。"""
    assert CLS_NAMES == dict(EVAL_CLS_NAMES), \
        f"类别顺序与 evaluate.py 不一致: {CLS_NAMES} vs {EVAL_CLS_NAMES}"
    assert NEU_IDX == 1 and CLS_NAMES[NEU_IDX] == "Neutral", "Neutral 索引必须为 1"
    log.info("[Step0] 类别顺序断言通过：%s（与 evaluate.py CLS_NAMES 一致）", CLS_NAMES)

    raw = logits.argmax(axis=1)
    m0 = metrics_at(logits, label, 0.0)
    assert np.array_equal(m0["pred"], raw), "b=0 未严格恢复原 argmax 决策"

    f1, cm = per_class_and_cm(raw, label)
    diffs = {
        "Acc3": abs(m0["Acc3"] - VALID_BASELINE["Acc3"]),
        "F1_macro": abs(m0["F1_macro"] - VALID_BASELINE["F1_macro"]),
        **{f"F1_{CLS_NAMES[k]}": abs(float(f1[k]) - v) for k, v in VALID_BASELINE["per_class_f1"].items()},
    }
    cm_ok = bool(np.array_equal(cm, np.asarray(VALID_BASELINE["confusion"])))
    bad = {k: v for k, v in diffs.items() if v > BASELINE_TOL}
    if bad or not cm_ok:
        log.error("[Step0] ABORT：b=0 与 Phase B valid 基准不一致 | 指标偏差=%s | CM 一致=%s", bad, cm_ok)
        log.error("[Step0] 实测 Acc3=%.6f F1_macro=%.6f | Phase B 基准 Acc3=%.6f F1_macro=%.6f",
                  m0["Acc3"], m0["F1_macro"], VALID_BASELINE["Acc3"], VALID_BASELINE["F1_macro"])
        sys.exit(3)
    log.info("[Step0] PASS：b=0 逐样本复现原决策；Acc3=%.6f F1_macro=%.6f；逐类 F1 与混淆矩阵"
             "与 Phase B 基准一致（max|Δ|=%.2e，CM 逐格相等）",
             m0["Acc3"], m0["F1_macro"], max(diffs.values()))

    # 单调性 sanity：中性偏置应确实增加 Neutral 预测数
    n_lo = int((metrics_at(logits, label, -1.0)["pred"] == NEU_IDX).sum())
    n_hi = int((metrics_at(logits, label, +1.0)["pred"] == NEU_IDX).sum())
    assert n_hi >= n_lo, f"中性偏置单调性异常：b=-1 预测中性 {n_lo} > b=+1 的 {n_hi}"
    log.info("[Step0] 单调性 sanity 通过：预测 Neutral 数 b=-1 → %d，b=+1 → %d", n_lo, n_hi)
    return {"class_index_assert_ok": True, "b0_reproduces_argmax": True,
            "b0_metrics": {k: m0[k] for k in ("Acc3", "F1_macro", "F1_neg", "F1_neu", "F1_pos")},
            "b0_confusion": cm.tolist(), "baseline_max_abs_diff": max(diffs.values()),
            "cm_matches_phaseB": cm_ok, "neutral_count_b_minus1": n_lo, "neutral_count_b_plus1": n_hi}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(EXP / "configs" / "default.yaml"))
    ap.add_argument("--stage", default="fa", choices=("fa",),
                    help="仅 F-A（valid-only）。F-B 需审阅通过后另行开启。")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ckpt_path = EXP / "outputs" / "default" / "checkpoints" / "best.pt"
    out_dir = new_run(EXP / "outputs", "neutral_bias", args.stage, ckpt_path, cfg)
    log = get_logger("PhaseF-A", str(out_dir / "neutral_bias.log"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    check_model_config(ckpt, cfg.model)
    model = MultimodalEmotionNet(cfg.model).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    for p in model.parameters():
        p.requires_grad_(False)
    log.info("E0 冻结只读（epoch=%s）；stage=%s；只在 valid 上搜索，不读 test", ckpt.get("epoch"), args.stage)

    ds = MOSEIDataset(cfg.data.cache_dir, "valid", require_text_mask=cfg.model.use_text_mask)
    ids, logits_all = list(ds.ids), []
    with torch.no_grad():
        for a in range(0, len(ds), BATCH):
            idx = list(range(a, min(a + BATCH, len(ds))))
            batch = {k: torch.stack([ds[i][k] for i in idx]) for k in
                     ("text", "audio", "vision", "audio_mask", "vision_mask", "text_mask")}
            _, o, _ = model(batch["text"].to(device), batch["audio"].to(device),
                            batch["vision"].to(device), batch["audio_mask"].to(device),
                            batch["vision_mask"].to(device), text_mask=batch["text_mask"].to(device))
            logits_all.append(o.float().cpu().numpy())
    logits = np.concatenate(logits_all)
    label = np.array([int(ds[i]["cls_label"]) for i in range(len(ds))])
    log.info("valid n=%d；cls_logits %s；真实类分布 %s", len(ids), logits.shape,
             {CLS_NAMES[k]: int((label == k).sum()) for k in (0, 1, 2)})

    check = step0_selfcheck(logits, label, log)

    # ── Step 1：201 点网格搜索 ──────────────────────────────────────────────
    grid = np.round(np.arange(B_MIN, B_MAX + B_STEP / 2, B_STEP), 6)
    assert len(grid) == 201, f"网格点数 {len(grid)} != 201"
    rows = []
    for b in grid:
        m = metrics_at(logits, label, float(b))
        rows.append({"b": float(b), "F1_macro": m["F1_macro"], "Acc3": m["Acc3"],
                     "F1_neg": m["F1_neg"], "F1_neu": m["F1_neu"], "F1_pos": m["F1_pos"]})
    f1s = np.array([r["F1_macro"] for r in rows])

    # ── Step 2：tie-break：max F1 → min|b| → min b ─────────────────────────
    best = f1s.max()
    tied = [r for r in rows if abs(r["F1_macro"] - best) <= TIE_EPS]
    b_star = min(tied, key=lambda r: (abs(r["b"]), r["b"]))["b"]
    log.info("[Step2] F1_macro 最优 %.6f；并列 %d 点；tie-break 后 b* = %+.2f",
             best, len(tied), b_star)

    r0 = next(r for r in rows if abs(r["b"]) < 1e-9)
    rstar = next(r for r in rows if abs(r["b"] - b_star) < 1e-9)
    d_f1 = rstar["F1_macro"] - r0["F1_macro"]
    d_acc = rstar["Acc3"] - r0["Acc3"]
    d_neu = rstar["F1_neu"] - r0["F1_neu"]

    # ── Step 3：boundary rule ──────────────────────────────────────────────
    boundary_hit = abs(b_star) >= BOUNDARY_THRESH - 1e-9
    # ── Step 4：G1/G2/G3 ───────────────────────────────────────────────────
    g1 = d_f1 >= G1_DELTA_F1_MACRO
    g2 = d_acc >= G2_DELTA_ACC3
    g3 = d_neu > 0.0
    if boundary_hit:
        decision = "boundary_hit"
    elif g1 and g2 and g3:
        decision = "candidate_for_adoption"
    else:
        decision = "keep_argmax"

    log.info("[Step3] boundary_hit=%s（|b*|=%.2f，阈值 %.2f）", boundary_hit, abs(b_star), BOUNDARY_THRESH)
    log.info("[Step4] ΔF1_macro=%+.6f (G1≥%.3f → %s) | ΔAcc3=%+.6f (G2≥%.2f → %s) | ΔF1_neu=%+.6f (G3>0 → %s)",
             d_f1, G1_DELTA_F1_MACRO, g1, d_acc, G2_DELTA_ACC3, g2, d_neu, g3)
    log.info("判定：%s；b*=0 时 F1_macro=%.6f Acc3=%.6f；b*=%.2f 时 F1_macro=%.6f Acc3=%.6f",
             decision, r0["F1_macro"], r0["Acc3"], b_star, rstar["F1_macro"], rstar["Acc3"])

    # ── 产物 ───────────────────────────────────────────────────────────────
    with open(out_dir / "neutral_bias_curve.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    pred0 = metrics_at(logits, label, 0.0)["pred"]
    preds = metrics_at(logits, label, b_star)["pred"]
    changes = []
    for i, sid in enumerate(ids):
        changes.append({
            "id": sid, "true_class": CLS_NAMES[int(label[i])],
            "pred_b0": CLS_NAMES[int(pred0[i])], "pred_bstar": CLS_NAMES[int(preds[i])],
            "changed": bool(pred0[i] != preds[i]),
            "logit_neg": round(float(logits[i, 0]), 6), "logit_neu": round(float(logits[i, 1]), 6),
            "logit_pos": round(float(logits[i, 2]), 6),
            "margin_neu_before": round(float(logits[i, 1] - max(logits[i, 0], logits[i, 2])), 6),
            "margin_neu_after": round(float(logits[i, 1] + b_star - max(logits[i, 0], logits[i, 2])), 6),
        })
    with open(out_dir / "neutral_bias_valid_changes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(changes[0].keys()))
        w.writeheader(); w.writerows(changes)

    trans = np.zeros((3, 3), dtype=int)
    for i in range(len(ids)):
        trans[int(pred0[i]), int(preds[i])] += 1
    trans_pairs = {f"{CLS_NAMES[a]}→{CLS_NAMES[b]}": int(trans[a, b])
                   for a in range(3) for b in range(3) if trans[a, b] > 0}
    _, cm_star = per_class_and_cm(preds, label)

    report = {
        "stage": "F-A (valid-only)", "n_valid": len(ids),
        "frozen": {"b_range": [B_MIN, B_MAX], "b_step": B_STEP, "n_grid": len(grid),
                   "tie_eps": TIE_EPS, "boundary_thresh": BOUNDARY_THRESH,
                   "G1_delta_f1_macro_min": G1_DELTA_F1_MACRO, "G2_delta_acc3_min": G2_DELTA_ACC3,
                   "G3_delta_f1_neutral": ">0", "objective": "max valid F1_macro",
                   "tie_break": "max F1 -> min|b| -> min b", "neutral_idx": NEU_IDX},
        "step0_selfcheck": check,
        "b_star": b_star, "n_tied_at_max": len(tied), "boundary_hit": boundary_hit,
        "valid_at_b0": {"F1_macro": r0["F1_macro"], "Acc3": r0["Acc3"],
                        "F1_neg": r0["F1_neg"], "F1_neu": r0["F1_neu"], "F1_pos": r0["F1_pos"]},
        "valid_at_bstar": {"F1_macro": rstar["F1_macro"], "Acc3": rstar["Acc3"],
                           "F1_neg": rstar["F1_neg"], "F1_neu": rstar["F1_neu"], "F1_pos": rstar["F1_pos"]},
        "delta": {"F1_macro": d_f1, "Acc3": d_acc, "F1_neutral": d_neu},
        "gates": {"G1_delta_f1_macro": g1, "G2_delta_acc3": g2, "G3_delta_f1_neutral": g3},
        "decision": decision,
        "prediction_transition_b0_to_bstar": trans_pairs,
        "n_changed": int((pred0 != preds).sum()),
        "confusion_at_bstar": cm_star.tolist(),
        "note": "F-A 仅用 valid；未读取 test / 附件 4。是否进入 F-B 由本判定与人工审阅共同决定。",
    }
    (out_dir / "neutral_bias_decision.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bs = np.array([r["b"] for r in rows])
    ax.plot(bs, f1s, color="#4C78A8", lw=1.6, label="$F1_{macro}$ (valid)")
    ax.plot(bs, [r["Acc3"] for r in rows], color="#54A24B", lw=1.6, ls="--", label="Acc3 (valid)")
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.axvline(b_star, color="#E45756", lw=1.4, label=f"$b^*$ = {b_star:+.2f}")
    ax.axhline(r0["F1_macro"], color="#4C78A8", lw=0.7, ls=":", alpha=0.6)
    ax.set_xlabel("neutral logit bias $b$")
    ax.set_ylabel("valid metric")
    ax.set_title("Phase F-A: Neutral boundary audit (valid-only)\n"
                 f"decision = {decision} | ΔF1_macro = {d_f1:+.4f}, ΔAcc3 = {d_acc:+.4f}", fontsize=10)
    ax.text(0.98, 0.04, f"$b=0$: F1={r0['F1_macro']:.4f}, Acc3={r0['Acc3']:.4f}\n"
                        f"$b^*$: F1={rstar['F1_macro']:.4f}, Acc3={rstar['Acc3']:.4f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "neutral_bias_curve.png", dpi=150)
    plt.close(fig)
    log.info("产物已写入 %s；改判样本 %d 条", out_dir, int((pred0 != preds).sum()))


if __name__ == "__main__":
    main()
