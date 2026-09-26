r"""Phase E：Text Mask Audit（valid-only，只审计、不改模型、不动 checkpoint）。

背景：赛题已提供 `text_bert` 的 attention mask，而 E0 的文本分支**未使用**任何掩码——
`model.py` 中 `valid_masks["text"] = None`，且 `z["text"] = H["text"].mean(dim=1)`
是对 **50 个位置（含 PAD 行）** 的无掩码平均；T0 已实测 PAD 行隐状态非零（92.5% 样本，
范数与有效行同量级）。本脚本量化"忽略 text mask 是否 materially 影响预测"。

═══ 预先冻结的判据（运行前确定，不因结果调整）═══

**审计对象**：valid split（728 条）。判据只看 valid；不跑 test、不碰附件 4。

**五种条件**（权重全部冻结，不做任何训练）：
  A0 `base`        ：原样前向（对照）
  A1 `pad_zero`    ：输入层把 PAD 行置 0（text[j]=0, j≥L_t）
  A2 `pad_mean`    ：输入层把 PAD 行替换为 train 逐位置均值（与 C1 reference 同源）
  A3 `masked_pool` ：**诊断** — 编码器不变，仅把 z_text 改为有效位 masked mean（隔离池化泄漏）
  A4 `mask_all`    ：**上界诊断** — 文本编码器加 `src_key_padding_mask=~mask` + masked pooling
                     （等价"旧权重 + text mask"；**不得**当作 E0 的修正性能）

**主判据 = A1 / A2**（纯输入扰动，最小侵入）；A3 / A4 用同一阈值分级，但仅作为
"若加掩码可能带来多大变化"的**上界诊断**记录。

**分级阈值（对 max(|ΔMAE|,|ΔCorr|)、median|Δpred|、cls_pred 一致率三条同时判定）**：

| 层级 | max(\|ΔMAE\|,\|ΔCorr\|) | median \|Δpred\| | cls_pred 一致率 | 动作 |
|---|---|---|---|---|
| Tier-1 可忽略 | < 0.005 | < 0.01 | ≥ 99.0% | **记录限制并停止**，不重训 |
| Tier-2 中等 | < 0.02 | < 0.05 | ≥ 95% | 记录限制 + 论文写明接口限制；暂不重训 |
| Tier-3 实质 | 否则 | 否则 | 否则 | 若 **A1/A2** 达 Tier-3 → 建议启动 $E_{\\text{textmask}}$ 独立重训；若**仅 A3/A4** 达 Tier-3 → 记为"潜在收益需重训验证"，**不得宣称 E0 指标有误** |

产物：outputs/text_mask_audit/{text_mask_audit.json, per_sample_deltas.csv, audit.log}
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.dataset import MOSEIDataset
from src.utils import get_logger

from experiments.baseline_cross_attn.models.fusion import masked_mean
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet

OUT = Path(__file__).parent / "outputs" / "text_mask_audit"
TE = Path(__file__).parent / "outputs" / "text_evidence_v1"
BATCH = 128
# 冻结阈值
T1 = {"metric": 0.005, "dpred": 0.01, "agree": 0.990}
T2 = {"metric": 0.02, "dpred": 0.05, "agree": 0.950}


def metrics(pred: np.ndarray, y: np.ndarray, logits: np.ndarray, cy: np.ndarray) -> dict:
    mae = float(np.mean(np.abs(pred - y)))
    corr = float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 1e-12 else 0.0
    cp = logits.argmax(1)
    acc = float((cp == cy).mean())
    f1s = []
    for c in (0, 1, 2):
        tp = float(((cp == c) & (cy == c)).sum())
        fp = float(((cp == c) & (cy != c)).sum())
        fn = float(((cp != c) & (cy == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return {"MAE": mae, "Corr": corr, "Acc3": acc, "F1_macro": float(np.mean(f1s))}


def custom_forward(model, text, audio, vision, am, vm, tm, text_enc_mask: bool, text_pool_mask: bool):
    """复刻 model.forward，仅用于审计：可选给文本编码器加 padding mask / 给文本池化加掩码。"""
    feats = {"text": text, "audio": audio, "vision": vision}
    valid = {"text": tm if text_enc_mask else None, "audio": am, "vision": vm}
    H, kpm = {}, {}
    for m in model.modalities:
        v = valid[m]
        kpm[m] = ~v if v is not None else None
        H[m] = model.encoders[m](feats[m], kpm[m])
    z = {}
    for m in model.cross_kv:
        H_cross, _ = model.cross_fwd[m](H["text"], H[m], kpm[m])
        if model.use_reverse:
            H_rev, _ = model.cross_rev[m](H[m], H["text"])
            z[m] = masked_mean(H_rev, vm if m == "vision" else am)
        else:
            z[m] = H_cross.mean(dim=1)
    z["text"] = masked_mean(H["text"], tm) if text_pool_mask else H["text"].mean(dim=1)
    z_fuse, _ = model.fusion([z[m] for m in model.modalities])
    return model.reg_head(z_fuse), model.cls_head(z_fuse)


def run_condition(model, name, batch, text_mean, tm, device):
    text, audio, vision = batch["text"].to(device), batch["audio"].to(device), batch["vision"].to(device)
    am, vm, tmv = batch["audio_mask"].to(device), batch["vision_mask"].to(device), tm.to(device)
    if name == "pad_zero":
        text = text.clone()
        text[~tmv] = 0.0
    elif name == "pad_mean":
        text = text.clone()
        ref = torch.from_numpy(text_mean).to(device, text.dtype)
        text[~tmv] = ref.unsqueeze(0).expand(text.shape[0], -1, -1)[~tmv]
    if name in ("masked_pool", "mask_all"):
        p, o = custom_forward(model, text, audio, vision, am, vm, tmv,
                              text_enc_mask=(name == "mask_all"),
                              text_pool_mask=True)
    else:
        p, o, _ = model(text, audio, vision, am, vm)
    return p.float().cpu().numpy().reshape(-1), o.float().cpu().numpy()


def grade(max_metric_diff: float, med_dpred: float, agree: float) -> str:
    if max_metric_diff < T1["metric"] and med_dpred < T1["dpred"] and agree >= T1["agree"]:
        return "Tier-1_negligible"
    if max_metric_diff < T2["metric"] and med_dpred < T2["dpred"] and agree >= T2["agree"]:
        return "Tier-2_moderate"
    return "Tier-3_material"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "configs" / "default.yaml"))
    ap.add_argument("--split", default="valid", choices=("valid",))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    log = get_logger("PhaseE", str(OUT / "audit.log"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(Path(__file__).parent / "outputs" / "default" / "checkpoints" / "best.pt",
                      map_location=device, weights_only=False)
    model = MultimodalEmotionNet(cfg.model).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    for p in model.parameters():
        p.requires_grad_(False)
    log.info("E0 冻结只读（epoch=%s）；split=%s（只审计，不训练、不改 checkpoint）",
             ckpt.get("epoch"), args.split)

    ds = MOSEIDataset(cfg.data.cache_dir, args.split)
    ids = list(ds.ids)
    ext = np.load(TE / "T0_extract_valid.npz", allow_pickle=False)
    tmap = {str(s): i for i, s in enumerate(ext["ids"])}
    # attn_mask 约定 1=有效；必须转 bool，否则 int64 的 ~ 是位取反（~1=-2 / ~0=-1 均 truthy）
    tm_all = torch.from_numpy(np.stack([ext["attn_mask"][tmap[s]] for s in ids]).astype(bool))
    y_all = np.array([float(ds[i]["label"]) for i in range(len(ds))])
    cy_all = np.array([int(ds[i]["cls_label"]) for i in range(len(ds))])
    text_mean = np.load(Path(__file__).parent / "outputs" / "attribution_v1" / "text_train_mean.npy")
    log.info("valid n=%d；PAD 行占比 %.1f%%", len(ids),
             100 * float((~tm_all.bool()).float().mean()))

    conds = ["base", "pad_zero", "pad_mean", "masked_pool", "mask_all"]
    out = {c: {"pred": [], "logits": []} for c in conds}
    for a in range(0, len(ds), BATCH):
        idx = list(range(a, min(a + BATCH, len(ds))))
        batch = {k: torch.stack([ds[i][k] for i in idx]) for k in
                 ("text", "audio", "vision", "audio_mask", "vision_mask")}
        tm = tm_all[idx]
        for c in conds:
            p, o = run_condition(model, c, batch, text_mean, tm, device)
            out[c]["pred"].append(p)
            out[c]["logits"].append(o)
    for c in conds:
        out[c]["pred"] = np.concatenate(out[c]["pred"])
        out[c]["logits"] = np.concatenate(out[c]["logits"])

    base_m = metrics(out["base"]["pred"], y_all, out["base"]["logits"], cy_all)
    report = {"split": args.split, "n": len(ids), "frozen_thresholds": {"T1": T1, "T2": T2},
              "conditions": {}, "base_metrics": base_m}
    rows = [{"id": s} for s in ids]
    for i, s in enumerate(ids):
        rows[i]["y"] = y_all[i]
        rows[i]["cls_label"] = int(cy_all[i])
    for c in conds:
        m = metrics(out[c]["pred"], y_all, out[c]["logits"], cy_all)
        dpred = np.abs(out[c]["pred"] - out["base"]["pred"])
        agree = float((out[c]["logits"].argmax(1) == out["base"]["logits"].argmax(1)).mean())
        max_metric = max(abs(m["MAE"] - base_m["MAE"]), abs(m["Corr"] - base_m["Corr"]))
        tier = "base" if c == "base" else grade(max_metric, float(np.median(dpred)), agree)
        report["conditions"][c] = {
            "metrics": {k: round(v, 6) for k, v in m.items()},
            "delta_MAE": round(m["MAE"] - base_m["MAE"], 6),
            "delta_Corr": round(m["Corr"] - base_m["Corr"], 6),
            "delta_Acc3": round(m["Acc3"] - base_m["Acc3"], 6),
            "delta_F1_macro": round(m["F1_macro"] - base_m["F1_macro"], 6),
            "abs_pred_delta": {"median": round(float(np.median(dpred)), 6),
                               "p90": round(float(np.percentile(dpred, 90)), 6),
                               "max": round(float(dpred.max()), 6)},
            "cls_pred_agreement": round(agree, 6),
            "tier": tier,
        }
        for i, s in enumerate(ids):
            rows[i][f"pred_{c}"] = round(float(out[c]["pred"][i]), 6)
            rows[i][f"absd_{c}"] = round(float(abs(out[c]["pred"][i] - out["base"]["pred"][i])), 6)
            rows[i][f"cls_{c}"] = int(out[c]["logits"][i].argmax())
        log.info("[%s] MAE=%.4f Corr=%.4f Acc3=%.4f F1m=%.4f | ΔMAE=%+.4f ΔCorr=%+.4f | "
                 "med|Δpred|=%.4f max=%.4f | cls一致率=%.2f%% | %s",
                 c, m["MAE"], m["Corr"], m["Acc3"], m["F1_macro"],
                 m["MAE"] - base_m["MAE"], m["Corr"] - base_m["Corr"],
                 np.median(dpred), dpred.max(), 100 * agree, tier)

    tiers = {c: report["conditions"][c]["tier"] for c in conds}
    primary = [tiers["pad_zero"], tiers["pad_mean"]]
    if all(t == "Tier-1_negligible" for t in primary):
        verdict = "影响极小 → 记录限制并停止（不重训）"
    elif all(t in ("Tier-1_negligible", "Tier-2_moderate") for t in primary):
        verdict = "影响中等 → 记录接口限制并在论文说明，暂不重训"
    else:
        verdict = "影响实质（A1/A2 达 Tier-3）→ 建议启动 E_textmask 独立重训（只用 valid 决定）"
    diag = {c: tiers[c] for c in ("masked_pool", "mask_all")}
    report["verdict"] = {
        "primary_axes": ["pad_zero", "pad_mean"], "primary_tiers": primary, "decision": verdict,
        "diagnostic_axes": diag,
        "note": "A3/A4 为冻结权重下的诊断上界（等价『旧权重 + text mask』），**不得**当作 E0 的修正性能，"
                "也不得据此改写 E0 的任何已报告指标",
    }
    (OUT / "text_mask_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    with open(OUT / "per_sample_deltas.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    log.info("判定：%s | 诊断轴 %s", verdict, diag)


if __name__ == "__main__":
    main()
