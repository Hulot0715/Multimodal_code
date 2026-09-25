"""Phase C1 归因编排 CLI：Mean-Replacement Modality Perturbation + 诊断性一致性统计。

执行顺序（2026-09-25 修订 9）：先 valid 验证 C1 → 代码/参数冻结 → test → 最后 attach4。
本阶段不改模型 / 不重训练；checkpoint 只读自 outputs/default/；全部产物写
outputs/<output-name>/（默认 attribution_v1），绝不触碰 outputs/default/ 与 leaderboard。

用法（problem3/ 目录下，multimodal 环境）：
    python experiments/baseline_cross_attn/run_attribution.py \
        --config experiments/baseline_cross_attn/configs/attribution_v1.yaml \
        --split valid          # 先跑 valid；冻结后依次 test、attach4

产物（outputs/attribution_v1/）：
    text_train_mean.npy                     text reference（修订 1，train per-position mean）
    modality_contribution_{split}.csv       逐样本 routing/delta/contrib/main/一致性列
    gate_vs_attribution_{split}.csv         诊断性一致性明细（§8）
    gate_vs_attribution_summary.json        按 split 汇总（degenerate/tie/valid 数、
                                            agreement、Spearman；修订 4/8）
    run_attribution_{split}.log             运行日志
"""
import argparse
import csv
import glob
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# 允许以脚本方式运行时找到 src 包（problem3/ 为项目根）
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.dataset import MOSEIDataset, load_unlabeled_sample
from src.utils import get_logger, set_seed

from experiments.baseline_cross_attn.attribution import (
    MODALITIES, attribution_forward, compute_text_train_mean,
    faithfulness_test, frame_importance, integrated_gradients)
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet

IG_FIELDS = ["id", "target", "modality", "steps", "valid_len",
             "f_x", "f_base", "delta_perturbation",
             "ig_sum", "completeness_abs_diff", "completeness_rel_err",
             "top5_mass", "top5_lift", "argmax_frame", "evidence_status",
             "ig_numeric_status"]

OCCL_FIELDS = ["id", "target", "variant", "modality", "valid_len",
               "window_r", "stride", "n_windows", "n_selected", "sel_ratio",
               "top_windows", "f_x", "f_top_deleted",
               "d_top_signed", "d_top_abs",
               "d_rand_mean_signed", "d_rand_mean_abs", "d_rand_std_abs",
               "faithfulness_gain_signed", "faithfulness_gain_abs",
               "deleted_valid_frames_top", "deleted_valid_ratio_top",
               "random_deleted_valid_ratio_mean",
               "rand_runs", "evidence_status"]

CONTRIB_FIELDS = [
    "id", "label", "pred", "cls_pred_idx", "p_max",
    "routing_w_text", "routing_w_audio", "routing_w_vision",
    "main_routing_modality", "tie_w",
    "delta_reg_text", "delta_reg_audio", "delta_reg_vision",
    "abs_delta_reg_text", "abs_delta_reg_audio", "abs_delta_reg_vision",
    "contrib_reg_text", "contrib_reg_audio", "contrib_reg_vision",
    "main_contributing_modality_reg", "status_reg", "tie_reg",
    "delta_cls_text", "delta_cls_audio", "delta_cls_vision",
    "contrib_cls_text", "contrib_cls_audio", "contrib_cls_vision",
    "main_contributing_modality_cls", "status_cls", "tie_cls",
    "top1_agree_reg", "top1_agree_cls", "spearman_reg", "spearman_cls",
    "valid_reg", "valid_cls",
]
GATE_FIELDS = ["id", "routing_w_text", "routing_w_audio", "routing_w_vision",
               "main_routing_modality",
               "contrib_reg_text", "contrib_reg_audio", "contrib_reg_vision",
               "main_contributing_modality_reg",
               "contrib_cls_text", "contrib_cls_audio", "contrib_cls_vision",
               "main_contributing_modality_cls",
               "top1_agree_reg", "top1_agree_cls", "spearman_reg", "spearman_cls",
               "valid_reg", "valid_cls"]


def assert_same_as_default(cfg, default_yaml: Path) -> None:
    """修订 2：attribution 配置的 data/model/train/explain/seed 必须与 default.yaml
    逐字段一致（归因实验不引入任何模型/训练侧差异），不一致即拒绝运行。"""
    d = load_config(default_yaml)
    for sec in ("data", "model", "train", "explain"):
        if asdict(getattr(cfg, sec)) != asdict(getattr(d, sec)):
            raise AssertionError(f"attribution 配置的 {sec} 节与 default.yaml 不一致")
    if cfg.seed != d.seed:
        raise AssertionError("seed 与 default.yaml 不一致")


def rows_from_csv(path: Path) -> list[dict]:
    """读回 modality_contribution CSV → 与 attribution_forward 输出同构的类型。

    供 --postprocess 使用（不重跑模型）。int 字段转 int，数值字段转 float，
    空串保留 ""。
    """
    import csv as _csv
    INT_KEYS = {"tie_w", "tie_reg", "tie_cls", "valid_reg", "valid_cls",
                "cls_pred_idx", "top1_agree_reg", "top1_agree_cls"}
    FLOAT_KEYS = {"label", "pred", "p_max", "spearman_reg", "spearman_cls",
                  "delta_reg_text", "delta_reg_audio", "delta_reg_vision",
                  "delta_cls_text", "delta_cls_audio", "delta_cls_vision"}
    FLOAT_KEYS |= {f"{p}_{m}" for p in ("routing_w", "abs_delta_reg",
                                        "contrib_reg", "contrib_cls")
                   for m in MODALITIES}
    out = []
    with open(path, encoding="utf-8") as f:
        for r in _csv.DictReader(f):
            row = dict(r)
            for k, v in row.items():
                if v == "" or v is None:
                    continue
                if k in INT_KEYS:
                    row[k] = int(v)
                elif k in FLOAT_KEYS:
                    row[k] = float(v)
            out.append(row)
    return out


def summarize(rows: list[dict]) -> dict:
    """修订 4 + 2026-09-25 审阅后处理：有效样本数、degenerate/tie 率、
    Top-1 agreement 及其独立边际基线 A₀ 与 Cohen's κ、按 split 的均值贡献、
    主贡献模态的 signed Δ 方向统计。一致性只作诊断性描述（修订 8）。"""
    n = len(rows)

    def agreement_stats(key_valid: str, agree_key: str,
                        main_w_key: str, main_c_key: str) -> dict:
        valid = [r for r in rows if r[key_valid]]
        nv = len(valid)
        if nv == 0:
            return {"observed": None, "expected_independent": None,
                    "cohen_kappa": None}
        obs = sum(r[agree_key] for r in valid) / nv
        # 独立边际基线 A₀ = Σ_m p_routing(m)·p_attr(m)（类别边际高度不均衡，
        # 严禁用 1/3 当"随机水平"）
        p_route = {m: sum(1 for r in valid if r[main_w_key] == m) / nv
                   for m in MODALITIES}
        p_attr = {m: sum(1 for r in valid if r[main_c_key] == m) / nv
                  for m in MODALITIES}
        a0 = sum(p_route[m] * p_attr[m] for m in MODALITIES)
        kappa = (obs - a0) / (1.0 - a0) if a0 < 1.0 else None
        return {"observed": round(obs, 6),
                "expected_independent": round(a0, 6),
                "cohen_kappa": round(kappa, 6),
                "p_routing_marginal": {m: round(v, 6) for m, v in p_route.items()},
                "p_attr_marginal": {m: round(v, 6) for m, v in p_attr.items()}}

    def agg(key_valid: str, key_status: str, key_tie: str, agree: str,
            rho: str, main_key: str, delta_pref: str) -> dict:
        valid = [r for r in rows if r[key_valid]]
        rhos = [r[rho] for r in valid if r[rho] != ""]
        # 主贡献模态对应的 signed Δ<0 比例（C=幅度、Δ=方向的展示约定）
        neg = [r for r in valid
               if r[main_key] in MODALITIES and float(r[f"{delta_pref}_{r[main_key]}"]) < 0]
        return {
            "n_total": n,
            "n_degenerate": sum(1 for r in rows if r[key_status] == "degenerate"),
            "degenerate_rate": round(sum(1 for r in rows if r[key_status] == "degenerate") / n, 6) if n else None,
            "n_tie_w": sum(r["tie_w"] for r in rows),
            "n_tie": sum(r[key_tie] for r in rows),
            "n_valid": len(valid),
            "valid_rate": round(len(valid) / n, 6) if n else None,
            "top1_agreement": agreement_stats(key_valid, agree,
                                              "main_routing_modality", main_key),
            "signed_delta_negative_rate_main": round(len(neg) / len(valid), 6)
                                               if valid else None,
            "spearman": {
                "mean": round(float(np.mean(rhos)), 6) if rhos else None,
                "median": round(float(np.median(rhos)), 6) if rhos else None,
                "std": round(float(np.std(rhos)), 6) if rhos else None,
                "note": "3 点 Spearman 仅 6 种排列，只作描述统计，不作检验推断",
            } if rhos else None,
        }

    def mean_contrib(prefix: str) -> dict:
        return {m: round(float(np.mean([float(r[f"{prefix}_{m}"]) for r in rows])), 6)
                for m in MODALITIES}

    out = {
        "reg": agg("valid_reg", "status_reg", "tie_reg", "top1_agree_reg",
                   "spearman_reg", "main_contributing_modality_reg", "delta_reg"),
        "cls": agg("valid_cls", "status_cls", "tie_cls", "top1_agree_cls",
                   "spearman_cls", "main_contributing_modality_cls", "delta_cls"),
        "mean_contribution": {
            "reg": mean_contrib("contrib_reg"),
            "cls": mean_contrib("contrib_cls"),
            "routing_w": mean_contrib("routing_w"),
            "note": "本 split 逐样本均值；不同 split 不可混用或泛化",
        },
        "main_modality_counts": {
            "routing": {m: sum(1 for r in rows
                               if r["main_routing_modality"] == m) for m in MODALITIES},
            "contrib_reg": {m: sum(1 for r in rows
                                   if r["main_contributing_modality_reg"] == m) for m in MODALITIES},
            "contrib_cls": {m: sum(1 for r in rows
                                   if r["main_contributing_modality_cls"] == m) for m in MODALITIES},
        },
    }
    return out


def write_csv(path: Path, fieldnames, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in fieldnames} for r in rows])


def _sample_iter(cfg, split: str, device):
    """逐样本（B=1）迭代：yield (id, t)；valid/test 走缓存，attach4 走逐样本 pkl。"""
    if split == "attach4":
        stats_path = Path(cfg.data.cache_dir) / "stats.npz"
        files = sorted(glob.glob(str(Path(cfg.data.test_dir) / "*.pkl")))
        for f in files:
            s = load_unlabeled_sample(f, stats_path)
            yield s["id"], {k: s[k].unsqueeze(0).to(device) for k in
                            ("text", "audio", "vision", "audio_mask", "vision_mask")}
    else:
        ds = MOSEIDataset(cfg.data.cache_dir, split)
        for i in range(len(ds)):
            item = ds[i]
            yield item["id"], {k: item[k].unsqueeze(0).to(device) for k in
                               ("text", "audio", "vision", "audio_mask", "vision_mask")}


def _run_ig(model, cfg, split: str, out_dir: Path, device, text_ref,
            logger, ig_modalities: list[str]) -> None:
    """Phase C2：IG + completeness 硬验收（修订 7）。

    completeness：Σ_{k,d} IG_m ≈ f(x) − f(x_{m←ref_m}) = Δ_m（reg/cls 双目标）。
    rel_err 分母取 max(|Δ|, 0.05)（|Δ| 过小时相对误差无意义，单独归入小扰动子集）。
    PASS 线：|Δ|≥0.1 子集 median rel_err < 0.05 且 p90 < 0.15。
    """
    steps = int(cfg.integrated_gradients.steps)
    saliency_eps = float(cfg.explain.saliency_eps)

    rows = []
    for sid, t in tqdm(_sample_iter(cfg, split, device), desc=f"ig-{split}", leave=False):
        with torch.no_grad():
            _, logits0, _ = model(t["text"], t["audio"], t["vision"],
                                  t["audio_mask"], t["vision_mask"])
        c_star = logits0.float().argmax(dim=1)
        for m in ig_modalities:
            valid_len = int(t[f"{m}_mask"].sum())
            for target in ("regression", "cls"):
                res = integrated_gradients(model, t, m, text_ref, target,
                                           steps, c_star if target == "cls" else None)
                delta = res["f_x"] - res["f_base"]
                abs_diff = abs(res["ig_sum"] - delta)
                rel_err = abs_diff / max(abs(delta), 0.05)
                _, top5, argmax_f, status = frame_importance(
                    res["ig"], valid_len, saliency_eps)
                # Lift：Top-5 质量相对该样本均匀分布基线 min(5,L)/L 的倍数
                # （有效长度逐样本不同，禁止用固定 0.04 当均匀基线跨样本/跨模态比较）
                base = min(5, valid_len) / valid_len if valid_len > 0 else None
                lift = top5 / base if base else None
                # 数值可信度标记：强扰动(|Δ|≥0.1)但 completeness 偏差大 → warning，
                # Phase D 解释卡只从 ok 样本中挑选
                numeric = "warning" if (abs(delta) >= 0.1 and rel_err >= 0.05) else "ok"
                rows.append({
                    "id": sid, "target": target, "modality": m, "steps": steps,
                    "valid_len": valid_len,
                    "f_x": round(res["f_x"], 6), "f_base": round(res["f_base"], 6),
                    "delta_perturbation": round(delta, 6),
                    "ig_sum": round(res["ig_sum"], 6),
                    "completeness_abs_diff": round(abs_diff, 6),
                    "completeness_rel_err": round(rel_err, 6),
                    "top5_mass": top5,
                    "top5_lift": round(lift, 4) if lift is not None else "",
                    "argmax_frame": argmax_f,
                    "evidence_status": status,
                    "ig_numeric_status": numeric,
                })

    write_csv(out_dir / f"ig_frame_importance_{split}.csv", IG_FIELDS, rows)

    # ---- completeness 汇总（按 target × modality）+ lift / 数值可信度 ---- #
    summary_split = {}
    for target in ("regression", "cls"):
        for m in ig_modalities:
            sub = [r for r in rows if r["target"] == target and r["modality"] == m]
            big = [r for r in sub if abs(r["delta_perturbation"]) >= 0.1]
            rels = [r["completeness_rel_err"] for r in big]
            lifts = [r["top5_lift"] for r in sub if r["top5_lift"] != ""]
            summary_split[f"{target}:{m}"] = {
                "n": len(sub),
                "median_abs_diff": round(float(np.median(
                    [r["completeness_abs_diff"] for r in sub])), 6) if sub else None,
                "n_delta_ge_0.1": len(big),
                "median_rel_err": round(float(np.median(rels)), 6) if rels else None,
                "p90_rel_err": round(float(np.percentile(rels, 90)), 6) if rels else None,
                "max_rel_err_strong": round(float(np.max(rels)), 6) if rels else None,
                "pass_rate_rel_lt_0.05": round(
                    sum(1 for x in rels if x < 0.05) / len(rels), 6) if rels else None,
                "n_warning": sum(1 for r in sub if r["ig_numeric_status"] == "warning"),
                "median_top5_lift": round(float(np.median(lifts)), 4) if lifts else None,
                "pct_lift_gt_1": round(
                    sum(1 for x in lifts if x > 1) / len(lifts), 6) if lifts else None,
            }
    # split 级 lift 汇总（回归/分类各自的全体行）
    lift_summary = {}
    for target in ("regression", "cls"):
        lifts = [r["top5_lift"] for r in rows
                 if r["target"] == target and r["top5_lift"] != ""]
        lift_summary[target] = {
            "median": round(float(np.median(lifts)), 4) if lifts else None,
            "pct_gt_1": round(sum(1 for x in lifts if x > 1) / len(lifts), 6)
                        if lifts else None,
        }
    summary_split["top5_lift"] = lift_summary
    summary_split["n_warning_total"] = sum(
        1 for r in rows if r["ig_numeric_status"] == "warning")
    ig_pass = all(
        v["median_rel_err"] is not None and v["median_rel_err"] < 0.05
        and v["p90_rel_err"] is not None and v["p90_rel_err"] < 0.15
        for v in summary_split.values() if isinstance(v, dict) and "n" in v)
    summary_split["PASS"] = bool(ig_pass)
    summary_split["note"] = ("rel_err 分母=max(|Δ|,0.05)；PASS 线=|Δ|≥0.1 子集 "
                             "median<0.05 且 p90<0.15（32 步中点求积 midpoint rule 近似）；"
                             "top5_lift=Top5Mass/(min(5,L)/L)，即相对该样本均匀基线的倍数；"
                             "ig_numeric_status=warning 的样本不得作为论文典型高可信解释案例，"
                             "附件4全量结果中仍保留并显式标注该状态")

    ig_summary_path = out_dir / "ig_completeness_summary.json"
    ig_summary = json.loads(ig_summary_path.read_text(encoding="utf-8")) \
        if ig_summary_path.exists() else {}
    ig_summary[split] = summary_split
    ig_summary_path.write_text(json.dumps(ig_summary, ensure_ascii=False, indent=2),
                               encoding="utf-8")
    for k, v in summary_split.items():
        if isinstance(v, dict):
            logger.info("[IG %s] %-16s n=%d |Δ|≥0.1: %d | median rel=%.4f p90=%.4f pass=%.1f%%",
                        split, k, v["n"], v["n_delta_ge_0.1"],
                        v["median_rel_err"] if v["median_rel_err"] is not None else float("nan"),
                        v["p90_rel_err"] if v["p90_rel_err"] is not None else float("nan"),
                        100 * (v["pass_rate_rel_lt_0.05"] or 0))
    n_ins = sum(1 for r in rows if r["evidence_status"] == "insufficient")
    logger.info("[IG %s] completeness PASS=%s | 证据不足样本行 %d/%d",
                split, summary_split["PASS"], n_ins, len(rows))


def _boot_ci(vals: list, stat_fn, n_boot: int = 1000, seed: int = 0):
    """bootstrap 95% CI（百分位法，确定性种子）。返回 (lo, hi) 或 None。"""
    if not vals:
        return None
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    stats = [stat_fn(rng.choice(arr, size=len(arr), replace=True))
             for _ in range(n_boot)]
    return (round(float(np.percentile(stats, 2.5)), 6),
            round(float(np.percentile(stats, 97.5)), 6))


def _run_occlusion(model, cfg, split: str, out_dir: Path, device, text_ref,
                   logger, ig_modalities: list[str]) -> None:
    """Phase C3 v2：基于有效长度的 Top-vs-Random deletion 忠实性检验。

    v1 的 P0 bug（窗口建在 padded 500 上）由 2026-09-25 审阅发现，本版修正：
    L_eff = mask.sum()，窗口严格 ⊆ [0, L_eff)。变体（修订 5）：
      - regression:sensitivity     L1 IG ranking + |Δŷ|
      - cls:sensitivity            L1 IG ranking + |Δmargin|
      - cls:supportive             positive signed IG ranking + signed margin drop
    valid_len<10 → short_sequence（summary 排除后另计）。旧 v1 产物保留并重命名
    标注 *_padded_length_invalid.csv，不得作为论文 faithfulness 结论。
    """
    steps = int(cfg.integrated_gradients.steps)
    wr = float(cfg.occlusion.window_ratio)
    tr = float(cfg.occlusion.top_ratio)
    rr = int(cfg.occlusion.random_runs)
    saliency_eps = float(cfg.explain.saliency_eps)
    t_idx = {"regression": 0, "cls": 1}
    var_idx = {"sensitivity": 0, "supportive": 1}
    m_idx = {m: i for i, m in enumerate(MODALITIES)}

    # ---- 旧 v1 产物保留并标注（幂等：invalid 已存在则视为 v1 已归档） ---- #
    old_csv = out_dir / f"faithfulness_test_{split}.csv"
    invalid_csv = out_dir / f"faithfulness_test_{split}_padded_length_invalid.csv"
    if old_csv.exists() and not invalid_csv.exists():
        old_csv.rename(invalid_csv)
        logger.warning("v1 产物已重命名：faithfulness_test_%s_padded_length_invalid.csv"
                       "（padded 长度窗口，不得作为最终结论）", split)
    fh_path = out_dir / "faithfulness_summary.json"
    fh = json.loads(fh_path.read_text(encoding="utf-8")) if fh_path.exists() else {}
    if split in fh:
        fh[f"{split}_padded_length_invalid"] = fh.pop(split)
        fh[f"{split}_padded_length_invalid"]["deprecated"] = True
        fh[f"{split}_padded_length_invalid"]["deprecated_reason"] = (
            "v1 窗口基于 padded 长度 500：单窗实占有效序列 18.5%~30.1%，Top 两窗删除"
            "有效帧 37%~60%，且 Random 可抽到 padding 窗口；协议严重偏离，仅留档")

    rows = []
    for i, (sid, t) in enumerate(tqdm(_sample_iter(cfg, split, device),
                                      desc=f"occl-{split}", leave=False)):
        with torch.no_grad():
            _, logits0, _ = model(t["text"], t["audio"], t["vision"],
                                  t["audio_mask"], t["vision_mask"])
        c_star = logits0.float().argmax(dim=1)
        for m in ig_modalities:
            valid_len = int(t[f"{m}_mask"].sum())
            for target in ("regression", "cls"):
                variants = [("sensitivity", "l1")] if target == "regression" else \
                           [("sensitivity", "l1"), ("supportive", "signed")]
                base = {"id": sid, "target": target, "modality": m,
                        "valid_len": valid_len, "rand_runs": rr,
                        "evidence_status": "ok"}
                # short_sequence（valid_len<10）：不做删除检验，逐 variant 落行留痕
                if valid_len < 10:
                    base["evidence_status"] = "short_sequence"
                    for variant, _ in variants:
                        rows.append({**base, "variant": variant})
                    continue
                res = integrated_gradients(model, t, m, text_ref, target, steps,
                                           c_star if target == "cls" else None)
                ig = np.asarray(res["ig"])[0]                       # (L, D)
                _, _, _, status = frame_importance(res["ig"], valid_len, saliency_eps)
                if status != "ok":
                    base["evidence_status"] = "insufficient"
                    for variant, _ in variants:
                        rows.append({**base, "variant": variant})
                    continue
                l1_scores = np.abs(ig).sum(-1)
                signed_scores = ig.sum(-1)
                for variant, score_kind in variants:
                    scores = l1_scores if score_kind == "l1" else signed_scores
                    seed = (cfg.seed * 100003 + i * 1000 + t_idx[target] * 100
                            + var_idx[variant] * 10 + m_idx[m]) & 0x7FFFFFFF
                    fr = faithfulness_test(model, t, m, scores, text_ref, target,
                                           valid_len, wr, tr, rr, seed,
                                           c_star if target == "cls" else None)
                    rows.append({**base, "variant": variant, **fr})

    write_csv(out_dir / f"faithfulness_test_{split}.csv", OCCL_FIELDS, rows)

    # ---- summary：分位数 + gain>0 rate + bootstrap 95% CI（排除 short/insufficient） ---- #
    summary_split = {}
    for target in ("regression", "cls"):
        for variant in (["sensitivity"] if target == "regression"
                        else ["sensitivity", "supportive"]):
            for m in ig_modalities:
                key = f"{target}:{variant}:{m}"
                sub = [r for r in rows if r["target"] == target
                       and r["variant"] == variant and r["modality"] == m
                       and r["evidence_status"] == "ok"]
                prim = ("faithfulness_gain_abs"
                        if variant == "sensitivity" else "faithfulness_gain_signed")
                vals = [r[prim] for r in sub]
                pos_rate = (sum(1 for v in vals if v > 0) / len(vals)) if vals else None
                med = float(np.median(vals)) if vals else None
                ci_med = _boot_ci(vals, np.median,
                                  seed=cfg.seed + t_idx[target] * 7 + var_idx[variant])
                ci_pos = _boot_ci([1.0 if v > 0 else 0.0 for v in vals], np.mean,
                                  seed=cfg.seed + 13 + t_idx[target])
                summary_split[key] = {
                    "n_ok": len(sub),
                    "n_short_sequence": sum(
                        1 for r in rows if r["target"] == target
                        and r["variant"] == variant and r["modality"] == m
                        and r["evidence_status"] == "short_sequence"),
                    "n_insufficient": sum(
                        1 for r in rows if r["target"] == target
                        and r["variant"] == variant and r["modality"] == m
                        and r["evidence_status"] == "insufficient"),
                    "primary": prim,
                    "gain_median": round(med, 6) if vals else None,
                    "gain_p25": round(float(np.percentile(vals, 25)), 6) if vals else None,
                    "gain_p75": round(float(np.percentile(vals, 75)), 6) if vals else None,
                    "gain_p90": round(float(np.percentile(vals, 90)), 6) if vals else None,
                    "gain_gt0_rate": round(pos_rate, 6) if vals else None,
                    "gain_median_ci95": ci_med,
                    "gain_gt0_rate_ci95": [round(x, 4) for x in ci_pos]
                                          if ci_pos else None,
                    "median_deleted_valid_ratio_top": round(float(np.median(
                        [r["deleted_valid_ratio_top"] for r in sub])), 4) if sub else None,
                    "median_window_r": int(np.median([r["window_r"] for r in sub])) if sub else None,
                    "median_n_windows": int(np.median([r["n_windows"] for r in sub])) if sub else None,
                    # 判读：主口径 gain>0 比例 ≥90% 且中位 >0 → pass，否则 auxiliary_only
                    "label": ("pass" if (pos_rate is not None and pos_rate >= 0.9
                                         and med is not None and med > 0)
                              else "auxiliary_only"),
                }
    summary_split["note"] = (
        "v2（P0 修正）：窗口严格基于 L_eff=mask.sum()，Top/Random 同一有效窗口集合、"
        "同数量同长度；variant——regression:sensitivity=L1 ranking+|Δŷ|；"
        "cls:sensitivity=L1+|Δmargin|；cls:supportive=positive-signed ranking+signed "
        "margin drop（修订5）。short_sequence(valid_len<10) 与 insufficient 已从统计排除"
        "（另计 n_*）。CI=bootstrap 1000 次百分位法。v1 结果见 *_padded_length_invalid，"
        "不得作为论文 faithfulness 结论")

    fh[split] = summary_split
    fh_path.write_text(json.dumps(fh, ensure_ascii=False, indent=2), encoding="utf-8")

    for k, v in summary_split.items():
        if isinstance(v, dict):
            logger.info("[FHv2 %s] %-28s n_ok=%d(short=%d,insuf=%d) r=%s n_win=%s "
                        "del=%s | median=%s CI95=%s gain>0=%s → %s",
                        split, k, v["n_ok"], v["n_short_sequence"],
                        v["n_insufficient"], v["median_window_r"],
                        v["median_n_windows"], v["median_deleted_valid_ratio_top"],
                        v["gain_median"], v["gain_median_ci95"],
                        v["gain_gt0_rate"], v["label"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="attribution_v1.yaml")
    parser.add_argument("--split", required=True, choices=["valid", "test", "attach4"])
    parser.add_argument("--checkpoint", default=None,
                        help="默认只读使用 outputs/default/checkpoints/best.pt")
    parser.add_argument("--output-name", default="attribution_v1")
    parser.add_argument("--postprocess", action="store_true",
                        help="不加载模型/不推理：从现有 modality_contribution_{split}.csv "
                             "重算 summary（A₀/κ/边际/均值/方向统计）并写回")
    parser.add_argument("--ig", action="store_true",
                        help="Phase C2：Integrated Gradients + completeness 硬验收"
                             "（逐样本 B=1，audio/vision × {regression, cls}），"
                             "产物 ig_frame_importance_{split}.csv + ig_completeness_summary.json")
    parser.add_argument("--occlusion", action="store_true",
                        help="Phase C3：IG saliency 的 Top-vs-Random deletion 忠实性检验"
                             "（等长连续窗口、固定 stride、random≥20），"
                             "产物 faithfulness_test_{split}.csv + faithfulness_summary.json")
    parser.add_argument("--ig-modalities", default="audio,vision",
                        help="IG 覆盖模态（默认 audio,vision；text 未接入 IG）")
    args = parser.parse_args()

    exp_dir = Path(__file__).resolve().parent
    default_yaml = exp_dir / "configs" / "default.yaml"
    cfg = load_config(args.config)
    assert_same_as_default(cfg, default_yaml)          # 修订 2 的一致性闸门
    set_seed(cfg.seed)

    out_dir = exp_dir / "outputs" / args.output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("run_attribution", str(out_dir / f"run_attribution_{args.split}.log"))
    eps = float(cfg.attribution.eps)

    summary_path = out_dir / "gate_vs_attribution_summary.json"
    if args.postprocess:
        # ---- 审阅后处理（2026-09-25）：纯 CSV 统计，不重跑模型 ---- #
        csv_path = out_dir / f"modality_contribution_{args.split}.csv"
        if not csv_path.exists():
            logger.error("缺少 %s，无法 postprocess", csv_path)
            sys.exit(2)
        rows = rows_from_csv(csv_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8")) \
            if summary_path.exists() else {}
        summary[args.split] = summarize(rows)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        _log_summary(logger, args.split, summary[args.split])
        logger.info("[postprocess] %s summary 已重算写回（n=%d）", args.split, len(rows))
        return

    logger.info("[C1] split=%s | eps=%.1e | 输出目录=%s（checkpoint 只读）",
                args.split, eps, out_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = Path(args.checkpoint) if args.checkpoint \
        else exp_dir / "outputs" / "default" / "checkpoints" / "best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MultimodalEmotionNet(cfg.model).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    logger.info("checkpoint=%s (epoch %s)", ckpt_path, ckpt["epoch"])

    # ---- text reference（修订 1）：train per-position empirical mean，三 split 共用 ---- #
    ref_path = out_dir / "text_train_mean.npy"
    if cfg.attribution.use_text_train_mean:
        if ref_path.exists():
            text_ref = np.load(ref_path)
            logger.info("text reference 已缓存：%s %s", ref_path, text_ref.shape)
        else:
            text_ref = compute_text_train_mean(cfg.data.cache_dir)
            np.save(ref_path, text_ref)
            logger.info("text reference 已计算并缓存：%s %s（仅用 train split）",
                        ref_path, text_ref.shape)
    else:
        text_ref = None
        logger.warning("use_text_train_mean=false：text 将退化为零向量 reference（不推荐）")

    if args.ig:
        # ---- Phase C2：IG + completeness（修订 7 硬验收），不进入 C1 流程 ---- #
        ig_modalities = [m.strip() for m in args.ig_modalities.split(",") if m.strip()]
        for m in ig_modalities:
            if m not in MODALITIES:
                raise ValueError(f"未知 IG 模态: {m}")
        logger.info("[C2] IG 启动：split=%s | modalities=%s | steps=%d | eval+FP32+autograd.grad",
                    args.split, ig_modalities, int(cfg.integrated_gradients.steps))
        _run_ig(model, cfg, args.split, out_dir, device, text_ref, logger, ig_modalities)
        return

    if args.occlusion:
        # ---- Phase C3：Top-vs-Random deletion（修订 5/6） ---- #
        ig_modalities = [m.strip() for m in args.ig_modalities.split(",") if m.strip()]
        for m in ig_modalities:
            if m not in MODALITIES:
                raise ValueError(f"未知模态: {m}")
        logger.info("[C3] occlusion 启动：split=%s | modalities=%s | window=%.0f%% "
                    "top_ratio=%.2f random_runs=%d（Top/Random 同数量同长度连续窗口）",
                    args.split, ig_modalities, 100 * cfg.occlusion.window_ratio,
                    cfg.occlusion.top_ratio, cfg.occlusion.random_runs)
        _run_occlusion(model, cfg, args.split, out_dir, device, text_ref,
                       logger, ig_modalities)
        return

    # ---- 构造 batch 流 ---- #
    if args.split in ("valid", "test"):
        ds = MOSEIDataset(cfg.data.cache_dir, args.split)
        expect = {"valid": 728, "test": 727}[args.split]
        if len(ds) != expect:
            logger.error("数据完整性失败：%s n=%d（应为 %d），STOP", args.split, len(ds), expect)
            sys.exit(2)
        loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                            num_workers=cfg.train.num_workers)
        batches = loader
    else:  # attach4：20 条无标签样本拼成单 batch（顺序 = 文件名排序，与 evaluate 一致）
        stats_path = Path(cfg.data.cache_dir) / "stats.npz"
        files = sorted(glob.glob(str(Path(cfg.data.test_dir) / "*.pkl")))
        if not files:
            raise FileNotFoundError(f"未找到附件 4 样本：{cfg.data.test_dir}/*.pkl")
        samples = [load_unlabeled_sample(f, stats_path) for f in files]
        batches = [{
            "id": [s["id"] for s in samples],
            "text": torch.stack([s["text"] for s in samples]),
            "audio": torch.stack([s["audio"] for s in samples]),
            "vision": torch.stack([s["vision"] for s in samples]),
            "audio_mask": torch.stack([s["audio_mask"] for s in samples]),
            "vision_mask": torch.stack([s["vision_mask"] for s in samples]),
        }]

    rows = []
    for batch in tqdm(batches, desc=args.split, leave=False):
        rows.extend(attribution_forward(model, batch, device, text_ref, eps))
    logger.info("[%s] 归因完成 n=%d", args.split, len(rows))

    # ---- 产物：明细 CSV ×2 + summary（按 split 合并） ---- #
    write_csv(out_dir / f"modality_contribution_{args.split}.csv", CONTRIB_FIELDS, rows)
    write_csv(out_dir / f"gate_vs_attribution_{args.split}.csv", GATE_FIELDS, rows)

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary[args.split] = summarize(rows)
    summary["_meta"] = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt["epoch"],
        "eps": eps,
        "reference": {
            "text": "train per-position empirical mean (50,768)" if text_ref is not None else "zeros",
            "audio": "zeros (z-scored, ≈ train mean)",
            "vision": "zeros (z-scored, ≈ train mean)",
        },
        "note_diagnostic": ("诊断性一致性（diagnostic consistency）：gate 的 audio/vision "
                            "分支为 text-conditioned cross-modal branch，w 与 C 语义不同构，"
                            "一致性结果不构成 gate=贡献度的证据（修订 8）"),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    _log_summary(logger, args.split, summary[args.split])
    logger.info("产物已写入 %s", out_dir)


def _log_summary(logger, split: str, s: dict) -> None:
    """统一打印：degenerate/tie、agreement（观测 vs 独立基线 A₀ vs κ）、Spearman、
    均值贡献（按 split）、主模态计数、signed Δ 方向。"""
    for pref in ("reg", "cls"):
        d = s[pref]
        ag = d["top1_agreement"] or {}
        sp = (d["spearman"] or {}).get("mean")
        logger.info("[%s] %s：degenerate %d/%d | tie_w %d | 有效 %d | "
                    "agreement obs=%.4f vs A₀=%.4f | κ=%.3f | Spearman mean=%s | "
                    "主模态 signedΔ<0 比例=%s",
                    split, pref, d["n_degenerate"], d["n_total"], d["n_tie_w"],
                    d["n_valid"], ag.get("observed", float("nan")),
                    ag.get("expected_independent", float("nan")),
                    ag.get("cohen_kappa", float("nan")),
                    f"{sp:.4f}" if sp is not None else "NA",
                    d["signed_delta_negative_rate_main"])
    mc = s["mean_contribution"]
    logger.info("[%s] 均值贡献（本 split）：C_reg=%s | C_cls=%s | w=%s",
                split, mc["reg"], mc["cls"], mc["routing_w"])
    c = s["main_modality_counts"]
    logger.info("[%s] 主模态计数 routing=%s | contrib_reg=%s | contrib_cls=%s",
                split, c["routing"], c["contrib_reg"], c["contrib_cls"])


if __name__ == "__main__":
    main()
