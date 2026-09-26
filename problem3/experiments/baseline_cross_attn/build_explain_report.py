"""Phase D：附件 4 最终解释产物（CSV + 解释卡），合并 C1 / C2 / C3v2 / T1 / T2 / D-L。

产物（outputs/explain_phaseD/）：
  predictions_with_explanation.csv   20 行宽表（样本级）
  evidence_by_target.csv             40 行长表（样本 × evidence_target，两目标不混用）
  cards/card_{id}.md                 逐样本解释卡（含 target-specific Primary Evidence 区块）
  figures/case_*.png                 复用解释卡图（attention 标注 diagnostic）
  phaseD_report.json                 字段覆盖自检 + 来源哈希 + 红线 + joint 公式 valid 校验

本版落实审阅意见（Phase D-L）：
  §1 A/V 直接局部时序定位（local_occlusion_*.csv）→ 原始时间区间 / keyframe
  §2 evidence_modality → av_local_evidence_modality（A/V 诊断），新增真正的主证据字段
  §3 short_sequence 不留空：localization_role 与 faithfulness_eval_status 解耦
  §4 解释卡新增 target-specific Primary Evidence 区块，其余降为 supporting diagnostics
  §5 报告层单一 main_reference_modality（joint = 分类/回归两任务等权，公式预定义）
  §6 修正 C3 红线措辞
"""
import argparse
import csv
import glob
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.utils import get_logger

EXP_DIR = Path(__file__).parent
ATT = EXP_DIR / "outputs" / "attribution_v1"
TE = EXP_DIR / "outputs" / "text_evidence_v1"
EXPLAIN_SRC = EXP_DIR / "outputs" / "explain_fix_v1"
FIGS_SRC = EXP_DIR / "outputs" / "explain_fix_v2"   # 图例/标题措辞修正版（仅展示层差异）

TGT = {"cls": "cls", "reg": "regression"}          # C2/C3 CSV 的目标命名
VARIANT = {"reg": "sensitivity", "cls": "supportive"}
MODS = ("text", "audio", "vision")
DIR_EPS = 1.0e-3                                   # 报告层方向判定阈值（固定，不调参）


def direction_of(target: str, signed) -> str:
    """分类：supportive(>+eps) / suppressive(<-eps) / near_zero；回归：not_applicable。

    避免把负 margin drop 的最优窗口误读为"支持当前类别的关键证据"——它实为
    counter-evidence（删除后原类别 margin 反而上升）。
    """
    if target != "cls" or signed in ("", None):
        return "not_applicable"
    s = float(signed)
    return "supportive" if s > DIR_EPS else ("suppressive" if s < -DIR_EPS else "near_zero")


def rd(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def fnum(v, nd=6):
    return "" if v in ("", None) else round(float(v), nd)


def joint_contribution(c_row: dict) -> dict:
    """报告层聚合：joint 贡献 = 分类/回归两任务等权平均（公式预定义，不用附件4调参）。

    仅用于满足结果文件「单一主要参考模态」的汇总需求，不参与模型预测。
    """
    j = {m: 0.5 * (float(c_row[f"contrib_reg_{m}"] or 0) + float(c_row[f"contrib_cls_{m}"] or 0))
         for m in MODS}
    return j


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(EXP_DIR / "configs" / "default.yaml"))
    ap.add_argument("--output-name", default="explain_phaseD")
    args = ap.parse_args()
    load_config(args.config)  # 校验配置可加载
    out = EXP_DIR / "outputs" / args.output_name
    (out / "cards").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    log = get_logger("phaseD")

    # ---------- 载入各阶段产物 ---------- #
    ex_rows = {r["id"]: r for r in rd(EXPLAIN_SRC / "predictions_with_explanation.csv")}
    order = [r["id"] for r in rd(EXPLAIN_SRC / "predictions_with_explanation.csv")]
    c1 = {r["id"]: r for r in rd(ATT / "modality_contribution_attach4.csv")}
    t1 = {r["id"]: r for r in rd(TE / "text_evidence_t1_attach4.csv")}
    t2 = {(r["id"], r["target"]): r for r in rd(TE / "text_evidence_t2_attach4.csv")}
    ig = {(r["id"], r["target"], r["modality"]): r
          for r in rd(ATT / "ig_frame_importance_attach4.csv")}
    c3v = {(r["id"], r["target"], r["variant"], r["modality"]): r
           for r in rd(ATT / "faithfulness_test_attach4.csv")}
    loc = {(r["id"], r["modality"], r["target"]): r
           for r in rd(TE / "local_occlusion_attach4.csv")}

    # joint 公式先在 valid 上校验（预定义，不调参），再用于附件 4
    valid_rows = rd(ATT / "modality_contribution_valid.csv")
    v_joint = [(joint_contribution(r), r) for r in valid_rows]
    v_argmax = {m: 0 for m in MODS}
    for j, r in v_joint:
        v_argmax[max(j, key=j.get)] += 1
    joint_valid_check = {"n": len(valid_rows), "argmax_counts": v_argmax,
                         "reg_main_counts": {m: sum(1 for r in valid_rows if r["main_contributing_modality_reg"] == m) for m in MODS},
                         "cls_main_counts": {m: sum(1 for r in valid_rows if r["main_contributing_modality_cls"] == m) for m in MODS},
                         "note": "joint = 0.5*(contrib_reg + contrib_cls)：在 validation 上做**实现 sanity check**"
                                 "并**冻结该预定义等权聚合公式**（报告层 summary operator，非训练/验证选优参数；"
                                 "valid 上的模态占比不构成 1/2:1/2 最优性的证明），随后原样应用于附件 4"}

    # ---------- 组装 ---------- #
    ET = ("cls", "reg")
    FIELDS = (["id", "raw_text", "pred", "cls_pred_idx", "cls_pred",
               "routing_w_text", "routing_w_audio", "routing_w_vision", "main_routing_modality",
               "contrib_reg_text", "contrib_reg_audio", "contrib_reg_vision", "main_contributing_modality_reg",
               "contrib_cls_text", "contrib_cls_audio", "contrib_cls_vision", "main_contributing_modality_cls",
               "contrib_status_reg", "contrib_status_cls",
               "delta_reg_text", "delta_reg_audio", "delta_reg_vision",
               "delta_cls_text", "delta_cls_audio", "delta_cls_vision",
               "joint_contrib_text", "joint_contrib_audio", "joint_contrib_vision", "main_reference_modality"]
              + [f"{p}_{t}" for t in ET for p in
                 ("primary_evidence_modality", "primary_evidence_type", "primary_evidence_location",
                  "primary_text_phrase", "primary_text_char_span",
                  "primary_frame_start", "primary_frame_end",
                  "primary_time_start_sec", "primary_time_end_sec", "primary_keyframe_sec",
                  "primary_effect", "primary_effect_abs", "primary_effect_signed",
                  "primary_evidence_direction", "primary_selection_mode",
                  "evidence_role", "evidence_confidence", "faithfulness_eval_status",
                  "av_local_evidence_modality", "av_local_modality_is_primary",
                  "av_local_ig_top5_mass", "av_local_ig_top5_lift", "av_local_ig_numeric_status",
                  "av_local_occlusion_drop", "av_local_random_drop_mean", "av_local_faithfulness_gain",
                  "av_local_faithfulness_variant", "av_local_valid_len")]
              + ["text_evidence_status", "text_n_words", "text_truncated", "truncation_boundary_partial",
                 "text_top_reg_phrase", "text_top_reg_char_span", "text_top_reg_delta_signed", "text_top_reg_effect_abs",
                 "text_top_cls_phrase", "text_top_cls_char_span", "text_top_cls_margin_drop",
                 "text_top_cls_sens_phrase", "text_top_cls_sens_abs"]
              + [f"text_cross_op_{t}_{k}" for t in ET for k in
                 ("phrase", "K", "gain", "rank", "p_rank", "direction", "status", "confidence", "resolution")]
              + ["duration_sec", "audio_len", "vision_len", "audio_step_ms", "vision_step_ms",
                 "attn_diagnostic_top_frames", "attn_diagnostic_top5_mass", "attn_diagnostic_concentration",
                 "text_token_top3_diagnostic"])

    def av_local_block(sid: str, t: str) -> dict:
        main = c1[sid][f"main_contributing_modality_{t}"]
        if main in ("audio", "vision"):
            mod, primary = main, True
        else:
            ca, cv = float(c1[sid][f"contrib_{t}_audio"] or 0), float(c1[sid][f"contrib_{t}_vision"] or 0)
            mod, primary = ("audio" if ca >= cv else "vision"), False
        g = ig.get((sid, TGT[t], mod), {})
        fa = c3v.get((sid, TGT[t], VARIANT[t], mod), {})
        signed = t == "cls"
        return {
            f"av_local_evidence_modality_{t}": mod,
            f"av_local_modality_is_primary_{t}": primary,
            f"av_local_ig_top5_mass_{t}": fnum(g.get("top5_mass")),
            f"av_local_ig_top5_lift_{t}": fnum(g.get("top5_lift")),
            f"av_local_ig_numeric_status_{t}": g.get("ig_numeric_status", ""),
            f"av_local_occlusion_drop_{t}": fnum(fa.get("d_top_signed" if signed else "d_top_abs")),
            f"av_local_random_drop_mean_{t}": fnum(fa.get("d_rand_mean_signed" if signed else "d_rand_mean_abs")),
            f"av_local_faithfulness_gain_{t}": fnum(fa.get("faithfulness_gain_signed" if signed else "faithfulness_gain_abs")),
            f"av_local_faithfulness_variant_{t}": VARIANT[t],
            f"av_local_valid_len_{t}": fa.get("valid_len", g.get("valid_len", "")),
        }

    def primary_block(sid: str, t: str) -> dict:
        """target-specific 主证据：由 C1 主要贡献模态决定，并落到原素材坐标。"""
        a = t1[sid]
        main = c1[sid][f"main_contributing_modality_{t}"]
        d = {f"primary_evidence_modality_{t}": main}
        if main == "text":
            if t == "cls":
                ph, span = a["top_cls_support_raw_phrase"], f'{a["top_cls_support_char_start"]}-{a["top_cls_support_char_end"]}'
                eff_s, eff_a = a["top_cls_margin_drop"], a["top_cls_sens_abs"]
            else:
                ph, span = a["top_reg_raw_phrase"], f'{a["top_reg_char_start"]}-{a["top_reg_char_end"]}'
                eff_s, eff_a = a["top_reg_delta_signed"], a["top_reg_effect_abs"]
            d.update({
                f"primary_evidence_type_{t}": "text_phrase",
                f"primary_evidence_location_{t}": f'text phrase "{ph}" (char {span})',
                f"primary_text_phrase_{t}": ph, f"primary_text_char_span_{t}": span,
                f"primary_frame_start_{t}": "", f"primary_frame_end_{t}": "",
                f"primary_time_start_sec_{t}": "", f"primary_time_end_sec_{t}": "", f"primary_keyframe_sec_{t}": "",
                f"primary_effect_{t}": fnum(eff_s), f"primary_effect_abs_{t}": fnum(eff_a),
                f"primary_effect_signed_{t}": fnum(eff_s),
                f"primary_evidence_direction_{t}": direction_of(t, eff_s),
                f"primary_selection_mode_{t}": "text_phrase",
                # 角色与置信解耦：它是报告层选出的「主要局部证据候选」，置信度来自 T2 跨算子验证
                f"evidence_role_{t}": "primary_candidate",
                f"evidence_confidence_{t}": t2.get((sid, t), {}).get("evidence_confidence", "weak"),
                f"faithfulness_eval_status_{t}": "not_applicable",
            })
            return d
        # audio / vision：直接局部时序 occlusion 定位
        loc_row = loc.get((sid, main, t), {})
        ts, te, tk = loc_row.get("time_start_sec", ""), loc_row.get("time_end_sec", ""), loc_row.get("keyframe_time_sec", "")
        fs, fe = loc_row.get("frame_start", ""), loc_row.get("frame_end", "")
        st_ = loc_row.get("eval_status", "not_evaluable")
        if st_ == "ok":
            human = (f'{main} {ts}-{te} s (frame {fs}-{fe}, keyframe {tk} s)')
            ev = "primary_av_interval"
        else:
            human = f"not_evaluable（{main} valid_len={loc_row.get('valid_len','')}，{st_}）"
            ev = "not_evaluable"
        d.update({
            f"primary_evidence_type_{t}": ev,
            f"primary_evidence_location_{t}": human,
            f"primary_text_phrase_{t}": "", f"primary_text_char_span_{t}": "",
            f"primary_frame_start_{t}": fs, f"primary_frame_end_{t}": fe,
            f"primary_time_start_sec_{t}": ts, f"primary_time_end_sec_{t}": te, f"primary_keyframe_sec_{t}": tk,
            f"primary_effect_{t}": loc_row.get("effect_primary", ""),
            f"primary_effect_abs_{t}": loc_row.get("effect_primary_abs", ""),
            f"primary_effect_signed_{t}": loc_row.get("effect_primary_signed", ""),
            f"primary_evidence_direction_{t}": direction_of(t, loc_row.get("effect_primary_signed", "")),
            f"primary_selection_mode_{t}": loc_row.get("selection_mode", ""),
            # 角色与置信解耦：报告层主要局部证据候选；置信度=auxiliary（该定位未通过 faithfulness）
            f"evidence_role_{t}": "primary_candidate",
            f"evidence_confidence_{t}": "auxiliary",
            f"faithfulness_eval_status_{t}": st_,
        })
        return d

    rows = []
    for sid in order:
        e, c, a = ex_rows[sid], c1[sid], t1[sid]
        j = joint_contribution(c)
        row = {
            "id": sid, "raw_text": a["raw_text"], "pred": fnum(e["pred"]),
            "cls_pred_idx": e["cls_pred_idx"], "cls_pred": e["cls_pred"],
            "routing_w_text": fnum(c["routing_w_text"], 4), "routing_w_audio": fnum(c["routing_w_audio"], 4),
            "routing_w_vision": fnum(c["routing_w_vision"], 4), "main_routing_modality": c["main_routing_modality"],
            "contrib_reg_text": fnum(c["contrib_reg_text"], 4), "contrib_reg_audio": fnum(c["contrib_reg_audio"], 4),
            "contrib_reg_vision": fnum(c["contrib_reg_vision"], 4),
            "main_contributing_modality_reg": c["main_contributing_modality_reg"],
            "contrib_cls_text": fnum(c["contrib_cls_text"], 4), "contrib_cls_audio": fnum(c["contrib_cls_audio"], 4),
            "contrib_cls_vision": fnum(c["contrib_cls_vision"], 4),
            "main_contributing_modality_cls": c["main_contributing_modality_cls"],
            "contrib_status_reg": c["status_reg"], "contrib_status_cls": c["status_cls"],
            # §14.4 红线：幅度 C_m 与方向 Δ_m 必须成对给出（否则"贡献大"易被误读为"正向支持"）
            "delta_reg_text": fnum(c["delta_reg_text"]), "delta_reg_audio": fnum(c["delta_reg_audio"]),
            "delta_reg_vision": fnum(c["delta_reg_vision"]),
            "delta_cls_text": fnum(c["delta_cls_text"]), "delta_cls_audio": fnum(c["delta_cls_audio"]),
            "delta_cls_vision": fnum(c["delta_cls_vision"]),
            "joint_contrib_text": round(j["text"], 4), "joint_contrib_audio": round(j["audio"], 4),
            "joint_contrib_vision": round(j["vision"], 4),
            "main_reference_modality": max(j, key=j.get),
            "text_evidence_status": a["evidence_status"], "text_n_words": a["n_words"],
            "text_truncated": a["text_truncated"], "truncation_boundary_partial": a["truncation_boundary_partial"],
            "text_top_reg_phrase": a["top_reg_raw_phrase"],
            "text_top_reg_char_span": f'{a["top_reg_char_start"]}-{a["top_reg_char_end"]}',
            "text_top_reg_delta_signed": a["top_reg_delta_signed"], "text_top_reg_effect_abs": a["top_reg_effect_abs"],
            "text_top_cls_phrase": a["top_cls_support_raw_phrase"],
            "text_top_cls_char_span": f'{a["top_cls_support_char_start"]}-{a["top_cls_support_char_end"]}',
            "text_top_cls_margin_drop": a["top_cls_margin_drop"],
            "text_top_cls_sens_phrase": a["top_cls_sens_raw_phrase"], "text_top_cls_sens_abs": a["top_cls_sens_abs"],
            "duration_sec": e["duration_sec"], "audio_len": e["audio_len"], "vision_len": e["vision_len"],
            "audio_step_ms": e["audio_step_ms"], "vision_step_ms": e["vision_step_ms"],
            "attn_diagnostic_top_frames": e["attn_diagnostic_top_frames"],
            "attn_diagnostic_top5_mass": e["attn_diagnostic_top5_mass"],
            "attn_diagnostic_concentration": e["attn_diagnostic_concentration"],
            "text_token_top3_diagnostic": e["text_token_top3_diagnostic"],
        }
        for t in ET:
            k = t2.get((sid, t), {})
            row[f"text_cross_op_{t}_phrase"] = k.get("top_raw_phrase", "")
            row[f"text_cross_op_{t}_K"] = k.get("K_matched", "")
            row[f"text_cross_op_{t}_gain"] = k.get("G_cross", "")
            row[f"text_cross_op_{t}_rank"] = k.get("rank_R", "")
            row[f"text_cross_op_{t}_p_rank"] = k.get("p_rank", "")
            row[f"text_cross_op_{t}_direction"] = k.get("cross_operator_direction", "")
            row[f"text_cross_op_{t}_status"] = k.get("evidence_status", "")
            row[f"text_cross_op_{t}_confidence"] = k.get("evidence_confidence", "")
            row[f"text_cross_op_{t}_resolution"] = k.get("verification_resolution", "")
            row.update(av_local_block(sid, t))
            row.update(primary_block(sid, t))
        rows.append(row)

    with open(out / "predictions_with_explanation.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    # ---------- 长表 ---------- #
    LF = ["id", "evidence_target", "primary_evidence_modality", "primary_evidence_type",
          "primary_evidence_location", "primary_text_phrase", "primary_text_char_span",
          "primary_frame_start", "primary_frame_end", "primary_time_start_sec", "primary_time_end_sec",
          "primary_keyframe_sec", "primary_effect", "primary_effect_abs", "primary_effect_signed",
          "primary_evidence_direction",
          "primary_selection_mode",
          "evidence_role", "evidence_confidence", "faithfulness_eval_status",
          "av_local_evidence_modality", "av_local_modality_is_primary", "av_local_faithfulness_variant",
          "av_local_ig_top5_mass", "av_local_ig_top5_lift", "av_local_ig_numeric_status",
          "av_local_occlusion_drop", "av_local_random_drop_mean", "av_local_faithfulness_gain", "av_local_valid_len",
          "text_top_phrase", "text_top_char_span",
          "delta_text", "delta_audio", "delta_vision",
          "cross_op_gain", "cross_op_rank", "cross_op_p_rank", "cross_op_direction",
          "cross_op_status", "cross_op_confidence", "cross_op_resolution"]
    lrows = []
    for r in rows:
        for t, tname in (("cls", "classification"), ("reg", "regression")):
            lrows.append({
                "id": r["id"], "evidence_target": tname,
                "primary_evidence_modality": r[f"primary_evidence_modality_{t}"],
                "primary_evidence_type": r[f"primary_evidence_type_{t}"],
                "primary_evidence_location": r[f"primary_evidence_location_{t}"],
                "primary_text_phrase": r[f"primary_text_phrase_{t}"],
                "primary_text_char_span": r[f"primary_text_char_span_{t}"],
                "primary_frame_start": r[f"primary_frame_start_{t}"],
                "primary_frame_end": r[f"primary_frame_end_{t}"],
                "primary_time_start_sec": r[f"primary_time_start_sec_{t}"],
                "primary_time_end_sec": r[f"primary_time_end_sec_{t}"],
                "primary_keyframe_sec": r[f"primary_keyframe_sec_{t}"],
                "primary_effect": r[f"primary_effect_{t}"],
                "primary_effect_abs": r[f"primary_effect_abs_{t}"],
                "primary_effect_signed": r[f"primary_effect_signed_{t}"],
                "primary_evidence_direction": r[f"primary_evidence_direction_{t}"],
                "primary_selection_mode": r[f"primary_selection_mode_{t}"],
                "evidence_role": r[f"evidence_role_{t}"],
                "evidence_confidence": r[f"evidence_confidence_{t}"],
                "faithfulness_eval_status": r[f"faithfulness_eval_status_{t}"],
                "av_local_evidence_modality": r[f"av_local_evidence_modality_{t}"],
                "av_local_modality_is_primary": r[f"av_local_modality_is_primary_{t}"],
                "av_local_faithfulness_variant": r[f"av_local_faithfulness_variant_{t}"],
                "av_local_ig_top5_mass": r[f"av_local_ig_top5_mass_{t}"],
                "av_local_ig_top5_lift": r[f"av_local_ig_top5_lift_{t}"],
                "av_local_ig_numeric_status": r[f"av_local_ig_numeric_status_{t}"],
                "av_local_occlusion_drop": r[f"av_local_occlusion_drop_{t}"],
                "av_local_random_drop_mean": r[f"av_local_random_drop_mean_{t}"],
                "av_local_faithfulness_gain": r[f"av_local_faithfulness_gain_{t}"],
                "av_local_valid_len": r[f"av_local_valid_len_{t}"],
                "text_top_phrase": r[f"primary_text_phrase_{t}"] if r[f"primary_evidence_modality_{t}"] == "text"
                else (r["text_top_cls_phrase"] if t == "cls" else r["text_top_reg_phrase"]),
                "text_top_char_span": r[f"primary_text_char_span_{t}"] if r[f"primary_evidence_modality_{t}"] == "text"
                else (r["text_top_cls_char_span"] if t == "cls" else r["text_top_reg_char_span"]),
                "delta_text": r[f"delta_{t}_text"], "delta_audio": r[f"delta_{t}_audio"],
                "delta_vision": r[f"delta_{t}_vision"],
                "cross_op_gain": r[f"text_cross_op_{t}_gain"], "cross_op_rank": r[f"text_cross_op_{t}_rank"],
                "cross_op_p_rank": r[f"text_cross_op_{t}_p_rank"],
                "cross_op_direction": r[f"text_cross_op_{t}_direction"],
                "cross_op_status": r[f"text_cross_op_{t}_status"],
                "cross_op_confidence": r[f"text_cross_op_{t}_confidence"],
                "cross_op_resolution": r[f"text_cross_op_{t}_resolution"],
            })
    with open(out / "evidence_by_target.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=LF, extrasaction="ignore")
        w.writeheader(); w.writerows(lrows)

    # ---------- 解释卡 ---------- #
    GLOSSARY = (
        "> **名词速查**：routing weight＝门控路由权重（网络内部如何分配三个分支，**不是**贡献度）；"
        "contribution＝扰动式模态贡献（删除/替换某模态后输出变化幅度，$C_m$）；"
        "Δ_m＝同一扰动的**带符号**变化（作用方向）；"
        "margin＝分类边界（正确类 logit 减最强其他类 logit）；"
        "IG＝Integrated Gradients 积分梯度（逐帧重要度，本报告仅作辅助线索）；"
        "occlusion＝遮挡/替换一小段后看输出变化；"
        "faithfulness gain＝「Top 窗口」删除效应减「匹配随机窗口」平均效应的差；"
        "gain>0 表示在该删除协议下 Top 窗口影响高于随机平均，**不等于**已获得强 faithfulness——"
        "解释可信度还需结合 bootstrap CI、样本级状态与跨算子结果综合判断。")
    for r in rows:
        sid = r["id"]
        parts = [f"# 解释卡 · 样本 {sid}", "", GLOSSARY, "", "## 1. 预测结果",
                 f"- 情感强度（回归）：**{r['pred']}**（范围 −3 ~ +3，越大越正面）",
                 f"- 情感极性（分类）：**{r['cls_pred']}**", ""]
        # 主证据区块
        parts.append("## 2. 关键证据定位（Primary Evidence，按任务分开）")
        for t, label in (("cls", "分类"), ("reg", "回归")):
            mm = r[f"primary_evidence_modality_{t}"]
            parts += [f"**{label}**",
                      f"- 主要参考模态：**{mm}**（依据：扰动式模态贡献 $C_m$ 最大）",
                      f"- 证据位置：{r[f'primary_evidence_location_{t}']}",
                      f"- 局部效应：{r[f'primary_effect_{t}']}"
                      f"（signed={r[f'primary_effect_signed_{t}']}，abs={r[f'primary_effect_abs_{t}']}）",
                      f"- **效应方向**：{r[f'primary_evidence_direction_{t}']}"
                      + ("（suppressive＝该片段删除后原预测类 margin **上升**，属反证/抑制性局部线索，"
                         "**不是**支持当前类别的证据）" if r[f'primary_evidence_direction_{t}'] == "suppressive"
                         else ("（该局部片段支持原预测类别）" if r[f'primary_evidence_direction_{t}'] == "supportive"
                               else "")),
                      f"- 证据角色：{r[f'evidence_role_{t}']}（报告层主要局部证据**候选**）　|　"
                      f"证据置信：{r[f'evidence_confidence_{t}']}　|　局部验证状态：{r[f'faithfulness_eval_status_{t}']}",
                      f"- 窗口选择模式：{r[f'primary_selection_mode_{t}']}"
                      + ("（存在支持性窗口，取支持效应最强者）" if r[f'primary_selection_mode_{t}'] == "supportive_top"
                         else ("（**无支持性窗口**，回退取抑制作用最强者＝最强反证线索）"
                               if r[f'primary_selection_mode_{t}'] == "suppressive_fallback" else ""))]
            if mm == "text":
                parts.append(f"- 跨扰动算子一致性：{r[f'text_cross_op_{t}_status']}"
                             f"（rank={r[f'text_cross_op_{t}_rank']}，K={r[f'text_cross_op_{t}_K']}，"
                             f"confidence={r[f'text_cross_op_{t}_confidence']}）")
            parts.append("")
        # 报告层汇总
        parts += ["## 3. 汇总「主要参考模态」（报告层）",
                  f"- joint contribution（分类/回归等权）：text={r['joint_contrib_text']} / "
                  f"audio={r['joint_contrib_audio']} / vision={r['joint_contrib_vision']}",
                  f"- **main_reference_modality = {r['main_reference_modality']}**"
                  f"（仅供结果文件单一字段汇总，不参与预测）",
                  f"- 分任务主要贡献模态：分类={r['main_contributing_modality_cls']}，回归={r['main_contributing_modality_reg']}",
                  ""]
        # supporting diagnostics
        parts += ["## 4. 支撑性诊断（Supporting Diagnostics）",
                  "### 4.1 Routing Weight（路由权重，**非**贡献度）",
                  f"- text={r['routing_w_text']} / audio={r['routing_w_audio']} / vision={r['routing_w_vision']}"
                  f"　|　主要路由模态={r['main_routing_modality']}",
                  "### 4.2 扰动式模态贡献（Contribution：幅度 $C_m$ + **方向 $\\Delta_m$**，成对给出）",
                  f"- 回归：text C={r['contrib_reg_text']} Δ={r['delta_reg_text']} ／ "
                  f"audio C={r['contrib_reg_audio']} Δ={r['delta_reg_audio']} ／ "
                  f"vision C={r['contrib_reg_vision']} Δ={r['delta_reg_vision']}（{r['contrib_status_reg']}）",
                  f"- 分类：text C={r['contrib_cls_text']} Δ={r['delta_cls_text']} ／ "
                  f"audio C={r['contrib_cls_audio']} Δ={r['delta_cls_audio']} ／ "
                  f"vision C={r['contrib_cls_vision']} Δ={r['delta_cls_vision']}（{r['contrib_status_cls']}）",
                  "　（$C_m$=作用**幅度**、$\\Delta_m$=作用**方向**；幅度大不等于正向支持——须成对阅读）",
                  "### 4.3 文本候选证据（T1 删除重编码 + T2 跨算子一致性）",
                  f"- 分类支持片段：`{r['text_top_cls_phrase']}`（char {r['text_top_cls_char_span']}，"
                  f"margin drop={r['text_top_cls_margin_drop']}）",
                  f"- 回归强影响片段：`{r['text_top_reg_phrase']}`（char {r['text_top_reg_char_span']}，"
                  f"Δ_signed={r['text_top_reg_delta_signed']}）",
                  "### 4.4 音频/视觉局部重要度（IG，辅助线索）",
                  f"- 分类（{r['av_local_evidence_modality_cls']}）：top5_mass={r['av_local_ig_top5_mass_cls']}，"
                  f"lift={r['av_local_ig_top5_lift_cls']}，numeric_status={r['av_local_ig_numeric_status_cls']}",
                  f"- 回归（{r['av_local_evidence_modality_reg']}）：top5_mass={r['av_local_ig_top5_mass_reg']}，"
                  f"lift={r['av_local_ig_top5_lift_reg']}，numeric_status={r['av_local_ig_numeric_status_reg']}",
                  "### 4.5 Occlusion 忠实性验证",
                  f"- 分类（{r['av_local_faithfulness_variant_cls']}）：drop={r['av_local_occlusion_drop_cls']}，"
                  f"random={r['av_local_random_drop_mean_cls']}，gain={r['av_local_faithfulness_gain_cls']}",
                  f"- 回归（{r['av_local_faithfulness_variant_reg']}）：drop={r['av_local_occlusion_drop_reg']}，"
                  f"random={r['av_local_random_drop_mean_reg']}，gain={r['av_local_faithfulness_gain_reg']}",
                  ""]
        parts += ["## 5. 证据状态小结",
                  f"- 文本候选状态：{r['text_evidence_status']}"
                  f"（截断={r['text_truncated']}，末端词内截断={r['truncation_boundary_partial']}）",
                  f"- 音频/视觉局部定位：证据角色 = **primary_candidate**（报告层主要局部证据候选），"
                  f"证据置信 = **auxiliary**（该定位未通过删除式 faithfulness 检验，不解释为因果证据）",
                  "- attention 相关列（attn_diagnostic_*）与文本 token Top-3 均为 **诊断量**，不作为关键证据。"]
        (out / "cards" / f"card_{sid.replace('$','-').replace('/','_')}.md").write_text("\n".join(parts), encoding="utf-8")

    n_png = 0
    for p in glob.glob(str(FIGS_SRC / "figures" / "case_*.png")):
        shutil.copy2(p, out / "figures" / Path(p).name)
        n_png += 1

    report = {
        "n_samples": len(rows), "n_long_rows": len(lrows), "n_cards": len(rows), "n_figures_copied": n_png,
        "field_coverage": {k: sum(1 for r in rows if r[k] != "") for k in FIELDS},
        "empty_columns": [k for k in FIELDS if all(r[k] == "" for r in rows)],
        "faithfulness_eval_status_counts": {
            f"{t}": {s: sum(1 for r in rows if r[f"faithfulness_eval_status_{t}"] == s)
                     for s in {r[f"faithfulness_eval_status_{t}"] for r in rows}} for t in ET},
        "primary_evidence_modality_counts": {
            f"{t}": {m: sum(1 for r in rows if r[f"primary_evidence_modality_{t}"] == m) for m in MODS} for t in ET},
        "primary_evidence_direction_counts": {
            f"{t}": {d: sum(1 for r in rows if r[f"primary_evidence_direction_{t}"] == d)
                     for d in {r[f"primary_evidence_direction_{t}"] for r in rows}} for t in ET},
        "primary_selection_mode_counts": {
            f"{t}": {d: sum(1 for r in rows if r[f"primary_selection_mode_{t}"] == d)
                     for d in {r[f"primary_selection_mode_{t}"] for r in rows}} for t in ET},
        "evidence_role_counts": {
            f"{t}": {d: sum(1 for r in rows if r[f"evidence_role_{t}"] == d)
                     for d in {r[f"evidence_role_{t}"] for r in rows}} for t in ET},
        "evidence_confidence_counts": {
            f"{t}": {d: sum(1 for r in rows if r[f"evidence_confidence_{t}"] == d)
                     for d in {r[f"evidence_confidence_{t}"] for r in rows}} for t in ET},
        "main_reference_modality_counts": {m: sum(1 for r in rows if r["main_reference_modality"] == m) for m in MODS},
        "joint_formula_valid_check": joint_valid_check,
        "sources": {p.name: sha16(p) for p in (
            EXPLAIN_SRC / "predictions_with_explanation.csv", ATT / "modality_contribution_attach4.csv",
            ATT / "ig_frame_importance_attach4.csv", ATT / "faithfulness_test_attach4.csv",
            TE / "text_evidence_t1_attach4.csv", TE / "text_evidence_t2_attach4.csv",
            TE / "local_occlusion_attach4.csv")},
        "red_lines": [
            "gate → routing weight（不得称贡献度）",
            "attention / 文本 token Top-3 → diagnostic only",
            "A/V 局部定位 → evidence_role=primary_candidate 但 evidence_confidence=auxiliary："
            "L1-sensitivity IG 未通过删除检验；positive-signed supportive IG 仅呈弱方向性信号"
            "（median 正、CI 未跨 0，但效应量 ~1e-3、样本胜率 ~55%），故置信度不升级；"
            "「主要局部证据候选」仅表示报告层选择，不解释为因果证据",
            "short_sequence → 显式标注，不留空、不解释为局部集中性",
        ],
    }
    (out / "phaseD_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Phase D：%d 宽表 + %d 长表 + %d 卡片 + %d 图", len(rows), len(lrows), len(rows), n_png)
    log.info("空列=%s | 主证据模态(分类)=%s | main_reference_modality=%s",
             report["empty_columns"] or "无", report["primary_evidence_modality_counts"]["cls"],
             report["main_reference_modality_counts"])
    log.info("faithfulness_eval_status=%s", report["faithfulness_eval_status_counts"])
    log.info("primary_evidence_direction=%s", report["primary_evidence_direction_counts"])
    log.info("primary_selection_mode=%s", report["primary_selection_mode_counts"])
    log.info("evidence_role=%s | evidence_confidence=%s",
             report["evidence_role_counts"], report["evidence_confidence_counts"])
    log.info("joint 公式 valid 实现 sanity check（公式已冻结）：%s", joint_valid_check["argmax_counts"])


if __name__ == "__main__":
    main()
