"""Phase T2：Cross-Operator Evidence Validation（防循环交叉验证，协议冻结版）。

反循环设计（核心）：
  - 选择算子：T1 deletion + BERT re-encode（直接读 T1 detail 的 deletion effect，不重跑）；
  - 评价算子：C1-style train-mean hidden replacement（独立局部扰动，不含 BERT 重编码）；
  - 禁止用 D^del 评价 T1 Top（selection/evaluation circularity）。

匹配池规则（确定性，枚举而非随机，冻结）：
  1. 与 Top 相同 lexical-word 数（同 level：word/phrase2/phrase3）；
  2. 若存在 exact token-budget 候选（n_token 相等）则只用这些；
  3. 否则保留 |n_token − n_token(Top)| 最小的候选；
  4. 排除 Top 本身。

统计量：
  cls：D^{cls,mean} = g_i − g_{i,B}^{mean}（固定原 c*，signed；>0 = 支持原类别）
  reg：D^{reg,mean} = |ŷ_i − ŷ_{i,B}^{mean}|
  G_i^{cross} = D^{mean}_{B*} − mean_{B∈R_i}[D^{mean}_B]
  经验秩尾分数（empirical rank-tail score，非经典显著性 p 值——Top 由相关算子选中，
  不满足 exchangeability 假设）：
      p_i^{rank} = (1 + #{B: D_B ≥ D_{B*}}) / (K_i + 1)
  秩百分位 R_i = 1 − #{B: D_B > D_{B*}} / K_i

字段语义（两概念解耦，2026-09-25 修订）：
  cross_operator_direction ∈ {maintained, reversed, not_applicable}
  evidence_status          ∈ {candidate_cross_operator_positive (cls, D>0),
                              candidate_direction_reversed (cls, D≤0),
                              candidate_cross_operator_magnitude (reg，|Δŷ| 无方向概念),
                              not_evaluable}
  evidence_confidence      ∈ {rank_supported, weak}
  verification_resolution  ∈ {rank_tail_supported, rank_tail_not_reached,
                              insufficient_matched_pool, no_matched_pool}

  说明：`insufficient_matched_pool` 仅表示「候选池不足以达到 5% 秩尾分辨率
  （K<19 ⟺ 1/(K+1)>0.05）」，**不表示该样本证据无效**——它仍有 G^{cross} 与 R_i。

bootstrap：median CI，1000 次，seed=42（冻结）。本脚本一次只跑一个 split。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.utils import get_logger

from experiments.baseline_cross_attn.attribution import compute_text_train_mean
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet
from experiments.baseline_cross_attn.run_text_evidence import load_items

OUT_DIR = Path(__file__).parent / "outputs" / "text_evidence_v1"
E0_CHUNK = 32
MIN_POOL_VERIFIABLE = 19  # 1/(K+1) ≤ 0.05 ⟺ K ≥ 19（冻结）
BOOT_N, BOOT_SEED = 1000, 42  # 冻结

FIELDS = ["id", "target", "top_level", "n_top_words", "n_top_tokens",
          "top_raw_phrase", "top_char_span", "top_del_effect_t1",
          "K_matched", "exact_token_match", "delta_token_min",
          "D_top_mean", "D_pool_mean", "G_cross", "rank_R", "p_rank",
          "cross_operator_direction", "evidence_status", "evidence_confidence",
          "verification_resolution"]

POOL_FIELDS = ["id", "target", "top_level", "rank_in_pool", "is_top",
               "tok_start", "tok_end", "char_start", "char_end", "raw_phrase", "D_mean"]


def e0_forward(model, text_np, audio, vision, am, vm, device):
    preds, logits = [], []
    n = text_np.shape[0]
    with torch.no_grad():
        for a in range(0, n, E0_CHUNK):
            t = torch.from_numpy(text_np[a:a + E0_CHUNK]).to(device)
            p, o, _ = model(t, audio.expand(t.shape[0], -1, -1),
                            vision.expand(t.shape[0], -1, -1),
                            am.expand(t.shape[0], -1), vm.expand(t.shape[0], -1))
            preds.append(p.float().reshape(-1).cpu())
            logits.append(o.float().cpu())
    return torch.cat(preds).numpy(), torch.cat(logits).numpy()


def margin_np(logits: np.ndarray, c_star: int) -> np.ndarray:
    others = np.delete(logits, c_star, axis=1)
    return logits[:, c_star] - others.max(axis=1)


def matched_pool(units: list[dict], top: dict) -> tuple[list[dict], bool]:
    """冻结规则：同 level → exact token 优先 → 最小 token 差 → 排除 Top。"""
    same = [u for u in units
            if u["level"] == top["level"] and (u["ts"], u["te"]) != (top["ts"], top["te"])]
    if not same:
        return [], False
    exact = [u for u in same if u["n_tok"] == top["n_tok"]]
    if exact:
        return exact, True
    dmin = min(abs(u["n_tok"] - top["n_tok"]) for u in same)
    return [u for u in same if abs(u["n_tok"] - top["n_tok"]) == dmin], False


def verdict(target: str, dt: float, p_rank: float, K: int) -> tuple[str, str, str, str]:
    """返回 (direction, evidence_status, confidence, resolution)。"""
    if K == 0:
        return ("not_applicable" if target == "reg" else "undefined",
                "not_evaluable", "weak", "no_matched_pool")
    if target == "reg":
        direction = "not_applicable"
        status = "candidate_cross_operator_magnitude"  # |Δŷ| 为幅度量，无方向概念
    else:
        direction = "maintained" if dt > 0 else "reversed"
        status = ("candidate_cross_operator_positive" if dt > 0
                  else "candidate_direction_reversed")
    if K < MIN_POOL_VERIFIABLE:
        return direction, status, "weak", "insufficient_matched_pool"
    if p_rank <= 0.05:
        return direction, status, "rank_supported", "rank_tail_supported"
    return direction, status, "weak", "rank_tail_not_reached"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "configs" / "default.yaml"))
    ap.add_argument("--split", required=True, choices=("valid", "test", "attach4"))
    ap.add_argument("--output-name", default="text_evidence_v1")
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("T2")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(BOOT_SEED)

    ckpt = torch.load(Path(__file__).parent / "outputs" / "default" / "checkpoints" / "best.pt",
                      map_location=device, weights_only=False)
    model = MultimodalEmotionNet(cfg.model).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    for p in model.parameters():
        p.requires_grad_(False)
    text_ref = compute_text_train_mean(cfg.data.cache_dir)
    log.info("E0(只读) + train-mean reference 已加载（评价算子 = C1-style mean replacement）")

    det = list(csv.DictReader(open(OUT_DIR / f"text_evidence_t1_detail_{args.split}.csv",
                                   encoding="utf-8-sig")))
    by_id: dict[str, list[dict]] = {}
    for d in det:
        u = {"level": d["level"], "ws": int(d["word_start"]), "we": int(d["word_end"]),
             "ts": int(d["tok_start"]), "te": int(d["tok_end"]),
             "cs": int(d["char_start"]), "ce": int(d["char_end"]),
             "n_tok": int(d["n_tokens"]), "raw": d["raw_phrase"],
             "del_cls": float(d["margin_drop_signed"]), "del_reg": float(d["delta_reg_abs"])}
        by_id.setdefault(d["id"], []).append(u)

    items = load_items(cfg, OUT_DIR, args.split)
    rows, pool_rows = [], []
    for sid, item, _raw, _ids, _attn in tqdm(items, desc=f"T2-{args.split}"):
        units = by_id.get(sid, [])
        if not units:
            continue
        ph = [u for u in units if u["level"] != "word"] or units  # 与 T1 的 Top 池规则一致
        top_cls = max(ph, key=lambda u: u["del_cls"])   # 选择算子：T1 deletion
        top_reg = max(ph, key=lambda u: u["del_reg"])

        audio = item["audio"].unsqueeze(0).to(device)
        vision = item["vision"].unsqueeze(0).to(device)
        am, vm = item["audio_mask"].unsqueeze(0).to(device), item["vision_mask"].unsqueeze(0).to(device)
        y0, o0 = e0_forward(model, item["text"].unsqueeze(0).numpy(), audio, vision, am, vm, device)
        y0, o0 = float(y0[0]), o0[0]
        c_star = int(o0.argmax())
        g0 = float(margin_np(o0[None, :], c_star)[0])

        pool_cls, ex_cls = matched_pool(units, top_cls)
        pool_reg, ex_reg = matched_pool(units, top_reg)
        cand_list = list({(u["ts"], u["te"]): u for u in
                          [top_cls, top_reg, *pool_cls, *pool_reg]}.values())
        base = item["text"].unsqueeze(0).numpy()
        t2 = np.repeat(base, len(cand_list), axis=0).copy()
        for j, u in enumerate(cand_list):
            t2[j, u["ts"]:u["te"], :] = text_ref[u["ts"]:u["te"], :]
        y_m, o_m = e0_forward(model, t2, audio, vision, am, vm, device)
        g_m = margin_np(o_m, c_star)
        key = lambda u: (u["ts"], u["te"])
        dreg = {key(u): abs(y0 - float(yv)) for u, yv in zip(cand_list, y_m)}
        dcls = {key(u): float(g0 - gv) for u, gv in zip(cand_list, g_m)}

        for target, top, pool, exf in (("cls", top_cls, pool_cls, ex_cls),
                                       ("reg", top_reg, pool_reg, ex_reg)):
            dmap = dcls if target == "cls" else dreg
            K = len(pool)
            dt = dmap[key(top)]
            if K == 0:
                G = R = p_rank = ""
                dmean = ""
            else:
                dv = np.array([dmap[key(u)] for u in pool])
                G = float(dt - dv.mean())
                R = float(1.0 - (dv > dt).sum() / K)
                p_rank = float((1 + (dv >= dt).sum()) / (K + 1))
                dmean = float(dv.mean())
                order = np.argsort(-dv)
                for rk, oi in enumerate(order, start=1):
                    u = pool[oi]
                    pool_rows.append({
                        "id": sid, "target": target, "top_level": top["level"],
                        "rank_in_pool": rk, "is_top": False,
                        "tok_start": u["ts"], "tok_end": u["te"],
                        "char_start": u["cs"], "char_end": u["ce"],
                        "raw_phrase": u["raw"], "D_mean": round(float(dv[oi]), 9),
                    })
            dirn, status, conf, resolu = verdict(target, dt, p_rank if K else 1.0, K)
            rows.append({
                "id": sid, "target": target, "top_level": top["level"],
                "n_top_words": top["we"] - top["ws"], "n_top_tokens": top["n_tok"],
                "top_raw_phrase": top["raw"], "top_char_span": f'{top["cs"]}-{top["ce"]}',
                "top_del_effect_t1": round(top["del_cls"] if target == "cls" else top["del_reg"], 6),
                "K_matched": K, "exact_token_match": exf if K else "",
                "delta_token_min": "" if not K else 0 if exf else
                min(abs(u["n_tok"] - top["n_tok"]) for u in pool),
                "D_top_mean": round(dt, 9) if K else "",
                "D_pool_mean": round(dmean, 9) if K else "",
                "G_cross": round(G, 9) if K else "", "rank_R": round(R, 6) if K else "",
                "p_rank": round(p_rank, 9) if K else "",
                "cross_operator_direction": dirn, "evidence_status": status,
                "evidence_confidence": conf, "verification_resolution": resolu,
            })

    # ---- 写出主表（含 Top 行插入 pool 明细）----
    out_csv = OUT_DIR / f"text_evidence_t2_{args.split}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    top_rows = []
    for r in rows:
        if r["K_matched"] == "" or int(r["K_matched"]) == 0:
            continue
        cs, ce = r["top_char_span"].split("-")
        top_rows.append({"id": r["id"], "target": r["target"], "top_level": r["top_level"],
                         "rank_in_pool": 0, "is_top": True, "tok_start": "", "tok_end": "",
                         "char_start": cs, "char_end": ce, "raw_phrase": r["top_raw_phrase"],
                         "D_mean": r["D_top_mean"]})
    with open(OUT_DIR / f"text_evidence_t2_pool_{args.split}.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=POOL_FIELDS)
        w.writeheader()
        w.writerows(top_rows + pool_rows)
    log.info("写出 %s（%d 行）+ pool 明细（%d 行）", out_csv, len(rows), len(top_rows) + len(pool_rows))

    # ---- 实现复现验收：从 pool 明细重算 G / R / p_rank 并逐行核对 ----
    pdf = {}
    for r in pool_rows:
        pdf.setdefault((r["id"], r["target"]), []).append(float(r["D_mean"]))
    tops = {(r["id"], r["target"]): float(r["D_mean"]) for r in top_rows}
    dG = dR = dP = 0.0
    n_chk = 0
    for r in rows:
        if r["K_matched"] == "" or int(r["K_matched"]) == 0:
            continue
        k = (r["id"], r["target"])
        dv = np.array(pdf[k]); dt = tops[k]; K = len(dv)
        n_chk += 1
        dG = max(dG, abs((dt - dv.mean()) - float(r["G_cross"])))
        dR = max(dR, abs((1.0 - (dv > dt).sum() / K) - float(r["rank_R"])))
        dP = max(dP, abs(((1 + (dv >= dt).sum()) / (K + 1)) - float(r["p_rank"])))
    impl = {"split": args.split, "n_checked": n_chk,
            "max_abs_diff_G_cross": dG, "max_abs_diff_rank_R": dR, "max_abs_diff_p_rank": dP,
            "verdict": "PASS" if max(dG, dR, dP) < 1e-6 else "FAIL"}
    (OUT_DIR / f"T2_impl_verify_{args.split}.json").write_text(
        json.dumps(impl, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("实现复现验收：%s（G/R/p 最大偏差 %.2e / %.2e / %.2e，n=%d）",
             impl["verdict"], dG, dR, dP, n_chk)

    # ---- dataset 级汇总 + bootstrap CI ----
    rng = np.random.default_rng(BOOT_SEED)
    status_keys = ("candidate_cross_operator_positive", "candidate_direction_reversed",
                   "candidate_cross_operator_magnitude", "not_evaluable")
    resolu_keys = ("rank_tail_supported", "rank_tail_not_reached",
                   "insufficient_matched_pool", "no_matched_pool")
    summary = {"split": args.split,
               "protocol": "cross-operator: select=T1 deletion+reencode, evaluate=C1 train-mean "
               "replacement; matched pool enumerated (same word count, exact token budget else "
               "min |Δtoken|, Top excluded); frozen 2026-09-25",
               "min_pool_verifiable": MIN_POOL_VERIFIABLE, "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED},
               "impl_verify": impl,
               "note_p_rank": "p_rank 为经验秩尾分数（empirical rank-tail score），非经典显著性 p 值："
               "Top 由相关算子 D^del 选出，不满足置换检验的 exchangeability 假设",
               "note_insufficient": "insufficient_matched_pool 仅表示候选池 K<19、无法达到 5% 秩尾分辨率，"
               "不表示证据无效（该样本仍有 G_cross 与 rank_R）"}
    for target in ("cls", "reg"):
        sub = [r for r in rows if r["target"] == target and r["G_cross"] != ""]
        g = np.array([float(r["G_cross"]) for r in sub])
        r_pct = np.array([float(r["rank_R"]) for r in sub])
        boots = [float(np.median(g[rng.integers(0, len(g), len(g))])) for _ in range(BOOT_N)]
        ok = [r for r in sub if r["verification_resolution"] == "rank_tail_supported"]
        g_ok = np.array([float(r["G_cross"]) for r in ok]) if ok else np.array([])
        summary[target] = {
            "n_with_pool": len(sub),
            "G_cross": {"median": float(np.median(g)), "p25": float(np.percentile(g, 25)),
                        "p75": float(np.percentile(g, 75)), "p90": float(np.percentile(g, 90)),
                        "gt0_rate": float((g > 0).mean()),
                        "median_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]},
            "median_rank_R": float(np.median(r_pct)),
            "G_cross_rank_supported_only": ({"median": float(np.median(g_ok)),
                                             "gt0_rate": float((g_ok > 0).mean()),
                                             "n": int(len(g_ok))} if len(g_ok) else None),
            "evidence_status_counts": {s: sum(1 for r in rows if r["target"] == target and r["evidence_status"] == s)
                                       for s in status_keys},
            "verification_resolution_counts": {s: sum(1 for r in rows if r["target"] == target and r["verification_resolution"] == s)
                                               for s in resolu_keys},
        }
    (OUT_DIR / f"text_evidence_t2_{args.split}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("汇总写出；cls median G=%.4f, reg median G=%.4f",
             summary["cls"]["G_cross"]["median"], summary["reg"]["G_cross"]["median"])


if __name__ == "__main__":
    main()
