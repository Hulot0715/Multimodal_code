"""Phase D-L：Audio/Vision 直接局部时序定位（Direct Local Temporal Occlusion）。

动机（审阅意见 P0）：附件 4 需要「关键证据 → 原始语音时段 / 视觉关键帧」，
而 C3v2 已证明 L1-IG magnitude 排序在 A/V 上未通过 deletion faithfulness，
因此**不能**直接把 IG 最大帧写成"关键证据"。本脚本改用与 C1/C3 同构的
**局部窗口参考替换**直接定义关键局部片段：排序依据就是局部扰动效应本身。

协议（与 C3v2 冻结口径一致，不引入新参数）：
  - 窗口网格：occlusion_windows(L_m, window_ratio=0.05) → r=max(1,⌊0.05L_m⌋)，
    固定 stride=r，严格位于 [0, L_m) 有效段（L_m = mask.sum()）；
  - 扰动：把窗口内特征替换为该模态 reference（audio/vision z-score 后均值 = 0），
    其余帧与 mask **逐位不变**；
  - regression：局部效应 O=|ŷ−ŷ_{-B}|（另存 signed Δ=ŷ−ŷ_{-B}）；
  - classification：固定原 c* 的 margin g，支持性定位取 signed drop g(x)−g(x_{-B}) 的最大者；
  - 关键片段 = argmax_j O_j（**由局部扰动效应定义，不依赖 IG 排序**）；
  - 原素材映射：t_s = s/L·T，t_e = (s+r)/L·T，keyframe = (s+r/2)/L·T，T = 视频时长（无 mp4 则留空）。

状态拆分（审阅意见 §3）：
  localization_role = auxiliary_only（方法角色：A/V 局部定位未通过 faithfulness，恒为辅助）
  eval_status       ∈ {ok, short_sequence(L<10), insufficient_window(窗口数<2)}

E0 冻结只读；不写 outputs/default 与 attribution_v1。
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.utils import get_logger

from experiments.baseline_cross_attn.attribution import (
    classification_target, occlusion_windows)
from experiments.baseline_cross_attn.explain import probe_duration_sec
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet
from experiments.baseline_cross_attn.run_text_evidence import load_items

OUT_DIR = Path(__file__).parent / "outputs" / "text_evidence_v1"
WINDOW_RATIO = 0.05      # 冻结（与 C3v2 一致）
MIN_LEN_LOCAL = 10       # <10 视为 short_sequence（与 C3v2 一致）
DIR_EPS = 1.0e-3         # 报告层方向判定阈值（固定，不调参）：|signed| ≤ eps → near_zero
MODALITIES = ("audio", "vision")

FIELDS = ["id", "modality", "target", "valid_len", "duration_sec", "window_r", "stride",
          "n_windows", "top_window_idx", "frame_start", "frame_end",
          "time_start_sec", "time_end_sec", "keyframe_time_sec", "frames_per_sec",
          "effect_primary", "effect_primary_abs", "effect_primary_signed", "effect_direction",
          "selection_mode", "localization_role", "eval_status"]

WINDOW_FIELDS = ["id", "modality", "target", "window_idx", "frame_start", "frame_end",
                 "effect_signed", "effect_abs", "is_selected", "valid_len", "window_r", "stride"]


def select_window(target: str, dvec: np.ndarray) -> tuple[int, str]:
    """局部窗口选择规则（2026-09-26 修正）：

    - regression：幅度量，取 |Δŷ| 最大 → `magnitude_top`；
    - classification：**优先支持性**——若存在 signed margin drop > +ε 的窗口，取其中最大者
      （`supportive_top`）；否则若存在 < −ε 的窗口，取**最负者**（`suppressive_fallback`，
      即最强的反证/抑制性局部线索）；全部接近 0 → `near_zero`（取 |d| 最大者）。

    修正的 bug：旧实现一律 `argmax signed`，在"无 supportive window"时（max d < 0）会选中
    抑制作用**最弱**（最接近 0）的窗口，而非最强 suppressive cue。
    """
    if target != "cls":
        return int(np.argmax(np.abs(dvec))), "magnitude_top"
    if float(dvec.max()) > DIR_EPS:
        return int(np.argmax(dvec)), "supportive_top"
    if float(dvec.min()) < -DIR_EPS:
        return int(np.argmin(dvec)), "suppressive_fallback"
    return int(np.argmax(np.abs(dvec))), "near_zero"


def direction_of(target: str, signed: float) -> str:
    """报告层方向语义（fix：避免负 margin drop 被误读为「支持性关键证据」）。

    classification：signed margin drop > +eps → supportive（支持原预测类）；
                   < -eps → suppressive（抑制原预测类，即 counter-evidence）；否则 near_zero。
    regression：|Δŷ| 为幅度量，无方向概念 → not_applicable。
    """
    if target != "cls":
        return "not_applicable"
    if signed > DIR_EPS:
        return "supportive"
    if signed < -DIR_EPS:
        return "suppressive"
    return "near_zero"


def forward(model, text, audio, vision, am, vm):
    with torch.no_grad():
        pred, logits, _ = model(text, audio, vision, am, vm)
    return float(pred[0]), logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "configs" / "default.yaml"))
    ap.add_argument("--split", default="attach4", choices=("valid", "test", "attach4"))
    ap.add_argument("--output-name", default="text_evidence_v1")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(__file__).parent / "outputs" / args.output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("D-L")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(Path(__file__).parent / "outputs" / "default" / "checkpoints" / "best.pt",
                      map_location=device, weights_only=False)
    model = MultimodalEmotionNet(cfg.model).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    for p in model.parameters():
        p.requires_grad_(False)

    items = load_items(cfg, out_dir, args.split)
    video_dir = Path(cfg.data.test_dir) / "videos"
    rows, window_rows = [], []
    for sid, item, _raw, _ids, _attn in tqdm(items, desc=f"D-L-{args.split}"):
        text = item["text"].unsqueeze(0).to(device)
        am, vm = item["audio_mask"].unsqueeze(0).to(device), item["vision_mask"].unsqueeze(0).to(device)
        y0, o0 = forward(model, text, item["audio"].unsqueeze(0).to(device),
                         item["vision"].unsqueeze(0).to(device), am, vm)
        c_star = int(o0.float().argmax(1)[0])
        g0 = float(classification_target(o0.float(), torch.tensor([c_star], device=o0.device))[0])
        # 视频时长（attach4 有配套 mp4；缓存 split 无 → 时间列为空，仅帧索引有效）
        T = None
        stem = sid.split("$_$")[0] if "$" in sid else sid
        mp4 = video_dir / f"{stem}.mp4"
        if mp4.exists():
            T = probe_duration_sec(mp4)

        for mod in MODALITIES:
            L = int(item[f"{mod}_mask"].sum())
            base = item[mod].unsqueeze(0).to(device)
            if L < MIN_LEN_LOCAL:
                rows.append({"id": sid, "modality": mod, "target": "", "valid_len": L,
                             "duration_sec": "" if T is None else round(T, 4),
                             "localization_role": "auxiliary_only", "eval_status": "short_sequence",
                             "window_r": "", "stride": "", "n_windows": 0})
                continue
            starts, r, stride = occlusion_windows(L, WINDOW_RATIO)
            if len(starts) < 2:
                rows.append({"id": sid, "modality": mod, "target": "", "valid_len": L,
                             "duration_sec": "" if T is None else round(T, 4),
                             "localization_role": "auxiliary_only", "eval_status": "insufficient_window",
                             "window_r": r, "stride": stride, "n_windows": len(starts)})
                continue
            # 批量构造 K 个窗口替换版本（其余帧与 mask 逐位不变）
            K = len(starts)
            xb = base.expand(K, -1, -1).clone()
            for k, s in enumerate(starts):
                xb[k, s:s + r, :] = 0.0  # audio/vision reference = z-score 均值 0
            other = item["vision" if mod == "audio" else "audio"].unsqueeze(0).to(device)
            other_m = vm if mod == "audio" else am
            with torch.no_grad():
                if mod == "audio":
                    pred_k, logits_k, _ = model(text.expand(K, -1, -1), xb, other.expand(K, -1, -1),
                                                am.expand(K, -1), other_m.expand(K, -1))
                else:
                    pred_k, logits_k, _ = model(text.expand(K, -1, -1), other.expand(K, -1, -1), xb,
                                                other_m.expand(K, -1), vm.expand(K, -1))
            yk = pred_k.float().reshape(-1).cpu().numpy()
            cstar_t = torch.full((K,), c_star, dtype=torch.long, device=device)
            gk = classification_target(logits_k.float(), cstar_t).cpu().numpy()
            d_reg = y0 - yk                    # signed Δ
            d_cls = g0 - gk                    # signed margin drop（>0 = 支持原类别）

            for target, dvec in (("reg", d_reg), ("cls", d_cls)):
                j, mode = select_window(target, dvec)
                s = starts[j]
                eff_abs, eff_signed = abs(float(dvec[j])), float(dvec[j])
                row = {
                    "id": sid, "modality": mod, "target": target, "valid_len": L,
                    "duration_sec": "" if T is None else round(T, 4),
                    "window_r": r, "stride": stride, "n_windows": K,
                    "top_window_idx": j, "frame_start": s, "frame_end": s + r,
                    "time_start_sec": "" if T is None else round(s / L * T, 4),
                    "time_end_sec": "" if T is None else round((s + r) / L * T, 4),
                    "keyframe_time_sec": "" if T is None else round((s + r / 2) / L * T, 4),
                    "frames_per_sec": "" if T is None else round(L / T, 4),
                    "effect_primary": round(eff_abs if target == "reg" else eff_signed, 6),
                    "effect_primary_abs": round(eff_abs, 6),
                    "effect_primary_signed": round(eff_signed, 6),
                    "effect_direction": direction_of(target, eff_signed),
                    "selection_mode": mode,
                    "localization_role": "auxiliary_only", "eval_status": "ok",
                }
                rows.append(row)
                # 候选窗口级明细（供审计独立复算 argmax）
                for wj, ws in enumerate(starts):
                    window_rows.append({
                        "id": sid, "modality": mod, "target": target, "window_idx": wj,
                        "frame_start": ws, "frame_end": ws + r,
                        "effect_signed": round(float(dvec[wj]), 9),
                        "effect_abs": round(abs(float(dvec[wj])), 9),
                        "is_selected": (wj == j), "valid_len": L, "window_r": r, "stride": stride,
                    })
        # 保证每个 (modality,target) 都有一行（供长表 join）
    # 为 short_sequence / insufficient_window 补 target 展开
    expanded = []
    for r in rows:
        if r["target"] == "":
            for t in ("reg", "cls"):
                d = dict(r); d["target"] = t
                expanded.append(d)
        else:
            expanded.append(r)
    out_csv = out_dir / f"local_occlusion_{args.split}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(expanded)
    win_csv = out_dir / f"local_occlusion_windows_{args.split}.csv"
    with open(win_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=WINDOW_FIELDS)
        w.writeheader(); w.writerows(window_rows)
    n_ok = sum(1 for r in expanded if r["eval_status"] == "ok")
    n_short = sum(1 for r in expanded if r["eval_status"] == "short_sequence")
    modes = {}
    for r in expanded:
        m = r.get("selection_mode", "")
        modes[m] = modes.get(m, 0) + 1
    log.info("写出 %s（%d 行；ok=%d short_sequence=%d）", out_csv, len(expanded), n_ok, n_short)
    log.info("写出候选窗口级明细 %s（%d 行；可直接复算 argmax）", win_csv, len(window_rows))
    log.info("selection_mode 分布：%s", modes)


if __name__ == "__main__":
    main()
