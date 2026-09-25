"""可解释性导出（阶段 5）：模态贡献 + 主要参考模态 + 关键证据定位 + 附件4 预测与解释 CSV。

用法（在 problem3/ 目录下，multimodal 环境）：
    python experiments/baseline_cross_attn/explain.py \
        --config experiments/baseline_cross_attn/configs/default.yaml
    # 可选：--checkpoint 指定权重，--split 指定有标签 split（默认 test）

产物（outputs/<配置名>/）：
    explanations/modality_contribution.csv    <split> 逐样本模态贡献（默认 727 行）
    predictions_with_explanation.csv          附件4「预测与解释结果 CSV」（20 行，赛题四(二)2）
    figures/modality_contribution.png         全局 + 按情感类别分组的模态贡献图
    figures/case_<id>.png                     典型样本解释卡（注意力热力图 + 局部片段重要性）

数学约定（详见 docs/problem3_实验报告.md 第 11.9 节）：
- 模态作用程度  w = softmax(门控 MLP) ∈ Δ²，主要参考模态 m* = argmax_m w_m；
- 帧级重要度    s_k = |∂ŷ/∂x_k ⊙ x_k|_1（输入×梯度显著度，逐帧 L1 归集后按有效帧归一），
  Σ_k s_k = 1，是帧上的良定义分布；取 Top-r 帧并合并相邻帧即得关键证据时段；
- 帧索引→时间  t_k = k · T / l_m（T 为视频时长、l_m 为该模态有效帧数）。
  ⚠️ 该映射假设「有效帧在整段视频上均匀分布」。实测附件 4 的 T/l_m 逐样本不同
  （语音 50–114 ms、视觉 67–151 ms），说明特征并非恒帧率提取，故**帧索引是精确的、
  时间为近似值**；CSV 同时输出 duration_sec / frame_step_ms 以便按其他约定重算。
- ⚠️ **为何主证据用显著度而非 cross-attention**：实测本模型（best.pt, epoch 5）的
  cross-attention 在有效帧上**近乎均匀**——逐 (head, token) 行熵的归一化集中度仅
  ≈0.017（a→t）/ ≈0.012（v→t），Top-5 帧质量 0.054 vs 均匀基线 0.035（音频）、
  0.062 vs 0.043（视觉），且把 token 聚合从 mean 换成 max 亦无改善（0.005）。
  即注意力图**不携带可用的定位信息**，故不作为关键证据来源，仅在 CSV/图中如实保留
  供审查（attn_* 列）；关键证据定位改由输入×梯度显著度给出。
- 文本侧：text 为预计算 BERT 类特征、附件不含 tokenizer 对齐信息，故按赛题「文本片段、
  语音时段或视觉关键帧」三选一的口径，**以音频时段/视觉关键帧为主证据**，文本侧仅给出
  raw_text 全文与 token 位置索引（token 重要度 = 该 token 落在高重要帧上的注意力质量）。
"""
import argparse
import csv
import glob
import math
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
from src.utils import get_logger, set_seed

from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet

CLS_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}
MODALITY_CN = {"text": "文本", "audio": "语音", "vision": "视觉"}
EV_METHOD = "gradient_x_input"     # 关键证据定位方法（写入 CSV，便于复核）
TOP_R = 5              # 关键证据取前 5 帧（相邻帧合并为连续时段）
MIN_EVIDENCE_LEN = 10  # 有效帧数下限；低于此值不做该模态的证据定位（附件4 有 vision_len=1 的样本）
GAP_TOL = 1            # 帧索引差 ≤ 该值视为同一连续片段
ATTN_CONC_ALERT = 0.05  # 注意力集中度低于该值即认为定位能力不足，会打印警告


# --------------------------------------------------------------------------- #
# 基础算子
# --------------------------------------------------------------------------- #
def probe_duration_sec(path: Path):
    """从 mp4 容器解析时长（秒），纯 Python 解析 moov/mvhd，无第三方依赖。失败返回 None。"""
    buf = Path(path).read_bytes()

    def walk(start: int, end: int):
        i = start
        while i + 8 <= end:
            size = int.from_bytes(buf[i:i + 4], "big")
            typ = buf[i + 4:i + 8]
            hdr = 8
            if size == 1:                      # 64 位长度
                size = int.from_bytes(buf[i + 8:i + 16], "big")
                hdr = 16
            elif size == 0:                    # 延伸到文件末尾
                size = end - i
            if size < hdr:
                return None
            if typ == b"moov":
                got = walk(i + hdr, min(i + size, end))
                if got:
                    return got
            elif typ == b"mvhd":
                p = i + hdr
                if buf[p] == 1:                # version 1：64 位字段
                    timescale = int.from_bytes(buf[p + 20:p + 24], "big")
                    duration = int.from_bytes(buf[p + 24:p + 32], "big")
                else:
                    timescale = int.from_bytes(buf[p + 12:p + 16], "big")
                    duration = int.from_bytes(buf[p + 16:p + 20], "big")
                return duration / timescale if timescale else None
            i += size
        return None

    return walk(0, len(buf))


def frame_saliency(model, sample, device):
    """输入×梯度显著度：对回归输出 ŷ 求导，逐帧取 L1 归集。

    返回 (sal_a, sal_v)，长度等于各模态序列长；仅在有效帧上非零。
    说明：预测头与主干均为分段线性/平滑激活，ŷ 对输入的局部敏感度是标准的显著度口径；
    已知局限为梯度饱和，故 6 节保留 LOMO / 遮挡作为交叉验证待办。
    """
    text = sample["text"].unsqueeze(0).to(device)
    am = sample["audio_mask"].unsqueeze(0).to(device)
    vm = sample["vision_mask"].unsqueeze(0).to(device)
    audio = sample["audio"].unsqueeze(0).to(device).requires_grad_(True)
    vision = sample["vision"].unsqueeze(0).to(device).requires_grad_(True)

    model.eval()                                   # 关闭 dropout，保证可复现
    pred, _, _ = model(text, audio, vision, am, vm)
    ga, gv = torch.autograd.grad(pred.sum(), [audio, vision])
    sal_a = (ga * audio).detach().abs().sum(-1)[0].cpu().numpy()
    sal_v = (gv * vision).detach().abs().sum(-1)[0].cpu().numpy()
    return sal_a, sal_v


def to_dist(sal: np.ndarray, valid_len: int) -> np.ndarray:
    """截到有效帧并归一化为分布（无效帧置 0；全零时原样返回）。"""
    x = np.asarray(sal, dtype=np.float64).copy()
    x[valid_len:] = 0.0
    tot = x.sum()
    return x / tot if tot > 0 else x


def attention_stats(attn: torch.Tensor, valid_mask: torch.Tensor):
    """注意力可信度自检与帧级聚合。

    attn: (heads, Lq=文本token, Lkv)；valid_mask: (Lkv,) True=有效帧。
    返回 dict：行和最大偏差、屏蔽位最大权重、逐样本归一化集中度、Top-5 帧质量、
    以及 head+token 平均后的帧级分布（供与显著度对照）。

    集中度 = 1 - E[H] / ln(l_m)，分母取**该样本有效帧数**——若误用 ln(500) 会因有效帧
    远少于 500 而虚高（口径失真，见实验报告 11.9.3）。
    """
    a = attn.float()
    dev = float((a.sum(-1) - 1.0).abs().max())
    masked_max = 0.0 if bool(valid_mask.all()) else float(a[..., ~valid_mask].abs().max())
    L = int(valid_mask.sum())
    P = a[..., valid_mask]                                   # 仅有效位
    p = P.clamp_min(1e-12)
    ent = float((-(p * p.log()).sum(-1)).mean())
    conc = 1.0 - ent / math.log(max(L, 2))
    s = P.mean(dim=(0, 1)).cpu().numpy()                     # head+token 平均 → 帧分布
    top5 = float(np.sort(s)[-5:].sum()) if s.size >= 5 else float(s.sum())
    return {"row_dev": dev, "masked_max": masked_max, "conc": conc, "top5": top5, "s": s}


def top_segments(s: np.ndarray, step_sec, top_r: int = TOP_R):
    """帧级重要度分布 → 前若干连续时段。

    s: (L,) 分布；step_sec: 每帧时长（秒），None 表示无时长（只给帧索引）。
    返回按 score 降序的 [{'start','end','score','frames'}]。
    """
    keep = np.sort(np.argsort(-s)[:top_r])
    groups, cur = [], [int(keep[0])]
    for k in keep[1:]:
        if int(k) - cur[-1] <= GAP_TOL:
            cur.append(int(k))
        else:
            groups.append(cur)
            cur = [int(k)]
    groups.append(cur)

    out = []
    for g in groups:
        lo, hi = g[0], g[-1] + 1                            # 右端开区间：覆盖最后一帧
        out.append({"start": round(float(lo * step_sec if step_sec else lo), 3),
                    "end": round(float(hi * step_sec if step_sec else hi), 3),
                    "score": round(float(s[g].sum()), 4),
                    "frames": "|".join(str(x) for x in g)})
    out.sort(key=lambda d: -d["score"])
    return out


def norm_w(w: np.ndarray) -> np.ndarray:
    """门控权重归一（数值兜底；模型已 softmax，此处只防浮点误差）。"""
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    return w / w.sum()


def pick_evidence_modality(m_star, conc_a, conc_v, has_a, has_v):
    """关键证据主模态：优先取主要参考模态（若为音频/视觉），否则取集中度更高者。

    has_a / has_v 表示该模态是否有足够的有效帧做定位（否则回退到另一模态）。
    """
    ev = m_star if m_star in ("audio", "vision") else ("vision" if conc_v >= conc_a else "audio")
    if ev == "audio" and not has_a:
        ev = "vision" if has_v else "none"
    if ev == "vision" and not has_v:
        ev = "audio" if has_a else "none"
    return ev


def build_maps(a2t, v2t, sal_a, sal_v, la, lv, duration_sec,
               pred, cls_name, w, m_star, sample_id):
    """打包绘图/CSV 共用的解释结果。"""
    st_a, st_v = attention_stats(a2t, torch.arange(a2t.shape[-1]) < la), \
        attention_stats(v2t, torch.arange(v2t.shape[-1]) < lv)
    has_a, has_v = la >= MIN_EVIDENCE_LEN, lv >= MIN_EVIDENCE_LEN
    ev_mod = pick_evidence_modality(m_star, st_a["conc"], st_v["conc"], has_a, has_v)

    d_a, d_v = to_dist(sal_a, la), to_dist(sal_v, lv)
    if ev_mod == "audio":
        segs = top_segments(d_a, duration_sec / la if duration_sec else None) if has_a else []
    elif ev_mod == "vision":
        segs = top_segments(d_v, duration_sec / lv if duration_sec else None) if has_v else []
    else:
        segs = []
    return {"A_a": a2t.mean(0).numpy(), "A_v": v2t.mean(0).numpy(),
            "sal_a": d_a, "sal_v": d_v, "la": la, "lv": lv, "duration": duration_sec,
            "pred": pred, "cls": cls_name, "w": w, "m_star": m_star, "segs": segs,
            "ev_mod": ev_mod, "st_a": st_a, "st_v": st_v, "id": sample_id}


# --------------------------------------------------------------------------- #
# 采集
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_labeled(model, loader, device, logger):
    """有标签 split 逐样本采集：预测 + 模态贡献 + 注意力可信度统计。"""
    model.eval()
    rows, conc_all, top5_all = [], [], []
    worst_row_sum, worst_masked = 0.0, 0.0
    for batch in tqdm(loader, desc="collect", leave=False):
        pred, logits, ex = model(
            batch["text"].to(device), batch["audio"].to(device), batch["vision"].to(device),
            batch["audio_mask"].to(device), batch["vision_mask"].to(device))
        names = ex["modality_names"]
        w = ex["modality_weight"].float().cpu().numpy()
        cls_pred = logits.float().argmax(1).cpu().numpy()
        for i in range(len(pred)):
            stats = [attention_stats(ex["attn_a2t"][i], batch["audio_mask"][i]),
                     attention_stats(ex["attn_v2t"][i], batch["vision_mask"][i])]
            worst_row_sum = max(worst_row_sum, *(s["row_dev"] for s in stats))
            worst_masked = max(worst_masked, *(s["masked_max"] for s in stats))
            conc_all.extend(s["conc"] for s in stats)
            top5_all.extend(s["top5"] for s in stats)
            wi = norm_w(w[i])
            rows.append({
                "id": batch["id"][i],
                "label": round(float(batch["label"][i]), 4),
                "cls_label": int(batch["cls_label"][i]),
                "pred": round(float(pred[i]), 4),
                "cls_pred_idx": int(cls_pred[i]),
                "w_text": round(float(wi[names.index("text")]), 4),
                "w_audio": round(float(wi[names.index("audio")]), 4),
                "w_vision": round(float(wi[names.index("vision")]), 4),
                "main_modality": names[int(np.argmax(wi))],
                "_conc": max(s["conc"] for s in stats),
                "_correct": int(cls_pred[i]) == int(batch["cls_label"][i]),
            })

    logger.info("[自检] 注意力行和最大偏差 = %.3e；屏蔽位最大权重 = %.3e", worst_row_sum, worst_masked)
    logger.info("[自检] 注意力集中度均值 = %.4f（逐样本归一化；Top-5 帧质量均值 = %.4f）",
                float(np.mean(conc_all)), float(np.mean(top5_all)))
    if worst_row_sum > 1e-4:
        logger.warning("注意力行和偏差偏大（%.3e），请确认模型处于 eval 模式", worst_row_sum)
    if worst_masked > 0:
        logger.warning("屏蔽位出现非零权重（%.3e），mask 可能未贯通", worst_masked)
    if float(np.mean(conc_all)) < ATTN_CONC_ALERT:
        logger.warning("注意力在有效帧上近乎均匀（集中度 %.4f < %.2f）：注意力图不足以支撑"
                       "关键证据定位，已改用输入×梯度显著度（详见文件头说明）",
                       float(np.mean(conc_all)), ATTN_CONC_ALERT)
    return rows


def explain_one(model, sample, device, duration_sec):
    """单样本（附件4）推理 + 解释。返回 (row_dict, maps)。"""
    with torch.no_grad():
        pred, logits, ex = model(
            sample["text"].unsqueeze(0).to(device), sample["audio"].unsqueeze(0).to(device),
            sample["vision"].unsqueeze(0).to(device),
            sample["audio_mask"].unsqueeze(0).to(device),
            sample["vision_mask"].unsqueeze(0).to(device))
        names = ex["modality_names"]
        w = norm_w(ex["modality_weight"][0].float().cpu().numpy())
        m_star = names[int(np.argmax(w))]
        a2t = ex["attn_a2t"][0].float().cpu()          # (heads, 50, Lkv)
        v2t = ex["attn_v2t"][0].float().cpu()
        pred_v = float(pred[0])
        cls_idx = int(logits.argmax(1)[0])

    sal_a, sal_v = frame_saliency(model, sample, device)
    la = int(sample["audio_mask"].sum())
    lv = int(sample["vision_mask"].sum())
    maps = build_maps(a2t, v2t, sal_a, sal_v, la, lv, duration_sec,
                      pred_v, CLS_NAMES[cls_idx], w, m_star, sample["id"])
    maps["raw_text"] = sample["raw_text"]

    # 文本 token 位置索引：token j 在高重要帧上的注意力质量（文本侧只给位置，不给词）
    d_a, d_v = maps["sal_a"], maps["sal_v"]
    hot_a = np.zeros(a2t.shape[-1], dtype=np.float64)
    hot_v = np.zeros(v2t.shape[-1], dtype=np.float64)
    if la:
        hot_a[np.argsort(-d_a)[:TOP_R]] = 1.0
    if lv:
        hot_v[np.argsort(-d_v)[:TOP_R]] = 1.0
    tok = (a2t.mean(0).numpy() @ hot_a / max(hot_a.sum(), 1)
           + v2t.mean(0).numpy() @ hot_v / max(hot_v.sum(), 1))
    top_tok = "|".join(str(int(j)) for j in np.argsort(-tok)[:3])

    segs = maps["segs"]
    blank = {"start": "", "end": "", "score": "", "frames": ""}
    lead, second = (segs[0] if segs else blank), (segs[1] if len(segs) > 1 else blank)
    step_a = duration_sec / la if (duration_sec and la > 0) else None
    used = maps["st_a"] if maps["ev_mod"] == "audio" else maps["st_v"]

    row = {
        "id": sample["id"],
        "raw_text": sample["raw_text"],
        "pred": round(pred_v, 4),
        "cls_pred_idx": cls_idx,
        "cls_pred": CLS_NAMES[cls_idx],
        "w_text": round(float(w[names.index("text")]), 4),
        "w_audio": round(float(w[names.index("audio")]), 4),
        "w_vision": round(float(w[names.index("vision")]), 4),
        "main_modality": MODALITY_CN[m_star],
        "evidence_modality": MODALITY_CN.get(maps["ev_mod"], "无"),
        "ev_method": EV_METHOD,
        "ev1_start_sec": lead["start"], "ev1_end_sec": lead["end"],
        "ev1_frames": lead["frames"], "ev1_score": lead["score"],
        "ev2_start_sec": second["start"], "ev2_end_sec": second["end"],
        "ev2_frames": second["frames"], "ev2_score": second["score"],
        "ev_top5_mass": (round(float(np.sort(d_a if maps["ev_mod"] == "audio" else d_v)[-TOP_R:].sum()), 4)
                         if segs else ""),
        "attn_top_frames": "|".join(str(int(k)) for k in np.argsort(-used["s"])[:TOP_R]),
        "attn_top5_mass": round(used["top5"], 4),
        "attn_concentration": round(float(used["conc"]), 4),
        "text_token_top3": top_tok,
        "duration_sec": round(duration_sec, 3) if duration_sec else "",
        "audio_len": la, "vision_len": lv,
        "frame_step_ms": round(1000 * step_a, 2) if step_a else "",
    }
    return row, maps


# --------------------------------------------------------------------------- #
# 产物写出
# --------------------------------------------------------------------------- #
def write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in fieldnames} for r in rows])


def plot_global(rows, out_path: Path):
    """全局模态贡献（均值±std）与按情感类别分组对比图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mods = ["text", "audio", "vision"]
    W = np.array([[r["w_text"], r["w_audio"], r["w_vision"]] for r in rows])
    cls = np.array([r["cls_label"] for r in rows])

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(mods, W.mean(0), yerr=W.std(0), capsize=4, color=["#4C78A8", "#F58518", "#54A24B"])
    ax[0].set_ylabel("modality contribution w")
    ax[0].set_title(f"Global modality contribution (n={len(W)})")
    ax[0].set_ylim(0, 1)

    x = np.arange(3)
    width = 0.25
    for i, (c, name) in enumerate([(0, "Negative"), (1, "Neutral"), (2, "Positive")]):
        sub = W[cls == c]
        ax[1].bar(x + (i - 1) * width, sub.mean(0), width,
                  yerr=sub.std(0), capsize=3, label=f"{name} (n={len(sub)})")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(mods)
    ax[1].set_title("By sentiment class")
    ax[1].legend(fontsize=8)
    ax[1].set_ylim(0, 1)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_case(maps, out_path: Path):
    """典型样本解释卡：a→t / v→t 注意力热力图 + 局部片段重要性曲线（标注 Top 证据时段）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A_a, A_v = maps["A_a"], maps["A_v"]
    la, lv, T = maps["la"], maps["lv"], maps["duration"]
    xlabel = "time (s)" if T else "frame index"

    def masked(A, valid_len):
        return np.where(np.arange(A.shape[1]) < valid_len, A, np.nan)

    fig, ax = plt.subplots(3, 1, figsize=(11, 9.5))
    for k, (A, valid_len, tag) in enumerate([(A_a, la, "text -> audio (attention)"),
                                             (A_v, lv, "text -> vision (attention)")]):
        M = masked(A, valid_len)
        vmax = np.nanpercentile(M, 99.5) if np.isfinite(M).any() else 1.0
        hi = T if T else valid_len
        im = ax[k].imshow(M, aspect="auto", origin="upper", extent=[0, hi, 0, A.shape[0]],
                          vmin=0, vmax=max(vmax, 1e-6), cmap="viridis")
        ax[k].set_ylabel("text token")
        ax[k].set_xlabel(xlabel)
        ax[k].set_title(f"{tag}  [head-averaged; near-uniform -> NOT used as evidence]")
        fig.colorbar(im, ax=ax[k], fraction=0.02, pad=0.01)

    def x_axis(valid_len):
        if T:
            return np.arange(valid_len) * (T / valid_len)
        return np.arange(valid_len)

    ax[2].plot(x_axis(la), maps["sal_a"][:la], label="audio importance (grad x input)",
               color="#F58518", lw=1.4)
    ax[2].plot(x_axis(lv), maps["sal_v"][:lv], label="vision importance (grad x input)",
               color="#54A24B", lw=1.4)
    for i, g in enumerate(maps["segs"][:2]):
        if g["start"] != "":
            ax[2].axvspan(g["start"], g["end"], color="red", alpha=0.25,
                          label="evidence segment" if i == 0 else None)
    ax[2].set_xlabel(xlabel)
    ax[2].set_ylabel("importance")
    ax[2].legend(fontsize=8)
    ax[2].set_title(f"Local segment importance (each curve sums to 1; evidence = "
                    f"{maps['ev_mod']})")

    wt, wa, wv = maps["w"]
    sid = str(maps.get("id", "")).replace("$", "")   # 去掉 "$"，否则被 matplotlib 当 mathtext
    fig.suptitle(f"id={sid}  pred={maps['pred']:+.4f}  cls={maps['cls']}  "
                 f"main modality={maps['m_star']}  w=(t {wt:.3f}, a {wa:.3f}, v {wv:.3f})",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="默认 outputs/<配置名>/checkpoints/best.pt")
    parser.add_argument("--split", default="test", help="有标签 split（test/valid/train）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    exp_dir = Path(__file__).resolve().parent
    run_dir = exp_dir / "outputs" / Path(args.config).stem
    ckpt_path = Path(args.checkpoint) if args.checkpoint else run_dir / "checkpoints" / "best.pt"
    logger = get_logger("explain", str(run_dir / "logs" / "explain.log"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MultimodalEmotionNet(cfg.model).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()   # 解释权重必须在 eval 模式导出（train 模式下 attn dropout 会破坏行和=1）
    logger.info("checkpoint=%s (epoch %s) | device=%s", ckpt_path, ckpt["epoch"], device)

    # ---------- 1) 有标签 split：模态贡献 CSV + 全局/分组图 ---------- #
    ds = MOSEIDataset(cfg.data.cache_dir, args.split)
    ld = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                    num_workers=cfg.train.num_workers)
    rows = collect_labeled(model, ld, device, logger)
    write_csv(run_dir / "explanations" / "modality_contribution.csv",
              ["id", "label", "cls_label", "pred", "cls_pred_idx",
               "w_text", "w_audio", "w_vision", "main_modality"], rows)
    mods = ["text", "audio", "vision"]
    W = np.array([[r["w_text"], r["w_audio"], r["w_vision"]] for r in rows])
    counts = {m: sum(r["main_modality"] == m for r in rows) for m in mods}
    logger.info("[%s] 模态贡献均值 w̄ = %s | std = %s", args.split,
                np.round(W.mean(0), 4).tolist(), np.round(W.std(0), 4).tolist())
    logger.info("[%s] 主要参考模态计数 = %s（n=%d）", args.split, counts, len(rows))
    plot_global(rows, run_dir / "figures" / "modality_contribution.png")

    # ---------- 2) 附件4：预测与解释结果 CSV ---------- #
    stats_path = Path(cfg.data.cache_dir) / "stats.npz"
    test_dir = Path(cfg.data.test_dir)
    files = sorted(glob.glob(str(test_dir / "*.pkl")))
    if not files:
        raise FileNotFoundError(f"未找到附件 4 样本：{test_dir}/*.pkl")
    attach_rows, attach_maps = [], []
    for f in tqdm(files, desc="attach4", leave=False):
        s = load_unlabeled_sample(f, stats_path)
        mp4 = test_dir / "videos" / f"{Path(f).stem}.mp4"
        T = probe_duration_sec(mp4) if mp4.exists() else None
        if T is None:
            logger.warning("%s 无配套视频或时长解析失败，时间列留空（帧索引仍有效）", Path(f).stem)
        row, maps = explain_one(model, s, device, T)
        attach_rows.append(row)
        attach_maps.append(maps)
    attach_fields = ["id", "raw_text", "pred", "cls_pred_idx", "cls_pred",
                     "w_text", "w_audio", "w_vision", "main_modality",
                     "evidence_modality", "ev_method",
                     "ev1_start_sec", "ev1_end_sec", "ev1_frames", "ev1_score",
                     "ev2_start_sec", "ev2_end_sec", "ev2_frames", "ev2_score", "ev_top5_mass",
                     "attn_top_frames", "attn_top5_mass", "attn_concentration",
                     "text_token_top3", "duration_sec", "audio_len", "vision_len", "frame_step_ms"]
    write_csv(run_dir / "predictions_with_explanation.csv", attach_fields, attach_rows)
    logger.info("附件4 预测与解释 CSV 已写出：%d 行 → %s",
                len(attach_rows), run_dir / "predictions_with_explanation.csv")

    # ---------- 3) 典型样本解释卡（正/负/中性覆盖） ---------- #
    n_case = cfg.explain.num_case_samples
    n_from_split = max(1, n_case - 2)                     # 其余名额留给附件4 样本
    picked = []
    for c in (0, 1, 2):                                   # 每类取证据最集中的预测正确样本
        pool = sorted([r for r in rows if r["cls_label"] == c and r["_correct"]],
                      key=lambda r: -r["_conc"])
        if pool and len(picked) < n_from_split:
            picked.append(("split", pool[0]["id"]))
    chosen = {sid for _, sid in picked}
    for m in sorted(attach_maps, key=lambda x: -(x["segs"][0]["score"] if x["segs"] else 0.0)):
        if len(picked) >= n_case:
            break
        if m["id"] not in chosen:
            picked.append(("attach4", m["id"]))

    idx_of = {r["id"]: i for i, r in enumerate(rows)}

    def maps_for(sample_id):
        """对有标签 split 的单个样本重跑前向，得到与附件4 同构的解释结果。"""
        sample = {k: ds[idx_of[sample_id]][k] for k in
                  ("text", "audio", "vision", "audio_mask", "vision_mask")}
        with torch.no_grad():
            pred, logits, ex = model(sample["text"].unsqueeze(0).to(device),
                                     sample["audio"].unsqueeze(0).to(device),
                                     sample["vision"].unsqueeze(0).to(device),
                                     sample["audio_mask"].unsqueeze(0).to(device),
                                     sample["vision_mask"].unsqueeze(0).to(device))
            w = norm_w(ex["modality_weight"][0].float().cpu().numpy())
            m_star = ex["modality_names"][int(np.argmax(w))]
            cls_name = CLS_NAMES[int(logits.argmax(1)[0])]
            pred_v = float(pred[0])
            a2t, v2t = ex["attn_a2t"][0].float().cpu(), ex["attn_v2t"][0].float().cpu()
        sal_a, sal_v = frame_saliency(model, sample, device)
        return build_maps(a2t, v2t, sal_a, sal_v, int(sample["audio_mask"].sum()),
                          int(sample["vision_mask"].sum()), None, pred_v, cls_name,
                          w, m_star, sample_id)

    for kind, sid in picked[:n_case]:
        maps = maps_for(sid) if kind == "split" \
            else next(m for m in attach_maps if m["id"] == sid)
        safe = str(maps["id"]).replace("/", "_").replace("$", "-")
        plot_case(maps, run_dir / "figures" / f"case_{safe}.png")
        logger.info("解释卡已导出：case_%s.png（%s，主要参考模态 %s，关键证据模态 %s）",
                    safe, kind, maps["m_star"], maps["ev_mod"])

    # ---------- 4) 汇总 ---------- #
    n_time = sum(1 for r in attach_rows if r["ev1_start_sec"] != "")
    logger.info("关键证据时段覆盖 %d/%d 条（其余样本因无视频时长或有效帧过少未定位）",
                n_time, len(attach_rows))
    logger.info("可解释性导出完成，产物目录 %s", run_dir)


if __name__ == "__main__":
    main()
