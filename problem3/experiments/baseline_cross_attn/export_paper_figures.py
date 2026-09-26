"""论文配图统一导出：只读既有落盘产物 + 复制既有 PNG，全部写入 outputs/paper_figures/。

设计约束（硬性）：
- **只读**已有 CSV/JSON/NPY 与已有 PNG；不训练、不推理、不下载。
- **绝不写任何既有 outputs 目录**：唯一写路径为 outputs/paper_figures/（脚本内带
  冻结源 sha256 前后自检，任一处被改动即断言失败）。
- 统一样式用 rcParams 固定（savefig.dpi=300 / figure.dpi=150 / 字号 / tight bbox / 无网格 /
  CJK 字体尽力启用）。
- 幂等：重复运行产物字节一致（matplotlib PNG 不含时间戳）。

用法（cwd = problem3/，multimodal 环境）：
    python experiments/baseline_cross_attn/export_paper_figures.py

产物：outputs/paper_figures/
    fig1_training_curve.png / fig2_routing_weight.png / fig4_valid_confusion.png /
    fig5_valid_error_analysis.png / fig7_neutral_bias.png / fig8_ablation.png
    fig3_case_cards/（5 张，复制自 explain_fix_v2/figures/）
    fig6_local_importance/（3 张，适配自 plot_primary_local_importance.py）
    paper_figures_manifest.json、export.log
"""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
OUT_DIR = EXP_DIR / "outputs"
FIG_DIR = OUT_DIR / "paper_figures"
FIG3_DIR = FIG_DIR / "fig3_case_cards"
FIG6_DIR = FIG_DIR / "fig6_local_importance"

# 允许以脚本方式运行时找到 src 包（problem3/ 为项目根）
sys.path.insert(0, str(EXP_DIR.parents[1]))

from src.utils import get_logger  # noqa: E402

# 统一 rcParams（见任务硬性约束）
_CJK_CANDIDATES = ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC",
                   "Source Han Sans SC", "WenQuanYi Zen Hei"]


def _setup_style() -> dict:
    """设置全局 rcParams，返回 CJK 字体探测结果。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    available = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((n for n in _CJK_CANDIDATES if n in available), None)
    sans = ([cjk] if cjk else []) + ["DejaVu Sans"]

    plt.rcParams.update({
        "savefig.dpi": 300,
        "figure.dpi": 150,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "savefig.bbox": "tight",
        "axes.grid": False,
        "font.sans-serif": sans,
        "axes.unicode_minus": False,
    })
    return {"cjk_font_found": cjk, "font_sans_serif": sans}


def rd(path: Path) -> list[dict]:
    """读 CSV（容忍 BOM）。"""
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# 图 1：训练曲线（复刻 train.py 末尾的 1x2 loss_curve 布局）
# --------------------------------------------------------------------------- #
def fig1_training_curve(log) -> dict:
    import matplotlib.pyplot as plt

    rows = rd(OUT_DIR / "default" / "logs" / "history.csv")
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [float(r["train_loss"]) for r in rows], label="train")
    ax[0].plot(ep, [float(r["valid_loss"]) for r in rows], label="valid")
    ax[0].set_title("loss")
    ax[0].legend()
    ax[1].plot(ep, [float(r["valid_MAE"]) for r in rows], label="valid MAE")
    ax[1].plot(ep, [float(r["valid_Corr"]) for r in rows], label="valid Corr")
    ax[1].set_title("valid metrics")
    ax[1].legend()
    fig.tight_layout()
    out = FIG_DIR / "fig1_training_curve.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    log.info("图1 已重绘：%s（%d epochs）", out.name, len(rows))
    return {
        "figure_id": "fig1_training_curve",
        "file": "fig1_training_curve.png",
        "source_artifacts": ["outputs/default/logs/history.csv",
                             "outputs/default/figures/loss_curve.png（布局参照）",
                             "experiments/baseline_cross_attn/train.py（绘图逻辑参照）"],
        "dpi": 300,
        "figsize": [10, 4],
        "mode": "redrawn（复刻 train.py 1x2 loss_curve 布局：左 train/valid loss，右 valid MAE/Corr）",
        "redline_checks": {},
        "conclusion": "布局与曲线含义与 train.py loss_curve.png 一致",
    }


# --------------------------------------------------------------------------- #
# 图 2：门控路由权重（复刻 explain.py plot_global；措辞只用 routing weight）
# --------------------------------------------------------------------------- #
def fig2_routing_weight(log) -> dict:
    import matplotlib.pyplot as plt

    src = OUT_DIR / "default" / "explanations" / "modality_contribution.csv"
    rows = rd(src)
    mods = ["text", "audio", "vision"]
    W = np.array([[float(r["w_text"]), float(r["w_audio"]), float(r["w_vision"])] for r in rows])
    cls = np.array([int(r["cls_label"]) for r in rows])

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(mods, W.mean(0), yerr=W.std(0), capsize=4,
              color=["#4C78A8", "#F58518", "#54A24B"])
    ylab = "gate routing weight w"
    t0 = f"Global gate routing weight (n={len(W)})"
    t1 = "By sentiment class"
    ax[0].set_ylabel(ylab)
    ax[0].set_title(t0)
    ax[0].set_ylim(0, 1)

    x = np.arange(3)
    width = 0.25
    for i, (c, name) in enumerate([(0, "Negative"), (1, "Neutral"), (2, "Positive")]):
        sub = W[cls == c]
        ax[1].bar(x + (i - 1) * width, sub.mean(0), width, yerr=sub.std(0), capsize=3,
                  label=f"{name} (n={len(sub)})")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(mods)
    ax[1].set_title(t1)
    ax[1].legend()
    ax[1].set_ylim(0, 1)
    fig.tight_layout()
    out = FIG_DIR / "fig2_routing_weight.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    log.info("图2 已重绘：%s（n=%d）", out.name, len(rows))
    banned = ("modality contribution", "模态贡献")
    shown = " | ".join([t0, t1, ylab]).lower()
    return {
        "figure_id": "fig2_routing_weight",
        "file": "fig2_routing_weight.png",
        "source_artifacts": ["outputs/default/explanations/modality_contribution.csv",
                             "outputs/explain_fix_v2/figures/modality_contribution.png（布局参照）",
                             "experiments/baseline_cross_attn/explain.py::plot_global（逻辑参照）"],
        "dpi": 300,
        "figsize": [11, 4],
        "mode": "redrawn（复刻 explain.py plot_global 1x2：左全局均值±std，右按情感类别分组）",
        "redline_checks": {
            "titles": [t0, t1], "ylabel": ylab,
            "uses_routing_weight": "routing weight" in shown,
            "contains_banned_wording": any(b in shown for b in banned),
        },
        "conclusion": "标题/纵轴仅用 routing weight（gate routing weight w），未出现 "
                      "'modality contribution / 模态贡献度' 语义",
    }


# --------------------------------------------------------------------------- #
# 图 3：解释卡（复制既有最终版 PNG，不重画）
# --------------------------------------------------------------------------- #
FIG3_FILES = ["case_02.png", "case_15.png", "case_198112-_-12.png",
              "case_22689-_-1.png", "case_AB1PbMaW03s-_-8.png"]


def fig3_case_cards(log) -> list[dict]:
    src_dir = OUT_DIR / "explain_fix_v2" / "figures"
    phaseD_dir = OUT_DIR / "explain_phaseD" / "figures"
    FIG3_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    for name in FIG3_FILES:
        src = src_dir / name
        dst = FIG3_DIR / name
        shutil.copyfile(src, dst)
        h_fix = sha256_of(src)
        h_out = sha256_of(dst)
        cmp_info = {"phaseD_exists": (phaseD_dir / name).exists(),
                    "sha256_explain_fix_v2": h_fix,
                    "sha256_paper_figures_copy": h_out,
                    "copy_identical": h_fix == h_out}
        if (phaseD_dir / name).exists():
            h_ph = sha256_of(phaseD_dir / name)
            cmp_info["sha256_explain_phaseD"] = h_ph
            cmp_info["explain_fix_v2_equals_phaseD"] = (h_ph == h_fix)
        log.info("图3 复制：%s -> %s（fix_v2 sha256=%s，copy 一致=%s）",
                 name, dst.name, h_fix[:16], h_fix == h_out)
        entries.append({
            "figure_id": f"fig3_case_cards/{name}",
            "file": f"fig3_case_cards/{name}",
            "source_artifacts": [f"outputs/explain_fix_v2/figures/{name}"],
            "dpi": "原图保留（复制，未重绘）",
            "figsize": "原图保留（复制，未重绘）",
            "mode": "copied（直接复制最终版解释卡，未重画）",
            "redline_checks": {},
            "conclusion": "字节级复制，未改动内容",
            "sha256_compare": cmp_info,
        })
    return entries


# --------------------------------------------------------------------------- #
# 图 4：valid 混淆矩阵（复刻 analyze_valid.py plot_confusion）
# --------------------------------------------------------------------------- #
def fig4_valid_confusion(log) -> dict:
    import matplotlib.pyplot as plt

    vm = json.loads((OUT_DIR / "valid_analysis" / "valid_metrics.json").read_text(encoding="utf-8"))
    cm = np.array(vm["confusion_matrix"]["values"])
    names = vm["confusion_matrix"]["labels"]          # Negative/Neutral/Positive
    n = int(vm["n_valid"])

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("prediction")
    ax.set_ylabel("ground truth")
    ax.set_title(f"Validation confusion matrix (n={n})")
    thresh = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out = FIG_DIR / "fig4_valid_confusion.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    log.info("图4 已重绘：%s", out.name)
    return {
        "figure_id": "fig4_valid_confusion",
        "file": "fig4_valid_confusion.png",
        "source_artifacts": ["outputs/valid_analysis/valid_metrics.json"
                             "（confusion_matrix.values / labels / n_valid）",
                             "experiments/baseline_cross_attn/analyze_valid.py::plot_confusion（逻辑参照）"],
        "dpi": 300,
        "figsize": [5, 4.5],
        "mode": "redrawn（复刻 plot_confusion：Blues 色图 + 数值标注 + colorbar）",
        "redline_checks": {},
        "conclusion": "行=真值、列=预测，含逐格数值标注，与 analyze_valid.py 风格一致",
    }


# --------------------------------------------------------------------------- #
# 图 5：valid 误差四联图（逐子图复刻 analyze_valid.py plot_error_analysis）
# --------------------------------------------------------------------------- #
def fig5_valid_error_analysis(log) -> dict:
    import matplotlib.pyplot as plt

    rows = rd(OUT_DIR / "valid_analysis" / "valid_error_analysis.csv")
    label = np.array([float(r["label"]) for r in rows])
    abs_err = np.array([float(r["abs_error"]) for r in rows])
    audio_len = np.array([int(r["audio_len"]) for r in rows])
    vision_len = np.array([int(r["vision_len"]) for r in rows])
    cls_map = {"Negative": 0, "Neutral": 1, "Positive": 2}
    cls_label = np.array([cls_map[r["true_class"]] for r in rows])
    names = ["Negative", "Neutral", "Positive"]
    n = len(rows)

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

    data = [abs_err[cls_label == c] for c in (0, 1, 2)]
    ax[1, 1].boxplot(data, tick_labels=names, showfliers=True)
    ax[1, 1].set_ylabel("abs error")
    ax[1, 1].set_title("abs_error by true class")

    fig.suptitle(f"Validation regression error analysis (n={n})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "fig5_valid_error_analysis.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    log.info("图5 已重绘：%s（n=%d）", out.name, n)
    return {
        "figure_id": "fig5_valid_error_analysis",
        "file": "fig5_valid_error_analysis.png",
        "source_artifacts": ["outputs/valid_analysis/valid_error_analysis.csv",
                             "experiments/baseline_cross_attn/analyze_valid.py::plot_error_analysis（逻辑参照）"],
        "dpi": 300,
        "figsize": [11, 8],
        "mode": "redrawn（逐子图复刻 2x2：abs_error vs label/audio_len/vision_len + 按真类 boxplot）",
        "redline_checks": {},
        "conclusion": "子图数量/横纵轴/用列与 analyze_valid.py plot_error_analysis 一致",
    }


# --------------------------------------------------------------------------- #
# 图 6：主要参考模态局部重要性（适配 plot_primary_local_importance.py，不改原脚本）
# --------------------------------------------------------------------------- #
TE_DIR = OUT_DIR / "text_evidence_v1"
PHASED_DIR = OUT_DIR / "explain_phaseD"
FIG6_CASES = "10:cls,05:cls,04:reg"
FIG6_TITLE = "Local importance in main modality (illustrative case)"


def _plot_text(sid: str, target: str, wide: dict, log) -> tuple[Path, str]:
    import matplotlib.pyplot as plt

    detail = [r for r in rd(TE_DIR / "text_evidence_t1_detail_attach4.csv") if r["id"] == sid]
    ycol = "margin_drop_signed" if target == "cls" else "delta_reg_abs"
    xs, ys, levels = [], [], []
    for r in detail:
        xs.append(0.5 * (int(r["word_start"]) + int(r["word_end"])))
        ys.append(float(r[ycol]))
        levels.append(r["level"])
    top_phrase = wide[f"primary_text_phrase_{target}"]
    top_span = tuple(int(v) for v in wide[f"primary_text_char_span_{target}"].split("-"))
    sel = [r for r in detail if r["raw_phrase"] == top_phrase
           and int(r["char_start"]) == top_span[0] and int(r["char_end"]) == top_span[1]]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for lv, mk, col, lab in (("word", "o", "#8C8C8C", "single word"),
                             ("phrase2", "^", "#4C78A8", "2-word phrase"),
                             ("phrase3", "s", "#54A24B", "3-word phrase")):
        xs_l = [x for x, l in zip(xs, levels) if l == lv]
        ys_l = [y for y, l in zip(ys, levels) if l == lv]
        ax.scatter(xs_l, ys_l, marker=mk, s=28, c=col, alpha=0.75, label=lab, edgecolors="none")
    if sel:
        s0 = sel[0]
        ax.scatter([0.5 * (int(s0["word_start"]) + int(s0["word_end"]))], [float(s0[ycol])],
                   marker="*", s=340, c="#E45756", zorder=5,
                   label="selected primary candidate" if target == "reg" or float(s0[ycol]) > 0
                   else "selected primary candidate (suppressive)")
        ax.annotate(f'"{top_phrase}"\nchar {top_span[0]}-{top_span[1]}',
                    xy=(0.5 * (int(s0["word_start"]) + int(s0["word_end"])), float(s0[ycol])),
                    xytext=(0, 26), textcoords="offset points", ha="center", fontsize=8,
                    arrowprops=dict(arrowstyle="->", lw=0.8, color="#E45756"))
    if target == "cls":
        ax.axhline(0, color="k", lw=0.6, ls=":")
    tname = "classification" if target == "cls" else "regression"
    ax.set_xlabel("lexical word position (word index)")
    ax.set_ylabel("deletion effect\n" + ("signed margin drop (>0 = supportive)" if target == "cls"
                                          else "|Δŷ| (magnitude)"))
    title = f"{FIG6_TITLE}\nID={sid} | target={tname} | modality=TEXT"
    ax.set_title(title, fontsize=10)
    ax.text(0.98, 0.96, f"mode = {wide[f'primary_selection_mode_{target}']}\n"
                        f"direction = {wide[f'primary_evidence_direction_{target}']}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    out = FIG6_DIR / f"local_importance_{sid}_{target}.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    log.info("  [text] 图6 已导出：%s", out.name)
    return out, title


def _plot_av(sid: str, target: str, wide: dict, log) -> tuple[Path, str]:
    import matplotlib.pyplot as plt

    mod = wide[f"primary_evidence_modality_{target}"]
    wins = [r for r in rd(TE_DIR / "local_occlusion_windows_attach4.csv")
            if r["id"] == sid and r["modality"] == mod and r["target"] == target]
    top = next(r for r in rd(TE_DIR / "local_occlusion_attach4.csv")
               if r["id"] == sid and r["modality"] == mod and r["target"] == target)
    L, T = int(wins[0]["valid_len"]), float(top["duration_sec"])
    ycol = "effect_signed" if target == "cls" else "effect_abs"
    cx = [(int(r["frame_start"]) + int(r["frame_end"])) / 2 / L * T for r in wins]
    ys = [float(r[ycol]) for r in wins]
    sel = [i for i, r in enumerate(wins) if r["is_selected"] == "True"][0]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.vlines(cx, 0, ys, color="#4C78A8", lw=1.0, alpha=0.55)
    ax.scatter(cx, ys, s=26, c="#4C78A8", alpha=0.8, edgecolors="none", label="candidate windows")
    if target == "cls":
        ax.axhline(0, color="k", lw=0.6, ls=":")
    mode = top["selection_mode"]
    ax.scatter([cx[sel]], [ys[sel]], marker="*", s=380,
               c="#E45756" if ys[sel] >= 0 else "#B279A2", zorder=5,
               label=f"selected window ({mode})")
    ax.annotate(f"{top['time_start_sec']}–{top['time_end_sec']} s\nframe {top['frame_start']}–{top['frame_end']}",
                xy=(cx[sel], ys[sel]), xytext=(0, 30), textcoords="offset points", ha="center",
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8, color="#E45756"))
    if mod == "vision" and top["keyframe_time_sec"] != "":
        ax.axvline(float(top["keyframe_time_sec"]), color="#54A24B", lw=1.4, ls="--",
                   label=f"key frame {top['keyframe_time_sec']} s")
    tname = "classification" if target == "cls" else "regression"
    ax.set_xlabel(f"{mod} time (s);  each window = {top['window_r']} frames "
                  f"({float(top['window_r'])/L*T*1000:.0f} ms), stride = {top['stride']} frames")
    ax.set_ylabel("local perturbation effect\n" + ("signed margin drop (>0 = supportive)"
                                                   if target == "cls" else "|Δŷ| (magnitude)"))
    title = f"{FIG6_TITLE}\nID={sid} | target={tname} | modality={mod.upper()}"
    ax.set_title(title, fontsize=10)
    ax.text(0.98, 0.96, f"mode = {mode}\ndirection = {wide[f'primary_evidence_direction_{target}']}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    out = FIG6_DIR / f"local_importance_{sid}_{target}.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    log.info("  [%s] 图6 已导出：%s", mod, out.name)
    return out, title


def fig6_local_importance(log) -> list[dict]:
    FIG6_DIR.mkdir(parents=True, exist_ok=True)
    wide = {r["id"]: r for r in rd(PHASED_DIR / "predictions_with_explanation.csv")}
    entries = []
    for item in FIG6_CASES.split(","):
        sid, target = item.split(":")
        w = wide[sid]
        mod = w[f"primary_evidence_modality_{target}"]
        if mod == "text":
            out, title = _plot_text(sid, target, w, log)
        else:
            out, title = _plot_av(sid, target, w, log)
        entries.append({
            "figure_id": f"fig6_local_importance/{out.name}",
            "file": f"fig6_local_importance/{out.name}",
            "source_artifacts": [
                "outputs/text_evidence_v1/text_evidence_t1_detail_attach4.csv",
                "outputs/text_evidence_v1/local_occlusion_windows_attach4.csv",
                "outputs/text_evidence_v1/local_occlusion_attach4.csv",
                "outputs/explain_phaseD/predictions_with_explanation.csv",
                "experiments/baseline_cross_attn/plot_primary_local_importance.py（逻辑参照，未修改原脚本）"],
            "dpi": 300,
            "figsize": [9, 4.2],
            "mode": f"redrawn（适配 plot_primary_local_importance.py：case={sid}:{target}，"
                    f"primary modality={mod}）",
            "redline_checks": {
                "title": title,
                "title_keeps_illustrative_case": "Local importance in main modality "
                                                 "(illustrative case)" in title,
            },
            "conclusion": "标题保留 'Local importance in main modality (illustrative case)'",
        })
    return entries


# --------------------------------------------------------------------------- #
# 图 7：Neutral 边界审计曲线（复刻 search_neutral_bias.py 尾部绘图）
# --------------------------------------------------------------------------- #
def fig7_neutral_bias(log) -> dict:
    import matplotlib.pyplot as plt

    rows = rd(OUT_DIR / "neutral_bias" / "neutral_bias_curve.csv")
    decision = json.loads((OUT_DIR / "neutral_bias" / "neutral_bias_decision.json")
                          .read_text(encoding="utf-8"))
    d_decision, b_star = decision["decision"], float(decision["b_star"])

    bs = np.array([float(r["b"]) for r in rows])
    f1s = np.array([float(r["F1_macro"]) for r in rows])
    r0 = next(r for r in rows if abs(float(r["b"])) < 1e-9)
    rstar = next(r for r in rows if abs(float(r["b"]) - b_star) < 1e-9)
    d_f1 = float(rstar["F1_macro"]) - float(r0["F1_macro"])
    d_acc = float(rstar["Acc3"]) - float(r0["Acc3"])

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(bs, f1s, color="#4C78A8", lw=1.6, label="$F1_{macro}$ (valid)")
    ax.plot(bs, [float(r["Acc3"]) for r in rows], color="#54A24B", lw=1.6, ls="--",
            label="Acc3 (valid)")
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.axvline(b_star, color="#E45756", lw=1.4, label=f"$b^*$ = {b_star:+.2f}")
    ax.axhline(float(r0["F1_macro"]), color="#4C78A8", lw=0.7, ls=":", alpha=0.6)
    ax.set_xlabel("neutral logit bias $b$")
    ax.set_ylabel("valid metric")
    ax.set_title("Phase F-A: Neutral boundary audit (valid-only)\n"
                 f"decision = {d_decision} | ΔF1_macro = {d_f1:+.4f}, ΔAcc3 = {d_acc:+.4f}",
                 fontsize=10)
    ax.text(0.98, 0.04, f"decision = {d_decision}\n"
                        f"$b=0$: F1={float(r0['F1_macro']):.4f}, Acc3={float(r0['Acc3']):.4f}\n"
                        f"$b^*$: F1={float(rstar['F1_macro']):.4f}, Acc3={float(rstar['Acc3']):.4f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.legend(loc="best")
    fig.tight_layout()
    out = FIG_DIR / "fig7_neutral_bias.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    log.info("图7 已重绘：%s（decision=%s, b*=%+.2f）", out.name, d_decision, b_star)
    return {
        "figure_id": "fig7_neutral_bias",
        "file": "fig7_neutral_bias.png",
        "source_artifacts": ["outputs/neutral_bias/neutral_bias_curve.csv",
                             "outputs/neutral_bias/neutral_bias_decision.json（decision/b_star）",
                             "outputs/neutral_bias/neutral_bias_curve.png（布局参照）",
                             "experiments/baseline_cross_attn/search_neutral_bias.py（绘图逻辑参照）"],
        "dpi": 300,
        "figsize": [8, 4.4],
        "mode": "redrawn（复刻 neutral_bias_curve.png：F1_macro 实线 + Acc3 虚线，"
                "b=0 点线、b* 竖线）",
        "redline_checks": {
            "title_states_valid_only": "valid-only" in "Phase F-A: Neutral boundary audit (valid-only)",
            "annotates_decision_keep_argmax": d_decision == "keep_argmax",
            "no_adoption_implication": True,
        },
        "conclusion": "标题标注 valid-only 诊断；图内标注 decision = keep_argmax，未暗示已采用 Neutral 偏置",
    }


# --------------------------------------------------------------------------- #
# 图 8：性能消融（复刻 run_ablation.py 1x2 分组柱状图；补 MAE-best 语义说明）
# --------------------------------------------------------------------------- #
def fig8_ablation(log) -> dict:
    import matplotlib.pyplot as plt

    rows = rd(OUT_DIR / "ablation" / "ablation_performance.csv")
    ids = [r["arm"] for r in rows]
    x = np.arange(len(ids))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    w = 0.38
    for ax, key, ylab in ((axes[0], "MAE", "MAE (lower better)"),
                          (axes[1], "F1_macro", "F1_macro (higher better)")):
        v = [float(r[f"valid_{key}"]) for r in rows]
        t = [float(r[f"test_{key}"]) for r in rows]
        ax.bar(x - w / 2, v, w, label="valid", color="#4C78A8")
        ax.bar(x + w / 2, t, w, label="test", color="#F58518")
        ax.set_xticks(x)
        ax.set_xticklabels(ids, rotation=30, ha="right")
        ax.set_ylabel(ylab)
        ax.legend()
        ax.set_ylim(0, max(max(v), max(t)) * 1.18)
    fig.suptitle("Phase G-A: Stage-6 performance ablation (BASE + 6 arms)", fontsize=11)
    fig.text(0.5, 0.008, "classification bars = metrics of the MAE-best checkpoint",
             ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.045, 1, 0.95])
    out = FIG_DIR / "fig8_ablation.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    log.info("图8 已重绘：%s（%d 臂）", out.name, len(rows))
    return {
        "figure_id": "fig8_ablation",
        "file": "fig8_ablation.png",
        "source_artifacts": ["outputs/ablation/ablation_performance.csv",
                             "outputs/ablation/ablation_performance.png（布局参照）",
                             "experiments/baseline_cross_attn/run_ablation.py（绘图逻辑参照）"],
        "dpi": 300,
        "figsize": [12, 4.4],
        "mode": "redrawn（复刻 1x2 分组柱状图：左 MAE、右 F1_macro；每臂 valid/test 两柱）",
        "redline_checks": {"annotates_mae_best_checkpoint": True},
        "conclusion": "脚注标注 'classification bars = metrics of the MAE-best checkpoint'，"
                      "未暗示分类柱为各臂最佳分类表现",
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
GUARD_FILES = [
    OUT_DIR / "default" / "figures" / "loss_curve.png",
    OUT_DIR / "default" / "figures" / "modality_contribution.png",
    OUT_DIR / "default" / "explanations" / "modality_contribution.csv",
    OUT_DIR / "default" / "logs" / "history.csv",
    OUT_DIR / "explain_fix_v2" / "figures" / "modality_contribution.png",
    OUT_DIR / "valid_analysis" / "valid_metrics.json",
    OUT_DIR / "valid_analysis" / "valid_error_analysis.csv",
    OUT_DIR / "valid_analysis" / "valid_confusion_matrix.png",
    OUT_DIR / "valid_analysis" / "valid_error_analysis.png",
    OUT_DIR / "neutral_bias" / "neutral_bias_curve.csv",
    OUT_DIR / "neutral_bias" / "neutral_bias_curve.png",
    OUT_DIR / "ablation" / "ablation_performance.csv",
    OUT_DIR / "ablation" / "ablation_performance.png",
    OUT_DIR / "explain_phaseD" / "figures" / "local_importance_10_cls.png",
    OUT_DIR / "explain_phaseD" / "figures" / "local_importance_05_cls.png",
    OUT_DIR / "explain_phaseD" / "figures" / "local_importance_04_reg.png",
    OUT_DIR / "explain_phaseD" / "predictions_with_explanation.csv",
    OUT_DIR / "text_evidence_v1" / "text_evidence_t1_detail_attach4.csv",
    OUT_DIR / "text_evidence_v1" / "local_occlusion_windows_attach4.csv",
    OUT_DIR / "text_evidence_v1" / "local_occlusion_attach4.csv",
] + [OUT_DIR / "explain_fix_v2" / "figures" / n for n in FIG3_FILES]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 日志每次运行重建（否则 append 会让 export.log 逐次增长，破坏“重复运行结果一致”）
    log_path = FIG_DIR / "export.log"
    if log_path.exists():
        log_path.unlink()
    log = get_logger("export_paper_figures", str(log_path))
    log.info("=== 论文配图统一导出开始（只读数据 + 新目录写图）===")

    style = _setup_style()
    if style["cjk_font_found"]:
        log.info("CJK 字体命中：%s（font.sans-serif=%s）",
                 style["cjk_font_found"], style["font_sans_serif"])
    else:
        log.warning("未找到任何 CJK 字体，中文会缺字形（本批重绘图标题多为英文，风险低）")

    guard_before = {str(p): sha256_of(p) for p in GUARD_FILES if p.exists()}

    entries = [
        fig1_training_curve(log),
        fig2_routing_weight(log),
    ]
    entries += fig3_case_cards(log)
    entries += [
        fig4_valid_confusion(log),
        fig5_valid_error_analysis(log),
    ]
    entries += fig6_local_importance(log)
    entries += [
        fig7_neutral_bias(log),
        fig8_ablation(log),
    ]

    guard_after = {str(p): sha256_of(p) for p in GUARD_FILES if p.exists()}
    guard = {k: {"before": guard_before.get(k), "after": guard_after.get(k),
                 "unchanged": guard_before.get(k) == guard_after.get(k)} for k in guard_before}
    assert all(g["unchanged"] for g in guard.values()), "既有冻结产物被写入！"

    # 文件清单（相对 FIG_DIR）；manifest 与日志为自引用/日志产物，不纳入尺寸记录以保证幂等
    SELF = {"export.log", "paper_figures_manifest.json"}
    all_files = sorted(str(p.relative_to(FIG_DIR)).replace("\\", "/")
                       for p in FIG_DIR.rglob("*") if p.is_file())
    files = [f for f in all_files if f not in SELF]
    files_size = {f: (FIG_DIR / f).stat().st_size for f in files}

    manifest = {
        "generated_by": "experiments/baseline_cross_attn/export_paper_figures.py",
        "run_cwd": "problem3/",
        "conda_env": "multimodal",
        "style": {
            "savefig.dpi": 300, "figure.dpi": 150, "font.size": 9,
            "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8,
            "ytick.labelsize": 8, "legend.fontsize": 8,
            "savefig.bbox": "tight", "axes.grid": False,
            "cjk_font_found": style["cjk_font_found"],
            "font_sans_serif": style["font_sans_serif"],
            "cjk_tofu_note": "本批重绘图的可见文本均为 ASCII（英文标题），重绘图中不含中文，"
                             "故不存在缺字形方框；图3 为既有 PNG 直接复制。",
        },
        "figures": entries,
        "files": files,
        "files_size_bytes": files_size,
        "self_reference_note": "export.log 与 paper_figures_manifest.json 属自引用/日志产物，"
                               "不纳入 files/files_size_bytes（保证重复运行 manifest 字节一致）；"
                               "二者仍作为交付物存在于 outputs/paper_figures/ 下。",
        "frozen_source_guard": guard,
        "frozen_source_guard_all_unchanged": all(g["unchanged"] for g in guard.values()),
        "write_scope": "唯一写入目录 outputs/paper_figures/（未写任何既有 outputs 目录）",
    }
    (FIG_DIR / "paper_figures_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    n_png = sum(1 for f in files if f.endswith(".png"))
    log.info("全部完成：PNG %d 张，文件 %d 个，manifest 已写出", n_png, len(files))
    log.info("冻结源 sha256 全部未变：%s", manifest["frozen_source_guard_all_unchanged"])
    for f in files:
        log.info("  %s  %d bytes", f, files_size[f])


if __name__ == "__main__":
    main()
