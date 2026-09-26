"""Phase D-Fig：主要参考模态内局部片段重要性分布可视化（赛题 §4(3) 对位图）。

用**最终采用的 primary evidence 方法**的原始逐候选结果作图，替代/补充此前已被降级为
auxiliary 的 gradient×input saliency 图（`case_*.png` 第 3 行）。不产生新实验，只读现有 CSV：

  - Text-main  ：x = lexical word 位置（词区间中心），y = 删除该 word/phrase 后的效应
                 （cls 用 signed margin drop，reg 用 |Δŷ|）；高亮最终选中的 Top phrase。
  - Audio/Vision-main：x = 窗口中心时间（秒），y = 该窗口的局部扰动效应
                 （读取 `local_occlusion_windows_attach4.csv` 的全部候选窗口）；
                 高亮最终 selected window；Vision 额外在顶部标 keyframe。

产物：outputs/explain_phaseD/figures/local_importance_{id}_{target}.png
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils import get_logger  # noqa: E402

EXP_DIR = Path(__file__).parent
OUT = EXP_DIR / "outputs" / "explain_phaseD"
TE = EXP_DIR / "outputs" / "text_evidence_v1"


def rd(p: Path) -> list[dict]:
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot_text(sid: str, target: str, wide: dict, log) -> Path:
    detail = [r for r in rd(TE / "text_evidence_t1_detail_attach4.csv") if r["id"] == sid]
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
                   label=f"selected primary candidate" if target == "reg" or float(s0[ycol]) > 0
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
    ax.set_title(f"Local importance in main modality (illustrative case)\n"
                 f"ID={sid} | target={tname} | modality=TEXT", fontsize=10)
    ax.text(0.98, 0.96, f"mode = {wide[f'primary_selection_mode_{target}']}\n"
                        f"direction = {wide[f'primary_evidence_direction_{target}']}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    out = OUT / "figures" / f"local_importance_{sid}_{target}.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    log.info("text 图已导出：%s", out.name)
    return out


def plot_av(sid: str, target: str, wide: dict, log) -> Path:
    mod = wide[f"primary_evidence_modality_{target}"]
    wins = [r for r in rd(TE / "local_occlusion_windows_attach4.csv")
            if r["id"] == sid and r["modality"] == mod and r["target"] == target]
    top = next(r for r in rd(TE / "local_occlusion_attach4.csv")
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
    ax.set_title(f"Local importance in main modality (illustrative case)\n"
                 f"ID={sid} | target={tname} | modality={mod.upper()}", fontsize=10)
    ax.text(0.98, 0.96, f"mode = {mode}\ndirection = {wide[f'primary_evidence_direction_{target}']}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="#CCCCCC", alpha=0.92))
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    out = OUT / "figures" / f"local_importance_{sid}_{target}.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    log.info("%s 图已导出：%s", mod, out.name)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="10:cls,05:cls,04:reg",
                    help="id:target 列表；默认 Text-main / Vision-main / Audio-main 各一")
    args = ap.parse_args()
    log = get_logger("D-Fig")
    OUT.joinpath("figures").mkdir(parents=True, exist_ok=True)
    wide = {r["id"]: r for r in rd(OUT / "predictions_with_explanation.csv")}
    made = []
    for item in args.cases.split(","):
        sid, target = item.split(":")
        w = wide[sid]
        mod = w[f"primary_evidence_modality_{target}"]
        made.append(plot_text(sid, target, w, log) if mod == "text" else plot_av(sid, target, w, log))
    log.info("共导出 %d 张「主要参考模态局部重要性分布」图：%s",
             len(made), ", ".join(p.name for p in made))


if __name__ == "__main__":
    main()
