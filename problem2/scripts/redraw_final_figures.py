"""问题二 · 最终正式图重绘（仅显示层）。

**不重算任何指标**：只读取 ``outputs/f0v2/regularity/{rate,modality,position}.csv``
（由 ``src.mask_sweep --regularity-dir`` 落盘的受控扰动结果），按与
``scripts/final_artifacts.py --step figures`` 相同的画法重绘，并在每张图上补注
"数据集=valid，n=728，checkpoint=F0v2，controlled perturbation"。

输出到 ``outputs/final_problem2/figures/``，不覆盖 ``outputs/f0v2/figures/`` 原图。

用法（在 ``problem2/`` 下、conda ``multimodal`` 环境）::

    python scripts/redraw_final_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_artifacts as fa  # noqa: E402

NOTE = ("数据集=valid，n=728，checkpoint=F0v2（best epoch 6）；"
        "controlled perturbation（受控扰动：同一样本重复测量）")


def _footnote(fig, y: float = 0.01) -> None:
    fig.text(0.5, y, NOTE, ha="center", va="bottom", fontsize=9, color="#444444")


def main() -> int:
    reg_dir = fa.REG_DIR_DEFAULT
    fig_dir = fa.ROOT / "outputs" / "final_problem2" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt, zh = fa.setup_matplotlib()
    print(f"matplotlib 中文可用={zh}；源={reg_dir}；输出={fig_dir}")

    FOUR, FOUR_ZH, MODS = fa.FOUR, fa.FOUR_ZH, fa.MODS
    rate = fa.read_csv_rows(reg_dir / "rate.csv")
    rate.sort(key=lambda r: float(r["r"]))
    rs = [float(r["r"]) for r in rate]

    # ---- 图1：缺失率/时长 vs 四指标 ------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.0))
    for ax, key in zip(axes.ravel(), FOUR):
        ys = [float(r[key]) for r in rate]
        ax.plot(rs, ys, marker="o", color="#1f77b4", linewidth=1.8)
        ax.scatter([rs[0]], [ys[0]], marker="*", s=180, color="#d62728", zorder=5,
                   label=fa._label("r=0 参照点（clean）", "r=0 reference (clean)", zh))
        ax.set_xlabel(fa._label("缺失率 r（区间长度 L_miss/L_shared）",
                                "missing rate r (L_miss/L_shared)", zh))
        ax.set_ylabel(key)
        ax.set_title(FOUR_ZH[key] if zh else key)
        ax.grid(alpha=0.3)
        if key == "MAE":
            ax.legend(fontsize=8, loc="best")
        if key in ("Corr", "Acc3", "F1_macro"):
            ax.set_ylim(0.0, 1.0)
    fig.suptitle(fa._label("规律1：缺失率/时长 vs 四项指标（position=middle，三模态全遮，"
                           "F0v2 checkpoint）",
                           "Regularity 1: missing rate vs metrics (middle, all-modal, F0v2)", zh),
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    _footnote(fig, 0.005)
    p1 = fig_dir / "fig_rate_vs_metrics.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    print(f"写出 {p1}")

    # ---- 图2：缺失模态类型（r=0.3, middle）----------------------------------------
    mod = {r["modalities"]: r for r in fa.read_csv_rows(reg_dir / "modality.csv")}
    ref = rate[0]
    x = np.arange(len(FOUR))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 5.8))
    series = [("clean(r=0)", ref, "#7f7f7f")] + [(m, mod[m], c) for m, c in
                                                 zip(MODS, ("#1f77b4", "#ff7f0e", "#2ca02c"))]
    for k, (name, row, color) in enumerate(series):
        vals = [float(row[key]) for key in FOUR]
        bars = ax.bar(x + (k - 1.5) * width, vals, width, label=name, color=color,
                      edgecolor="black", linewidth=0.5)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    ax.set_xticks(x)
    ax.set_xticklabels([FOUR_ZH[k] if zh else k for k in FOUR])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(fa._label("指标值", "metric value", zh))
    ax.set_title(fa._label("规律2：缺失模态类型（r=0.3，position=middle；只遮一个模态，"
                           "其余模态干净；F0v2 checkpoint）",
                           "Regularity 2: missing modality type (r=0.3, middle, F0v2)", zh))
    ax.legend(fontsize=9, ncol=4, loc="upper center")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _footnote(fig, 0.005)
    p2 = fig_dir / "fig_modality_type.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    print(f"写出 {p2}")

    # ---- 图3：缺失位置（r=0.3, 三模态全遮）----------------------------------------
    pos = {r["position"]: r for r in fa.read_csv_rows(reg_dir / "position.csv")}
    fig, ax = plt.subplots(figsize=(11, 5.8))
    series = [("clean(r=0)", ref, "#7f7f7f")] + [(p, pos[p], c) for p, c in
                                                 zip(("front", "middle", "back"),
                                                     ("#1f77b4", "#ff7f0e", "#2ca02c"))]
    for k, (name, row, color) in enumerate(series):
        vals = [float(row[key]) for key in FOUR]
        bars = ax.bar(x + (k - 1.5) * width, vals, width, label=name, color=color,
                      edgecolor="black", linewidth=0.5)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    ax.set_xticks(x)
    ax.set_xticklabels([FOUR_ZH[k] if zh else k for k in FOUR])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(fa._label("指标值", "metric value", zh))
    ax.set_title(fa._label("规律3：缺失位置（r=0.3，三模态全遮；F0v2 checkpoint）",
                           "Regularity 3: missing position (r=0.3, all-modal, F0v2)", zh))
    ax.legend(fontsize=9, ncol=4, loc="upper center")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _footnote(fig, 0.005)
    p3 = fig_dir / "fig_position.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    print(f"写出 {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
