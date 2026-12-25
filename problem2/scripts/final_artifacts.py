"""问题二 · 收尾实验的报告产物脚本（图 / 汇总表 / 错误案例证据）。

**不参与建模与评测流程**：只读 ``outputs/`` 下已落盘的指标与逐样本预测，产出
独立目录 outputs/runs/report_*/ 下的图表与汇总表，以及错误案例的候选证据
（供人工挑样后撰写 ``outputs/f0v2/error_cases.md``）。不改任何 benchmark、不读 checkpoint、
不做任何训练或推理。

用法（在 ``problem2/`` 下、conda ``multimodal`` 环境）::

    python scripts/final_artifacts.py --step figures
    python scripts/final_artifacts.py --step summary
    python scripts/final_artifacts.py --step error-evidence --top 12

图形标签用中文（``SimHei`` 等 CJK 字体；缺失时自动回退到英文并在 stdout 说明）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

try:  # Windows 上 Git Bash 管道默认 GBK，中文输出会乱码
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parents[1]          # problem2/
PROJECT_ROOT = ROOT.parent
for _p in (str(PROJECT_ROOT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FOUR = ("MAE", "Corr", "Acc3", "F1_macro")
FOUR_ZH = {"MAE": "MAE（越低越好）", "Corr": "相关系数 Corr（越高越好）",
           "Acc3": "三分类准确率 Acc3（越高越好）", "F1_macro": "F1_macro（越高越好）"}
MODS = ("text", "audio", "vision")
REG_DIR_DEFAULT = ROOT / "outputs" / "f0v2" / "regularity"


# --------------------------------------------------------------------------------------
# 通用
# --------------------------------------------------------------------------------------
def read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def setup_matplotlib():
    """返回 ``(plt, zh)``；``zh=False`` 表示没有可用 CJK 字体，图形标签回退英文。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    names = {f.name for f in fm.fontManager.ttflist}
    cjk = [n for n in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC")
           if n in names]
    if cjk:
        plt.rcParams["font.sans-serif"] = cjk + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt, bool(cjk)


def _label(zh_text: str, en_text: str, zh: bool) -> str:
    return zh_text if zh else en_text


# --------------------------------------------------------------------------------------
# 步骤 1：三张图
# --------------------------------------------------------------------------------------
def step_figures(reg_dir: Path, fig_dir: Path) -> int:
    plt, zh = setup_matplotlib()
    print(f"matplotlib 中文可用={zh}"
          + ("" if zh else "（未找到 CJK 字体，图形标签回退英文）"))
    fig_dir.mkdir(parents=True, exist_ok=False)

    # ---- 图1：缺失率 r vs 四指标（middle、三模态全遮，含 r=0 参照点）----------------------
    rate = read_csv_rows(reg_dir / "rate.csv")
    rate.sort(key=lambda r: float(r["r"]))
    rs = [float(r["r"]) for r in rate]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, key in zip(axes.ravel(), FOUR):
        ys = [float(r[key]) for r in rate]
        ax.plot(rs, ys, marker="o", color="#1f77b4", linewidth=1.8)
        ax.scatter([rs[0]], [ys[0]], marker="*", s=180, color="#d62728", zorder=5,
                   label=_label("r=0 参照点（clean）", "r=0 reference (clean)", zh))
        ax.set_xlabel(_label("缺失率 r（区间长度 L_miss/L_shared）",
                             "missing rate r (L_miss/L_shared)", zh))
        ax.set_ylabel(key)
        ax.set_title(FOUR_ZH[key] if zh else key)
        ax.grid(alpha=0.3)
        if key == "MAE":
            ax.legend(fontsize=8, loc="best")
        if key in ("Corr", "Acc3", "F1_macro"):
            ax.set_ylim(0.0, 1.0)
    fig.suptitle(_label("规律1：缺失率/时长 vs 四项指标（position=middle，三模态全遮，"
                        "F0v2 checkpoint）",
                        "Regularity 1: missing rate vs metrics (middle, all-modal, F0v2)", zh),
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p1 = fig_dir / "fig_rate_vs_metrics.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    print(f"写出 {p1}")

    # ---- 图2：缺失模态类型（r=0.3, middle）---------------------------------------------
    mod = {r["modalities"]: r for r in read_csv_rows(reg_dir / "modality.csv")}
    ref = rate[0]                                    # r=0 参照（middle/三模态不遮）
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(FOUR))
    width = 0.2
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
    ax.set_ylabel(_label("指标值", "metric value", zh))
    ax.set_title(_label("规律2：缺失模态类型（r=0.3，position=middle；只遮一个模态，"
                        "其余模态干净；F0v2 checkpoint）",
                        "Regularity 2: missing modality type (r=0.3, middle, F0v2)", zh))
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p2 = fig_dir / "fig_modality_type.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    print(f"写出 {p2}")

    # ---- 图3：缺失位置（r=0.3, 三模态全遮）---------------------------------------------
    pos = {r["position"]: r for r in read_csv_rows(reg_dir / "position.csv")}
    fig, ax = plt.subplots(figsize=(10, 5.2))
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
    ax.set_ylabel(_label("指标值", "metric value", zh))
    ax.set_title(_label("规律3：缺失位置（r=0.3，三模态全遮；F0v2 checkpoint）",
                        "Regularity 3: missing position (r=0.3, all-modal, F0v2)", zh))
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p3 = fig_dir / "fig_position.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    print(f"写出 {p3}")
    return 0


# --------------------------------------------------------------------------------------
# 步骤 2：汇总表（最终消融表）
# --------------------------------------------------------------------------------------
RUN_ORDER = ("f1", "f2", "f0v2", "f3", "f4")
RUN_NOTE = {
    "f1": "完整 MR-Net 结构 + 只用干净样本训练（mask_prob=0）",
    "f2": "随机连续置零增强 + 普通动态门控（保留掩码池化和重建）",
    "f0v2": "完整 MR-Net（缺失感知 + mask-aware cross-attn + 可用性门控 + 重建）+ 同样的增强（主模型）",
    "f3": "F0v2 去重建项（λ_rec=0）",
    "f4": "F0v2 去 cross-attention（use_cross=false）",
}
SUMMARY_FIELDS = ["run", "split", "view", "n", "epoch", "seed", *FOUR,
                  "MSE", "F1_weighted", "Acc2", "F1_2", "Agreement", "S_val"]


def step_summary(out_dir: Path) -> int:
    rows_by_run: dict[str, dict[str, dict]] = {}
    for run in RUN_ORDER:
        run_dir = ROOT / "outputs" / run
        for split in ("valid", "test"):
            path = run_dir / f"{split}_metrics.json"
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            rows_by_run.setdefault(run, {})[split] = data
    if not rows_by_run:
        raise SystemExit("找不到任何 *_metrics.json")

    def get(run: str, split: str, view: str) -> dict | None:
        return rows_by_run.get(run, {}).get(split, {}).get(f"{split}/{view}")

    table_rows: list[dict] = []
    for run in RUN_ORDER:
        for split in ("valid", "test"):
            for view in ("clean", "masked"):
                rec = get(run, split, view)
                if not rec:
                    continue
                table_rows.append({"run": run, "split": split, "view": view,
                                   **{k: rec.get(k) for k in SUMMARY_FIELDS if k in rec}})
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary_ablation.csv"
    with open(csv_path, "x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        for row in table_rows:
            w.writerow({k: row.get(k, "") for k in SUMMARY_FIELDS})
    print(f"写出 {csv_path}（{len(table_rows)} 行）")

    def fmt(v, nd=4):
        return "-" if v is None else f"{float(v):.{nd}f}"

    lines = ["# 问题二 · 最终消融汇总表（F0v2 + F1 / F2" +
             ("".join(f" / {r.upper()}" for r in RUN_ORDER[3:] if r in rows_by_run)) + "）", ""]
    lines.append("口径：回归指标用评价口径 clip(-3,3) 的预测，分类指标用分类头 argmax；"
                 "四项指标全部由 `problem3/src/metrics.py::compute_all` 计算；"
                 "masked 视图的掩码来源为**冻结 benchmark v2（static，records.csv 真值 q）**，"
                 "clean 视图 = `mask_prob=0`（两组共用，无任何人工遮蔽）。**判定依据为 masked valid**"
                 "（训练早停用固定在线掩码，汇总用静态掩码，test 只作泛化复核）。")
    lines.append("")
    for split in ("valid", "test"):
        lines.append(f"## {split}")
        lines.append("")
        lines.append("| run | view | n | MAE | Corr | Acc3 | F1_macro | Agreement | S_val |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for run in RUN_ORDER:
            for view in ("clean", "masked"):
                rec = get(run, split, view)
                if not rec:
                    continue
                lines.append(f"| {run} | {view} | {rec['n']} | {fmt(rec['MAE'])} | "
                             f"{fmt(rec['Corr'])} | {fmt(rec['Acc3'])} | {fmt(rec['F1_macro'])} | "
                             f"{fmt(rec.get('Agreement'))} | {fmt(rec.get('S_val'), 5)} |")
        lines.append("")
    lines.append("## Δ_robust = M_clean − M_masked（MAE 为负表示退化，其余指标为正表示退化）"
                 "；masked 取 static benchmark")
    lines.append("")
    lines.append("| run | split | ΔMAE | ΔCorr | ΔAcc3 | ΔF1_macro |")
    lines.append("|---|---|---|---|---|---|")
    for run in RUN_ORDER:
        for split in ("valid", "test"):
            c, m = get(run, split, "clean"), get(run, split, "masked")
            if not c or not m:
                continue
            lines.append(f"| {run} | {split} | " +
                         " | ".join(fmt(float(c[k]) - float(m[k]), 6) for k in FOUR) + " |")
    lines.append("")
    lines.append("## 各 run 的配置摘要")
    lines.append("")
    lines.append("| run | 说明 | epochs_run | best epoch | best S_val^masked | 训练总时长(s) |")
    lines.append("|---|---|---|---|---|---|")
    for run in RUN_ORDER:
        if run not in rows_by_run:
            continue
        sm_path = ROOT / "outputs" / run / "summary.json"
        sm = json.loads(sm_path.read_text(encoding="utf-8")) if sm_path.exists() else {}
        lines.append(f"| {run} | {RUN_NOTE.get(run, '')} | {sm.get('epochs_run', '-')} | "
                     f"{sm.get('best_epoch', '-')} | "
                     f"{fmt(sm.get('best_S_val_masked'), 5)} | {sm.get('total_time_s', '-')} |")
    lines.append("")
    lines.append("> 注：`masked` 列均为 static（冻结 benchmark v2）口径；F0v2 的 checkpoint "
                 "在本次收尾实验中被**只读**使用，未重训、未覆盖。")
    lines.append("")
    md_path = out_dir / "summary_ablation.md"
    with md_path.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"写出 {md_path}")
    print("\n".join(lines[:40]))
    return 0


# --------------------------------------------------------------------------------------
# 步骤 3：错误案例候选证据（只打印，供人工挑样撰写 error_cases.md）
# --------------------------------------------------------------------------------------
def _split_stats(split: str, ids: list[str]) -> dict[str, dict]:
    """对给定 id 计算少量可解释的原始特征统计（支撑长度 / 能量），供归因参考。"""
    from src.dataset import load_pkl_cached
    from src.masks import attention_length, last_nonzero_length

    data = load_pkl_cached(ROOT / "data" / "train" / "aligned_50.pkl", splits=(split,))[split]
    idx = {str(sid): i for i, sid in enumerate(data["id"])}
    out = {}
    for sid in ids:
        i = idx.get(str(sid))
        if i is None:
            continue
        tb = np.asarray(data["text_bert"][i], dtype=np.int64)
        audio = np.asarray(data["audio"][i], dtype=np.float64)
        vision = np.asarray(data["vision"][i], dtype=np.float64)
        text = np.asarray(data["text"][i], dtype=np.float64)
        l_t = int(attention_length(tb[None, ...])[0])
        l_a = int(last_nonzero_length(audio)[0])
        l_v = int(last_nonzero_length(vision)[0])
        a_e = float(np.sum(audio[:l_a] * audio[:l_a])) if l_a else 0.0
        v_m = float(np.mean(np.abs(vision[:l_v]))) if l_v else 0.0
        t_n = float(np.sum(text[:l_t] * text[:l_t])) if l_t else 0.0
        out[str(sid)] = {"L_text": l_t, "L_audio": l_a, "L_vision": l_v,
                         "L_shared": min(l_t, l_a, l_v),
                         "audio_energy": a_e, "vision_mean_abs": v_m, "text_energy": t_n}
    return out


def step_error_evidence(top: int, reg_dir: Path) -> int:
    pred_path = ROOT / "outputs" / "f0v2" / "predictions.csv"
    rows = read_csv_rows(pred_path)
    test_clean = [r for r in rows if r["split"] == "test" and r["view"] == "clean"]
    test_masked = [r for r in rows if r["split"] == "test" and r["view"] == "masked"]
    by_id_masked = {r["id"]: r for r in test_masked}

    def err(r):
        return abs(float(r["regression_prediction"]) - float(r["regression_label"]))

    test_clean_sorted = sorted(test_clean, key=err, reverse=True)
    print("=== (a) F0v2 test / clean 预测误差最大的候选（挑 3–5 条写进 error_cases.md）===")
    print("| id | 真实强度 | 预测强度 | |误差| | 真实极性 | 预测极性 | w_text | w_audio | "
          "w_vision | |Δerr(masked-static − clean)| |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    sel = test_clean_sorted[:top]
    stats = _split_stats("test", [r["id"] for r in sel])
    for r in sel:
        mid = by_id_masked.get(r["id"], {})
        d = (abs(float(mid["regression_prediction"]) - float(mid["regression_label"])) - err(r)) \
            if mid else float("nan")
        st = stats.get(r["id"], {})
        print(f"| {r['id']} | {r['regression_label']} | {r['regression_prediction']} | "
              f"{err(r):.4f} | {r['classification_label']} | "
              f"{r['classification_prediction']} | {r['w_text']} | {r['w_audio']} | "
              f"{r['w_vision']} | {d:+.4f} |"
              + f"  <!-- L={st.get('L_text')}/{st.get('L_audio')}/{st.get('L_vision')} "
                f"aE={st.get('audio_energy', 0):.1f} vM={st.get('vision_mean_abs', 0):.3f} "
                f"tE={st.get('text_energy', 0):.1f} -->")

    reg = read_csv_rows(reg_dir / "preds.csv")
    ref = {r["id"]: r for r in reg
           if r["position"] == "middle" and float(r["r"]) == 0.0
           and r["modalities"] == "text+audio+vision"}
    target = [r for r in reg
              if r["position"] == "middle" and float(r["r"]) == 0.3
              and r["modalities"] == "text+audio+vision"]
    from src.dataset import load_pkl_cached
    valid = load_pkl_cached(ROOT / "data" / "train" / "aligned_50.pkl", splits=("valid",))["valid"]
    lab = {str(s): float(v) for s, v in zip(valid["id"], valid["regression_labels"])}
    cls_lab = {str(s): int(v) for s, v in zip(valid["id"], valid["classification_labels"])}
    cand = []
    for r in target:
        c = ref.get(r["id"])
        if not c:
            continue
        y = lab[r["id"]]
        e_m = abs(float(r["pred_clip"]) - y)
        e_c = abs(float(c["pred_clip"]) - y)
        cand.append((e_m - e_c, r["id"], y, float(c["pred_clip"]), float(r["pred_clip"]),
                     c["cls_pred"], r["cls_pred"], float(r["delta_pred_vs_clean"])))
    cand.sort(reverse=True)
    print("\n=== (b) r=0.3 / middle / 三模态全遮 下误差恶化最大的候选（valid，对照 r=0 参照）===")
    print("| id | 真实强度 | clean 预测 | masked 预测 | Δerr=masked−clean | |Δpred| | "
          "真实极性 | clean 极性 | masked 极性 |")
    print("|---|---|---|---|---|---|---|---|---|")
    sel2 = cand[:top]
    stats2 = _split_stats("valid", [c[1] for c in sel2])
    for (de, sid, y, pc, pm, cc, cm, dp) in sel2:
        st = stats2.get(sid, {})
        print(f"| {sid} | {y} | {pc} | {pm} | {de:+.4f} | {dp:.4f} | {cls_lab[sid]} | {cc} | {cm} |"
              + f"  <!-- L={st.get('L_text')}/{st.get('L_audio')}/{st.get('L_vision')} "
                f"L_shared={st.get('L_shared')} vM={st.get('vision_mean_abs', 0):.3f} -->")
    print("\n（表格下方 HTML 注释内为辅助特征：L_text/L_audio/L_vision = clean 支撑长度；"
          "aE = 音频支撑段能量；vM = 视觉支撑段平均绝对值；tE = 文本特征能量）")
    return 0


# --------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Problem 2: report artifacts (figures / summary / "
                                           "error-case evidence)")
    p.add_argument("--step", default="all",
                   choices=("figures", "summary", "error-evidence", "all"))
    p.add_argument("--regularity-dir", default=str(REG_DIR_DEFAULT))
    p.add_argument("--figure-dir", help="新图表目录，已存在则拒绝覆盖")
    p.add_argument("--out-dir", help="汇总表目录，默认在 outputs/runs 下独立生成")
    p.add_argument("--top", type=int, default=12)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    reg_dir = Path(args.regularity_dir)
    if args.step != "error-evidence":
        root = ROOT / "outputs" / "runs"
        root.mkdir(parents=True, exist_ok=True)
        out = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(dir=root, prefix="report_"))
        if args.step in ("figures", "all"):
            step_figures(reg_dir, Path(args.figure_dir) if args.figure_dir else out / "figures")
        if args.step in ("summary", "all"):
            step_summary(out)
    if args.step in ("error-evidence", "all"):
        step_error_evidence(int(args.top), reg_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
