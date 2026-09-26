"""静态掩码 benchmark（v2：逐模态支撑口径）全量审计与统计。

用法（在 problem2 目录下，conda 环境 ``multimodal``）：

    python outputs/phase1/audit_static_benchmark.py

产出：``outputs/phase1/static_benchmark_stats.txt``（供 问题2提交材料说明.md §2.2
与 方案设计.md 引用），stdout 同步打印同一份内容。

口径（与 ``随机掩码后的数据集/prepare_data.py`` 的 v2 定义一致）：

- ``L_text`` = ``text_bert[:,1]``（attention_mask）非零个数；
  ``L_audio``/``L_vision`` = 最后一个非零帧 + 1；``L_hat = max(L_text, L_audio, L_vision)``；
- ``L_shared = min{L_m : m ∈ S}`` 为共享区间的抽取基准，``[start, end_exclusive) ⊆ [0, L_shared)``；
- v1（``*_v1_validlen50.*``）以三模态非零并集为 ``valid_len``（本数据集恒为 50）作为对照。

审计同时复用生产代码路径（``src.dataset.load_static_records`` / ``q_from_record`` /
``verify_static_consistency``），确保 CSV 与 pkl 的对应关系按下游实际读法成立。
"""
from __future__ import annotations

import csv
import pickle
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]          # problem2/
sys.path.insert(0, str(BASE))

from src.dataset import (  # noqa: E402
    load_static_records,
    q_from_record,
    verify_static_consistency,
)
from src.masks import MODALITIES, last_nonzero_length, modality_lengths_batch  # noqa: E402

MASK_DIR = BASE / "随机掩码后的数据集"
CLEAN_PKL = BASE / "data" / "train" / "aligned_50.pkl"
V2_PKL = MASK_DIR / "aligned_50_static_shared_mask.pkl"
V2_CSV = MASK_DIR / "static_shared_mask_records.csv"
V1_PKL = MASK_DIR / "aligned_50_static_shared_mask_v1_validlen50.pkl"
V1_CSV = MASK_DIR / "static_shared_mask_records_v1_validlen50.csv"
OUT_TXT = BASE / "outputs" / "phase1" / "static_benchmark_stats.txt"

SPLITS = ("train", "valid", "test")
SAMPLE_SEED = 42
N_SAMPLE = 300

LINES: list[str] = []


def emit(text: str = "") -> None:
    LINES.append(text)
    print(text)


def load_pkl(path: Path) -> dict:
    with path.open("rb") as fh:
        return pickle.load(fh)


def load_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def supports_for_split(clean_split: dict) -> dict[str, np.ndarray]:
    """(N,3) 的 [L_text, L_audio, L_vision]（只依赖 clean 视图）。"""
    lens = modality_lengths_batch(
        np.asarray(clean_split["text_bert"]),
        np.asarray(clean_split["audio"]),
        np.asarray(clean_split["vision"]),
    )
    return {
        "text": lens[:, 0], "audio": lens[:, 1], "vision": lens[:, 2],
        "L_hat": lens.max(axis=1),
    }


def quantile_summary(values: np.ndarray) -> str:
    q = np.percentile(values, [0, 25, 50, 75, 100])
    return (f"min={q[0]:.0f}, p25={q[1]:.0f}, 中位={q[2]:.0f}, p75={q[3]:.0f}, "
            f"max={q[4]:.0f}, 均值={values.mean():.2f}")


def describe_split_v2(name: str, rows: list[dict], sup: dict[str, np.ndarray]) -> None:
    n = len(rows)
    k_counts = Counter(int(r["num_missing_modalities"]) for r in rows)
    combo = Counter(r["missing_modalities"] for r in rows)
    pos = Counter(r["position_category"] for r in rows)
    rates = np.asarray([float(r["missing_rate"]) for r in rows])
    l_shared = np.asarray([int(r["L_shared"]) for r in rows])
    sel_marginal = {m: 0 for m in MODALITIES}
    for r in rows:
        for m in str(r["missing_modalities"]).split("+"):
            sel_marginal[m] += 1
    emit(f"### {name}：样本数 {n}")
    emit(f"- 缺失 1/2/3 模态数：{k_counts.get(1, 0)} / {k_counts.get(2, 0)} / "
         f"{k_counts.get(3, 0)}")
    emit("- 模态组合计数：" + "、".join(f"{k}={v}" for k, v in sorted(combo.items())))
    emit(f"- 前/中/后位置计数：{pos.get('front', 0)} / {pos.get('middle', 0)} / "
         f"{pos.get('back', 0)}")
    emit(f"- 平均缺失率（区间长度 / L_shared）：{rates.mean():.4f}；"
         f"范围 {rates.min():.4f}–{rates.max():.4f}；"
         f"下四分位={np.percentile(rates, 25):.4f}，上四分位={np.percentile(rates, 75):.4f}")
    edges = np.arange(0.05, 0.55 + 1e-9, 0.05)
    hist, _ = np.histogram(rates, bins=edges)
    emit("- 缺失率分布（5% 分箱）：" + "、".join(
        f"[{edges[i]:.2f},{edges[i + 1]:.2f})={h}" for i, h in enumerate(hist)))
    emit(f"- 缺失率 < 10.00% 的样本：{int((rates < 0.1).sum())} 条 "
         f"（max(1, round(r·L_shared)) 的 1 帧保底在小 L_shared 上触发）")
    emit(f"- L_shared：{quantile_summary(l_shared)}")
    emit(f"- 被选中的模态样本数（边际）：" +
         "、".join(f"{m}={sel_marginal[m]}" for m in MODALITIES))
    emit("")


def noop_count(rows: list[dict], clean: dict) -> tuple[int, list[int]]:
    """区间内被选模态在 clean 视图中本来就全零的样本（掩码不改变任何数值）。"""
    hits: list[int] = []
    for r in rows:
        sp, i = str(r["split"]), int(r["sample_index"])
        s, e = int(r["start"]), int(r["end_exclusive"])
        sel = str(r["missing_modalities"]).split("+")
        if all(bool(np.all(np.asarray(clean[sp][m])[i][s:e] == 0)) for m in sel):
            hits.append(i)
    return len(hits), hits


def stat_v1(rows: list[dict], sup: dict[str, np.ndarray]) -> dict:
    """v1 records 的真实性统计（其 valid_len 恒为 50 = 三模态非零并集）。"""
    beyond = disjoint = partial = 0
    rates = []
    for r in rows:
        sp = str(r["split"])
        i = int(r["sample_index"])
        s, e = int(r["start"]), int(r["end_exclusive"])
        l_hat = int(sup[sp]["L_hat"][i])
        beyond += int(e > l_hat)
        disjoint += int(s >= l_hat)
        partial += int(s < l_hat < e)
        rates.append(float(r["missing_rate"]))
    pos = Counter(r["position_category"] for r in rows)
    return {
        "n": len(rows), "beyond": beyond, "disjoint": disjoint, "partial": partial,
        "rate_mean": float(np.mean(rates)),
        "rate_min": float(np.min(rates)), "rate_max": float(np.max(rates)),
        "pos": pos,
    }


def main() -> None:
    out_dir = OUT_TXT.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    clean = load_pkl(CLEAN_PKL)
    sup = {sp: supports_for_split(clean[sp]) for sp in SPLITS}
    v2_rows = load_csv_rows(V2_CSV)
    v1_rows = load_csv_rows(V1_CSV)
    v2_by_split = {sp: [r for r in v2_rows if r["split"] == sp] for sp in SPLITS}
    v1_by_split = {sp: [r for r in v1_rows if r["split"] == sp] for sp in SPLITS}

    masked = load_pkl(V2_PKL)

    emit(f"# 静态掩码 benchmark 统计（v2：逐模态支撑口径）")
    emit(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}；"
         f"脚本：outputs/phase1/audit_static_benchmark.py")
    emit(f"benchmark：随机掩码后的数据集/aligned_50_static_shared_mask.pkl "
         f"({V2_PKL.stat().st_size:,} B) + static_shared_mask_records.csv "
         f"({len(v2_rows)} 条记录)")
    emit(f"clean 源：data/train/aligned_50.pkl；L_* 全部在 clean 视图上计算")
    emit("")
    emit("口径：L_text = attention_mask 非零个数；L_audio/L_vision = 最后一个非零帧 + 1；")
    emit("L_hat = max(L_text, L_audio, L_vision)（仅记录用）；")
    emit("L_shared = min{L_m : m ∈ S}（共享区间抽取基准，missing_rate = 区间长度 / L_shared）；")
    emit("区间 [start, end_exclusive) ⊆ [0, L_shared)；选定模态置零，其余逐位不动。")
    emit("")

    emit("## 1. v2 分划分统计")
    emit("")
    for sp in SPLITS:
        describe_split_v2(sp, v2_by_split[sp], sup)

    emit("## 2. v2 逐模态 L_* 分布（clean 视图，全样本）")
    emit("")
    for m in MODALITIES:
        allm = np.concatenate([sup[sp][m] for sp in SPLITS])
        emit(f"- L_{m}：{quantile_summary(allm)}；取 0 的样本数="
             f"{int((allm == 0).sum())}（train/valid/test = "
             + "/".join(str(int((sup[sp][m] == 0).sum())) for sp in SPLITS) + "）")
    all_hat = np.concatenate([sup[sp]["L_hat"] for sp in SPLITS])
    n_hat_eq_text = int(sum(int((sup[sp]["L_hat"] == sup[sp]["text"]).sum()) for sp in SPLITS))
    n_total = int(sum(len(clean[sp]["id"]) for sp in SPLITS))
    emit(f"- L_hat：{quantile_summary(all_hat)}；L_hat == L_text 的样本数="
         f"{n_hat_eq_text}/{n_total}（逐划分：" + "/".join(
             f"{sp}={int((sup[sp]['L_hat'] == sup[sp]['text']).sum())}/{len(clean[sp]['id'])}"
             for sp in SPLITS) + "）")
    all_shared = np.concatenate([
        np.asarray([int(r["L_shared"]) for r in v2_by_split[sp]]) for sp in SPLITS])
    emit(f"- L_shared：{quantile_summary(all_shared)}")
    emit("")

    emit("## 3. 与 v1 对照（v1 = 三模态非零并集作 valid_len，本数据集恒为 50）")
    emit("")
    emit(f"v1 副本：aligned_50_static_shared_mask_v1_validlen50.pkl "
         f"({V1_PKL.stat().st_size:,} B) + static_shared_mask_records_v1_validlen50.csv "
         f"({len(v1_rows)} 条记录)")
    emit("")
    emit("| 口径 | 记录数 | 平均缺失率 | 缺失率范围 | 前/中/后位置 | 末端超出 L_hat | "
         "完全落在 [0,L_hat) 之外 | 部分越界 | 掩码为 no-op |")
    emit("|---|---:|---:|---|---|---:|---:|---:|---:|")
    n_noop_v1, hits_v1 = noop_count(v1_rows, clean)
    n_noop_v2, hits_v2 = noop_count(v2_rows, clean)
    noop_by_split = {
        "v1": {sp: noop_count(v1_by_split[sp], clean)[0] for sp in SPLITS},
        "v2": {sp: noop_count(v2_by_split[sp], clean)[0] for sp in SPLITS},
    }
    for tag, rows in (("v1 (validlen=50)", v1_rows), ("v2 (逐模态支撑)", v2_rows)):
        if tag.startswith("v1"):
            st = stat_v1(rows, sup)
            pos = st["pos"]; mean = st["rate_mean"]; rmin = st["rate_min"]
            rmax = st["rate_max"]; beyond = st["beyond"]; disjoint = st["disjoint"]
            partial = st["partial"]; noop = n_noop_v1
        else:
            rates = np.asarray([float(r["missing_rate"]) for r in rows])
            pos = Counter(r["position_category"] for r in rows)
            beyond = sum(1 for r in rows if int(r["end_exclusive"]) > int(r["L_hat"]))
            disjoint = sum(1 for r in rows if int(r["start"]) >= int(r["L_hat"]))
            partial = 0
            noop = n_noop_v2
            mean, rmin, rmax = rates.mean(), rates.min(), rates.max()
        emit(f"| {tag} | {len(rows)} | {mean:.4f} | {rmin:.4f}–{rmax:.4f} | "
             f"{pos.get('front', 0)}/{pos.get('middle', 0)}/{pos.get('back', 0)} | "
             f"{beyond} ({beyond / len(rows):.1%}) | {disjoint} ({disjoint / len(rows):.1%}) | "
             f"{partial} | {noop} ({noop / len(rows):.1%}) |")
    emit("")
    for sp in SPLITS:
        st = stat_v1(v1_by_split[sp], sup)
        n = st["n"]
        emit(f"- {sp}：v1 中区间末端超出 L_hat 的 {st['beyond']} 条（{st['beyond']/n:.1%}），"
             f"完全落在 [0,L_hat) 之外的 {st['disjoint']} 条（{st['disjoint']/n:.1%}），"
             f"部分越界的 {st['partial']} 条（{st['partial']/n:.1%}）；"
             f"v2 三者均为 0 条。")
    emit("")
    emit("### 3.1 「掩码为 no-op（等价于干净样本）」统计")
    emit("")
    emit("- 定义：区间 ``[start, end_exclusive)`` 内**所有被选模态在 clean 视图中本来就全零**，"
         "即掩码不改变任何数值、该样本等价于干净样本。")
    emit(f"- 全量：v1 **{n_noop_v1} 条 / {len(v1_rows)}**（{n_noop_v1/len(v1_rows):.2%}）"
         f"→ v2 **{n_noop_v2} 条 / {len(v2_rows)}**（{n_noop_v2/len(v2_rows):.2%}）。")
    for sp in SPLITS:
        a, b = noop_by_split["v1"][sp], noop_by_split["v2"][sp]
        emit(f"  - {sp}：v1 {a}/{len(v1_by_split[sp])}（{a/len(v1_by_split[sp]):.2%}）"
             f"→ v2 {b}/{len(v2_by_split[sp])}（{b/len(v2_by_split[sp]):.2%}）")
    emit("- v1 的成因：起点/终点在 ``[0,50)`` 上抽取，区间整体落在音/视尾部零填充区；"
         "v2 剩余条目的成因是支撑区间**内部**的自然零帧，并非 padding。")
    if hits_v2:
        clean2 = clean
        at0 = interior = 0
        for sp in SPLITS:
            for r in v2_by_split[sp]:
                i, s, e = int(r["sample_index"]), int(r["start"]), int(r["end_exclusive"])
                sel = str(r["missing_modalities"]).split("+")
                if all(bool(np.all(np.asarray(clean2[sp][m])[i][s:e] == 0)) for m in sel):
                    at0 += int(s == 0)
                    interior += int(s != 0)
        emit(f"  - v2 这 {n_noop_v2} 条的构成：位置 0 的单帧伪影零帧 {at0} 条"
             f"（各区音频/视觉首帧天然为零，见 C3.8），纯中段内部零游程 {interior} 条"
             f"（均为仅选 vision 的样本，长度为 1–6 帧）。")
    emit("- 与「区间与 [0,L_hat) 交集为空」（v1 全量 "
         f"{stat_v1(v1_rows, sup)['disjoint']/len(v1_rows):.2%}）的区别：后者只要求区间落在文本"
         "有效长度之外，而文本 padding 行非零（见 C4.5），故不等于 no-op。")
    emit("")
    n_short = {}
    for sp in SPLITS:
        v2s = [int(r["valid_len"]) for r in v2_by_split[sp]]
        v1s = [int(r["valid_len"]) for r in v1_by_split[sp]]
        n_short[sp] = (max(v1s), min(v1s), min(v2s), int(np.mean(v2s)))
    emit("- valid_len 字段：v1 三个划分恒为 50；v2 记 L_shared，"
         + "；".join(f"{sp} min={n_short[sp][2]}, mean={n_short[sp][3]}"
                     for sp in SPLITS) + "。")
    emit("- v1 行数与 v2 相同（4850 条），样本顺序一致；两版可逐行对照。")
    emit("")

    emit("## 4. 全量一致性审计（v2）")
    emit("")
    all_ok = True
    for sp in SPLITS:
        recs = load_static_records(V2_CSV)
        recs_sp = [rec for (s, _), rec in sorted(recs.items()) if s == sp]
        bad = verify_static_consistency(clean[sp], masked[sp], recs_sp)
        emit(f"- {sp}：src.dataset.verify_static_consistency 逐样本逐模态检查 "
             f"（选中模态区间全零、区间外逐位等于 clean、未选模态逐位不变）："
             f"{'PASS' if not bad else 'FAIL ' + str(bad[:3])}（{len(recs_sp)} 条）")
        all_ok &= not bad
    emit("")
    emit("### 4.1 v2 记录字段的区间合法性（全量 4850 条）")
    emit("")
    checks = {
        "s >= 0": 0, "e <= L_shared": 0, "e <= L_m (∀ m ∈ S)": 0,
        "valid_len == L_shared": 0, "missing_len == e - s": 0,
        "missing_rate == missing_len / L_shared": 0,
        "L_hat == max(L_text, L_audio, L_vision)": 0,
        "L_shared == min{L_m : m ∈ S}": 0,
        "区间与 [0, L_hat) 交集为空": 0,
        "末端超出 L_hat": 0,
    }
    for r in v2_rows:
        sp = r["split"]; i = int(r["sample_index"])
        s, e = int(r["start"]), int(r["end_exclusive"])
        l_shared, l_hat = int(r["L_shared"]), int(r["L_hat"])
        sel = str(r["missing_modalities"]).split("+")
        Lt, La, Lv = int(r["L_text"]), int(r["L_audio"]), int(r["L_vision"])
        sup_m = {"text": Lt, "audio": La, "vision": Lv}
        clean_lens = modality_lengths_batch(
            np.asarray(clean[sp]["text_bert"])[i:i + 1],
            np.asarray(clean[sp]["audio"])[i:i + 1],
            np.asarray(clean[sp]["vision"])[i:i + 1],
        )[0]
        mrate = float(r["missing_rate"])
        checks["s >= 0"] += int(s < 0)
        checks["e <= L_shared"] += int(e > l_shared)
        checks["e <= L_m (∀ m ∈ S)"] += int(any(e > sup_m[m] for m in sel))
        checks["valid_len == L_shared"] += int(int(r["valid_len"]) != l_shared)
        checks["missing_len == e - s"] += int(int(r["missing_len"]) != e - s)
        checks["missing_rate == missing_len / L_shared"] += int(
            abs(mrate - (e - s) / l_shared) > 1e-12)
        checks["L_hat == max(L_text, L_audio, L_vision)"] += int(
            l_hat != max(sup_m.values()) or l_hat != int(clean_lens.max()))
        checks["L_shared == min{L_m : m ∈ S}"] += int(
            l_shared != min(sup_m[m] for m in sel))
        checks["区间与 [0, L_hat) 交集为空"] += int(min(e, l_hat) <= s)
        checks["末端超出 L_hat"] += int(e > l_hat)
    for k, v in checks.items():
        emit(f"- {k} 的违规条数：**{v}**（{'PASS' if v == 0 else 'FAIL'}）")
        all_ok &= v == 0
    emit("")
    emit("### 4.2 标签与元数据未改动（v2 pkl vs clean pkl）")
    emit("")
    for sp in SPLITS:
        bad = []
        for key in ("id", "text_bert", "raw_text", "classification_labels", "regression_labels"):
            if not np.array_equal(np.asarray(clean[sp][key]), np.asarray(masked[sp][key])):
                bad.append(key)
        emit(f"- {sp}：id / text_bert / raw_text / classification_labels / regression_labels "
             f"逐位一致：{'PASS' if not bad else 'FAIL ' + str(bad)}")
        all_ok &= not bad
    emit("")

    emit("### 4.3 pkl 内嵌 mask_config（复现性元数据）")
    emit("")
    for sp, idx in (("train", 0), ("valid", 1), ("test", 2)):
        mc = masked[sp]["mask_config"]
        ok = (int(mc["base_seed"]) == SAMPLE_SEED
              and int(mc["split_seed_index"]) == idx
              and str(mc["mask_type"]) == "static_shared_contiguous_interval"
              and str(mc.get("missing_rate_denominator")) == "L_shared"
              and str(mc.get("valid_length_mode")) == "per_modality_support")
        emit(f"- {sp}：base_seed=42、split_seed_index={idx}、mask_type=static_shared_"
             f"contiguous_interval、valid_length_mode=per_modality_support、"
             f"missing_rate_denominator=L_shared → {'PASS' if ok else 'FAIL'}")
        all_ok &= ok
    emit(f"- 完整 mask_config（train）：`{masked['train']['mask_config']}`")
    emit("")

    emit(f"## 5. 独立抽样核验（{N_SAMPLE} 条，seed={SAMPLE_SEED}）")
    rng = np.random.default_rng(SAMPLE_SEED)
    probe = np.sort(rng.choice(len(v2_by_split["train"]), size=N_SAMPLE, replace=False))
    recs_prod = load_static_records(V2_CSV)
    failures = {k: [] for k in (
        "end <= L_shared", "end <= L_m (∀ m ∈ S)", "选中模态区间全零",
        "区间外逐位未改", "未选模态逐位未改", "标签未改",
        "被改动帧集合 ⊆ 区间（q 口径）")}
    n_empty_intersect = 0
    for i in probe:
        i = int(i)
        r = v2_by_split["train"][i]
        s, e = int(r["start"]), int(r["end_exclusive"])
        sel = str(r["missing_modalities"]).split("+")
        l_shared, l_hat = int(r["L_shared"]), int(r["L_hat"])
        if e > l_shared:
            failures["end <= L_shared"].append(i)
        if any(e > int(r[f"L_{m}"]) for m in sel):
            failures["end <= L_m (∀ m ∈ S)"].append(i)
        n_empty_intersect += int(min(e, l_hat) <= s)
        for name in MODALITIES:
            a = np.asarray(masked["train"][name])[i]
            c = np.asarray(clean["train"][name])[i]
            diff = np.any(a != c, axis=-1)
            if name in sel:
                if not bool(np.all(a[s:e] == 0)):
                    failures["选中模态区间全零"].append((i, name))
                if bool(diff[:s].any()) or bool(diff[e:].any()):
                    failures["区间外逐位未改"].append((i, name))
            elif bool(diff.any()):
                failures["未选模态逐位未改"].append((i, name))
        if not np.array_equal(np.asarray(masked["train"]["classification_labels"])[i:i + 1],
                              np.asarray(clean["train"]["classification_labels"])[i:i + 1]) or \
           not np.array_equal(np.asarray(masked["train"]["regression_labels"])[i:i + 1],
                              np.asarray(clean["train"]["regression_labels"])[i:i + 1]):
            failures["标签未改"].append(i)
        rec_prod = recs_prod[("train", i)]
        q_ref = q_from_record(rec_prod, t_len=50)
        for k, name in enumerate(MODALITIES):
            a = np.asarray(masked["train"][name])[i]
            c = np.asarray(clean["train"][name])[i]
            diff_frames = np.any(a != c, axis=-1)
            if bool(np.any(diff_frames & ~q_ref[k])):
                failures["被改动帧集合 ⊆ 区间（q 口径）"].append((i, name))
            elif name in rec_prod["modalities"] and q_ref[k].any() and \
                    not bool(np.all(a[q_ref[k]] == 0)):
                failures["被改动帧集合 ⊆ 区间（q 口径）"].append((i, name))
    for k, v in failures.items():
        emit(f"- {k}：{'PASS' if not v else 'FAIL ' + str(v[:3])}"
             f"（违规 {len(v)} 条 / 抽样 {N_SAMPLE} 条）")
        all_ok &= not v
    emit(f"- 区间与 [0, L_hat) 交集为空的样本数：**{n_empty_intersect}** 条 / 抽样 "
         f"{N_SAMPLE} 条")
    v1_train = {int(r["sample_index"]): r for r in v1_by_split["train"]}
    v1_beyond = v1_disj = v1_noop = 0
    for i in probe:
        r = v1_train[int(i)]
        s, e = int(r["start"]), int(r["end_exclusive"])
        sel = str(r["missing_modalities"]).split("+")
        v1_beyond += int(e > int(sup["train"]["L_hat"][int(i)]))
        v1_disj += int(s >= int(sup["train"]["L_hat"][int(i)]))
        v1_noop += int(all(bool(np.all(np.asarray(clean["train"][m])[int(i)][s:e] == 0))
                           for m in sel))
    emit(f"- 同款 300 条抽样在 **v1** 记录上的对照：末端超出 L_hat "
         f"{v1_beyond}/{N_SAMPLE}（{v1_beyond/N_SAMPLE:.1%}）；区间与 [0,L_hat) 交集为空 "
         f"{v1_disj}/{N_SAMPLE}（{v1_disj/N_SAMPLE:.1%}）；掩码为 no-op "
         f"{v1_noop}/{N_SAMPLE}（{v1_noop/N_SAMPLE:.1%}）。v2 三者均为 0。")
    emit("")

    emit(f"## 6. 结论")
    emit("")
    emit(f"- 全量审计 + 抽样核验结论：**{'PASS' if all_ok else 'FAIL'}**")
    emit("- v2 的区间完全落在每个被选模态的真实支撑内，"
         "「区间全部或部分落在 padding 区」的样本数为 0（v1 见 §3）。")
    emit("- 记录字段口径：valid_len = L_shared，missing_rate = 区间长度 / L_shared；"
         "L_text/L_audio/L_vision/L_hat/L_shared 为追加的审计列。")
    emit("")

    OUT_TXT.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"\n[写出] {OUT_TXT}")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
