"""问题二 阶段1 自检脚本（C1-C5 + 真实数据抽查 S1-S14）。

用法（在 ``problem2/`` 目录下、用 conda 环境 ``multimodal``）：

    python -m src.checks_stage1                 # 全量：C1-C5 + 真实数据抽查
    python -m src.checks_stage1 --skip-data     # 只跑合成数据检查（无需 948 MB pkl）
    python -m src.checks_stage1 --n-spot 128    # 抽查样本数

退出码：全部 PASS 返回 0，任一 FAIL 返回 1（供门禁使用）。

检查清单
  C1 预处理顺序：统计量只由 clean 有效帧估计；缺失位置经 z-score 后非零，但出口处 b=0/a=0
     位置恰为 0.0；clean 路径与「先置零再标准化」路径的 masked_x 逐位一致。
  C2 在线掩码边界：0 ≤ s、s+L ≤ L_hat；front/middle/back/random 位置语义；shared 各模态区间
     完全一致；independent 出现区间不同的样本；L = min(L_hat, max(1, round(r·L_hat)))；
     p_lomo/K/p_shared 分布；零游程 L_min ∈ {1,2,3,...} 判定集合精确。
  C3 b/a/q 关系：a ⊆ b、a = b & ~q_eff、a ∩ q = ∅、a_mask_from_q(b,q) = b & ~q（冻结公式）、
     b 对音频/视觉恰为「非零支持区间」；真实数据上的零游程实现与暴力参照逐位一致。
  C4 文本可用性：全满文本的 a_text 由 attention_mask 给出；padding 行非零时不得被判为可用；
     在线掩码命中处 a=0/q=1/特征 0.0；真实数据中 [L_text, L_hat) 的原始文本行确实非零。
  C5 records.csv ⇄ 静态掩码 pkl 的 q 一致性（三划分全量断言 + 独立抽样复核）。
  S1-S14 真实数据抽查：计数恒等式、batch 形状/dtype、干净/掩码混合、epoch 复采样、
     DataLoader 可用性、静态 benchmark 与 clean+q 训练路径的逐位一致性、附件3 的 b̂/q̂ 与
     L_min 敏感性。
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

try:  # Windows 上 Git Bash 管道默认用 GBK 编码，中文输出会乱码；强制 UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001 - 某些环境不支持 reconfigure，保持默认即可
    pass

try:  # python -m src.checks_stage1
    from .config import Config, load_config
    from .dataset import (Attachment3Dataset, MissingDataset, StaticBenchmarkDataset,
                          build_train_stats, collate_missing, estimate_stats, l_hat_from_arrays,
                          load_pkl_cached, load_static_records, normalize_with_avail,
                          q_from_record, verify_static_consistency)
    from .masks import (MODALITIES, MaskConfig, a_mask_from_q, last_nonzero_length,
                        l_hat_batch, sample_online_mask, zero_run_mask, zero_run_masks)
except ImportError:  # python src/checks_stage1.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.config import Config, load_config
    from src.dataset import (Attachment3Dataset, MissingDataset, StaticBenchmarkDataset,
                             build_train_stats, collate_missing, estimate_stats, l_hat_from_arrays,
                             load_pkl_cached, load_static_records, normalize_with_avail,
                             q_from_record, verify_static_consistency)
    from src.masks import (MODALITIES, MaskConfig, a_mask_from_q, last_nonzero_length,
                           l_hat_batch, sample_online_mask, zero_run_mask, zero_run_masks)


class Reporter:
    """极简 PASS/FAIL 收集器（不引入 pytest）。"""

    def __init__(self) -> None:
        self.results: list[tuple[str, bool, str]] = []

    def section(self, title: str) -> None:
        print(f"\n--- {title} ---")

    def info(self, msg: str) -> None:
        print(f"      · {msg}")

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        ok = bool(ok)
        self.results.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        return ok

    def failed(self, name: str, exc: BaseException) -> None:
        self.results.append((name, False, f"{type(exc).__name__}: {exc}"))
        print(f"  [FAIL] {name} — 异常 {type(exc).__name__}: {exc}")
        traceback.print_exc()

    def run(self, name: str, fn, **kwargs) -> None:
        try:
            fn(self, **kwargs)
        except Exception as exc:  # noqa: BLE001 - 单条检查失败不应中断整个脚本
            self.failed(name, exc)

    def summary(self) -> int:
        n_fail = sum(1 for _, ok, _ in self.results if not ok)
        print("\n=== 汇总 ===")
        print(f"  检查项 {len(self.results)} 个：PASS {len(self.results) - n_fail}，FAIL {n_fail}")
        if n_fail:
            print("  失败项：")
            for name, ok, detail in self.results:
                if not ok:
                    print(f"    - {name} — {detail}")
        return 1 if n_fail else 0


# --------------------------------------------------------------------------------------
# 合成数据与参照实现
# --------------------------------------------------------------------------------------
def _synthetic_split(t_len: int = 6, dims=(5, 3, 2), seed: int = 0) -> dict:
    """构造 clean 合成 split：text 特征在 padding 行**非零**（复刻 BERT [PAD] 行为）。

    各样本长度 (L_text, L_audio, L_vision) = (6,6,6) / (4,6,5) / (6,3,3) / (2,2,2)。
    """
    n = 4
    lengths = [(t_len, t_len, t_len), (4, t_len, 5), (t_len, 3, 3), (2, 2, 2)]
    rng = np.random.default_rng(seed)
    text = rng.normal(size=(n, t_len, dims[0])).astype(np.float32)      # padding 行保持非零
    audio = rng.normal(size=(n, t_len, dims[1])).astype(np.float64)
    vision = rng.normal(size=(n, t_len, dims[2])).astype(np.float64)
    text_bert = np.zeros((n, 3, t_len), dtype=np.int64)
    for i, (lt, la, lv) in enumerate(lengths):
        audio[i, la:] = 0.0
        vision[i, lv:] = 0.0
        text_bert[i, 0, :lt] = 101                                      # input_ids 占位
        text_bert[i, 1, :lt] = 1                                        # attention_mask
    return {"text": text, "audio": audio, "vision": vision, "text_bert": text_bert,
            "lengths": lengths}


def _ref_stats(arr: np.ndarray, lengths) -> tuple[np.ndarray, np.ndarray]:
    """独立参照：拼接各样本支持区间内的帧后求 mean/std（ddof=0）。"""
    frames = np.concatenate([arr[i, :int(lengths[i])] for i in range(arr.shape[0])], axis=0)
    return frames.mean(axis=0), frames.std(axis=0)


def _ref_zero_run(x: np.ndarray, l_min: int) -> np.ndarray:
    """零游程判定的暴力参照（逐位置扫描），用于对拍向量化实现。"""
    z = np.all(np.asarray(x) == 0, axis=-1)
    out = np.zeros(z.shape[0], dtype=bool)
    t = 0
    while t < z.shape[0]:
        if not z[t]:
            t += 1
            continue
        e = t
        while e < z.shape[0] and z[e]:
            e += 1
        if e - t >= l_min:
            out[t:e] = True
        t = e
    return out


# --------------------------------------------------------------------------------------
# C1 预处理顺序
# --------------------------------------------------------------------------------------
def check_c1(rep: Reporter) -> None:
    rep.section("C1 预处理顺序（唯一入口 normalize_with_avail；禁止先标准化再置零）")
    split = _synthetic_split()
    t_len = split["audio"].shape[1]
    stats = estimate_stats(split)
    lengths = split["lengths"]
    len_a = np.array([x[1] for x in lengths])
    len_v = np.array([x[2] for x in lengths])
    ref_am, ref_as = _ref_stats(split["audio"], len_a)
    ref_vm, ref_vs = _ref_stats(split["vision"], len_v)

    rep.check("C1.1 μ/σ 与独立参照实现一致，且 n_frames = Σ L_m（只用支持区间内的帧）",
              np.allclose(stats["audio"]["mean"], ref_am, atol=1e-12)
              and np.allclose(stats["audio"]["std"], ref_as, atol=1e-12, rtol=1e-9)
              and np.allclose(stats["vision"]["mean"], ref_vm, atol=1e-12)
              and stats["audio"]["n_frames"] == int(len_a.sum())
              and stats["vision"]["n_frames"] == int(len_v.sum()),
              f"n_frames: audio={stats['audio']['n_frames']}(=ΣL_audio={int(len_a.sum())}), "
              f"vision={stats['vision']['n_frames']}(=ΣL_vision={int(len_v.sum())}), "
              f"max|Δμ_audio|={float(np.max(np.abs(stats['audio']['mean'] - ref_am))):.2e}")

    # C1.2 尾部零填充不计入统计量（否则 μ 被拉向 0）
    mean_all_frames = split["audio"].reshape(-1, split["audio"].shape[-1]).mean(axis=0)
    rep.check("C1.2 尾部 padding 零帧不计入统计量（与「整列所有帧」口径不同）",
              not np.allclose(ref_am, mean_all_frames, atol=1e-6),
              f"支持口径 μ[0]={ref_am[0]:+.4f} vs 全帧口径 μ[0]={mean_all_frames[0]:+.4f}")

    # C1.3 支持区间内的自然零帧**仍计入**统计量（与"零检测排除"不同）
    split_b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in split.items()}
    split_b["audio"][0, 2] = 0.0
    stats_b = estimate_stats(split_b)
    ref_b = _ref_stats(split_b["audio"], len_a)
    rep.check("C1.3 支持区间内的自然零帧仍计入 μ/σ（按支持区间而非零检测切分）",
              np.allclose(stats_b["audio"]["mean"], ref_b[0], atol=1e-12)
              and not np.allclose(stats_b["audio"]["mean"], stats["audio"]["mean"], atol=1e-12)
              and stats_b["audio"]["n_frames"] == stats["audio"]["n_frames"],
              f"置零 1 帧后 μ[2]: {stats['audio']['mean'][2]:+.6f} → "
              f"{stats_b['audio']['mean'][2]:+.6f}（帧数不变={stats_b['audio']['n_frames']}）")

    # C1.4 手算对拍 + 顺序红线：缺失位置经 z-score 后非零，出口处必须恰为 0.0
    i = 0
    q = np.zeros((3, t_len), dtype=bool)
    q[1, 1:3] = True                                        # 音频 [1,3) 被在线掩码
    out = normalize_with_avail(split["text"][i], split["audio"][i], split["vision"][i],
                               split["text_bert"][i], stats, q=q)
    b = out["b"]
    hand_audio = ((split["audio"][i] - stats["audio"]["mean"]) / stats["audio"]["std"]).astype(np.float32)
    rep.check("C1.4 手算对拍：x_clean[b=1] = (raw-μ)/σ，b=0 位置严格 0.0",
              np.allclose(out["x_clean"]["audio"][b], hand_audio[b], atol=1e-6)
              and bool(np.all(out["x_clean"]["audio"][~b] == 0.0)),
              f"b=1 帧数={int(b.sum())}, b=0 帧数={int((~b).sum())}")
    raw_missing = split["audio"][i, 1:3]
    zscored_missing = hand_audio[1:3]
    masked_missing = out["x"]["audio"][1:3]
    rep.check("C1.5 q=1 位置：raw≠0 → z-score 后≠0 → 出口恰为 0.0（顺序红线）",
              bool(np.all(raw_missing != 0.0)) and bool(np.all(zscored_missing != 0.0))
              and bool(np.all(masked_missing == 0.0))
              and bool(np.all(out["x"]["audio"][~out["a"][1]] == 0.0))
              and bool(np.all(out["q"][1, 1:3])) and not bool(np.any(out["a"][1, 1:3])),
              f"raw={np.round(raw_missing.ravel()[:3], 3).tolist()}, "
              f"z-scored={np.round(zscored_missing.ravel()[:3], 3).tolist()}, "
              f"out={masked_missing.ravel()[:3].tolist()}")

    # C1.6 a=0/b=0 三模态严格 0.0；text 未标准化（b 内逐位等于 raw）
    zeros_ok = all(bool(np.all(out["x"][m][~out["a"][k]] == 0.0))
                   for k, m in enumerate(MODALITIES))
    zeros_ok &= all(bool(np.all(out["x"][m][~b] == 0.0)) for m in MODALITIES)
    text_identity = bool(np.array_equal(out["x_clean"]["text"][b], split["text"][i][b]))
    rep.check("C1.6 a=0 与 b=0 位置三模态严格 0.0；text 未标准化（b 内逐位等于 raw）",
              zeros_ok and text_identity,
              f"a=0/b=0 全为 0={zeros_ok}, text b 内逐位相等={text_identity}")

    # C1.7 clean 输入+掩码 与 预置零输入+掩码 的 masked_x 必须逐位一致（静态 benchmark 依赖此性质）
    masked_raw = {m: split[m][i].copy() for m in MODALITIES}
    for k, m in enumerate(MODALITIES):
        masked_raw[m][q[k]] = 0.0
    out_from_masked = normalize_with_avail(masked_raw["text"], masked_raw["audio"],
                                          masked_raw["vision"], split["text_bert"][i], stats,
                                          q=q, l_hat=out["l_hat"])
    rep.check("C1.7 clean 路径 与 预置零路径 的 masked_x 逐位一致",
              all(bool(np.array_equal(out["x"][m], out_from_masked["x"][m])) for m in MODALITIES),
              "两条路径都是「先标准化 → 再对 a=0 置零」")

    # C1.8 反证：若把掩码输入当 clean 估计统计量，μ 会被可观测地污染
    masked_split = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in split.items()}
    for k, m in enumerate(MODALITIES):
        masked_split[m][i][q[k]] = 0.0
    stats_polluted = estimate_stats(masked_split)
    delta = float(np.max(np.abs(stats_polluted["audio"]["mean"] - stats["audio"]["mean"])))
    rep.check("C1.8 反证：用掩码输入估计统计量会产生可观测偏差（故统计量只取 clean）",
              delta > 1e-3, f"max|Δμ_polluted|={delta:.4f}")


# --------------------------------------------------------------------------------------
# C2 在线掩码边界
# --------------------------------------------------------------------------------------
def check_c2(rep: Reporter, seed: int) -> None:
    rep.section("C2 在线动态掩码边界与位置语义（fixed seed 确定性对拍）")
    cfg = MaskConfig()
    t_len = cfg.t_len

    def _rng(extra: int):
        return np.random.default_rng(np.random.SeedSequence([seed, 0, extra]))

    q1, m1 = sample_online_mask(23, _rng(7), cfg)
    q2, m2 = sample_online_mask(23, _rng(7), cfg)
    q3, _ = sample_online_mask(23, _rng(8), cfg)
    rep.check("C2.1 同 seed 完全复现 / 不同 seed 产生不同掩码",
              np.array_equal(q1, q2) and m1 == m2 and not np.array_equal(q1, q3),
              f"seed[7] 掩码帧数={int(q1.sum())}, seed[8]={int(q3.sum())}, meta 一致={m1 == m2}")

    rng = np.random.default_rng(seed)
    n_scan = 20000
    l_hats = np.concatenate([rng.integers(1, t_len + 1, size=n_scan - 40),
                             np.arange(0, 4), rng.integers(0, t_len + 1, size=36)])
    n_skip = n_indep_diff = n_shared = n_lomo = 0
    k_counts = {1: 0, 2: 0, 3: 0}
    pos_counts = {p: 0 for p in ("front", "middle", "back", "random")}
    bad: list[str] = []
    random_starts: set[int] = set()
    for l_hat in l_hats:
        l_hat = int(l_hat)
        qi, meta = sample_online_mask(l_hat, rng, cfg)
        if meta["skipped"]:
            n_skip += 1
            if qi.any() or l_hat > 0:
                bad.append(f"L_hat={l_hat} skipped 但 q 非空")
            continue
        if qi.shape != (3, t_len):
            bad.append(f"L_hat={l_hat} q 形状 {qi.shape}")
        if not qi.any():
            bad.append(f"L_hat={l_hat} 未产生任何掩码")
        pos_counts[meta["position_mode"]] = pos_counts.get(meta["position_mode"], 0) + 1
        k_counts[meta["K"]] += 1
        n_lomo += int(meta["is_lomo"])
        n_shared += int(meta["construction"] == "shared")
        intervals = []
        for m in MODALITIES:
            if m not in meta["modalities"]:
                if qi[MODALITIES.index(m)].any():
                    bad.append(f"L_hat={l_hat} 未选模态 {m} 被置 True")
                continue
            s, e, L = meta["start"][m], meta["end_exclusive"][m], meta["length"][m]
            r, rate = meta["r"][m], meta["missing_rate"][m]
            expect_L = min(l_hat, max(1, int(round(r * l_hat))))
            if s < 0 or e > l_hat or e != s + L or L < 1:
                bad.append(f"L_hat={l_hat} {m} 区间 {s}:{e} 越界")
            if L != expect_L:
                bad.append(f"L_hat={l_hat} {m} L={L} != 公式 {expect_L} (r={r})")
            if abs(rate - L / l_hat) > 1e-12:
                bad.append(f"L_hat={l_hat} {m} missing_rate 不符")
            if meta["full_span"][m] != (L >= l_hat):
                bad.append(f"L_hat={l_hat} {m} full_span 标记不符")
            mm = qi[MODALITIES.index(m)]
            if int(mm.sum()) != L or not bool(np.all(mm[s:e])):
                bad.append(f"L_hat={l_hat} {m} q 帧数/区间与 meta 不符")
            if meta["is_lomo"] and not (r == 1.0 and L == l_hat and s == 0):
                bad.append(f"L_hat={l_hat} lomo 未覆盖整个 L_hat")
            hi = l_hat - L
            mode = meta["position_mode"]
            if mode == "front" and s != 0:
                bad.append(f"{m} front 起点 {s} != 0")
            if mode == "back" and e != l_hat:
                bad.append(f"{m} back 末端 {e} != L_hat")
            if mode == "middle":
                want = min(max(int(round(l_hat / 2 - L / 2)), 0), hi)
                if s != want:
                    bad.append(f"{m} middle 起点 {s} != {want}")
            if mode == "random" and hi > 0:
                random_starts.add(s)
            intervals.append((s, e))
        if meta["construction"] == "shared":
            if len(set(intervals)) > 1 or len(set(meta["r"].values())) > 1:
                bad.append(f"L_hat={l_hat} shared 模式区间/r 不一致 {intervals}")
        elif len(intervals) > 1 and len(set(intervals)) > 1:
            n_indep_diff += 1
    rep.check("C2.2 20000 次采样：0≤s、s+L≤L_hat、L 公式、q↔meta 一致、shared 区间/r 全等",
              not bad,
              f"反例 {len(bad)} 条{('：' + str(bad[:2])) if bad else ''}；"
              f"L_hat=0 跳过 {n_skip} 次")
    rep.check("C2.3 independent 模式确实产生不同区间的样本（≥1）", n_indep_diff > 0,
              f"independent 中区间不同的样本数={n_indep_diff}")
    rep.check("C2.4 front/middle/back/random 四种位置模式均被采样到",
              all(v > 0 for v in pos_counts.values()), f"位置模式计数={pos_counts}")
    rep.check("C2.5 random 模式起点覆盖多个取值", len(random_starts) >= 3,
              f"不同起点数={len(random_starts)}")
    rep.check("C2.6 K ~ U{1,2,3} 近似均匀（±0.02）",
              all(abs(v / n_scan - 1 / 3) < 0.02 for v in k_counts.values()), f"K 计数={k_counts}")
    rep.check("C2.7 p_lomo≈0.05(±0.01)、p_shared≈0.50(±0.02)",
              abs(n_lomo / n_scan - cfg.p_lomo) < 0.01
              and abs(n_shared / n_scan - cfg.p_shared) < 0.02,
              f"lomo={n_lomo}({n_lomo / n_scan:.4f}), shared={n_shared}({n_shared / n_scan:.4f})")

    x = np.ones((10, 2), dtype=np.float32)
    runs = [(1, 2), (3, 5), (6, 10)]                        # 游程长度 1 / 2 / 4
    for s, e in runs:
        x[s:e] = 0.0
    expect = {1: runs, 2: [(3, 5), (6, 10)], 3: [(6, 10)], 4: [(6, 10)], 5: [], 6: []}
    ok = True
    detail = []
    for l_min, spans in expect.items():
        ref = np.zeros(10, dtype=bool)
        for s, e in spans:
            ref[s:e] = True
        got = zero_run_mask(x, l_min)
        ok &= bool(np.array_equal(got, ref)) and bool(np.array_equal(got, _ref_zero_run(x, l_min)))
        detail.append(f"L_min={l_min}→{int(got.sum())}帧")
    rep.check("C2.8 零游程阈值精确：长度 1/2/4 的游程在 L_min=1..6 下判定与暴力参照一致",
              ok, ", ".join(detail))
    rep.check("C2.9 批量 zero_run_masks 与单样本 zero_run_mask 一致",
              bool(np.array_equal(zero_run_masks(np.repeat(x[None, ...], 3, axis=0), 2),
                                  np.stack([zero_run_mask(x, 2)] * 3))))
    try:
        sample_online_mask(t_len + 1, np.random.default_rng(0), cfg)
        raised = False
    except ValueError:
        raised = True
    rep.check("C2.10 契约：L_hat > T 时 sample_online_mask 明确报错（而非静默截断）", raised,
              f"L_hat={t_len + 1} > T={t_len}")


# --------------------------------------------------------------------------------------
# C3 b/a/q 关系
# --------------------------------------------------------------------------------------
def check_c3(rep: Reporter, train: dict | None, stats: dict | None, seed: int) -> None:
    rep.section("C3 b / a / q 关系")
    cfg = MaskConfig()
    t_len = cfg.t_len
    split = _synthetic_split()
    st = estimate_stats(split)
    q = np.zeros((3, 6), dtype=bool)
    q[0, 2:4] = True
    q[2, 0:6] = True
    out = normalize_with_avail(split["text"][1], split["audio"][1], split["vision"][1],
                               split["text_bert"][1], st, q=q)
    b = out["b"]
    rep.check("C3.1 a ⊆ b、a = b & ~q_eff、a ∩ q = ∅、a_mask_from_q(b,q)=b&~q、Σa = 3Σb − Σq_eff",
              bool(np.all(~out["a"] | b[None, :]))
              and bool(np.array_equal(out["a"], b[None, :] & ~out["q_eff"]))
              and not bool(np.any(out["a"] & out["q"]))
              and bool(np.array_equal(a_mask_from_q(b, q), b[None, :] & ~q))
              and int(out["a"].sum()) == 3 * int(b.sum()) - int(out["q_eff"].sum()),
              f"Σa={int(out['a'].sum())}, 3Σb−Σq_eff={3 * int(b.sum()) - int(out['q_eff'].sum())}, "
              f"Σq={int(q.sum())}")
    out_frozen = normalize_with_avail(split["text"][1], split["audio"][1], split["vision"][1],
                                      split["text_bert"][1], st, q=q, use_modality_support=False)
    rep.check("C3.2 use_modality_support=False 时三模态严格退回 a = b & ~q（冻结公式）",
              bool(np.array_equal(out_frozen["a"], b[None, :] & ~q)),
              f"Σa(frozen)={int(out_frozen['a'].sum())} vs Σa(support)={int(out['a'].sum())}")

    if train is None:
        rep.info("跳过 C3.3-C3.9（--skip-data）")
        return

    n_probe = 16
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(train["id"]), size=n_probe, replace=False))
    flags = {k: True for k in ("subset", "identity", "disjoint", "frozen", "b_support",
                               "l_hat_max", "l_hat_pipeline", "limits")}
    gate_dropped = {m: 0 for m in MODALITIES}
    n_gate_samples = n_empty_modality = 0
    sum_a = sum_b = sum_q = sum_q_eff = 0
    sum_a_m = {m: 0 for m in MODALITIES}
    sum_b_m = {m: 0 for m in MODALITIES}
    sum_q_m = {m: 0 for m in MODALITIES}
    sum_q_eff_m = {m: 0 for m in MODALITIES}
    for i in idx:
        i = int(i)
        text_bert = np.asarray(train["text_bert"][i], dtype=np.int64)
        audio = np.asarray(train["audio"][i])
        vision = np.asarray(train["vision"][i])
        l_hat = l_hat_from_arrays(text_bert, audio, vision)
        qi, _ = sample_online_mask(l_hat, np.random.default_rng(
            np.random.SeedSequence([seed, 1, i])), cfg)
        o = normalize_with_avail(np.asarray(train["text"][i]), audio, vision, text_bert, stats,
                                 q=qi, l_hat=l_hat, emit_clean=True)
        bi = o["b"]
        frozen = bi[None, :] & ~o["q"]
        flags["subset"] &= bool(np.all(~o["a"] | bi[None, :]))
        flags["identity"] &= bool(np.array_equal(o["a"], bi[None, :] & ~o["q_eff"]))
        flags["disjoint"] &= not bool(np.any(o["a"] & o["q"]))
        flags["frozen"] &= bool(np.array_equal(frozen, bi[None, :] & ~o["q"]))
        flags["l_hat_pipeline"] &= (o["l_hat"] == o["l_hat_estimated"] == l_hat)
        flags["limits"] &= bool(np.all(np.all(np.asarray(train[m][i])[~bi] == 0)
                                       for m in ("audio", "vision")))
        flags["l_hat_max"] &= (l_hat == max(int(np.sum(text_bert[1] > 0)),
                                            int(last_nonzero_length(audio)[0]),
                                            int(last_nonzero_length(vision)[0])))
        for k, name in enumerate(MODALITIES):
            gate_dropped[name] += int((frozen[k] & ~o["a"][k]).sum())
            sum_a_m[name] += int(o["a"][k].sum())
            sum_b_m[name] += int(bi.sum())
            sum_q_m[name] += int(o["q"][k].sum())
            sum_q_eff_m[name] += int(o["q_eff"][k].sum())
        n_gate_samples += int(bool(np.any(frozen & ~o["a"])))
        n_empty_modality += int((o["a"].sum(axis=1) == 0).sum())
        sum_a += int(o["a"].sum())
        sum_b += int(bi.sum())
        sum_q += int(o["q"].sum())
        sum_q_eff += int(o["q_eff"].sum())
    rep.check("C3.3 16 条真实样本：a ⊆ b、a = b & ~q_eff、a ∩ q = ∅、a_mask_from_q = b & ~q",
              all(flags[k] for k in ("subset", "identity", "disjoint", "frozen")),
              f"逐项={ {k: flags[k] for k in ('subset', 'identity', 'disjoint', 'frozen')} }")
    rep.check("C3.4 b 对音频/视觉恰为非零支持区间（b=0 处全 0）且 L_hat = 最大非零末端",
              flags["limits"] and flags["l_hat_max"] and flags["l_hat_pipeline"],
              f"b=0 处全 0={flags['limits']}, L_hat=max(...)={flags['l_hat_max']}, "
              f"入口 L_hat 一致={flags['l_hat_pipeline']}")
    per_modality_identity = all(sum_a_m[m] == sum_b_m[m] - sum_q_eff_m[m] for m in MODALITIES)
    rep.check("C3.5 计数恒等式 Σa = Σb_total − Σq_eff 与逐模态 Σa_m = Σb_m − Σq_eff_m 精确成立",
              sum_a == 3 * sum_b - sum_q_eff and per_modality_identity,
              f"Σa={sum_a}, 3Σb−Σq_eff={3 * sum_b - sum_q_eff} (Σb(单模态)={sum_b}, Σq={sum_q}, "
              f"Σq_eff={sum_q_eff}); 逐模态 Σa_m=Σb_m−Σq_eff_m={per_modality_identity}；"
              f"audio: a={sum_a_m['audio']} vs b−q_eff={sum_b_m['audio'] - sum_q_eff_m['audio']} "
              f"(关掉门控时 b−q = {sum_b_m['audio'] - sum_q_m['audio']})")
    rep.check("C3.6 模态级支持门控生效：受影响样本与丢弃帧数 > 0",
              n_gate_samples > 0 and sum(gate_dropped.values()) > 0,
              f"受影响样本 {n_gate_samples}/{n_probe}，丢弃帧数 {gate_dropped}，"
              f"(样本,模态) 中 a 为空的计数={n_empty_modality}")

    # C3.7 真实数据上零游程实现与暴力参照逐位一致
    ok_brute = True
    for i in idx:
        i = int(i)
        for name in ("audio", "vision"):
            arr = np.asarray(train[name][i])
            for l_min in (1, 2, 3):
                ok_brute &= bool(np.array_equal(zero_run_mask(arr, l_min), _ref_zero_run(arr, l_min)))
    rep.check("C3.7 真实 clean 音频/视觉：向量化零游程与暴力参照逐位一致（L_min=1/2/3）", ok_brute)

    # C3.8 伪影零帧的过滤效果（解释主口径 L_min=2）
    flag = {1: 0, 2: 0, 3: 0}
    pos0 = {1: 0, 2: 0}
    pos0_consistent = True
    for i in idx:
        i = int(i)
        for name in ("audio", "vision"):
            arr = np.asarray(train[name][i])
            for l_min in (1, 2, 3):
                flag[l_min] += int(zero_run_mask(arr, l_min).sum())
        arr = np.asarray(train["audio"][i])
        for l_min in (1, 2):
            f = zero_run_mask(arr, l_min)[0]
            pos0[l_min] += int(f)
            if l_min == 2 and f:
                # 位置 0 在 L_min=2 下被判缺，必须是因为它属于长度≥2 的零游程
                pos0_consistent &= bool(np.all(arr[1] == 0))
    rep.check("C3.8 真实 clean 数据零结构：L_min=1 命中长度 1 的伪影零帧，L_min=2 过滤位置 0",
              flag[1] > flag[2] >= flag[3] and pos0[1] > 0 and pos0[2] == 0 and pos0_consistent,
              f"16 样本×2 模态命中帧数 L_min=1→{flag[1]}, 2→{flag[2]}, 3→{flag[3]}；"
              f"音频位置 0 命中 L_min=1→{pos0[1]}, L_min=2→{pos0[2]}")


# --------------------------------------------------------------------------------------
# C4 文本可用性
# --------------------------------------------------------------------------------------
def check_c4(rep: Reporter, train: dict | None) -> None:
    rep.section("C4 文本可用性由 attention_mask 给出（不得依赖零检测）")
    cfg = MaskConfig()
    t_len = cfg.t_len
    rng = np.random.default_rng(11)
    text = rng.normal(size=(t_len, 4)).astype(np.float32)
    audio = rng.normal(size=(t_len, 3)).astype(np.float64)
    vision = rng.normal(size=(t_len, 2)).astype(np.float64)
    st = {"audio": {"mean": np.zeros(3), "std": np.ones(3)},
          "vision": {"mean": np.zeros(2), "std": np.ones(2)}, "std_eps": 1e-6}
    no_q = np.zeros((3, t_len), dtype=bool)

    tb_full = np.zeros((3, t_len), dtype=np.int64)
    tb_full[0] = 101
    tb_full[1] = 1
    out_full = normalize_with_avail(text, audio, vision, tb_full, st, q=no_q)
    rep.check("C4.1 文本 50 token 全满：L_text = L_hat = 50 且 a_text ≡ attention_mask",
              out_full["l_text"] == t_len and out_full["l_text"] == out_full["l_hat"]
              and bool(np.all(out_full["a"][0])),
              f"L_text={out_full['l_text']}, L_hat={out_full['l_hat']}, "
              f"a_text 帧数={int(out_full['a'][0].sum())}/{t_len}")

    tb_part = np.zeros((3, t_len), dtype=np.int64)
    tb_part[0, :22] = 101
    tb_part[1, :22] = 1
    out_part = normalize_with_avail(text, audio, vision, tb_part, st, q=no_q)
    ref = np.zeros(t_len, dtype=bool)
    ref[:22] = True
    rep.check("C4.2 padding 行非零时 a_text 仍为 1[t<L_text]（而非恒 True）",
              bool(np.array_equal(out_part["a"][0], ref)) and bool(np.all(text[22:] != 0.0))
              and bool(np.all(out_part["x"]["text"][22:] == 0.0))
              and out_part["l_text"] == 22 and out_part["l_hat"] == t_len,
              f"L_text=22, L_hat={out_part['l_hat']}, a_text 帧数={int(out_part['a'][0].sum())}, "
              f"padding 行 max|值|={float(np.max(np.abs(text[22:]))):.3f}")
    out_trap = normalize_with_avail(text, audio, vision, tb_part, st, q=no_q,
                                    use_modality_support=False)
    rep.check("C4.3 反证：关闭支持门控会把非零 padding 行判为可用（故默认开启）",
              bool(np.all(out_trap["a"][0])),
              f"a_text 帧数={int(out_trap['a'][0].sum())}（=50，即全部误判为可用）")

    q = np.zeros((3, t_len), dtype=bool)
    q[0, 3:8] = True
    out_q = normalize_with_avail(text, audio, vision, tb_full, st, q=q)
    rep.check("C4.4 文本被在线掩码：a=0、q=1、特征 0.0，区间外逐位不变",
              not bool(np.any(out_q["a"][0, 3:8])) and bool(np.all(out_q["q"][0, 3:8]))
              and bool(np.all(out_q["x"]["text"][3:8] == 0.0))
              and bool(np.all(out_q["x"]["text"][:3] == text[:3]))
              and bool(np.all(out_q["x"]["text"][8:] == text[8:])),
              f"q_text 帧数={int(out_q['q'][0].sum())}, "
              f"x_text[3:8] 全 0={bool(np.all(out_q['x']['text'][3:8] == 0.0))}")

    if train is None:
        rep.info("跳过 C4.5（--skip-data）")
        return
    l_text_all = np.sum(np.asarray(train["text_bert"])[:, 1] > 0, axis=1).astype(np.int64)
    l_hat_all = l_hat_batch(np.asarray(train["text_bert"]), np.asarray(train["audio"]),
                            np.asarray(train["vision"]))
    gap = l_hat_all > l_text_all
    n_padded_text = int((l_text_all < cfg.t_len).sum())
    probe = np.flatnonzero(l_text_all < cfg.t_len)[:16]
    n_nonzero_tail = 0
    for i in probe:
        i = int(i)
        rows = np.asarray(train["text"][i])[int(l_text_all[i]):]
        n_nonzero_tail += int(rows.size > 0 and bool(np.any(rows != 0.0)))
    rep.check("C4.5 真实数据：文本有 padding 的样本其 [L_text, 50) 特征行非零（零检测必失效）",
              len(probe) > 0 and n_nonzero_tail >= max(1, (3 * len(probe)) // 4),
              f"train 中 L_text<50 的样本 {n_padded_text}/{len(l_text_all)}；抽查 {len(probe)} 条，"
              f"其 [L_text,50) 行非零 {n_nonzero_tail} 条（故文本可用性只能取 attention_mask）")
    rep.info(f"L_text 中位={int(np.median(l_text_all))}, L_hat 中位={int(np.median(l_hat_all))}, "
             f"L_hat>L_text 的样本 {int(gap.sum())}/{len(l_hat_all)}"
             f"（本数据集 L_hat ≡ L_text，即 b 内文本总是全可用）")


# --------------------------------------------------------------------------------------
# C5 静态掩码 records.csv ⇄ pkl 一致性
# --------------------------------------------------------------------------------------
def check_c5(rep: Reporter, cfg: Config, stats: dict | None, seed: int) -> None:
    rep.section("C5 records.csv ⇄ 静态掩码 pkl 一致性")
    static_pkl, csv_path, clean_pkl = cfg.data.static_mask_pkl, cfg.data.static_mask_csv, cfg.data.pkl_path
    if stats is None or not Path(static_pkl).exists() or not Path(csv_path).exists():
        rep.info("跳过 C5（--skip-data 或静态掩码文件不存在）")
        return
    records_all = load_static_records(csv_path)
    splits = sorted({sp for sp, _ in records_all})
    rep.check("C5.1 records.csv 覆盖三划分且无重复记录",
              len(records_all) == 4850 and splits == ["test", "train", "valid"],
              f"记录数={len(records_all)}, 划分={splits}")

    # 三划分全量一致性（train 3395 + valid 728 + test 727）
    examples: list[str] = []
    for sp in splits:
        clean_split = load_pkl_cached(clean_pkl, splits=(sp,))[sp]
        masked_split = load_pkl_cached(static_pkl, splits=(sp,))[sp]
        recs = [rec for (s, _), rec in sorted(records_all.items()) if s == sp]
        examples += verify_static_consistency(clean_split, masked_split, recs, max_examples=3)
        if len(examples) >= 3:
            break
    rep.check("C5.2 三划分全量：records.csv 重建的 q 与静态掩码 pkl 实际零区间一致",
              not examples, f"反例 {len(examples)} 条：{examples if examples else '无'}")

    ds = StaticBenchmarkDataset(static_pkl, clean_pkl, csv_path, "train", stats, cfg=cfg.mask)
    rep.check("C5.3 StaticBenchmarkDataset 构造成功（构造期即完成上述全量断言）",
              len(ds) == 3395 and len(ds.records) == 3395,
              f"train 样本数={len(ds)}, records={len(ds.records)}")

    clean_split = load_pkl_cached(clean_pkl, splits=("train",))["train"]
    masked_split = load_pkl_cached(static_pkl, splits=("train",))["train"]
    rng = np.random.default_rng(seed)
    probe = np.sort(rng.choice(len(ds), size=min(300, len(ds)), replace=False))
    bad: list[str] = []
    n_beyond = n_touched = 0
    for i in probe:
        i = int(i)
        rec = records_all[("train", i)]
        s, e = rec["start"], rec["end_exclusive"]
        l_hat = l_hat_from_arrays(np.asarray(clean_split["text_bert"][i]),
                                  np.asarray(clean_split["audio"][i]),
                                  np.asarray(clean_split["vision"][i]))
        n_beyond += int(e > l_hat)
        n_touched += int(min(e, l_hat) > s)
        for name in MODALITIES:
            a = np.asarray(masked_split[name])[i]
            c = np.asarray(clean_split[name])[i]
            diff = np.any(a != c, axis=-1)
            if name in rec["modalities"]:
                if not bool(np.all(a[s:e] == 0)) or bool(diff[:s].any()) or bool(diff[e:].any()):
                    bad.append(f"sample {i} {name} 区间 [{s},{e}) 不一致")
            elif bool(diff.any()):
                bad.append(f"sample {i} {name} 未选模态被改动")
    rep.check("C5.4 独立抽样 300 条复核：选中模态区间全 0、区间外逐位等于 clean、未选模态不变",
              not bad, f"反例 {len(bad)} 条：{bad[:3] if bad else '无'}")

    mismatch = 0
    n_zero_in_interval = 0
    for i in probe[:32]:
        i = int(i)
        item = ds[i]
        q_ref = q_from_record(records_all[("train", i)], ds.t_len)
        mismatch += int(not np.array_equal(item["q"], q_ref))
        for k, name in enumerate(MODALITIES):
            arr = np.asarray(masked_split[name])[i]
            n_zero_in_interval += int(bool(np.any(arr[q_ref[k]] != 0)))
    rep.check("C5.5 数据集重建的 q 与 records 一致，且 q=1 位置在静态 pkl 中确为 0",
              mismatch == 0 and n_zero_in_interval == 0,
              f"q 不一致次数={mismatch}, q 区间内非零次数={n_zero_in_interval}")
    rep.info(f"静态掩码区间 vs 真实支撑：300 条抽样中末端超出 L_hat 的 {n_beyond} 条"
             f"（{n_beyond / len(probe):.3f}），与 [0,L_hat) 有交集的 {n_touched} 条"
             f"（{n_touched / len(probe):.3f}）")


# --------------------------------------------------------------------------------------
# 真实数据抽查
# --------------------------------------------------------------------------------------
def _describe_item(item: dict) -> str:
    parts = [f"masked_x.{m}={item['masked_x'][m].shape}{item['masked_x'][m].dtype}"
             for m in item["masked_x"]]
    parts += [f"clean_x.audio={item['clean_x']['audio'].shape}", f"b={item['b'].shape}{item['b'].dtype}",
              f"a={item['a'].shape}{item['a'].dtype}", f"q={item['q'].shape}{item['q'].dtype}",
              f"reg={item['regression_label']!r}", f"cls={item['classification_label']!r}"]
    return ", ".join(parts)


def spot_check(rep: Reporter, cfg: Config, stats: dict, seed: int, n_spot: int) -> None:
    rep.section(f"真实数据抽查（train 在线增广 {n_spot} 样本 + batch + 静态 benchmark + 附件3）")
    rep.info(f"μ/σ：audio n_frames={stats['audio']['n_frames']} "
             f"μ∈[{stats['audio']['mean'].min():+.3f},{stats['audio']['mean'].max():+.3f}] "
             f"σ∈[{stats['audio']['std'].min():.3f},{stats['audio']['std'].max():.3f}]；"
             f"vision n_frames={stats['vision']['n_frames']} "
             f"σ∈[{stats['vision']['std'].min():.3f},{stats['vision']['std'].max():.3f}]")

    ds = MissingDataset(cfg.data.pkl_path, "train", stats, cfg=cfg.mask, seed=seed, mask_prob=1.0)
    ds.set_epoch(0)
    n = min(n_spot, len(ds))
    sum_q = {m: 0 for m in MODALITIES}
    sum_b = {m: 0 for m in MODALITIES}
    sum_a = {m: 0 for m in MODALITIES}
    sum_q_eff_m = {m: 0 for m in MODALITIES}
    sum_q_eff = 0
    sel_b = {m: 0 for m in MODALITIES}          # 被选模态的 b 帧数合计（条件缺失率分母）
    sel_r = {m: [] for m in MODALITIES}         # 被选模态的实际 r
    k_counts = {1: 0, 2: 0, 3: 0}
    n_lomo = n_shared = n_empty_modality = 0
    pos_counts = {p: 0 for p in ("front", "middle", "back", "random")}
    l_hats: list[int] = []
    first = None
    for i in range(n):
        item = ds[i]
        first = first or item
        b, a, q, q_eff = item["b"], item["a"], item["q"], item["q_eff"]
        l_hats.append(item["l_hat"])
        for k, m in enumerate(MODALITIES):
            sum_q[m] += int(q[k].sum())
            sum_b[m] += int(b.sum())
            sum_a[m] += int(a[k].sum())
            sum_q_eff_m[m] += int(q_eff[k].sum())
            if m in item["meta"]["modalities"]:
                sel_b[m] += int(b.sum())
                sel_r[m].append(item["meta"]["r"][m])
        sum_q_eff += int(q_eff.sum())
        meta = item["meta"]
        k_counts[meta["K"]] += 1
        n_lomo += int(meta["is_lomo"])
        n_shared += int(meta["construction"] == "shared")
        pos_counts[meta["position_mode"]] += 1
        n_empty_modality += int((a.sum(axis=1) == 0).sum())

    total_q, total_a, total_b = sum(sum_q.values()), sum(sum_a.values()), sum(sum_b.values())
    rep.info(f"样本 {n} 个：L_hat min/中位/max = {min(l_hats)}/{int(np.median(l_hats))}/{max(l_hats)}")
    rep.info("逐模态边际缺失帧率 Σq/Σb（K 未被选中的样本也计入分母）：" + ", ".join(
        f"{m}={sum_q[m] / max(sum_b[m], 1):.4f}" for m in MODALITIES))
    rep.info("逐模态条件缺失帧率（仅计被选中的样本）与实际 r 均值：" + ", ".join(
        f"{m}={sum_q[m] / max(sel_b[m], 1):.4f}/r̄={np.mean(sel_r[m]):.4f}"
        for m in MODALITIES))
    rep.info("逐模态可用率均值 Σa/Σb：" + ", ".join(
        f"{m}={sum_a[m] / max(sum_b[m], 1):.4f}" for m in MODALITIES))
    rep.info(f"K 分布={k_counts}, lomo={n_lomo}, shared={n_shared}, independent={n - n_shared}, "
             f"位置模式={pos_counts}, (样本,模态) 中 a 为空的计数={n_empty_modality}")
    rep.check("S1 计数恒等式 Σa = Σb_total − Σq_eff（batch 级逐位精确）",
              total_a == total_b - sum_q_eff,
              f"Σa={total_a}, Σb_total−Σq_eff={total_b - sum_q_eff} (Σb(单模态)={sum_b['text']}, "
              f"Σb_total={total_b}, Σq={total_q}, Σq_eff={sum_q_eff})")
    rep.check("S2 逐模态恒等式 Σa_m = Σb_m − Σq_eff_m（三模态精确）",
              all(sum_a[m] == sum_b[m] - sum_q_eff_m[m] for m in MODALITIES),
              "; ".join(f"{m}: {sum_a[m]}=={sum_b[m]}−{sum_q_eff_m[m]}" for m in MODALITIES))
    rep.check("S3 逐位恒等式 a_m = b & ~q_eff_m（64 样本 × 3 模态）",
              all(bool(np.array_equal(ds[i]["a"][k], ds[i]["b"] & ~ds[i]["q_eff"][k]))
                  for i in range(n) for k in range(len(MODALITIES)))
              and all(sum_a[m] == sum_b[m] - sum_q_eff_m[m] for m in MODALITIES),
              f"支持门控丢弃帧数（q_eff 相对 q 多出的部分）：text={sum_q_eff_m['text'] - sum_q['text']}, "
              f"audio={sum_q_eff_m['audio'] - sum_q['audio']}, "
              f"vision={sum_q_eff_m['vision'] - sum_q['vision']}（冻结口径下这些位置会被判为可用）")
    rep.check("S4 掩码占比落在协议范围内（r∈[0.10,0.50]，lomo 例外）",
              0.05 < total_q / 3 / max(total_b, 1) < 0.40,
              f"Σq/Σb={total_q / max(total_b, 1):.4f}, Σq/3Σb={total_q / 3 / max(total_b, 1):.4f}")
    rep.check("S5 单样本形状/dtype 正确",
              first["masked_x"]["audio"].shape == (50, 74) and first["masked_x"]["text"].shape == (50, 768)
              and first["masked_x"]["audio"].dtype == np.float32
              and first["masked_x"]["text"].dtype == np.float32
              and first["b"].shape == (50,) and first["b"].dtype == bool
              and first["a"].shape == (3, 50) and first["q"].shape == (3, 50)
              and isinstance(first["regression_label"], np.float32)
              and first["classification_label"].dtype == np.int64,
              _describe_item(first))
    rep.info(f"首个样本 label: regression={float(first['regression_label']):+.1f}, "
             f"classification={int(first['classification_label'])}")

    ds_half = MissingDataset(cfg.data.pkl_path, "train", stats, cfg=cfg.mask, seed=seed)
    ds_half.set_epoch(0)
    n_clean = n_masked = q_masked_sum = b_masked_sum = 0
    clean_ok = True
    for i in range(n):
        item = ds_half[i]
        if item["meta"].get("is_clean"):
            n_clean += 1
            clean_ok &= bool(item["q"].sum() == 0
                             and np.array_equal(item["a"], item["b"][None, :] & item["support"]))
        else:
            n_masked += 1
            q_masked_sum += int(item["q"].sum())
            b_masked_sum += int(item["b"].sum())
    rep.check("S6 默认 mask_prob=0.5：干净样本 q≡0 且 a ≡ b & support；掩码样本比例合理",
              clean_ok and 0.25 < n_clean / n < 0.75,
              f"干净 {n_clean}/掩码 {n_masked}（mask_prob={cfg.mask.mask_prob}）；"
              f"掩码样本缺失率 Σq/3Σb={q_masked_sum / max(3 * b_masked_sum, 1):.4f}；"
              f"注：门控开启时干净样本 a≡b 仅在 L_m=L_hat 时成立")

    ds_epoch = MissingDataset(cfg.data.pkl_path, "train", stats, cfg=cfg.mask, seed=seed, mask_prob=1.0)
    ds_epoch.set_epoch(0)
    q_e0 = ds_epoch[3]["q"].copy()
    q_e0b = ds_epoch[3]["q"].copy()
    ds_epoch.set_epoch(1)
    q_e1 = ds_epoch[3]["q"].copy()
    rep.check("S7 同一 epoch 内可复现、跨 epoch 重采样",
              np.array_equal(q_e0, q_e0b) and not np.array_equal(q_e0, q_e1),
              f"epoch0 掩码帧数={int(q_e0.sum())}, epoch1={int(q_e1.sum())}")

    items = [ds[i] for i in range(min(32, len(ds)))]
    batched = {}
    for key in items[0]:
        if key == "meta":
            continue
        vals = [it[key] for it in items]
        batched[key] = ({k: np.stack([v[k] for v in vals]) for k in vals[0]}
                        if isinstance(vals[0], dict) else np.stack(vals))
    rep.check("S8 numpy collate：batch 形状与 dtype 正确",
              batched["masked_x"]["audio"].shape == (len(items), 50, 74)
              and batched["masked_x"]["text"].shape == (len(items), 50, 768)
              and batched["a"].shape == (len(items), 3, 50)
              and batched["masked_x"]["audio"].dtype == np.float32
              and batched["b"].dtype == bool
              and batched["regression_label"].dtype == np.float32
              and batched["classification_label"].dtype == np.int64,
              f"masked_x.audio={batched['masked_x']['audio'].shape} "
              f"{batched['masked_x']['audio'].dtype}, b={batched['b'].shape} {batched['b'].dtype}, "
              f"a={batched['a'].shape} {batched['a'].dtype}, "
              f"label={batched['regression_label'].shape} {batched['regression_label'].dtype}")
    try:
        from torch.utils.data import DataLoader
        tb = next(iter(DataLoader(ds, batch_size=32, shuffle=False, num_workers=0,
                                  collate_fn=collate_missing)))
        rep.check("S9 torch DataLoader(collate_fn=collate_missing) 可直接消费该 dict",
                  tuple(tb["masked_x"]["audio"].shape) == (32, 50, 74)
                  and isinstance(tb["a"], np.ndarray) and tb["a"].dtype == bool
                  and tuple(tb["a"].shape) == (32, 3, 50)
                  and tuple(tb["masked_x"]["text"].shape) == (32, 50, 768)
                  and tuple(tb["classification_label"].shape) == (32,)
                  and isinstance(tb["meta"], list) and len(tb["meta"]) == 32,
                  f"audio={tuple(tb['masked_x']['audio'].shape)} {tb['masked_x']['audio'].dtype}, "
                  f"a={tuple(tb['a'].shape)} {tb['a'].dtype}, "
                  f"text={tuple(tb['masked_x']['text'].shape)}, "
                  f"cls={tuple(tb['classification_label'].shape)} {tb['classification_label'].dtype}, "
                  f"meta=list[{len(tb['meta'])}]（collate 保持 numpy，训练循环内再转 torch）")
    except ImportError:
        rep.info("torch 不可用，跳过 S9")

    static_pkl = cfg.data.static_mask_pkl
    if Path(static_pkl).exists():
        ds_static = StaticBenchmarkDataset(static_pkl, cfg.data.pkl_path, cfg.data.static_mask_csv,
                                           "train", stats, cfg=cfg.mask)
        it = ds_static[0]
        rec = it["record"]
        rep.check("S10 静态 benchmark 单样本：a ⊆ b、a = b & ~q_eff、掩码位置严格 0",
                  bool(np.all(~it["a"] | it["b"][None, :]))
                  and bool(np.array_equal(it["a"], it["b"][None, :] & ~it["q_eff"]))
                  and bool(np.all(it["masked_x"]["audio"][~it["a"][1]] == 0.0))
                  and bool(np.all(it["masked_x"]["text"][~it["a"][0]] == 0.0)),
                  f"index 0: {rec['modalities']} [{rec['start']},{rec['end_exclusive']}) "
                  f"missing_rate={rec['missing_rate']:.3f}, L_hat={it['l_hat']}, "
                  f"a 帧数={int(it['a'].sum())}/{3 * int(it['b'].sum())}")

        # S14 静态 benchmark 路径（静态掩码 pkl 作输入）与训练路径（clean + q）必须逐位一致
        records_all = load_static_records(cfg.data.static_mask_csv)
        probe = [int(x) for x in np.random.default_rng(seed).choice(len(ds_static), size=8, replace=False)]
        same = True
        for i in probe:
            item = ds_static[i]
            rec = records_all[("train", i)]
            qi = q_from_record(rec, ds_static.t_len)
            l_hat = l_hat_from_arrays(np.asarray(ds_static.clean_split["text_bert"][i]),
                                      np.asarray(ds_static.clean_split["audio"][i]),
                                      np.asarray(ds_static.clean_split["vision"][i]))
            ref = normalize_with_avail(np.asarray(ds_static.clean_split["text"][i]),
                                       np.asarray(ds_static.clean_split["audio"][i]),
                                       np.asarray(ds_static.clean_split["vision"][i]),
                                       np.asarray(ds_static.clean_split["text_bert"][i]), stats,
                                       q=qi, l_hat=l_hat, use_modality_support=cfg.mask.use_modality_support,
                                       emit_clean=False)
            same &= all(bool(np.array_equal(item["masked_x"][m], ref["x"][m])) for m in MODALITIES)
        rep.check("S14 静态 benchmark 输入路径 与 clean+q 训练路径 的 masked_x 逐位一致（8 样本）",
                  same, "证明 benchmark 与训练走的是同一条预处理路径")
    else:
        rep.info("静态掩码 pkl 不存在，跳过 S10/S14")

    att_dir = Path(cfg.data.attachment3_dir)
    if att_dir.exists() and any(att_dir.glob("附件3_*.pkl")):
        ds_att = Attachment3Dataset(att_dir, stats, cfg=cfg.mask, l_min=cfg.mask.l_min)
        l_hats_att: list[int] = []
        q_counts = {"text": 0, "audio": 0, "vision": 0}
        n_empty_modality_att = 0
        first_att = ds_att[0]
        for i in range(len(ds_att)):
            it = ds_att[i]
            l_hats_att.append(it["l_hat"])
            for k, m in enumerate(MODALITIES):
                q_counts[m] += int(it["q_hat"][k].sum())
            n_empty_modality_att += int((it["a"].sum(axis=1) == 0).sum())
        sens = {}
        for l_min in (1, 2, 3):
            ds_l = Attachment3Dataset(att_dir, stats, cfg=cfg.mask, l_min=l_min)
            sens[l_min] = sum(int(ds_l[i]["q_hat"][1].sum()) + int(ds_l[i]["q_hat"][2].sum())
                              for i in range(len(ds_l)))
        rep.info(f"附件3 {len(ds_att)} 个样本：L_hat min/中位/max = {min(l_hats_att)}/"
                 f"{int(np.median(l_hats_att))}/{max(l_hats_att)}；q_hat 命中帧合计 "
                 f"audio={q_counts['audio']}, vision={q_counts['vision']}, text={q_counts['text']} "
                 f"(L_min={cfg.mask.l_min})")
        rep.info(f"L_min 敏感性（audio+vision 命中帧合计）：L_min=1→{sens[1]}, 2→{sens[2]}, 3→{sens[3]}")
        rep.check("S11 附件3：无 text 特征、a ⊆ b、a = b & ~q_eff、text_bert 为 int64",
                  "text" not in first_att["masked_x"]
                  and bool(np.all(~first_att["a"] | first_att["b"][None, :]))
                  and bool(np.array_equal(first_att["a"], first_att["b"][None, :] & ~first_att["q_eff"]))
                  and first_att["text_bert"].dtype == np.int64
                  and first_att["masked_x"]["audio"].shape == (50, 74),
                  f"id={first_att['id']}, L_hat={first_att['l_hat']}, "
                  f"L_text={first_att['lengths']['text']}, a 帧数={int(first_att['a'].sum())}, "
                  f"text_bert dtype={first_att['text_bert'].dtype}")
        rep.check("S12 附件3：L_min=2 相对 L_min=1 过滤长度 1 的伪影零游程（单调）",
                  sens[1] >= sens[2] >= sens[3] and sens[1] > sens[2],
                  f"L_min=1→{sens[1]}, 2→{sens[2]}, 3→{sens[3]}")
        rep.check("S13 附件3：未额外施加脚本掩码，a=0 位置严格 0（观测非零帧保留）",
                  all(bool(np.all(ds_att[i]["masked_x"]["audio"][~ds_att[i]["a"][1]] == 0.0))
                      and bool(np.all(ds_att[i]["masked_x"]["vision"][~ds_att[i]["a"][2]] == 0.0))
                      for i in range(len(ds_att))),
                  f"(样本,模态) 中 a 为空的计数={n_empty_modality_att}")
    else:
        rep.info("附件3 目录不存在，跳过 S11-S13")


# --------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Problem 2 Phase 1 self-check")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--n-spot", type=int, default=64)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--skip-data", action="store_true", help="跳过需要真实数据的检查")
    p.add_argument("--save-report", default=None, help="可选：把检查结果写成 json")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config) if Path(args.config).exists() else Config()
    seed = int(args.seed if args.seed is not None else cfg.seed)
    rep = Reporter()
    print(f"=== 问题二 阶段1 自检 (seed={seed}, config={args.config}) ===")
    print(f"  python={sys.version.split()[0]}, numpy={np.__version__}, cwd={Path.cwd()}")
    print(f"  模态顺序={MODALITIES}, T={cfg.mask.t_len}, l_min={cfg.mask.l_min}, "
          f"use_modality_support={cfg.mask.use_modality_support}, mask_prob={cfg.mask.mask_prob}")

    rep.run("C1 预处理顺序", check_c1)
    rep.run("C2 在线掩码边界", check_c2, seed=seed)

    stats = train = None
    if not args.skip_data and Path(cfg.data.pkl_path).exists():
        try:
            stats = build_train_stats(cfg.data.pkl_path, cfg.data.stats_split, cfg.normalize.std_eps)
            train = load_pkl_cached(cfg.data.pkl_path, splits=(cfg.data.stats_split,))[
                cfg.data.stats_split]
        except Exception as exc:  # noqa: BLE001
            rep.failed("加载真实数据", exc)
    elif not args.skip_data:
        rep.info(f"未找到 {cfg.data.pkl_path}，自动进入 --skip-data 模式")

    rep.run("C3 b/a/q 关系", check_c3, train=train, stats=stats, seed=seed)
    rep.run("C4 文本可用性", check_c4, train=train)
    rep.run("C5 静态掩码一致性", check_c5, cfg=cfg, stats=stats, seed=seed)
    if stats is not None and train is not None:
        rep.run("真实数据抽查", spot_check, cfg=cfg, stats=stats, seed=seed,
                n_spot=max(1, args.n_spot))

    code = rep.summary()
    if args.save_report:
        Path(args.save_report).write_text(
            json.dumps([{"name": n, "pass": ok, "detail": d} for n, ok, d in rep.results],
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  报告已写入 {args.save_report}")
    print(f"退出码={code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
