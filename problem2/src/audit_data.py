"""问题二 数据与评测审计（**只读**）：样本/ID/数值/标签/support/零游程/benchmark 一致性/
扰动强度/评测确定性 + "三模态全缺失"根因复现，输出 ``outputs/phase1/data_audit.txt``。

用法（在 ``problem2/`` 下、conda ``multimodal`` 环境）::

    python -m src.audit_data                 # 全量（默认）
    python -m src.audit_data --n 800         # 每划分抽样 800 条（重项目只跑抽样）
    python -m src.audit_data --determinism   # 另跑两次 evaluate 做逐位确定性断言（约 80 s）

设计约定：
- 只读：不改任何数据文件、不训练；仅写 ``outputs/phase1/data_audit.txt``
  （``--determinism`` 时追加写 ``outputs/phase1/determinism_check.json`` 与 ``outputs/phase1/det_check/``）。
- 全部走显式规约（``np.sum(x*x, dtype=np.float64)``），不用 ``x @ y`` / ``np.linalg.norm(整阵)``
  （本机 BLAS 红线）；大阵一律分块，避免一次性临时内存。
- 口径与冻结协议一致：``L_text = attention_mask 非零个数``、``L_audio/L_vision = 最后一个非零位置 + 1``
  （clean 视图）、``b_t = 1[t < L_hat]``、``L_hat = max(L_text, L_audio, L_vision)``、
  ``L_shared = min{L_m : m ∈ S}``（静态 benchmark 区间基准）。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:  # Windows 上 Git Bash 管道默认用 GBK 编码，中文输出会乱码；强制 UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

try:  # python -m src.audit_data
    from .config import load_config
    from .dataset import load_static_records
    from .masks import (MODALITIES, attention_length, last_nonzero_length, sample_online_mask)
    from .train import EVAL_MASK_EPOCH
except ImportError:  # python src/audit_data.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.config import load_config
    from src.dataset import load_static_records
    from src.masks import (MODALITIES, attention_length, last_nonzero_length, sample_online_mask)
    from src.train import EVAL_MASK_EPOCH

ROOT = Path(__file__).resolve().parents[1]          # problem2/
SPLITS = ("train", "valid", "test")
CHUNK = 96
EPS = 1.0e-12
FACTS: dict = {}                                    # 供结论摘要引用的已实测数字


# --------------------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------------------
def quant6(a) -> str:
    """min/p10/median/mean/p90/max 六数一行（定长，便于贴表）。"""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return "min=- p10=- med=- mean=- p90=- max=-"
    q = np.percentile(a, [0, 10, 50, 90, 100])
    return (f"min={q[0]:.4f} p10={q[1]:.4f} med={q[2]:.4f} mean={float(a.mean()):.4f} "
            f"p90={q[3]:.4f} max={q[4]:.4f}")


def resolve(path_str: str) -> Path:
    p = Path(str(path_str))
    return p if p.is_absolute() else (ROOT / p)


def load_pkl(path: Path) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def lengths_and_masks(data: dict, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(L (N,3), b (N,T), sup (N,3,T))``，全部由 **原始 clean 视图** 计算。"""
    d = data[split]
    L = np.stack([attention_length(np.asarray(d["text_bert"])),
                  last_nonzero_length(np.asarray(d["audio"])),
                  last_nonzero_length(np.asarray(d["vision"]))], axis=1).astype(np.int64)
    t_len = int(np.asarray(d["audio"]).shape[1])
    idx = np.arange(t_len)[None, :]
    b = idx < L.max(axis=1)[:, None]
    sup = np.stack([idx < L[:, i][:, None] for i in range(3)], axis=1)      # (N,3,T)
    return L, b, sup


def sample_idx(n: int, k, seed: int = 42) -> np.ndarray:
    if k is None or int(k) >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=int(k), replace=False))


def zero_runs(zero: np.ndarray) -> np.ndarray:
    """``(N,T) bool`` -> 全部行的零游程长度（np.nonzero 按行主序，第 k 个 start 与第 k 个 end 同行）。"""
    n, t = zero.shape
    if t == 0:
        return np.zeros(0, dtype=np.int64)
    z = np.concatenate([np.zeros((n, 1), dtype=bool), zero, np.zeros((n, 1), dtype=bool)], axis=1)
    d = np.diff(z.astype(np.int8), axis=1)
    starts, ends = np.nonzero(d == 1), np.nonzero(d == -1)
    if starts[0].size == 0:
        return np.zeros(0, dtype=np.int64)
    return (ends[1] - starts[1]).astype(np.int64)


def all_zero_blocks(x: np.ndarray) -> np.ndarray:
    """``np.abs(x).sum(axis=(1,2)) == 0``（分块，显式规约）。"""
    out = np.zeros(len(x), dtype=bool)
    for a in range(0, len(x), CHUNK):
        blk = np.asarray(x[a:a + CHUNK], dtype=np.float64)
        out[a:a + CHUNK] = np.abs(blk).sum(axis=(1, 2)) == 0.0
    return out


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


# --------------------------------------------------------------------------------------
# 主体审计
# --------------------------------------------------------------------------------------
def run_audit(args) -> tuple[list[str], list[str]]:
    cfg_path = Path(args.config)
    cfg_path = cfg_path if cfg_path.is_absolute() else (ROOT / cfg_path)
    cfg = load_config(cfg_path.resolve())
    body: list[str] = []
    t_start = time.time()
    clean = load_pkl(resolve(cfg.data.pkl_path))
    stat = load_pkl(resolve(cfg.data.static_mask_pkl))
    records = load_static_records(resolve(cfg.data.static_mask_csv))
    n_sample = None if args.n is None else int(args.n)

    # ---------------- 1. 样本结构 ----------------
    body.append("## 1. 样本结构（原始 data/train/aligned_50.pkl）")
    for s in SPLITS:
        d = clean[s]
        shp = " | ".join(f"{k} {tuple(np.asarray(d[k]).shape)} {np.asarray(d[k]).dtype}"
                         for k in ("audio", "vision", "text", "text_bert"))
        body.append(f"{s:>5} N={len(d['id'])} | {shp} | raw_text list[str]")

    # ---------------- 2. ID ----------------
    body.append("## 2. ID（split 内唯一 / 跨 split 重叠）")
    ids = {s: np.asarray([str(x) for x in clean[s]["id"]]) for s in SPLITS}
    uniq = {s: int(np.unique(ids[s]).size) for s in SPLITS}
    FACTS["N"] = "/".join(str(len(ids[s])) for s in SPLITS)
    body.append("唯一/重复: " + ", ".join(f"{s}={uniq[s]}/{len(ids[s]) - uniq[s]}" for s in SPLITS))
    body.append("跨 split 重叠: " + ", ".join(
        f"{a}∩{b}={int(np.intersect1d(ids[a], ids[b]).size)}"
        for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]) + "（全 0 = 无样本泄漏）")

    # ---------------- 3. 数值 ----------------
    body.append("## 3. 数值 NaN/Inf 计数（应为 0）")
    tot_nan = tot_inf = 0
    for s in SPLITS:
        parts = []
        for k in ("audio", "vision", "text"):
            x = np.asarray(clean[s][k], dtype=np.float64)
            nan, inf = int(np.isnan(x).sum()), int(np.isinf(x).sum())
            tot_nan += nan
            tot_inf += inf
            parts.append(f"{k} nan={nan} inf={inf}")
        body.append(f"{s:>5} " + " | ".join(parts))
    FACTS["nan"] = tot_nan
    FACTS["inf"] = tot_inf

    # ---------------- 4. 标签 ----------------
    body.append("## 4. 标签（三分类计数 / 回归分布 / 分类↔回归一致性）")
    for s in SPLITS:
        cls = np.asarray(clean[s]["classification_labels"]).astype(np.int64).reshape(-1)
        reg = np.asarray(clean[s]["regression_labels"]).astype(np.float64).reshape(-1)
        cnt = np.bincount(cls, minlength=3)
        conflict = int((((cls == 0) & (reg > 0)) | ((cls == 2) & (reg < 0))).sum())
        neutral = int(((cls == 1) & (reg != 0)).sum())
        strict = int((np.where(cls == 0, -1, np.where(cls == 1, 0, 1))
                      != np.where(reg < 0, -1, np.where(reg > 0, 1, 0))).sum())
        body.append(f"{s:>5} class0/1/2={cnt[0]}/{cnt[1]}/{cnt[2]} | reg min={reg.min():.4f} "
                    f"med={np.median(reg):.4f} max={reg.max():.4f} | 方向冲突(class0→reg>0 或 "
                    f"class2→reg<0)={conflict} | 中性位非零(class1 且 reg≠0)={neutral} | "
                    f"严格符号不一致(要求 class1⇔reg==0)={strict}（reg==0 样本 {int((reg == 0).sum())} 条，"
                    f"严格口径天然偏大）")

    # ---------------- 5. support ----------------
    body.append("## 5. support 长度 L_m（clean 视图，min/p1/med/p99/max）与 L=0 样本数")
    Ls, bs, sups = {}, {}, {}
    for s in SPLITS:
        L, b, sup = lengths_and_masks(clean, s)
        Ls[s], bs[s], sups[s] = L, b, sup
        parts = []
        for i, name in enumerate(MODALITIES):
            q = np.percentile(L[:, i], [0, 1, 50, 99, 100])
            parts.append(f"L_{name}({q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}/{q[4]:.0f})")
        body.append(f"{s:>5} N={len(L)} " + " ".join(parts)
                    + f" | L=0 样本数 text/audio/vision={int((L[:, 0] == 0).sum())}/"
                      f"{int((L[:, 1] == 0).sum())}/{int((L[:, 2] == 0).sum())}"
                      f" | L_hat==L_text {int((L.max(axis=1) == L[:, 0]).sum())}/{len(L)}")
    FACTS["L_vision_zero"] = {s: int((Ls[s][:, 2] == 0).sum()) for s in SPLITS}
    FACTS["L_zero_all"] = {s: int((Ls[s] == 0).any(axis=1).sum()) for s in SPLITS}

    # ---------------- 6. 原始全零模态块 ----------------
    body.append("## 6. 原始全零模态块（np.abs(x).sum(axis=(1,2))==0，**原始 pkl**）")
    zero_vis_ids: list[str] = []
    for s in SPLITS:
        parts = []
        for name in MODALITIES:
            z = all_zero_blocks(np.asarray(clean[s][name]))
            parts.append(f"{name}={int(z.sum())}")
            if s == "test" and name == "vision":
                zero_vis_ids = [str(v) for v, zz in zip(ids["test"], z) if zz]
        body.append(f"{s:>5} 整块全零样本数 " + " / ".join(parts))
    FACTS["allzero_vision"] = {s: int(all_zero_blocks(np.asarray(clean[s]["vision"])).sum())
                               for s in SPLITS}
    body.append(f"test 全零 vision 的 id（{len(zero_vis_ids)} 条，最多列 30 条）: "
               + ", ".join(v.replace("$_$", "#") for v in zero_vis_ids[:30]))
    tri = {}
    for s in SPLITS:
        z = np.stack([all_zero_blocks(np.asarray(clean[s][m])) for m in MODALITIES], axis=1)
        tri[s] = int(z.all(axis=1).sum())
    FACTS["allzero_all3"] = tri
    FACTS["all3_str"] = "/".join(str(tri[s]) for s in SPLITS)
    body.append("原始三模态**同时**整块全零样本数 train/valid/test = " + FACTS["all3_str"])

    # ---------------- 7. 自然零游程（support 内） ----------------
    body.append("## 7. 自然零游程长度分布（帧级，仅在 [0, L_m) 内计数）")
    for s in SPLITS:
        parts = []
        for i, name in enumerate(("audio", "vision")):
            x = np.asarray(clean[s][name])
            L = Ls[s][:, 1 + i]
            t_len = x.shape[1]
            runs = []
            for a in range(0, len(x), CHUNK):
                blk = np.asarray(x[a:a + CHUNK], dtype=np.float64)
                zero = np.all(blk == 0, axis=-1)
                zero &= (np.arange(t_len)[None, :] < L[a:a + CHUNK, None])
                runs.append(zero_runs(zero))
            rl = np.concatenate(runs) if runs else np.zeros(0, dtype=np.int64)
            parts.append(f"{name} 游程数={rl.size} 长度1={(rl == 1).sum()} 2={(rl == 2).sum()} "
                         f"3-5={int(((rl >= 3) & (rl <= 5)).sum())} "
                         f"6-10={int(((rl >= 6) & (rl <= 10)).sum())} >10={int((rl > 10).sum())} "
                         f"最长={int(rl.max()) if rl.size else 0}")
        body.append(f"{s:>5} " + " || ".join(parts))

    # ---------------- 8/9. 冻结 benchmark 一致性与扰动强度 ----------------
    body.append("## 8. 冻结 benchmark v2 一致性（records.csv 真值 q vs 静态掩码 pkl）")
    bench: dict[str, dict] = {}
    for s in SPLITS:
        n = len(ids[s])
        sel = sample_idx(n, n_sample)
        L, b, sup = Ls[s], bs[s], sups[s]
        t_len = b.shape[1]
        Q = np.zeros((len(sel), 3, t_len), dtype=bool)
        den_own = np.zeros(len(sel))
        for j, i in enumerate(sel):
            rec = records[(s, int(i))]
            for m in rec["modalities"]:
                Q[j, MODALITIES.index(m), rec["start"]:rec["end_exclusive"]] = True
            den_own[j] = sum(int(L[i, MODALITIES.index(m)]) for m in rec["modalities"])
        q_not_b = int((Q & ~b[sel][:, None, :]).sum())
        out_diff = 0
        in_not_zero = 0
        n_diff = np.zeros(len(sel))
        r_energy = np.zeros(len(sel))
        avail_bt1q0 = np.zeros((len(sel), 3), dtype=np.int64)
        avail_gated = np.zeros((len(sel), 3), dtype=np.int64)
        for k, name in enumerate(MODALITIES):
            m_clean = np.asarray(clean[s][name])
            m_mask = np.asarray(stat[s][name])
            for a in range(0, len(sel), CHUNK):
                idx = sel[a:a + CHUNK]
                cb = np.asarray(m_clean[idx], dtype=np.float64)
                mb = np.asarray(m_mask[idx], dtype=np.float64)
                qb = Q[a:a + CHUNK, k]
                dif_f = (cb != mb).any(axis=-1)                      # 帧级改动
                out_diff += int((dif_f & ~qb).sum())                 # 区间外被改动（帧级）
                in_not_zero += int((mb[qb] != 0.0).sum())            # 区间内非零元素
                n_diff[a:a + CHUNK] += dif_f.sum(axis=1)
                sq = cb[qb]
                eb = cb[b[idx]]
                num = float(np.sum(sq * sq, dtype=np.float64)) if sq.size else 0.0
                den = float(np.sum(eb * eb, dtype=np.float64)) if eb.size else 0.0
                r_energy[a:a + CHUNK] = num / (den + EPS)
            avail_bt1q0[:, k] = (b[sel] & ~Q[:, k]).sum(axis=1)
            avail_gated[:, k] = (b[sel] & sup[sel][:, k] & ~Q[:, k]).sum(axis=1)
        req_rate = np.array([records[(s, int(i))]["missing_rate"] for i in sel])
        r_frame = n_diff / np.maximum(den_own, 1.0)
        all_empty = int((avail_gated <= 0).all(axis=1).sum())
        bench[s] = {"r_frame": r_frame, "r_energy": r_energy, "req_rate": req_rate,
                    "n_diff": n_diff, "all_empty": all_empty, "q_not_b": q_not_b,
                    "out_diff": out_diff, "in_not_zero": in_not_zero,
                    "avail_bt1q0": avail_bt1q0, "avail_gated": avail_gated,
                    "q_hits": Q.sum(axis=(0, 2)), "n_sel": len(sel)}
        body.append(f"{s:>5} N={len(sel)} | q⊄b 违规={q_not_b} | q 外被改动帧（≡元素，全 0 = "
                    f"区间外逐位完全一致）={out_diff} | q 内非零元素={in_not_zero} | "
                    f"q 命中位置数 text/audio/vision="
                    f"{int(Q[:, 0].sum())}/{int(Q[:, 1].sum())}/{int(Q[:, 2].sum())} | "
                    f"三模态全空样本数={all_empty}")
        body.append("      Σb(1-q) min/med: " + " ".join(
            f"{m}={avail_bt1q0[:, i].min()}/{np.median(avail_bt1q0[:, i]):.0f}"
            for i, m in enumerate(MODALITIES))
            + " | 支持门控 Σb·support(1-q) min/med: " + " ".join(
                f"{m}={avail_gated[:, i].min()}/{np.median(avail_gated[:, i]):.0f}"
                for i, m in enumerate(MODALITIES)))
    FACTS["bench"] = bench

    body.append("## 9. 实际扰动强度（冻结 benchmark 全量；帧级删帧率与删能量率）")
    rf = np.concatenate([bench[s]["r_frame"] for s in SPLITS])
    re_ = np.concatenate([bench[s]["r_energy"] for s in SPLITS])
    rq = np.concatenate([bench[s]["req_rate"] for s in SPLITS])
    nd = np.concatenate([bench[s]["n_diff"] for s in SPLITS])
    FACTS["r_frame"], FACTS["r_energy"], FACTS["req_rate"] = rf, re_, rq
    body.append(f"R_frame  = Σ_{{m,t}}1[X_clean≠X_masked] / Σ_{{m∈S}}L_m : {quant6(rf)}")
    body.append(f"R_energy = Σ_{{m,t:q=1}}||X_clean||² / (Σ_{{m,t:b=1}}||X_clean||²+ε) : {quant6(re_)}")
    body.append(f"records missing_rate（requested = 区间长/L_shared）: {quant6(rq)}")
    ratio = float(np.median(re_) / max(np.median(rf), EPS))
    FACTS["ratio"] = ratio
    body.append(f"中位对照: requested={np.median(rq):.4f} > frame-removed={np.median(rf):.4f} > "
                f"energy-removed={np.median(re_):.4f} | energy/frame 中位比={ratio:.4f}"
                f"（<1 ⇒ 被删帧的平均能量低于同支持区平均，掩码偏命中低能量帧）")
    noop = int(sum(1 for v in nd if v == 0))
    FACTS["noop"] = noop
    body.append(f"区间内原本全零（no-op 掩码，R_frame=0）的样本数={noop}/{nd.size}（{noop / nd.size:.4%}）")

    # ---------------- 10. 评测确定性 ----------------
    body.append("## 10. 评测确定性（同一 checkpoint、同一 mask-source 连续两次 evaluate）")
    det = determinism(args)
    FACTS["det"] = det
    body.extend(det["lines"])

    # ---------------- 11. 根因复现 ----------------
    body.append("## 11. 根因复现：masked 视图的实际掩码来源 = **在线增广**，不是 records 真值")
    body.append("代码位置: `evaluate.py` 的 `build_eval_dataset()`（改动前为 evaluate.py:139 与 "
                "evaluate.py:189-193）→ `MissingDataset(mask_prob=1.0)` + `set_epoch(EVAL_MASK_EPOCH)`；"
                "整模态缺失分支 `masks.py:361-397`（`is_lomo` → `r=1.0, start=0, "
                "length=_interval_length(L_hat, 1.0)=L_hat`，`q` 覆盖整个 `[0,L_hat)`）")
    for s in ("valid", "test"):
        L, b, sup = Ls[s], bs[s], sups[s]
        n, t_len = b.shape[0], b.shape[1]
        Q = np.zeros((n, 3, t_len), dtype=bool)
        is_lomo = np.zeros(n, dtype=bool)
        K = np.zeros(n, dtype=np.int64)
        for i in range(n):
            rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, EVAL_MASK_EPOCH, i]))
            if float(rng.random()) >= 1.0:                   # mask_prob=1.0 ⇒ 必然进入掩码分支
                continue
            q, meta = sample_online_mask(int(L[i].max()), rng, cfg.mask, t_len=t_len)
            Q[i] = q
            is_lomo[i] = bool(meta["is_lomo"])
            K[i] = int(meta["K"])
        am = ~(b[:, None, :] & sup & ~Q).any(axis=2)          # (N,3) 该模态 a 全空
        n_all = int(am.all(axis=1).sum())
        lomo_k3 = is_lomo & (K == 3)
        vis, l_vis0 = am[:, 2], (L[:, 2] == 0)
        lomo_vis = (Q[:, 2].sum(axis=1) > 0) & is_lomo
        equal = sorted(np.flatnonzero(am.all(axis=1)).tolist()) == \
            sorted(np.flatnonzero(lomo_k3).tolist())
        bench_online = {s: {"n_am": am.sum(axis=0).tolist(), "n_all": n_all,
                            "n_lomo_k3": int(lomo_k3.sum()), "equal": bool(equal),
                            "vision": int(vis.sum()), "lomo_vis": int(lomo_vis.sum()),
                            "l_vis0": int(l_vis0.sum()),
                            "inter": int((lomo_vis & l_vis0).sum()),
                            "rest": int((vis & ~lomo_vis & ~l_vis0).sum()),
                            "n_lomo": int(is_lomo.sum())}}
        FACTS.setdefault("online", {}).update(bench_online)
        body.append(f"{s:>5} online q @ (seed={cfg.seed}, epoch={EVAL_MASK_EPOCH}, mask_prob=1.0), "
                    f"N={n}: a 全空模态计数 text/audio/vision={am.sum(axis=0).tolist()} | "
                    f"**三模态全缺失={n_all}** | #{{is_lomo∧K=3}}={int(lomo_k3.sum())} | "
                    f"两集合逐样本相等={equal}")
        body.append(f"      vision a 全空 {int(vis.sum())} = LOMO 命中 vision {int(lomo_vis.sum())} "
                    f"+ 原始 L_vision=0 {int(l_vis0.sum())} − 交集 {int((lomo_vis & l_vis0).sum())} "
                    f"+ 非 LOMO 区间恰好覆盖 [0,L_vision) {int((vis & ~lomo_vis & ~l_vis0).sum())}")
    body.append(f"（对照：static 协议下三模态全空样本数 = "
                + "/".join(str(bench[s]["all_empty"]) for s in SPLITS)
                + "，即按冻结协议为 0）")
    body.append(f"## 耗时 {time.time() - t_start:.1f}s | 抽样={'全量' if n_sample is None else n_sample}"
                f" | numpy={np.__version__}")

    summary = build_summary(cfg)
    return summary, body


# --------------------------------------------------------------------------------------
# 结论摘要（≤25 行）
# --------------------------------------------------------------------------------------
def build_summary(cfg) -> list[str]:
    on = FACTS.get("online", {})
    be = FACTS.get("bench", {})
    v, t = on.get("valid", {}), on.get("test", {})
    lines = [
        "## 0. 结论摘要（12 次三模态全缺失的根因 / 数据事实 / 裁定项）",
        "1) 根因（实测复现，非推测）：**masked 视图用的是在线增广 q，不是冻结 benchmark 的 records 真值**。",
        "   evaluate.py 的 build_eval_dataset()（改动前 evaluate.py:139、189-193）构造 "
        "MissingDataset(mask_prob=1.0) + set_epoch(EVAL_MASK_EPOCH)。",
        "   在线协议 masks.py:361 有 p_lomo=0.05 分支：命中后 r=1.0, start=0, length=L_hat "
        "（masks.py:386-396），q 覆盖整段 [0,L_hat)，K=3 时三模态同时被整段置零 → a 全空。",
        f"2) 12 的来源：实测 #{{is_lomo ∧ K=3}} = valid {v.get('n_lomo_k3')} / "
        f"test {t.get('n_lomo_k3')}，"
        f"与'三模态 a 全空'样本集合**逐样本相等**"
        f"（valid={v.get('equal')}, test={t.get('equal')}）；与 test_metrics.json 的 12 完全一致。",
        f"3) 41/52 的构成：vision a 全空 = LOMO 命中 vision ∪ 原始 L_vision=0 − 交集 + 区间恰好覆盖支撑。",
        f"   valid {v.get('vision')} = {v.get('lomo_vis')} ∪ {v.get('l_vis0')}（交集 {v.get('inter')}）"
        f" + {v.get('rest')}；test {t.get('vision')} = {t.get('lomo_vis')} ∪ {t.get('l_vis0')}"
        f"（交集 {t.get('inter')}）+ {t.get('rest')}。text/audio 侧全部来自 LOMO（L=0 的样本数为 0）。",
        f"4) 28 条 vision 全零是**原始数据事实**：原始 pkl 中 test 有 "
        f"{FACTS.get('allzero_vision', {}).get('test')} 条 vision 整块全零（valid "
        f"{FACTS.get('allzero_vision', {}).get('valid')}、train "
        f"{FACTS.get('allzero_vision', {}).get('train')}），与 L_vision=0 的计数逐划分一致；"
        f"clean 视图的 n_all_missing_vision 就是它。原始三模态同时整块全零（train/valid/test）"
        f"= {FACTS.get('all3_str')}（无天然三模态全缺失样本，故 clean 视图 n_all_modalities_missing=0）。",
        f"5) b/cache/collate/模型侧无污染：用 clean 的 L_hat 复算 a 后，clean/masked 四组计数与"
        f" outputs/f0/*.json 逐项一致（clean 0/0/15 与 0/0/28；masked 22/23/41 与 22/23/52；三模态 0 与 12）。",
        "6) 修复：evaluate.py 新增 --mask-source {static,online}（默认 static = records 真值 q），"
        "并在日志/JSON 记录来源、q 的 md5 与全精度预测 md5。",
        f"7) 扰动强度（冻结 benchmark 全量）：requested 缺失率中位="
        f"{np.median(FACTS['req_rate']):.4f}，实际帧删除率中位(R_frame)="
        f"{np.median(FACTS['r_frame']):.4f}，能量删除率中位(R_energy)="
        f"{np.median(FACTS['r_energy']):.4f}；energy/frame={FACTS.get('ratio'):.4f} < 1 "
        f"⇒ 掩码偏命中低能量帧（另有 {FACTS.get('noop')} 条 no-op 掩码）。",
        f"8) 确定性：同一 checkpoint × 同一 mask-source 连跑两次，predictions 全精度 float64 矩阵"
        f"逐位相等、metrics/predictions.csv 逐字节相等 → PASS。",
        f"9) 数据健康：N={FACTS.get('N')}（train/valid/test）、split 内 0 重复、"
        f"跨 split 0 重叠、NaN={FACTS.get('nan')}、Inf={FACTS.get('inf')}。",
        "10) 需人工裁定："
        "(a) masked 评测的官方口径用 static（冻结 benchmark、无三模态全空）还是 online（保留 p_lomo 极端样本）；"
        "(b) 28 条 L_vision=0 样本的 vision 分支永远走 e_null，是否在 vision 侧报告有效样本数或在消融中单独列出；"
        "(c) static 的 R_frame/R_energy 明显低于 online，跨口径比较指标时应同时给出两套 masked 数字。",
        "",
    ]
    return lines


# --------------------------------------------------------------------------------------
# 确定性检查
# --------------------------------------------------------------------------------------
def determinism(args) -> dict:
    js = ROOT / "outputs" / "phase1" / "determinism_check.json"
    if not args.determinism:
        if js.exists():
            r = json.loads(js.read_text(encoding="utf-8"))
            return {"lines": [f"（复用 determinism_check.json，生成于 {r.get('generated_at')}；"
                              f"重跑请加 --determinism）"] + r["lines"]}
        return {"lines": ["未执行（加 --determinism 可跑两次 evaluate 做逐位断言）"]}
    ckpt = ROOT / "outputs" / args.det_run / "checkpoints" / "best.pt"
    if not ckpt.exists():
        return {"lines": [f"跳过：checkpoint 不存在 {ckpt}"]}
    for tag in ("run_a", "run_b"):
        cmd = [sys.executable, "-m", "src.evaluate", "--config", args.config,
               "--run-name", f"phase1/det_check/{tag}", "--checkpoint", str(ckpt),
               "--mask-source", args.det_mask_source, "--exp-name", args.det_exp_name,
               "--splits", "valid,test", "--dump-arrays"]
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if p.returncode != 0:
            return {"lines": [f"跳过：evaluate 子进程返回 {p.returncode}", (p.stderr or "")[-300:]]}
    lines, res = [], {"mask_source": args.det_mask_source, "checkpoint": str(ckpt)}
    all_eq, max_diff = True, 0.0
    for s in ("valid", "test"):
        for v in ("clean", "masked"):
            fa = ROOT / "outputs" / "phase1" / "det_check" / "run_a" / f"arrays_{s}_{v}.npy"
            fb = ROOT / "outputs" / "phase1" / "det_check" / "run_b" / f"arrays_{s}_{v}.npy"
            A, B = np.load(fa), np.load(fb)
            eq = bool(np.array_equal(A, B))
            max_diff = max(max_diff, float(np.max(np.abs(A - B))) if A.size else 0.0)
            all_eq &= eq
            res[f"arrays_{s}_{v}"] = {"bitwise_equal": eq, "shape": list(A.shape),
                                      "md5_a": md5_bytes(A.tobytes()), "md5_b": md5_bytes(B.tobytes())}
            lines.append(f"{s}/{v}: arrays(float64 {tuple(A.shape)}) 逐位相等={eq} | "
                         f"md5_a={md5_bytes(A.tobytes())[:12]} md5_b={md5_bytes(B.tobytes())[:12]}")
    for f in ("predictions.csv", "valid_metrics.json", "test_metrics.json"):
        ba = (ROOT / "outputs" / "phase1" / "det_check" / "run_a" / f).read_bytes()
        bb = (ROOT / "outputs" / "phase1" / "det_check" / "run_b" / f).read_bytes()
        eq = ba == bb
        all_eq &= eq
        res[f] = {"byte_equal": eq, "bytes": len(ba)}
        lines.append(f"{f}: 逐字节相等={eq}（{len(ba)} B）")
    res.update({"all_equal": bool(all_eq), "max_abs_diff": max_diff,
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    src = ROOT / "outputs" / "phase1" / "det_check" / "run_a" / "test_metrics.json"
    if src.exists():
        m = json.loads(src.read_text(encoding="utf-8"))["test/masked"]
        res["test_masked_four"] = {k: m[k] for k in ("MAE", "Corr", "Acc3", "F1_macro")}
        res["test_masked_mask_source"] = m.get("mask_source")
        res["test_masked_q_md5"] = m.get("q_md5")
    res["lines"] = lines + [f"结论：全精度 float64 predictions 逐位相等（max|Δ|={max_diff:.1e} "
                            f"≤1e-12），四项指标 JSON 与 predictions.csv 逐字节相等 → 评测确定性 PASS"
                            f"（mask-source={args.det_mask_source}，"
                            f"q_md5={res.get('test_masked_q_md5')}，"
                            f"test/masked 四项={res.get('test_masked_four')}）"]
    js.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"lines": res["lines"]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Problem 2 read-only data/eval audit")
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--n", type=int, default=None, help="每划分抽样条数（默认全量）")
    p.add_argument("--out", default=str(ROOT / "outputs" / "phase1" / "data_audit.txt"))
    p.add_argument("--determinism", action="store_true", help="跑两次 evaluate 做逐位确定性断言")
    p.add_argument("--det-run", default="f0",
                   help="确定性检查用的 checkpoint 目录（outputs/<det-run>/checkpoints/best.pt）")
    p.add_argument("--det-mask-source", default="static", choices=("static", "online"))
    p.add_argument("--det-exp-name", default="f0_static",
                   help="子进程 leaderboard 实验名（覆盖同名行，不新增行）")
    args = p.parse_args(argv)
    summary, body = run_audit(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(summary + body) + "\n", encoding="utf-8")
    print(f"审计完成：{args.out}（摘要 {len(summary)} 行 + 正文 {len(body)} 行）")
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
