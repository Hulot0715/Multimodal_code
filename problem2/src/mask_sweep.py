"""问题二 · 自检实验：模型到底有没有"看到" mask（用已有 F0 checkpoint，不重新训练）。

受控缺失强度扫描（协议冻结，不得为结论好看而调整）
--------------------------------------------------
- ``r ∈ {0.0, 0.1, 0.3, 0.5}``；对每个样本令**三个模态共享同一个连续区间**，
  区间完全落在 ``[0, L_shared)`` 内，``L_shared = min(L_text, L_audio, L_vision)``
  （均为 **clean 视图**的真实支持长度：``L_text`` 取 ``text_bert[:,1].sum()``，
  音/视取最后一个非零位置 + 1）；
  ``L_miss = 0``（``r = 0``）或 ``min(L_shared, max(1, round(r·L_shared)))``。
  于是每个模态至少保留 50%，**完全是"局部连续缺失"**，不含任何整模态擦除。
- 位置：``middle``（主结果，区间中心对准 ``L_shared/2``）、``front``（起点 0）、
  ``back``（起点 ``L_shared - L_miss``）各跑一遍，front/back 只作附录表格。
- **施加掩码的模态**：``--modalities {all,text,audio,vision}``（默认 ``all`` = 三模态共享同一区间
  全部置零，即原有行为）。取单个模态时只有该模态的 q 行置 1、其余模态完全干净
  （用于"缺失模态类型"对照）；区间长度/位置协议不变，故不同模态的缺失**帧数不同**
  （各自 q 落在同一 ``[start, start+L_miss)`` 区间内）。
- 预处理只走唯一入口 :func:`dataset.normalize_with_avail`（clean 统计量先算好，
  ``q`` 由本脚本给出、``l_hat`` 与 ``support_lengths`` 取自 clean 视图），
  掩码置零后送模型；``a_{m,t} = b_{m,t}·(1-q_{m,t})``，``b_{m,t} = 1[t < L_m]``
  （即任务冻结定义的**逐模态** b；``normalize_with_avail`` 的 ``use_modality_support=True``
  恰好实现该式，因为 ``support ⊆ 1[t < L_hat]``）。

关于 "X_clean" 的一个口径澄清（实测踩到的坑，必须写清）
------------------------------------------------------
``normalize_with_avail`` 返回的 ``x_clean`` 是**按全局** ``b_t = 1[t < L_hat]``
（``L_hat = max_m L_m``）置零的视图，它在 ``[L_m, L_hat)`` 这些"模态自身支撑之外、但仍在
全局 b 内"的位置**保留**了 raw 0 经 z-score 后的 ``-μ/σ ≠ 0``；而模型真正见过的 clean 输入
（``a = b_{m,t}``，逐模态）在这些位置是 0。因此本脚本把"输入是否被改"的主口径定义为
**与 r=0 模型输入视图（``X|a=b_m``，即 clean 评测路径实际喂给模型的张量）逐帧比较**：
``n_changed_frames = Σ_{m,t} 1[X_ref ≠ X_masked]``，并额外报告
``n_changed_vs_dataset_clean_view = Σ_{m,t} 1[x_clean ≠ X_masked]`` 作为透明性附注
（二者之差恒等于支撑门控的固定偏移 ``n_support_gate_frames = Σ 1[x_clean ≠ X_ref]``，
与 r 无关；脚本对它做恒等式断言）。恒等事实：``X_masked ≠ X_ref`` 只可能发生在 q 帧上，
故 ``n_changed_frames ≡ Σ_{q-frame} 1[x_clean ≠ 0]``（脚本断言二者逐位相等）。

必须报告"输入确实被改了"
------------------------
- ``n_changed_frames``（全体样本合计）与期望值 ``n_missing_frames = Σ 3·L_miss``
  （若被掩码帧的 clean 值恰为 0 则略小于期望值——音频位置 0 是数据集已知的伪影零帧）；
- ``R_frame = n_changed_frames / Σ_m L_m``（分母为全体样本逐模态支撑长度之和）；
- ``R_energy = Σ_{q=1}||X_clean||² / (Σ_{b=1}||X_clean||² + ε)``，
  ``b`` 为逐模态支撑 ``b_{m,t} = 1[t < L_m]``，范数一律用显式规约
  ``np.sum(x*x, dtype=np.float64)``（BLAS 崩溃红线）。
- ``r > 0`` 且 ``n_changed_frames == 0`` → 直接报错退出（掩码未生效，曲线不可信）。
  ``r = 0`` 按定义 ``L_miss = 0``，此时断言 ``n_changed_frames == 0``。

指标与产物
----------
四项指标（MAE / Corr / Acc3 / F1_macro）由 ``problem3/src/metrics.py`` 的 ``compute_all``
计算（禁止另写），预测按评价口径 ``clip(-3,3)``；同一 ``(position, r)`` 连算两次并断言四项
指标与预测数组逐位一致（``model.eval()`` + ``torch.no_grad()``）。另外输出逐样本
``Δ_pred = |ŷ_masked − ŷ_clean|`` 的分位数与 ``frac(Δ_pred < 1e-3)`` / ``frac(Δ_pred < 0.01)``、
分类 logits 最大绝对变化 ``Δlogit`` 的中位数、路由权重 ``w`` 在各 ``r`` 下的均值。

产物：独立目录下的 ``mask_sweep.csv``、``mask_sweep.json``，并在终端打印 Markdown 表。

"缺失规律"模式（``--regularity-dir``，可选，默认关闭 = 上面全部行为不变）
------------------------------------------------------------------------
给 ``--regularity-dir DIR`` 时进入"缺失规律"三组受控实验（同一 checkpoint、同一区间协议），
只写 ``DIR/{rate.csv, modality.csv, position.csv, regularity.json}``，不写 ``mask_sweep.*``：

1. ``rate``：``position=middle``、三模态全遮，``r ∈ {0.0, 0.1, 0.3, 0.5}``（r=0 为参照点）；
2. ``modality``：``position=middle``、``r=0.3``，分别只遮 ``text`` / ``audio`` / ``vision``；
3. ``position``：``r=0.3``、三模态全遮，``position ∈ {front, middle, back}``。

用法（在 ``problem2/`` 下、conda ``multimodal`` 环境）::

    python -m src.mask_sweep --config configs/default.yaml \
        --checkpoint outputs/f0/checkpoints/best.pt --split valid
    python -m src.mask_sweep --config configs/default.yaml \
        --checkpoint outputs/f0v2/checkpoints/best.pt --split valid \
        --regularity-dir outputs/f0v2/regularity
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

try:  # Windows 上 Git Bash 管道默认 GBK，中文输出会乱码
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

try:  # python -m src.mask_sweep
    from .config import load_config
    from .dataset import build_train_stats, load_pkl_cached, normalize_with_avail
    from .masks import MODALITIES, attention_length, last_nonzero_length
    from .models.model import MRNet, MRNetConfig, clip_predictions
except ImportError:  # python src/mask_sweep.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.config import load_config
    from src.dataset import build_train_stats, load_pkl_cached, normalize_with_avail
    from src.masks import MODALITIES, attention_length, last_nonzero_length
    from src.models.model import MRNet, MRNetConfig, clip_predictions

ROOT = Path(__file__).resolve().parents[1]          # problem2/
PROJECT_ROOT = ROOT.parent                          # 仓库根（problem3 只读引用）
for _p in (str(PROJECT_ROOT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from problem3.src.runs import new_run
from problem3.src.metrics import compute_all  # noqa: E402
from problem3.src.utils import set_seed  # noqa: E402

FOUR = ("MAE", "Corr", "Acc3", "F1_macro")
RS_DEFAULT = (0.0, 0.1, 0.3, 0.5)
POSITIONS_DEFAULT = ("middle", "front", "back")
ENERGY_EPS = 1.0e-12


# --------------------------------------------------------------------------------------
# 协议：区间长度与起点
# --------------------------------------------------------------------------------------
def interval_length(l_shared: int, r: float) -> int:
    """``L_miss = 0``（r=0）或 ``min(L_shared, max(1, round(r·L_shared)))``。"""
    if float(r) == 0.0:
        return 0
    return int(min(int(l_shared), max(1, int(round(float(r) * int(l_shared))))))


def interval_start(l_shared: int, l_miss: int, position: str) -> int:
    """区间起点；``middle`` 令区间中心对准 ``L_shared/2`` 并夹到 ``[0, L_shared-L_miss]``。"""
    hi = int(l_shared) - int(l_miss)
    if hi < 0:
        raise ValueError(f"L_miss={l_miss} 超过 L_shared={l_shared}")
    if position == "front":
        return 0
    if position == "back":
        return hi
    if position == "middle":
        return int(min(max(int(round(int(l_shared) / 2 - int(l_miss) / 2)), 0), hi))
    raise ValueError(f"未知位置模式 {position!r}（只允许 middle/front/back）")


def clean_sample_arrays(split_data: dict, i: int):
    """取单样本 clean 原始视图与逐模态支撑长度 ``(L_text, L_audio, L_vision)``。"""
    tb = np.asarray(split_data["text_bert"][i], dtype=np.int64)
    text = np.asarray(split_data["text"][i], dtype=np.float32)
    audio = np.asarray(split_data["audio"][i])
    vision = np.asarray(split_data["vision"][i])
    lengths = (int(attention_length(tb[None, ...])[0]),
               int(last_nonzero_length(audio)[0]),
               int(last_nonzero_length(vision)[0]))
    return tb, text, audio, vision, lengths


# --------------------------------------------------------------------------------------
# 逐样本建视图（normalize_with_avail 是唯一预处理入口）
# --------------------------------------------------------------------------------------
def build_chunk(split_data: dict, stats: dict, idxs, position: str, r: float, *,
                use_modality_support: bool, standardize_text: bool, std_eps: float,
                x_ref: dict | None = None, q_modalities: tuple = MODALITIES) -> dict:
    """构造一个 chunk 的掩码视图/掩码，并统计"输入确实被改了"的量。

    ``x_ref``：r=0 的模型输入视图（全 split 堆叠后的 ``{m: (N,T,d_m)}``）。
    为 ``None`` 时表示本次就是 r=0 参考跑（``n_changed_frames`` 恒为 0）。
    ``q_modalities``：区间内被置零的模态子集（默认全部三个 = 原有行为）。
    """
    if x_ref is None and float(r) != 0.0:
        raise ValueError("x_ref=None 只允许用于 r=0 的参考跑")
    q_mods = tuple(q_modalities)
    for m in q_mods:
        if m not in MODALITIES:
            raise ValueError(f"q_modalities 含未知模态 {m!r}（允许 {MODALITIES}）")
    if not q_mods:
        raise ValueError("q_modalities 不能为空")
    x_masked = {m: [] for m in MODALITIES}
    a_list, sup_list = [], []
    n_changed = 0
    n_changed_clean_view = 0
    n_changed_q_nonzero = 0
    n_expected = 0
    n_a_zero = 0
    n_x_zero = 0
    a_zero_ok = True
    a_q_disjoint = True
    e_missing = 0.0
    e_support = 0.0
    sum_l_m = 0
    l_shared_list: list[int] = []
    l_miss_list: list[int] = []
    n_all_missing = {m: 0 for m in MODALITIES}
    n_all_modalities_missing = 0
    for i in idxs:
        i = int(i)
        tb, text, audio, vision, lens = clean_sample_arrays(split_data, i)
        l_shared = int(min(lens))
        l_miss = interval_length(l_shared, r)
        start = interval_start(l_shared, l_miss, position)
        t_len = int(audio.shape[0])
        q = np.zeros((len(MODALITIES), t_len), dtype=bool)
        if l_miss > 0:
            for j, m in enumerate(MODALITIES):
                if m in q_mods:
                    q[j, start:start + l_miss] = True

        out = normalize_with_avail(
            text, audio, vision, tb, stats, q=q, l_hat=int(max(lens)),
            use_modality_support=bool(use_modality_support),
            standardize_text=bool(standardize_text), std_eps=float(std_eps),
            emit_clean=True, support_lengths=tuple(int(x) for x in lens),
        )
        a = np.asarray(out["a"], dtype=bool)
        sup = np.asarray(out["support"], dtype=bool)
        for j, m in enumerate(MODALITIES):
            xc = np.asarray(out["x_clean"][m])
            xm = np.asarray(out["x"][m])
            x_masked[m].append(xm)
            # 主口径：与 r=0 模型输入视图逐帧比较
            if x_ref is not None:
                n_changed += int(np.count_nonzero(np.any(x_ref[m][i] != xm, axis=-1)))
            # 附注口径：与 normalize_with_avail 的 x_clean 字段比较（含支撑门控偏移）
            n_changed_clean_view += int(np.count_nonzero(np.any(xc != xm, axis=-1)))
            if l_miss > 0:
                seg = xc[q[j]]
                n_changed_q_nonzero += int(np.count_nonzero(np.any(seg != 0.0, axis=-1)))
            n_expected += int(l_miss) if (l_miss > 0 and m in q_mods) else 0
            # 结构性证据：a 的零位置（a 不为全 1）、x 在 a=0 处必须严格为 0、a ∩ q = ∅
            n_a_zero += int(np.count_nonzero(~a[j]))
            n_x_zero += int(np.count_nonzero(np.all(xm == 0.0, axis=-1)))
            if not bool(np.all(xm[~a[j]] == 0.0)):
                a_zero_ok = False
            if bool((a[j] & q[j]).any()):
                a_q_disjoint = False
            xc64 = xc.astype(np.float64)
            l_m = int(lens[j])
            if l_m > 0:                                        # b_{m,t} = 1[t < L_m]
                seg = xc64[:l_m]
                e_support += float(np.sum(seg * seg, dtype=np.float64))
            if l_miss > 0 and m in q_mods:                     # q 帧（q ⊆ [0, L_shared) ⊆ support）
                seg = xc64[start:start + l_miss]
                e_missing += float(np.sum(seg * seg, dtype=np.float64))
            if not bool(a[j].any()):
                n_all_missing[m] += 1
        if not bool(a.any()):
            n_all_modalities_missing += 1
        a_list.append(a)
        sup_list.append(sup)
        sum_l_m += int(sum(lens))
        l_shared_list.append(l_shared)
        l_miss_list.append(l_miss)

    if x_ref is not None and n_changed != n_changed_q_nonzero:
        raise AssertionError(f"n_changed_frames({n_changed}) != Σ_(q 帧) 1[x_clean≠0]"
                             f"({n_changed_q_nonzero})：掩码改动的帧集与 q 不一致")

    return {
        "x_masked": {m: np.stack(v) for m, v in x_masked.items()},
        "a": np.stack(a_list),
        "support": np.stack(sup_list),
        "n_changed": int(n_changed),
        "n_changed_clean_view": int(n_changed_clean_view),
        "n_changed_q_nonzero": int(n_changed_q_nonzero),
        "n_expected": int(n_expected),
        "n_a_zero": int(n_a_zero),
        "n_x_zero": int(n_x_zero),
        "a_zero_implies_x_zero": bool(a_zero_ok),
        "a_q_disjoint": bool(a_q_disjoint),
        "e_missing": float(e_missing),
        "e_support": float(e_support),
        "sum_l_m": int(sum_l_m),
        "l_shared": np.asarray(l_shared_list, dtype=np.int64),
        "l_miss": np.asarray(l_miss_list, dtype=np.int64),
        "n_all_missing": n_all_missing,
        "n_all_modalities_missing": int(n_all_modalities_missing),
    }


def _tensors(chunk: dict, device):
    def tt(arr):
        return torch.from_numpy(np.ascontiguousarray(arr))

    x = {m: tt(chunk["x_masked"][m]).float().to(device) for m in MODALITIES}
    return x, tt(chunk["a"]).to(device), tt(chunk["support"]).to(device)


# --------------------------------------------------------------------------------------
# 跑一个 (position, r) 组合
# --------------------------------------------------------------------------------------
def run_combo(model, split_data: dict, stats: dict, labels: np.ndarray, cls_labels: np.ndarray,
              position: str, r: float, device, batch_size: int, n: int, *,
              use_modality_support: bool, standardize_text: bool, std_eps: float,
              x_ref: dict | None = None, return_inputs: bool = False,
              q_modalities: tuple = MODALITIES) -> dict:
    """返回该组合的完整结果（四项指标 + 逐样本预测 + "输入被改了"的统计量）。

    ``q_modalities``：区间内被置零的模态子集（默认三个全遮 = 原有行为）。
    """
    preds, logits_all, ws, safes = [], [], [], []
    n_changed = n_changed_clean = n_changed_q_nonzero = n_expected = 0
    n_a_zero = n_x_zero = 0
    a_zero_ok = True
    a_q_disjoint = True
    e_missing = e_support = 0.0
    sum_l_m = 0
    l_shared_chunks, l_miss_chunks = [], []
    x_collect = {m: [] for m in MODALITIES}
    n_all_missing = {m: 0 for m in MODALITIES}
    n_all_modalities_missing = 0
    for s in range(0, int(n), int(batch_size)):
        idxs = np.arange(s, min(int(n), s + int(batch_size)))
        chunk = build_chunk(split_data, stats, idxs, position, r,
                            use_modality_support=use_modality_support,
                            standardize_text=standardize_text, std_eps=std_eps, x_ref=x_ref,
                            q_modalities=q_modalities)
        x, a, sup = _tensors(chunk, device)
        with torch.no_grad():
            fwd = model(x, a, sup, compute_recon=False)
        preds.append(fwd["pred"].detach().float().cpu().numpy())
        logits_all.append(fwd["cls_logits"].detach().float().cpu().numpy())
        ws.append(fwd["w"].detach().float().cpu().numpy())
        safes.append(fwd["safeguard"].detach().cpu().numpy().astype(bool))
        n_changed += int(chunk["n_changed"])
        n_changed_clean += int(chunk["n_changed_clean_view"])
        n_changed_q_nonzero += int(chunk["n_changed_q_nonzero"])
        n_expected += int(chunk["n_expected"])
        n_a_zero += int(chunk["n_a_zero"])
        n_x_zero += int(chunk["n_x_zero"])
        a_zero_ok = a_zero_ok and bool(chunk["a_zero_implies_x_zero"])
        a_q_disjoint = a_q_disjoint and bool(chunk["a_q_disjoint"])
        e_missing += float(chunk["e_missing"])
        e_support += float(chunk["e_support"])
        sum_l_m += int(chunk["sum_l_m"])
        l_shared_chunks.append(chunk["l_shared"])
        l_miss_chunks.append(chunk["l_miss"])
        if return_inputs:
            for m in MODALITIES:
                x_collect[m].append(chunk["x_masked"][m])
        for m in MODALITIES:
            n_all_missing[m] += int(chunk["n_all_missing"][m])
        n_all_modalities_missing += int(chunk["n_all_modalities_missing"])

    pred_raw = np.concatenate(preds)
    logits = np.concatenate(logits_all)
    w = np.concatenate(ws)
    safeguard = np.concatenate(safes)
    pred_clip = clip_predictions(pred_raw)                 # 评价口径：clip 到 [-3,3]
    metrics = compute_all(pred_clip, labels, logits, cls_labels)

    if float(r) > 0.0 and int(n_changed) == 0:
        raise RuntimeError(f"r={r} 时 n_changed_frames == 0：掩码没有生效，曲线不可信，直接退出")
    if float(r) == 0.0 and int(n_changed) != 0:
        raise AssertionError(f"r=0 时 n_changed_frames={n_changed} != 0")

    l_shared = np.concatenate(l_shared_chunks)
    l_miss = np.concatenate(l_miss_chunks)
    res = {
        "position": position,
        "r": float(r),
        "pred_raw": pred_raw,
        "pred_clip": pred_clip,
        "logits": logits,
        "w": w,
        "safeguard": int(np.count_nonzero(safeguard)),
        "safeguard_arr": safeguard,
        "raw_absmax": float(np.max(np.abs(pred_raw))) if pred_raw.size else float("nan"),
        "n_changed_frames": int(n_changed),
        "n_changed_vs_dataset_clean_view": int(n_changed_clean),
        "n_changed_q_nonzero": int(n_changed_q_nonzero),
        "n_missing_frames_expected": int(n_expected),
        "n_a_zero_frames": int(n_a_zero),
        "n_x_zero_frames": int(n_x_zero),
        "a_zero_implies_x_zero": bool(a_zero_ok),
        "a_q_disjoint": bool(a_q_disjoint),
        "R_frame": float(n_changed) / float(sum_l_m) if sum_l_m else float("nan"),
        "R_energy": float(e_missing) / (float(e_support) + ENERGY_EPS),
        "e_missing": float(e_missing),
        "e_support": float(e_support),
        "sum_l_m": int(sum_l_m),
        "l_shared_median": float(np.median(l_shared)),
        "l_shared_min": int(l_shared.min()),
        "l_shared_max": int(l_shared.max()),
        "l_miss_median": float(np.median(l_miss)),
        "n_samples_l_shared_zero": int(np.count_nonzero(l_shared == 0)),
        "n_all_missing": {m: int(v) for m, v in n_all_missing.items()},
        "n_all_modalities_missing": int(n_all_modalities_missing),
        "metrics": {k: float(v) for k, v in metrics.items()},
    }
    if return_inputs:
        res["x_input"] = {m: np.concatenate(v) for m, v in x_collect.items()}
    return res


def _delta_stats(y_masked: np.ndarray, y_clean: np.ndarray) -> dict:
    d = np.abs(np.asarray(y_masked, dtype=np.float64) - np.asarray(y_clean, dtype=np.float64))
    q = np.percentile(d, [10.0, 50.0, 90.0])
    return {
        "min": float(d.min()), "p10": float(q[0]), "median": float(q[1]),
        "mean": float(d.mean()), "p90": float(q[2]), "max": float(d.max()),
        "frac_lt_1e-3": float(np.mean(d < 1.0e-3)),
        "frac_lt_0.01": float(np.mean(d < 0.01)),
    }


# --------------------------------------------------------------------------------------
# 输出
# --------------------------------------------------------------------------------------
CSV_FIELDS = ["position", "r", "l_shared_median", "l_miss_median", "n_changed_frames",
              "n_missing_frames_expected", "n_changed_vs_dataset_clean_view",
              "R_frame", "R_energy", "MAE", "Corr", "Acc3", "F1_macro",
              "d_pred_min", "d_pred_p10", "d_pred_median", "d_pred_mean",
              "d_pred_p90", "d_pred_max", "frac_d_pred_lt_1e-3", "frac_d_pred_lt_0.01",
              "d_logit_median", "w_text_mean", "w_audio_mean", "w_vision_mean",
              "n_a_zero_frames", "n_x_zero_frames", "a_zero_implies_x_zero", "a_q_disjoint",
              "mae_paired_mean_delta_err", "mae_paired_se", "mae_paired_t",
              "n_err_worse", "n_err_better", "n_err_tie",
              "safeguard", "n_all_modalities_missing", "raw_absmax", "determinism_identical"]


def _paired_mae(y_masked: np.ndarray, y_clean: np.ndarray, labels: np.ndarray) -> dict:
    """附注诊断（不改主协议）：逐样本绝对误差的成对差 ``|ŷ_m − y| − |ŷ_c − y|``。

    用于判断"MAE 非单调"是否只是逐样本误差正负抵消：给出成对均值、标准误、t 值与
    变差/变好/持平的样本数。
    """
    e_m = np.abs(np.asarray(y_masked, dtype=np.float64) - labels)
    e_c = np.abs(np.asarray(y_clean, dtype=np.float64) - labels)
    d = e_m - e_c
    n = int(d.size)
    se = float(np.std(d, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {
        "mean_delta_err": float(d.mean()),
        "se": se,
        "t": float(d.mean() / se) if se and np.isfinite(se) and se > 0 else float("nan"),
        "n_worse": int(np.count_nonzero(d > 0.0)),
        "n_better": int(np.count_nonzero(d < 0.0)),
        "n_tie": int(np.count_nonzero(d == 0.0)),
    }


def row_of(res: dict, det_identical: bool) -> dict:
    row = {
        "position": res["position"], "r": res["r"],
        "l_shared_median": res["l_shared_median"], "l_miss_median": res["l_miss_median"],
        "n_changed_frames": res["n_changed_frames"],
        "n_missing_frames_expected": res["n_missing_frames_expected"],
        "n_changed_vs_dataset_clean_view": res["n_changed_vs_dataset_clean_view"],
        "R_frame": res["R_frame"], "R_energy": res["R_energy"],
        "safeguard": res["safeguard"],
        "n_all_modalities_missing": res["n_all_modalities_missing"],
        "raw_absmax": res["raw_absmax"],
        "determinism_identical": bool(det_identical),
    }
    row.update({k: res["metrics"][k] for k in FOUR})
    row.update({f"d_pred_{k}": v for k, v in res["delta"].items()
                if not k.startswith("frac_")})
    row["frac_d_pred_lt_1e-3"] = res["delta"]["frac_lt_1e-3"]
    row["frac_d_pred_lt_0.01"] = res["delta"]["frac_lt_0.01"]
    row["d_logit_median"] = res["d_logit_median"]
    row["n_a_zero_frames"] = res["n_a_zero_frames"]
    row["n_x_zero_frames"] = res["n_x_zero_frames"]
    row["a_zero_implies_x_zero"] = bool(res["a_zero_implies_x_zero"])
    row["a_q_disjoint"] = bool(res["a_q_disjoint"])
    par = res["paired_mae"]
    row["mae_paired_mean_delta_err"] = par["mean_delta_err"]
    row["mae_paired_se"] = par["se"]
    row["mae_paired_t"] = par["t"]
    row["n_err_worse"] = par["n_worse"]
    row["n_err_better"] = par["n_better"]
    row["n_err_tie"] = par["n_tie"]
    for j, m in enumerate(MODALITIES):
        row[f"w_{m}_mean"] = float(np.mean(res["w"][:, j]))
    return row


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def print_main_table(rows: list[dict]) -> None:
    print("\n#### 主表：position = middle\n")
    print("| r | L_miss中位 | n_changed | R_frame | R_energy | MAE | Corr | Acc3 | F1_macro | "
          "Δpred中位 | Δpred均值 | frac(Δ<1e-3) | frac(Δ<0.01) | Δlogit中位 | w_text | w_audio | "
          "w_vision |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['r']} | {fmt(row['l_miss_median'], 1)} | {row['n_changed_frames']} | "
              f"{fmt(row['R_frame'], 6)} | {fmt(row['R_energy'], 6)} | {fmt(row['MAE'])} | "
              f"{fmt(row['Corr'])} | {fmt(row['Acc3'])} | {fmt(row['F1_macro'])} | "
              f"{fmt(row['d_pred_median'], 5)} | {fmt(row['d_pred_mean'], 5)} | "
              f"{fmt(row['frac_d_pred_lt_1e-3'], 4)} | {fmt(row['frac_d_pred_lt_0.01'], 4)} | "
              f"{fmt(row['d_logit_median'], 5)} | {fmt(row['w_text_mean'])} | "
              f"{fmt(row['w_audio_mean'])} | {fmt(row['w_vision_mean'])} |")


def print_delta_table(rows: list[dict]) -> None:
    print("\n#### Δ_pred 全分位（|ŷ_masked − ŷ_clean|，n=728，clean 参考 = middle/r=0）\n")
    print("| r | min | p10 | median | mean | p90 | max |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['r']} | {fmt(row['d_pred_min'], 6)} | {fmt(row['d_pred_p10'], 6)} | "
              f"{fmt(row['d_pred_median'], 6)} | {fmt(row['d_pred_mean'], 6)} | "
              f"{fmt(row['d_pred_p90'], 6)} | {fmt(row['d_pred_max'], 6)} |")


def print_masked_input_table(rows: list[dict]) -> None:
    print("\n#### 输入确实被改了（掩码生效证据）\n")
    print("| position | r | n_changed_frames | Σ3·L_miss | R_frame | R_energy | n(a=0) | n(X=0 帧) "
          "| a=0⇒X=0 | a∩q=∅ | safeguard | 三模态全缺失 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['position']} | {row['r']} | {row['n_changed_frames']} | "
              f"{row['n_missing_frames_expected']} | {fmt(row['R_frame'], 6)} | "
              f"{fmt(row['R_energy'], 6)} | {row['n_a_zero_frames']} | "
              f"{row['n_x_zero_frames']} | {row['a_zero_implies_x_zero']} | "
              f"{row['a_q_disjoint']} | {row['safeguard']} | "
              f"{row['n_all_modalities_missing']} |")


def print_paired_table(rows: list[dict]) -> None:
    print("\n#### 附注诊断：逐样本绝对误差的成对变化 "
          "（|ŷ_masked−y| − |ŷ_clean−y|；用于解释 MAE 是否只是正负抵消）\n")
    print("| r | mean Δerr | paired SE | paired t | n 变差 | n 变好 | n 持平 |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['r']} | {row['mae_paired_mean_delta_err']:.6f} | "
              f"{row['mae_paired_se']:.6f} | {row['mae_paired_t']:.3f} | "
              f"{row['n_err_worse']} | {row['n_err_better']} | {row['n_err_tie']} |")


# --------------------------------------------------------------------------------------
# "缺失规律"三组受控实验（--regularity-dir；协议与主 sweep 完全一致，只按组切分维度）
# --------------------------------------------------------------------------------------
REG_RS = (0.0, 0.1, 0.3, 0.5)          # 规律1：缺失率/时长（含 r=0 参照点）
REG_R_MAIN = 0.3                       # 规律2/3 固定缺失率
REG_POSITIONS = ("front", "middle", "back")   # 规律3：缺失位置
REG_CSV_FIELDS = ["group", "position", "r", "modalities", "l_shared_median", "l_miss_median",
                  "n_changed_frames", "n_missing_frames_expected", "R_frame", "R_energy",
                  "MAE", "Corr", "Acc3", "F1_macro",
                  "d_pred_median", "d_pred_mean",
                  "w_text_mean", "w_audio_mean", "w_vision_mean",
                  "safeguard", "n_all_modalities_missing", "determinism_identical"]


def _reg_row(group: str, position: str, r: float, mods: tuple, res: dict,
             delta: dict) -> dict:
    row = {"group": group, "position": position, "r": float(r),
           "modalities": "+".join(mods) if len(mods) > 1 else mods[0],
           "l_shared_median": res["l_shared_median"], "l_miss_median": res["l_miss_median"],
           "n_changed_frames": res["n_changed_frames"],
           "n_missing_frames_expected": res["n_missing_frames_expected"],
           "R_frame": round(res["R_frame"], 10), "R_energy": round(res["R_energy"], 10),
           "d_pred_median": delta["median"], "d_pred_mean": delta["mean"],
           "safeguard": res["safeguard"],
           "n_all_modalities_missing": res["n_all_modalities_missing"],
           "determinism_identical": bool(res.get("det_identical", True))}
    row.update({k: res["metrics"][k] for k in FOUR})
    for j, m in enumerate(MODALITIES):
        row[f"w_{m}_mean"] = round(float(np.mean(res["w"][:, j])), 10)
    return row


def _print_reg_table(title: str, rows: list[dict]) -> None:
    print(f"\n#### {title}\n")
    print("| position | r | 缺失模态 | L_miss中位 | n_changed | R_frame | R_energy | MAE | Corr | "
          "Acc3 | F1_macro | Δpred中位 | w_text | w_audio | w_vision |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['position']} | {row['r']:.1f} | {row['modalities']} | "
              f"{fmt(row['l_miss_median'], 1)} | {row['n_changed_frames']} | "
              f"{fmt(row['R_frame'], 6)} | {fmt(row['R_energy'], 6)} | {fmt(row['MAE'])} | "
              f"{fmt(row['Corr'])} | {fmt(row['Acc3'])} | {fmt(row['F1_macro'])} | "
              f"{fmt(row['d_pred_median'], 5)} | {fmt(row['w_text_mean'])} | "
              f"{fmt(row['w_audio_mean'])} | {fmt(row['w_vision_mean'])} |")


def run_regularity(one, *, out_dir: Path, split: str, n: int, seed: int, device: str,
                   ckpt_path: Path, ckpt: dict, mc: dict, cfg, det_records: list,
                   ckpt_dir: Path | None, ids: list | None = None) -> int:
    """三组"缺失规律"实验：率/时长、缺失模态类型、缺失位置（同一 checkpoint，不重训）。

    只写 ``out_dir/{rate.csv, modality.csv, position.csv, regularity.json, preds.csv}``；协议与主
    sweep 逐项一致（共享连续区间 ⊆ [0, L_shared)、每模态至少保留 50%、指标用 problem3 metrics）。
    每个 (position, r, 模态子集) 组合仍做双跑一致性断言（由 ``one`` 负责）。``preds.csv`` 为逐样本
    预测（含与 clean 参照的 Δ_pred），供错误案例分析与复核，不是新的评测口径。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== 缺失规律实验模式：checkpoint={ckpt_path} | split={split} | n={n} | "
          f"产物目录={out_dir} ===")

    ref, x_ref = one("middle", 0.0, x_ref=None, want_inputs=True)
    print(f"  [clean 参照 middle/r=0.00/三模态不遮] n_changed={ref['n_changed_frames']} | "
          f"MAE={ref['metrics']['MAE']:.4f} Corr={ref['metrics']['Corr']:.4f} "
          f"Acc3={ref['metrics']['Acc3']:.4f} F1={ref['metrics']['F1_macro']:.4f}")

    groups: dict[str, list[tuple]] = {
        "rate": [("middle", float(r), MODALITIES) for r in REG_RS],
        "modality": [("middle", float(REG_R_MAIN), (m,)) for m in MODALITIES],
        "position": [(p, float(REG_R_MAIN), MODALITIES) for p in REG_POSITIONS],
    }
    cache: dict[tuple, dict] = {("middle", 0.0, MODALITIES): ref}
    tables: dict[str, list[dict]] = {}
    for group, combos in groups.items():
        rows = []
        for (position, r, mods) in combos:
            key = (position, float(r), tuple(mods))
            if key not in cache:
                res, _ = one(position, float(r), x_ref=x_ref, q_mods=tuple(mods))
                cache[key] = res
                print(f"  [{group:8s} {position:6s} r={r:.2f} {key[2]}] "
                      f"n_changed={res['n_changed_frames']:6d} R_frame={res['R_frame']:.6f} "
                      f"| MAE={res['metrics']['MAE']:.4f} Corr={res['metrics']['Corr']:.4f} "
                      f"Acc3={res['metrics']['Acc3']:.4f} F1={res['metrics']['F1_macro']:.4f}")
            res = cache[key]
            delta = _delta_stats(res["pred_clip"], ref["pred_clip"])
            rows.append(_reg_row(group, position, float(r), tuple(mods), res, delta))
        tables[group] = rows
        with open(out_dir / f"{group}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=REG_CSV_FIELDS)
            w.writeheader()
            for row in rows:
                w.writerow({k: (round(v, 10) if isinstance(v, float) else v)
                            for k, v in row.items()})
        _print_reg_table(f"规律 {group}（rate=缺失率/时长，modality=缺失模态类型，"
                         f"position=缺失位置）", rows)

    # ---- 逐样本预测（含 Δ_pred vs clean 参照），供错误案例分析与复核 ------------------------
    ref_clip = ref["pred_clip"]
    pred_rows: list[dict] = []
    for key in sorted(cache, key=lambda k: (k[0], k[1], k[2])):
        res = cache[key]
        position, r, mods = key
        for i in range(n):
            pred_rows.append({
                "position": position, "r": float(r),
                "modalities": "+".join(mods) if len(mods) > 1 else mods[0],
                "id": str(ids[i]) if ids is not None else str(i),
                "pred_raw": round(float(res["pred_raw"][i]), 6),
                "pred_clip": round(float(res["pred_clip"][i]), 6),
                "cls_pred": int(np.argmax(res["logits"][i])),
                "safeguard": int(bool(res["safeguard_arr"][i])),
                "delta_pred_vs_clean": round(float(abs(res["pred_clip"][i] - ref_clip[i])), 6),
                "w_text": round(float(res["w"][i, 0]), 6),
                "w_audio": round(float(res["w"][i, 1]), 6),
                "w_vision": round(float(res["w"][i, 2]), 6),
            })
    with open(out_dir / "preds.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
        w.writeheader()
        w.writerows(pred_rows)
    print(f"  逐样本预测写出 {len(pred_rows)} 行 -> {out_dir / 'preds.csv'}")

    # ---- 自检与外校 ---------------------------------------------------------------------
    assert all(row["determinism_identical"] for rows in tables.values() for row in rows), \
        "确定性断言失败：同一组合两次计算的预测/指标不逐位一致"
    for group, combos in groups.items():
        for (position, r, mods) in combos:
            if float(r) == 0.0:
                continue
            res = cache[(position, float(r), tuple(mods))]
            if res["n_changed_frames"] <= 0:
                raise RuntimeError(f"{group}/{position}/r={r}/{mods} 的 n_changed_frames=0，"
                                   f"掩码未生效，结论不可信")
    l_shared = ref  # ref 内已含 l_shared_min / l_shared_median / l_shared_max / n_samples_l_shared_zero
    baseline_ref = None
    if ckpt_dir is not None and (ckpt_dir / f"{split}_metrics.json").exists():
        with open(ckpt_dir / f"{split}_metrics.json", encoding="utf-8") as fh:
            entry = json.load(fh).get(f"{split}/clean")
        if entry:
            baseline_ref = {k: round(float(entry[k]), 6) for k in FOUR}
    clean_metrics = {k: ref["metrics"][k] for k in FOUR}

    protocol = {
        "scope": "缺失规律三组受控实验（rate / modality / position）；受控扰动 = 同一样本重复测量",
        "rate": {"rs": list(REG_RS), "position": "middle",
                 "modalities": "text+audio+vision（三模态共享同一区间全遮）",
                 "note": "r=0 为参照点（clean 视图，X_ref 即模型输入视图）"},
        "modality": {"r": float(REG_R_MAIN), "position": "middle",
                     "modalities": list(MODALITIES),
                     "note": "每次只遮一个模态，其余两个模态完全干净；区间长度/位置协议不变，"
                             "故不同模态的 n_changed_frames 不同（各自 q 落在同一区间内）"},
        "position": {"r": float(REG_R_MAIN), "positions": list(REG_POSITIONS),
                     "modalities": "text+audio+vision（全遮）"},
        "L_shared": "min(L_text, L_audio, L_vision)；L_text = text_bert[:,1].sum()，"
                    "L_audio/L_vision = 最后一个非零位置 + 1（均为 clean 视图）",
        "L_miss": "0（r=0）或 min(L_shared, max(1, round(r·L_shared)))",
        "interval_start": "front→0；back→L_shared-L_miss；"
                          "middle→clip(round(L_shared/2 - L_miss/2), 0, L_shared-L_miss)",
        "q": "被选模态共享同一连续区间 [start, start+L_miss)，完全落在 [0, L_shared) 内"
             "（每模态至少保留 50%）",
        "a": "a_{m,t} = b_{m,t}·(1-q_{m,t})，b_{m,t} = 1[t<L_m]（逐模态）；"
             f"normalize_with_avail(use_modality_support={cfg.mask.use_modality_support})",
        "metrics": "problem3/src/metrics.py::compute_all（MAE/Corr/Acc3/F1_macro，"
                   "回归预测按评价口径 clip(-3,3)）",
        "delta_pred": "|ŷ_masked,i − ŷ_clean,i|（clean 参照 = middle/r=0，评价口径 clip(-3,3)）",
        "n_changed_frames": "Σ_{m 属于被遮模态,t} 1[X_ref ≠ X_masked]，X_ref = middle/r=0 的模型输入视图",
        "R_frame": "n_changed_frames / Σ_m L_m（全体样本逐模态支撑长度之和）",
        "R_energy": "Σ_{q=1}||X_clean||² / (Σ_{b=1}||X_clean||² + 1e-12)，显式规约求和",
        "determinism": "model.eval() + torch.no_grad()，同一 (position, r, 模态子集) 连算两次并要求"
                       "四项指标与预测数组逐位一致",
        "no_retraining": "F0v2 checkpoint 只读加载，未做任何梯度更新",
        "excluded": "不做 MixedLM / Holm 校正 / 多层 bootstrap（按任务要求）",
    }
    payload = {
        "mode": "regularity",
        "checkpoint": {"path": str(ckpt_path), "epoch": int(ckpt["epoch"]),
                       "s_val_masked": float(ckpt.get("s_val_masked", float("nan"))),
                       "model_config": {k: (list(v) if isinstance(v, tuple) else v)
                                        for k, v in mc.items()}},
        "split": split, "n_samples": int(n), "seed": int(seed), "device": str(device),
        "batch_size": int(cfg.train.batch_size),
        "normalize": {"use_modality_support": bool(cfg.mask.use_modality_support),
                      "standardize_text": bool(cfg.normalize.standardize_text),
                      "std_eps": float(cfg.normalize.std_eps)},
        "protocol": protocol,
        "l_shared_stats": {"min": int(l_shared["l_shared_min"]),
                           "median": float(l_shared["l_shared_median"]),
                           "max": int(l_shared["l_shared_max"]),
                           "n_l_shared_zero": int(l_shared["n_samples_l_shared_zero"])},
        "clean_reference": {"n_changed_frames": ref["n_changed_frames"],
                            "metrics": clean_metrics,
                            "existing_valid_clean_metrics": baseline_ref,
                            "delta_vs_existing": (
                                {k: clean_metrics[k] - baseline_ref[k] for k in FOUR}
                                if baseline_ref else None)},
        "determinism": {"all_identical": bool(all(d["identical"] for d in det_records)),
                        "n_combos": len(det_records),
                        "records": [{k: v for k, v in d.items() if k != "metrics_run1"} |
                                    {"metrics": d["metrics_run1"]} for d in det_records]},
        "tables": {group: rows for group, rows in tables.items()},
    }
    with open(out_dir / "regularity.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    print(f"\nL_shared：min={payload['l_shared_stats']['min']} "
          f"中位={payload['l_shared_stats']['median']} max={payload['l_shared_stats']['max']} | "
          f"L_shared=0 的样本 {payload['l_shared_stats']['n_l_shared_zero']} 条"
          f"（恒不可掩码，r>0 时其输入不变）")
    print(f"确定性：{len(det_records)} 个 (position, r, 模态子集) 组合双跑逐位一致 = "
          f"{payload['determinism']['all_identical']}")
    if baseline_ref:
        print(f"clean 参照四项指标 = { {k: round(v, 6) for k, v in clean_metrics.items()} }；"
              f"与 {ckpt_dir.name}/{split}_metrics.json 的 clean 之差 = "
              f"{ {k: round(v, 8) for k, v in payload['clean_reference']['delta_vs_existing'].items()} }")
    print(f"产物：{out_dir / 'rate.csv'} / {out_dir / 'modality.csv'} / "
          f"{out_dir / 'position.csv'} / {out_dir / 'regularity.json'}")
    return 0


# --------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Problem 2: controlled missing-rate sweep "
                                           "(frozen F0 checkpoint, no retraining)")
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--checkpoint", default=str(ROOT / "outputs" / "f0" / "checkpoints" / "best.pt"))
    p.add_argument("--split", default="valid")
    p.add_argument("--rs", default=",".join(str(x) for x in RS_DEFAULT))
    p.add_argument("--positions", default=",".join(POSITIONS_DEFAULT),
                   help="逗号分隔；第一个位置为主结果")
    p.add_argument("--out-dir", default=None, help="新目录，默认在 outputs/runs/ 下独立生成")
    p.add_argument("--modalities", default="all", choices=("all",) + tuple(MODALITIES),
                   help="区间内被置零的模态：all（默认，三模态全遮 = 原有行为）或单个模态名")
    p.add_argument("--regularity-dir", default=None,
                   help="给定时进入'缺失规律'三组实验模式：只写 DIR/{rate,modality,position}.csv "
                        "与 DIR/regularity.json（不写 mask_sweep.*，见模块 docstring）")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--skip-determinism", action="store_true",
                   help="跳过同一组合的第二次计算（默认做双跑一致性断言）")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (Path.cwd() / cfg_path) if cfg_path.exists() else (ROOT / cfg_path)
    os.chdir(ROOT)
    cfg = load_config(cfg_path.resolve())
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = (Path.cwd() / ckpt_path) if ckpt_path.exists() else (ROOT / ckpt_path)
    ckpt_path = ckpt_path.resolve()
    source_dir = ckpt_path.parent.parent

    rs = [float(x) for x in str(args.rs).split(",") if str(x).strip()]
    positions = [x.strip() for x in str(args.positions).split(",") if x.strip()]
    if 0.0 not in rs and not args.regularity_dir:
        raise ValueError("rs 必须包含 0.0（clean 参考点，Δ_pred 的基线）")
    q_modalities = MODALITIES if str(args.modalities) == "all" else (str(args.modalities),)
    target = args.regularity_dir or args.out_dir
    if target:
        out_dir = ROOT / target
        out_dir.mkdir(parents=True, exist_ok=False)
    else:
        out_dir = new_run(ROOT / "outputs", source_dir.name, f"sweep_{args.split}", ckpt_path, cfg)
    reg_dir = out_dir if args.regularity_dir else None

    set_seed(cfg.seed)
    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(args.batch_size or cfg.train.batch_size)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = dict(ckpt["model_config"])
    mc["modalities"] = tuple(mc.get("modalities", MODALITIES))
    model_cfg = MRNetConfig(**mc)
    model = MRNet(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"checkpoint={ckpt_path} (epoch {ckpt['epoch']}, "
          f"S_val^masked={ckpt.get('s_val_masked', float('nan')):.5f})")
    print(f"device={device} | split={args.split} | d={model_cfg.d_model} enc={model_cfg.enc_layers} "
          f"cross={model_cfg.cross_layers} fusion_query={model_cfg.use_fusion_query} "
          f"use_cross={model_cfg.use_cross} | batch={batch_size}")
    print(f"use_modality_support={cfg.mask.use_modality_support} | "
          f"standardize_text={cfg.normalize.standardize_text} | "
          f"rs={rs} | positions={positions}")

    stats = build_train_stats(cfg.data.pkl_path, cfg.data.stats_split, cfg.normalize.std_eps)
    split_data = load_pkl_cached(cfg.data.pkl_path, splits=(args.split,))[args.split]
    labels = np.asarray(split_data["regression_labels"], dtype=np.float64)
    cls_labels = np.asarray(split_data["classification_labels"], dtype=np.int64)
    n = int(len(split_data["id"]))
    print(f"{args.split}: n={n} | stats split={cfg.data.stats_split} "
          f"(audio 帧 {stats['audio']['n_frames']} / vision 帧 {stats['vision']['n_frames']})")

    kw = dict(use_modality_support=bool(cfg.mask.use_modality_support),
              standardize_text=bool(cfg.normalize.standardize_text),
              std_eps=float(cfg.normalize.std_eps))

    results: dict[tuple[str, float], dict] = {}
    det_records: list[dict] = []

    def one(position: str, r: float, *, x_ref, want_inputs: bool = False,
            q_mods: tuple | None = None) -> tuple[dict, dict | None]:
        mods_ = q_modalities if q_mods is None else tuple(q_mods)
        res = run_combo(model, split_data, stats, labels, cls_labels, position, r,
                        device, batch_size, n, x_ref=x_ref, return_inputs=want_inputs,
                        q_modalities=mods_, **kw)
        x_in = res.pop("x_input", None)
        identical = True
        if not args.skip_determinism:
            res2 = run_combo(model, split_data, stats, labels, cls_labels, position, r,
                             device, batch_size, n, x_ref=x_ref, q_modalities=mods_, **kw)
            identical = bool(
                np.array_equal(res["pred_clip"], res2["pred_clip"])
                and np.array_equal(res["pred_raw"], res2["pred_raw"])
                and np.array_equal(res["logits"], res2["logits"])
                and np.array_equal(res["w"], res2["w"])
                and all(res["metrics"][k] == res2["metrics"][k] for k in FOUR))
            rec = {
                "position": position, "r": r, "modalities": list(mods_), "identical": identical,
                "metrics_run1": {k: res["metrics"][k] for k in FOUR},
                "metrics_run2": {k: res2["metrics"][k] for k in FOUR},
                "max_abs_pred_diff": float(np.max(np.abs(res["pred_raw"] - res2["pred_raw"]))),
                "max_abs_logit_diff": float(np.max(np.abs(res["logits"] - res2["logits"]))),
                "max_abs_w_diff": float(np.max(np.abs(res["w"] - res2["w"]))),
            }
            det_records.append(rec)
            if not identical:
                print(f"[FATAL] 双跑不一致：position={position} r={r} "
                      f"modalities={mods_} "
                      f"run1={rec['metrics_run1']} run2={rec['metrics_run2']}", file=sys.stderr)
                raise AssertionError("确定性断言失败：同一 (position, r) 两次计算四项指标不逐位一致")
        res["det_identical"] = identical
        return res, x_in

    # ---- "缺失规律"三组实验模式（只写 regularity 目录，不改默认行为的产物）------------------
    if reg_dir is not None:
        ckpt_dir = ckpt_path.parent.parent if ckpt_path.parent.name == "checkpoints" else None
        return run_regularity(one, out_dir=reg_dir, split=str(args.split), n=n,
                              seed=int(cfg.seed), device=str(device), ckpt_path=ckpt_path,
                              ckpt=ckpt, mc=mc, cfg=cfg, det_records=det_records,
                              ckpt_dir=ckpt_dir, ids=list(split_data["id"]))

    # ---- 先跑 r=0 参考（得到 X_ref = clean 模型输入视图，后续 n_changed 都以它为基准）-------
    ref_key = (positions[0], 0.0)
    ref, x_ref = one(positions[0], 0.0, x_ref=None, want_inputs=True)
    results[ref_key] = ref
    print(f"  [{positions[0]:6s} r=0.00] n_changed=0 R_frame=0.000000 R_energy=0.000000 | "
          f"MAE={ref['metrics']['MAE']:.4f} Corr={ref['metrics']['Corr']:.4f} "
          f"Acc3={ref['metrics']['Acc3']:.4f} F1={ref['metrics']['F1_macro']:.4f}")

    for position in positions:
        for r in rs:
            if (position, r) == ref_key:
                continue
            res, _ = one(position, r, x_ref=x_ref)
            results[(position, r)] = res
            print(f"  [{position:6s} r={r:.2f}] n_changed={res['n_changed_frames']:6d} "
                  f"R_frame={res['R_frame']:.6f} R_energy={res['R_energy']:.6f} | "
                  f"MAE={res['metrics']['MAE']:.4f} Corr={res['metrics']['Corr']:.4f} "
                  f"Acc3={res['metrics']['Acc3']:.4f} F1={res['metrics']['F1_macro']:.4f}")

    # ---- Δ_pred / Δlogit（逐样本，基准 = ref）------------------------------------------
    rows: list[dict] = []
    for position in positions:
        for r in rs:
            res = results[(position, r)]
            res["delta"] = _delta_stats(res["pred_clip"], ref["pred_clip"])
            res["d_logit_median"] = float(np.median(
                np.max(np.abs(res["logits"] - ref["logits"]), axis=1)))
            res["paired_mae"] = _paired_mae(res["pred_clip"], ref["pred_clip"], labels)
            rows.append(row_of(res, res["det_identical"]))

    # ---- 自检 ---------------------------------------------------------------------------
    # (1) r=0 各位置输入一致（n_changed 相对 ref 必须为 0）+ 与既有 clean 评测对齐
    r0_rows = [row for row in rows if row["r"] == 0.0]
    r0_zero_changed = all(row["n_changed_frames"] == 0 for row in r0_rows)
    support_gate_offset = int(ref["n_changed_vs_dataset_clean_view"])
    identity_ok = all(
        results[k]["n_changed_vs_dataset_clean_view"]
        == results[k]["n_changed_frames"] + support_gate_offset for k in results)
    baseline_path = source_dir / f"{args.split}_metrics.json"
    baseline_ref = None
    if baseline_path.exists():
        with open(baseline_path, encoding="utf-8") as fh:
            base = json.load(fh)
        entry = base.get(f"{args.split}/clean")
        if entry:
            baseline_ref = {k: float(entry[k]) for k in FOUR}
    clean_metrics = {k: ref["metrics"][k] for k in FOUR}
    expected_hit = {f"{k[0]}|r={k[1]}": bool(results[k]["n_changed_frames"]
                                              == results[k]["n_missing_frames_expected"])
                    for k in results}

    protocol = {
        "r_values": rs,
        "positions": positions,
        "main_position": positions[0],
        "L_shared": "min(L_text, L_audio, L_vision)；L_text = text_bert[:,1].sum()，"
                    "L_audio/L_vision = 最后一个非零位置 + 1（均为 clean 视图）",
        "L_miss": "0（r=0）或 min(L_shared, max(1, round(r·L_shared)))",
        "interval_start": "front→0；back→L_shared-L_miss；"
                          "middle→clip(round(L_shared/2 - L_miss/2), 0, L_shared-L_miss)",
        "q": "三模态共享同一连续区间 [start, start+L_miss)，完全落在 [0, L_shared) 内",
        "a": "a_{m,t} = b_{m,t}·(1-q_{m,t})，b_{m,t} = 1[t<L_m]（逐模态）；"
             f"normalize_with_avail(use_modality_support={cfg.mask.use_modality_support})",
        "n_changed_frames": "Σ_{m,t} 1[X_ref ≠ X_masked]，X_ref = r=0 的模型输入视图"
                            "（a=b 逐模态门控），全体样本合计",
        "n_changed_vs_dataset_clean_view": "Σ_{m,t} 1[x_clean ≠ X_masked]（附注口径；"
                                           "x_clean 按全局 b=1[t<L_hat] 门控，"
                                           "比模型输入多保留 [L_m,L_hat) 的支撑尾部）",
        "R_frame": "n_changed_frames / Σ_m L_m（全体样本逐模态支撑长度之和）",
        "R_energy": "Σ_{q=1}||X_clean||² / (Σ_{b=1}||X_clean||² + 1e-12)，"
                    "b 为逐模态支撑 b_{m,t}=1[t<L_m]，显式规约求和",
        "delta_pred": f"|ŷ_masked,i − ŷ_clean,i|（评价口径 clip(-3,3)，clean 参考 = "
                      f"{positions[0]} 位置 r=0）",
        "delta_logit": "逐样本 max_c |logits_masked − logits_clean| 的中位数",
        "metrics": "problem3/src/metrics.py::compute_all（MAE/Corr/Acc3/F1_macro）",
        "determinism": "model.eval() + torch.no_grad()，同一 (position, r) 连算两次并要求"
                       "四项指标与预测数组逐位一致",
        "no_retraining": "checkpoint 只读加载，未做任何梯度更新",
    }
    payload = {
        "checkpoint": {"path": str(ckpt_path), "epoch": int(ckpt["epoch"]),
                       "s_val_masked": float(ckpt.get("s_val_masked", float("nan"))),
                       "model_config": {k: (list(v) if isinstance(v, tuple) else v)
                                        for k, v in mc.items()}},
        "split": args.split, "n_samples": n, "seed": int(cfg.seed),
        "device": str(device),
        "protocol": protocol,
        "clean_reference_metrics": clean_metrics,
        "existing_valid_clean_metrics": baseline_ref,
        "clean_metrics_delta_vs_existing": (
            {k: clean_metrics[k] - baseline_ref[k] for k in FOUR} if baseline_ref else None),
        "self_checks": {
            "r0_positions_bitwise_identical": bool(r0_zero_changed),
            "support_gate_offset_frames": support_gate_offset,
            "clean_view_identity_holds": bool(identity_ok),
            "n_changed_equals_expected": expected_hit,
        },
        "determinism": {"all_identical": bool(all(d["identical"] for d in det_records)),
                        "n_combos": len(det_records), "records": det_records},
        "l_shared_stats": {
            "min": int(ref["l_shared_min"]), "median": float(ref["l_shared_median"]),
            "n_l_shared_zero": int(ref["n_samples_l_shared_zero"])},
        "rows": rows,
    }

    with open(out_dir / "mask_sweep.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: (round(v, 10) if isinstance(v, float) else v)
                        for k, v in row.items()})
    with open(out_dir / "mask_sweep.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    # ---- 终端 Markdown 表 ---------------------------------------------------------------
    main_rows = [row for row in rows if row["position"] == positions[0]]
    print_main_table(main_rows)
    print_delta_table(main_rows)
    print_paired_table(main_rows)
    print_masked_input_table([row for row in rows if row["position"] == positions[0]])
    for position in positions[1:]:
        print(f"\n#### 附录：position = {position}\n")
        print("| r | L_miss中位 | n_changed | R_frame | R_energy | MAE | Corr | Acc3 | F1_macro | "
              "Δpred中位 | Δpred均值 | frac(Δ<1e-3) | frac(Δ<0.01) | Δlogit中位 |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for row in rows:
            if row["position"] != position:
                continue
            print(f"| {row['r']} | {fmt(row['l_miss_median'], 1)} | {row['n_changed_frames']} | "
                  f"{fmt(row['R_frame'], 6)} | {fmt(row['R_energy'], 6)} | {fmt(row['MAE'])} | "
                  f"{fmt(row['Corr'])} | {fmt(row['Acc3'])} | {fmt(row['F1_macro'])} | "
                  f"{fmt(row['d_pred_median'], 5)} | {fmt(row['d_pred_mean'], 5)} | "
                  f"{fmt(row['frac_d_pred_lt_1e-3'], 4)} | {fmt(row['frac_d_pred_lt_0.01'], 4)} | "
                  f"{fmt(row['d_logit_median'], 5)} |")
        print_masked_input_table([row for row in rows if row["position"] == position])

    print(f"\n确定性：{len(det_records)} 个 (position, r) 组合双跑逐位一致 = "
          f"{payload['determinism']['all_identical']}；r=0 各位置 n_changed 全为 0 = "
          f"{r0_zero_changed}")
    print(f"支撑门控固定偏移 n_support_gate_frames = {support_gate_offset}（与 r 无关）；"
          f"恒等式 n_changed_vs_clean_view == n_changed + offset 全部成立 = {identity_ok}")
    if baseline_ref:
        print(f"r=0（clean 参考）四项指标 = { {k: round(v, 6) for k, v in clean_metrics.items()} }；"
              f"与既有 {baseline_path.name} 的 valid/clean 之差 = "
              f"{ {k: round(v, 8) for k, v in payload['clean_metrics_delta_vs_existing'].items()} }")
    print(f"产物：{out_dir / 'mask_sweep.csv'} / {out_dir / 'mask_sweep.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
