"""问题二 阶段1：唯一预处理入口 + 三类数据集（在线掩码训练/静态掩码 benchmark/附件3 推理）。

预处理顺序（红线，方案设计.md §4.1；train/valid/test/附件3 **共用同一函数**）：

```text
raw feature
  ↓ (1) 由 clean 视图算 L_hat = max(L_text, L_audio_last, L_vision_last) → b_t = 1[t < L_hat]
        （附件3 无 clean 视图：用观测输入代入同一函数，结果记为估计 b_hat）
  ↓ (2) 由 train split 的「clean 有效帧」估计逐模态逐维 μ_m, σ_m（见 estimate_stats，函数外预计算）
  ↓ (3) 仅对 b=1 的位置做 z-score（text 不标准化）
  ↓ (4) 把 b=0 位置强制置 0
  ↓ (5) 掩码视图再把 a=0 位置（= q_eff，含人工遮蔽与模态自然不可用）强制置 0 → masked_x
```

禁止任何位置"先标准化再零检测"：标准化会把缺失帧的 ``0`` 变成 ``-μ/σ ≠ 0``，之后零检测会把
全部缺失帧判为有效，缺失感知设计整体失效。因此本模块把 L_hat/零游程推断全部放在标准化之前。

模态顺序固定 ``[text, audio, vision]``；三模态维度不同（768/74/35），故张量一律以
``dict`` 按模态名给出（键固定为 ``text/audio/vision``），时序维统一前置于各模态数组首位，
即 ``(T, d_m)``；掩码为 ``b (T,)``、``a/q/q_eff/support (3, T)``。

返回的数组均为 numpy（float32/bool），**不依赖 torch**；训练时的 batch 组装请用
``collate_missing``（``meta`` 为不定长 dict，torch 的 ``default_collate`` 会报错）。
"""
from __future__ import annotations

import csv
import pickle
from pathlib import Path

import numpy as np

from .masks import (MODALITIES, T_DEFAULT, MaskConfig, a_mask_from_q, attention_length,
                    b_mask, infer_q_hat, l_hat_from_arrays, last_nonzero_length, modality_lengths,
                    modality_support, q_effective, sample_online_mask)

__all__ = [
    "load_pkl_cached", "clear_pkl_cache", "estimate_stats", "build_train_stats",
    "normalize_with_avail", "load_static_records", "q_from_record", "collate_missing",
    "verify_static_consistency", "MissingDataset", "StaticBenchmarkDataset",
    "StaticBenchmarkDatasetWithClean", "Attachment3Dataset", "MODALITIES",
]

_PKL_CACHE: dict[tuple, dict] = {}
_STATS_CACHE: dict[tuple, dict] = {}


# --------------------------------------------------------------------------------------
# 数据加载（进程内单例缓存）
# --------------------------------------------------------------------------------------
def load_pkl_cached(path: str | Path, splits: tuple | list | None = None) -> dict:
    """``pickle.load`` 单例缓存；``splits`` 非空时只保留这些顶层划分并释放其余划分的内存。

    948 MB 的 ``aligned_50.pkl`` 每进程只加载一次（约 1-2 s）；同一路径不同 ``splits``
    组合各自缓存一份，避免整文件常驻内存。
    """
    key = (str(Path(path).resolve()), tuple(splits) if splits else None)
    if key not in _PKL_CACHE:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        if splits:
            keep = set(splits)
            data = {k: v for k, v in data.items() if k in keep}
            missing = keep - set(data)
            if missing:
                raise KeyError(f"{path} 中不存在划分 {sorted(missing)}")
        _PKL_CACHE[key] = data
    return _PKL_CACHE[key]


def clear_pkl_cache() -> None:
    """释放进程内缓存（测试或内存紧张时使用）。"""
    _PKL_CACHE.clear()
    _STATS_CACHE.clear()


# --------------------------------------------------------------------------------------
# 统计量估计（step 2）
# --------------------------------------------------------------------------------------
def estimate_stats(split: dict, *, std_eps: float = 1.0e-6, chunk: int = 512) -> dict:
    """用 split 中**各模态自身 clean 支持区间内**的帧估计逐模态逐维 ``μ_m, σ_m``。

    - 支持区间：``t < L_x_last``（最后一个非零位置 + 1）。尾部零填充不属于"有效帧"，
      若把它们计入会把 ``μ`` 拉向 0（音频位置 0 的伪影零帧同理被排除）；
    - 全程显式规约（``np.sum(x * x, dtype=np.float64)``），不用 ``x @ y`` / ``einsum``
      大阵路径（BLAS 崩溃红线）；按 ``chunk`` 分块以限制临时内存；
    - 返回 ``{"audio": {"mean","std","n_frames"}, "vision": {...}, "std_eps": float}``
      （text 不参与标准化，故不估计）。``σ`` 下限为 ``std_eps``，避免除零。
    """
    stats: dict = {"std_eps": float(std_eps), "frames": "clean support (t < last_nonzero+1)"}
    for name in ("audio", "vision"):
        arr = np.asarray(split[name])
        if arr.ndim != 3:
            raise ValueError(f"{name} 应为 (N,T,d)，实际 {arr.shape}")
        n_samples, t_len, dim = arr.shape
        lengths = last_nonzero_length(arr)                     # (N,)
        sum_x = np.zeros(dim, dtype=np.float64)
        sum_x2 = np.zeros(dim, dtype=np.float64)
        n_frames = 0
        for start in range(0, n_samples, int(chunk)):
            stop = min(n_samples, start + int(chunk))
            block = arr[start:stop]
            sel = np.arange(t_len)[None, :] < lengths[start:stop, None]     # (b,T)
            x = block * sel[..., None]                                       # 逐元素掩码，非 BLAS
            sum_x += np.sum(x, axis=(0, 1), dtype=np.float64)
            sum_x2 += np.sum(x * x, axis=(0, 1), dtype=np.float64)
            n_frames += int(np.sum(sel))
        if n_frames == 0:
            raise ValueError(f"{name} 没有任何有效帧，无法估计统计量")
        mean = sum_x / n_frames
        var = np.maximum(sum_x2 / n_frames - mean * mean, 0.0)
        stats[name] = {
            "mean": mean.astype(np.float64),
            "std": np.maximum(np.sqrt(var), float(std_eps)).astype(np.float64),
            "n_frames": int(n_frames),
        }
    return stats


def build_train_stats(pkl_path: str | Path, split: str = "train",
                      std_eps: float = 1.0e-6) -> dict:
    """``load_pkl_cached`` + ``estimate_stats`` 的进程内缓存包装（阶段1 不落盘任何缓存文件）。"""
    key = (str(Path(pkl_path).resolve()), str(split), float(std_eps))
    if key not in _STATS_CACHE:
        _STATS_CACHE[key] = estimate_stats(load_pkl_cached(pkl_path, splits=(split,))[split],
                                           std_eps=std_eps)
    return _STATS_CACHE[key]


# --------------------------------------------------------------------------------------
# 唯一预处理入口（step 1-5）
# --------------------------------------------------------------------------------------
def normalize_with_avail(text: np.ndarray | None, audio: np.ndarray, vision: np.ndarray,
                         text_bert: np.ndarray, stats: dict, *,
                         q: np.ndarray | None = None, l_hat: int | None = None,
                         l_min: int | None = None, use_modality_support: bool = True,
                         standardize_text: bool = False, std_eps: float | None = None,
                         emit_clean: bool = True,
                         support_lengths: tuple | None = None) -> dict:
    """唯一入口：按 step 1→5 处理**单样本**的三模态特征。train/valid/test/附件3 共用。

    参数
    ----
    text ``(T,768)``：raw 文本特征；附件3 **没有** 768 维 text 特征，传 ``None``
        （此时 ``x["text"]`` / ``x_clean["text"]`` 为 ``None``，文本可用性仍由 ``text_bert``
        的 attention_mask 给出，供下游走冻结 BERT 路线 B）。
    audio ``(T,74)``、vision ``(T,35)``：raw 特征（float32/float64 均可）。
        train/valid 传 clean 视图；静态掩码 benchmark 传静态掩码副本；附件3 传观测输入。
    text_bert ``(3,T)``：``[input_ids, attention_mask, token_type_ids]``（int64/float32 均可）。
    stats：``estimate_stats`` 的输出（只有 audio/vision 的 ``mean/std``）。
    q ``(3,T) bool``：**人工遮蔽真值**（train/valid = 在线增广返回；静态 benchmark = records.csv
        重建）。与 ``l_min`` 互斥。
    l_min：推理期零游程推断阈值（附件3 用，默认配置为 2）。给定时本函数在**标准化之前**对
        raw audio/vision 做零游程检测得到 ``q_hat``（text 侧仍由 attention_mask 决定）。
    l_hat：显式指定基础有效掩码的支撑长度。train/valid 由调用方用 clean 视图先算一次
        （在线掩码采样需要它），传进来可避免重复计算；静态 benchmark 也必须用 clean 视图算；
        附件3 不传 → 由观测输入估计（``l_hat_estimated == l_hat``）。
    use_modality_support：是否把"模态自身支持区间之外、但仍在 b 内"的位置视为不可用
        （默认 True，见 masks.py 模块 docstring）。False 即退回严格冻结公式 ``a = b & ~q``。
    standardize_text：text 是否标准化（默认 False，与 problem3 规范一致）。
    emit_clean：是否额外返回 clean 视图（``x_clean``）。静态 benchmark / 推理不需要，可关闭。
    support_lengths ``(l_text, l_audio, l_vision)``：各模态 **clean 视图**的真实支撑长度。
        不传时按输入视图估计（text 取 attention_mask，音/视取最后一个非零位置）。**静态掩码
        benchmark 必须传**：掩码可能把某模态的支撑整段抹掉（实测训练集样本 1 的 vision 被掩码
        后全零），若从掩码视图估计会把 ``support``/``L_hat`` 低估，使 a 被错误截断。
        附件3 无 clean 视图，不传（估计量即为本问题的不可辨识部分，见实验报告）。

    返回（dict，键固定）
    ----
    ``x``          模型输入视图：``{m: (T,d_m) float32}``，``a=0`` 位置严格为 ``0.0``；
    ``x_clean``    clean 视图（``emit_clean=False`` 时为 ``None``）：``b=0`` 位置严格为 ``0.0``，
                   不含人工遮蔽；
    ``b`` ``(T,) bool``、``a`` ``(3,T) bool``、``support`` ``(3,T) bool``；
    ``q``          人工遮蔽真值（无 q 输入时为 ``None``）；
    ``q_hat``      推理期零游程推断结果（非推理模式为 ``None``）；
    ``q_eff``      ``q | (b & ~support)``，满足 ``a = b & ~q_eff`` 恒等；
    ``l_hat`` ``l_hat_estimated`` ``l_hat_source`` ``l_text`` ``l_audio`` ``l_vision`` ``t_len``。
    """
    text = None if text is None else np.asarray(text, dtype=np.float32)
    audio = np.asarray(audio, dtype=np.float64)
    vision = np.asarray(vision, dtype=np.float64)
    text_bert = np.asarray(text_bert)
    t_len = int(audio.shape[0])
    if vision.shape[0] != t_len or (text is not None and text.shape[0] != t_len):
        raise ValueError(f"三模态时序长度不一致：text={None if text is None else text.shape}, "
                         f"audio={audio.shape}, vision={vision.shape}")
    if text_bert.shape != (len(MODALITIES), t_len):
        raise ValueError(f"text_bert 应为 (3,{t_len})，实际 {text_bert.shape}")
    if q is not None and l_min is not None:
        raise ValueError("q 与 l_min 互斥：训练/静态掩码用已知 q，附件3 用零游程推断")
    if std_eps is None:
        std_eps = float(stats.get("std_eps", 1.0e-6))

    # ---- step (1)：clean/观测视图 → L_hat、b、模态支持区间 --------------------------------
    l_text = int(attention_length(text_bert[None, ...])[0])
    l_audio = int(last_nonzero_length(audio)[0])
    l_vision = int(last_nonzero_length(vision)[0])
    if support_lengths is not None:
        # 调用方给出 clean 视图的支撑长度（必须同源同视图，避免掩码把支撑抹掉后低估）
        l_text, l_audio, l_vision = (int(x) for x in support_lengths)
    l_hat_estimated = max(l_text, l_audio, l_vision)
    if l_hat is None:
        l_hat = l_hat_estimated
        l_hat_source = "estimated_from_input_view"
    else:
        l_hat = int(l_hat)
        l_hat_source = "provided_by_caller"
    b = b_mask(l_hat, t_len)
    support = modality_support(l_text, l_audio, l_vision, t_len)

    # 推理期缺失推断：必须在标准化之前做（标准化后 0 会变成 -μ/σ）
    q_hat = None
    if q is None and l_min is not None:
        q_hat = infer_q_hat(audio, vision, b, support, int(l_min))
        q_used = q_hat
    else:
        q_used = np.zeros((len(MODALITIES), t_len), dtype=bool) if q is None \
            else np.asarray(q, dtype=bool)
        if q_used.shape != (len(MODALITIES), t_len):
            raise ValueError(f"q 应为 (3,{t_len})，实际 {q_used.shape}")
    q_eff = q_effective(q_used, b, support if use_modality_support else None)
    a = a_mask_from_q(b, q_used, support if use_modality_support else None)

    # ---- step (2)(3)：仅 audio/vision 用 train clean 有效帧统计量做 z-score -----------------
    raw_map = {"text": text if text is None else np.asarray(text, dtype=np.float32),
               "audio": audio, "vision": vision}
    if text is None:
        MODALITY_FEATURES: tuple = ("audio", "vision")     # 附件3 无 768 维 text 特征
    else:
        MODALITY_FEATURES = MODALITIES
    z: dict[str, np.ndarray] = {}
    for name in MODALITY_FEATURES:
        raw = raw_map[name]
        if name == "text" and not standardize_text:
            z[name] = raw.astype(np.float32)                     # astype 必然拷贝，不改调用方数组
        else:
            mean = np.asarray(stats[name]["mean"], dtype=np.float64)
            std = np.maximum(np.asarray(stats[name]["std"], dtype=np.float64), float(std_eps))
            z[name] = ((raw - mean) / std).astype(np.float32)

    # ---- step (4)：b=0（padding）强制置 0 -------------------------------------------------
    for name in MODALITY_FEATURES:
        z[name][~b] = 0.0
    x_clean = {name: z[name].copy() for name in MODALITY_FEATURES} if emit_clean else None

    # ---- step (5)：掩码视图把 a=0 位置强制置 0 --------------------------------------------
    x = {}
    for i, name in enumerate(MODALITIES):
        if name not in z:
            continue
        arr = z[name].copy()
        arr[~a[i]] = 0.0
        x[name] = arr

    return {
        "x": x,
        "x_clean": x_clean,
        "b": b,
        "a": a,
        "support": support,
        "q": None if q is None else np.asarray(q, dtype=bool).copy(),
        "q_hat": q_hat,
        "q_eff": q_eff,
        "l_hat": int(l_hat),
        "l_hat_estimated": int(l_hat_estimated),
        "l_hat_source": l_hat_source,
        "l_text": l_text,
        "l_audio": l_audio,
        "l_vision": l_vision,
        "t_len": t_len,
    }


# --------------------------------------------------------------------------------------
# 静态掩码 benchmark：records.csv ⇄ pkl 一致性
# --------------------------------------------------------------------------------------
def load_static_records(csv_path: str | Path) -> dict[tuple[str, int], dict]:
    """读 ``static_shared_mask_records.csv`` -> ``{(split, sample_index): row}``。

    ``missing_modalities`` 解析为按 MODALITIES 顺序的 tuple；``start``/``end_exclusive`` 为 int。
    """
    out: dict[tuple[str, int], dict] = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            mods = tuple(m for m in MODALITIES
                         if m in str(row["missing_modalities"]).split("+"))
            rec = {
                "split": str(row["split"]),
                "sample_index": int(row["sample_index"]),
                "id": str(row["id"]),
                "valid_len": int(row["valid_len"]),
                "modalities": mods,
                "K": int(row["num_missing_modalities"]),
                "start": int(row["start"]),
                "end_exclusive": int(row["end_exclusive"]),
                "missing_len": int(row["missing_len"]),
                "missing_rate": float(row["missing_rate"]),
                "position_category": str(row["position_category"]),
            }
            key = (rec["split"], rec["sample_index"])
            if key in out:
                raise ValueError(f"records.csv 中重复记录 {key}")
            out[key] = rec
    return out


def q_from_record(rec: dict, t_len: int = T_DEFAULT) -> np.ndarray:
    """由一条 records.csv 记录重建 ``q (3,T) bool``（选中的模态在 ``[start, end_exclusive)`` 置 True）。"""
    q = np.zeros((len(MODALITIES), int(t_len)), dtype=bool)
    for m in rec["modalities"]:
        q[MODALITIES.index(m), int(rec["start"]):int(rec["end_exclusive"])] = True
    return q


def collate_missing(batch: list[dict]) -> dict:
    """Dataset 返回 dict 的 batch 组装（numpy，不依赖 torch）。

    ``masked_x``/``clean_x``/``lengths`` 等嵌套 dict 逐键 ``np.stack``；``meta`` 与
    ``id``/``split`` 这类不定长对象保留为 list（torch 的 default_collate 会在 ``meta``
    上因键集/长度不一致报错，故训练时请显式传 ``collate_fn=collate_missing``）。
    """
    keep_list = ("meta", "id", "split")
    out: dict = {}
    for key in batch[0]:
        vals = [item[key] for item in batch]
        if key in keep_list:
            out[key] = vals
        elif isinstance(vals[0], dict):
            out[key] = {k: (np.stack([v[k] for v in vals]) if isinstance(vals[0][k], np.ndarray)
                            else [v[k] for v in vals])
                        for k in vals[0]}
        elif isinstance(vals[0], (np.ndarray, np.generic)):
            out[key] = np.stack(vals)
        else:
            out[key] = vals
    return out


def verify_static_consistency(clean_split: dict, masked_split: dict, records,
                              max_examples: int = 3) -> list[str]:
    """断言 records.csv 重建的 ``q`` 与静态掩码 pkl 中的实际零区间一致。

    逐样本逐模态检查（与 ``prepare_data.py`` 的自动质检同口径）：
      - 选中模态：``masked[start:end]`` 全为 0，且 ``masked`` 与 ``clean`` 的差异**只**出现在
        ``[start, end)`` 之内（区间外必须逐元素相等）；
      - 未选模态：``masked`` 与 ``clean`` 完全相同。
    返回反例描述列表（最多 ``max_examples`` 条，空列表表示全部通过）。
    """
    examples: list[str] = []
    for rec in records:
        i = int(rec["sample_index"])
        s, e = int(rec["start"]), int(rec["end_exclusive"])
        for name in MODALITIES:
            masked = np.asarray(masked_split[name])[i]
            clean = np.asarray(clean_split[name])[i]
            if masked.shape != clean.shape:
                examples.append(f"sample {i} {name}: 形状不一致 {masked.shape} vs {clean.shape}")
                continue
            diff = np.any(masked != clean, axis=-1) if masked.ndim > 1 else (masked != clean)
            if name in rec["modalities"]:
                if not bool(np.all(masked[s:e] == 0)):
                    examples.append(f"sample {i} {name}: 选中模态区间 [{s},{e}) 未完全置零")
                elif bool(diff[:s].any()) or bool(diff[e:].any()):
                    bad = np.flatnonzero(diff)
                    outside = bad[(bad < s) | (bad >= e)]
                    examples.append(f"sample {i} {name}: 零区间与 records 不一致，"
                                    f"区间 [{s},{e}) 之外仍有 {len(outside)} 个位置被改动"
                                    f"（前几个位置 {outside[:5].tolist()}）")
            elif bool(diff.any()):
                idxs = np.flatnonzero(diff)
                examples.append(f"sample {i} {name}: 未选模态被改动 "
                                f"({len(idxs)} 个位置，前几个 {idxs[:5].tolist()})")
            if len(examples) >= max_examples:
                return examples
    return examples


# --------------------------------------------------------------------------------------
# 数据集
# --------------------------------------------------------------------------------------
class MissingDataset:
    """train/valid：clean 视图 + 在线动态掩码增广（每 epoch 每样本重采样）。

    ``__getitem__(i)`` 返回 dict（键固定；模态顺序 ``[text, audio, vision]``）：

    ====================  ==========================================================
    ``index``            int，split 内样本下标
    ``id``               str
    ``masked_x``         ``{m: (T,d_m) float32}`` 模型输入（a=0 位置严格 0）
    ``clean_x``          ``{m: (T,d_m) float32}`` clean 视图（b=0 位置严格 0）
    ``b`` ``(T,) bool``  基础有效掩码（clean 视图）
    ``a`` ``(3,T) bool`` 当前可用掩码
    ``q`` ``(3,T) bool`` 在线人工遮蔽真值（干净样本全 False）
    ``q_eff`` ``(3,T)``  ``q | (b & ~support)``，``a = b & ~q_eff``
    ``support`` ``(3,T)`` 模态自身 clean 支持区间
    ``lengths``          ``{"text","audio","vision"}`` 即 ``L_text/L_audio_last/L_vision_last``
    ``l_hat``            int
    ``text_bert``        ``(3,T) int64``（路线 B 用；路线 A 用 ``masked_x["text"]``）
    ``regression_label`` np.float32；``classification_label`` np.int64
    ``meta``             在线掩码元数据（``masks.sample_online_mask``）或 ``{"is_clean": True}``
    ====================  ==========================================================

    掩码的随机性由 ``(seed, epoch, index)`` 决定：同一 epoch 内可复现且与访问顺序无关，
    每个 epoch 用 :meth:`set_epoch` 推进即得到新的在线分布。
    """

    def __init__(self, pkl_path: str | Path, split: str, stats: dict, cfg: MaskConfig | None = None,
                 seed: int = 42, mask_prob: float | None = None, standardize_text: bool = False,
                 mask_cfg: MaskConfig | None = None):
        self.pkl_path = str(pkl_path)
        self.split = str(split)
        self.cfg = cfg or mask_cfg or MaskConfig()
        self.stats = stats
        self.seed = int(seed)
        self.epoch = 0
        self.mask_prob = float(self.cfg.mask_prob if mask_prob is None else mask_prob)
        self.standardize_text = bool(standardize_text)
        self.split_data = load_pkl_cached(pkl_path, splits=(split,))[split]
        self.ids = [str(s) for s in self.split_data["id"]]
        self.n = len(self.ids)
        self.t_len = int(np.asarray(self.split_data["audio"]).shape[1])
        self.regression_labels = np.asarray(self.split_data["regression_labels"], dtype=np.float32)
        self.classification_labels = np.asarray(self.split_data["classification_labels"], dtype=np.int64)

    def set_epoch(self, epoch: int) -> None:
        """切换 epoch（在线掩码按 (seed, epoch, index) 重新采样）。"""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        i = int(i)
        text_bert = np.asarray(self.split_data["text_bert"][i], dtype=np.int64)
        text = np.asarray(self.split_data["text"][i], dtype=np.float32)
        audio = np.asarray(self.split_data["audio"][i])
        vision = np.asarray(self.split_data["vision"][i])

        # 在线掩码需要 L_hat（clean 视图），故先算一次并作为已知量传给唯一入口
        l_hat = l_hat_from_arrays(text_bert, audio, vision)
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, self.epoch, i]))
        if float(rng.random()) < self.mask_prob:
            q, meta = sample_online_mask(l_hat, rng, self.cfg, t_len=self.t_len)
        else:
            q = np.zeros((len(MODALITIES), self.t_len), dtype=bool)
            meta = {"is_clean": True, "l_hat": int(l_hat), "K": 0, "modalities": ()}

        out = normalize_with_avail(
            text, audio, vision, text_bert, self.stats,
            q=q, l_hat=l_hat, use_modality_support=self.cfg.use_modality_support,
            standardize_text=self.standardize_text, emit_clean=True,
        )
        return {
            "index": i,
            "id": self.ids[i],
            "split": self.split,
            "masked_x": out["x"],
            "clean_x": out["x_clean"],
            "b": out["b"],
            "a": out["a"],
            "q": out["q"],
            "q_eff": out["q_eff"],
            "support": out["support"],
            "lengths": {"text": out["l_text"], "audio": out["l_audio"], "vision": out["l_vision"]},
            "l_hat": out["l_hat"],
            "text_bert": text_bert,
            "regression_label": np.float32(self.regression_labels[i]),
            "classification_label": np.int64(self.classification_labels[i]),
            "meta": meta,
        }


class StaticBenchmarkDataset:
    """固定 benchmark：静态掩码副本 + records.csv 重建的 ``q``（所有候选模型共用同一套掩码）。

    与 :class:`MissingDataset` 的差异：
      - ``q`` 不是在线采样而是由 records.csv 重建，并在 ``__init__`` 中断言它与静态掩码
        pkl 的实际零区间一致（不一致直接抛 ``AssertionError`` 并打印前 3 个反例）；
      - ``b``/``L_hat`` 取自**原始 clean 视图**（``clean_pkl`` 的对应样本），不使用静态掩码
        视图估计（否则落在尾部的掩码会把 ``L_hat`` 低估）；
      - 输入张量来自静态掩码 pkl（``masked_x``），不返回 clean 视图（benchmark 只用掩码视图）。

    返回 dict 键：``index`` ``id`` ``split`` ``masked_x`` ``b`` ``a`` ``q`` ``q_eff`` ``support``
    ``lengths`` ``l_hat`` ``record`` ``regression_label`` ``classification_label``（无 ``clean_x``）。
    """

    def __init__(self, static_pkl: str | Path, clean_pkl: str | Path, records_csv: str | Path,
                 split: str, stats: dict, cfg: MaskConfig | None = None,
                 standardize_text: bool = False, verify: bool = True,
                 mask_cfg: MaskConfig | None = None):
        self.cfg = cfg or mask_cfg or MaskConfig()
        self.split = str(split)
        self.stats = stats
        self.standardize_text = bool(standardize_text)
        self.masked_split = load_pkl_cached(static_pkl, splits=(split,))[split]
        self.clean_split = load_pkl_cached(clean_pkl, splits=(split,))[split]
        records = load_static_records(records_csv)
        if [str(x) for x in self.clean_split["id"]] != [str(x) for x in self.masked_split["id"]]:
            raise AssertionError("静态掩码 pkl 与 clean pkl 的 id 序列不一致，样本顺序无法对齐")
        self.records = {idx: rec for (sp, idx), rec in records.items() if sp == split}
        self.ids = [str(s) for s in self.masked_split["id"]]
        self.n = len(self.ids)
        self.t_len = int(np.asarray(self.masked_split["audio"]).shape[1])
        if len(self.records) != self.n:
            raise AssertionError(f"records.csv 中 {split} 记录数 {len(self.records)} != 样本数 {self.n}")
        if verify:
            examples = verify_static_consistency(self.clean_split, self.masked_split,
                                                 [self.records[i] for i in sorted(self.records)])
            if examples:
                raise AssertionError("records.csv 与静态掩码 pkl 不一致，前若干反例：\n  "
                                     + "\n  ".join(examples))
        self.regression_labels = np.asarray(self.masked_split["regression_labels"], dtype=np.float32)
        self.classification_labels = np.asarray(self.masked_split["classification_labels"],
                                                dtype=np.int64)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        i = int(i)
        rec = self.records[i]
        q = q_from_record(rec, self.t_len)
        text_bert = np.asarray(self.masked_split["text_bert"][i], dtype=np.int64)
        l_hat = l_hat_from_arrays(
            np.asarray(self.clean_split["text_bert"][i]),
            np.asarray(self.clean_split["audio"][i]),
            np.asarray(self.clean_split["vision"][i]),
        )
        clean_lengths = modality_lengths(
            np.asarray(self.clean_split["text_bert"][i]),
            np.asarray(self.clean_split["audio"][i]),
            np.asarray(self.clean_split["vision"][i]),
        )
        out = normalize_with_avail(
            np.asarray(self.masked_split["text"][i], dtype=np.float32),
            np.asarray(self.masked_split["audio"][i]),
            np.asarray(self.masked_split["vision"][i]),
            text_bert, self.stats, q=q, l_hat=l_hat, support_lengths=clean_lengths,
            use_modality_support=self.cfg.use_modality_support,
            standardize_text=self.standardize_text, emit_clean=False,
        )
        return {
            "index": i,
            "id": self.ids[i],
            "split": self.split,
            "masked_x": out["x"],
            "b": out["b"],
            "a": out["a"],
            "q": out["q"],
            "q_eff": out["q_eff"],
            "support": out["support"],
            "lengths": {"text": out["l_text"], "audio": out["l_audio"], "vision": out["l_vision"]},
            "l_hat": out["l_hat"],
            "record": {k: rec[k] for k in ("modalities", "start", "end_exclusive", "missing_len",
                                           "missing_rate", "position_category")},
            "regression_label": np.float32(self.regression_labels[i]),
            "classification_label": np.int64(self.classification_labels[i]),
        }


class StaticBenchmarkDatasetWithClean(StaticBenchmarkDataset):
    """静态 benchmark + clean 视图（评测用；``masked_x``/``q``/``a`` 语义与父类逐位相同）。

    父类为省内存不返回 clean 视图（benchmark 只评测）；但评测脚本复用训练期的
    ``run_epoch``，其中 ``λ_r>0`` 的掩码重建损失需要 ``clean_x`` 作为目标。本类在父类返回值上
    追加 ``clean_x``：由 ``clean_pkl`` 的对应样本经唯一入口 ``normalize_with_avail``（``q≡0``、
    ``support_lengths`` 取 clean 长度）得到，与 :class:`MissingDataset` 的 ``clean_x`` 同定义
    （两者都只把 ``b=0`` 位置置 0）。``clean_x`` 不出现在模型输入路径上，不影响 ``masked_x``。
    """

    def __getitem__(self, i: int) -> dict:
        i = int(i)
        item = super().__getitem__(i)
        text_bert = np.asarray(self.clean_split["text_bert"][i], dtype=np.int64)
        clean_lengths = modality_lengths(
            text_bert,
            np.asarray(self.clean_split["audio"][i]),
            np.asarray(self.clean_split["vision"][i]),
        )
        clean = normalize_with_avail(
            np.asarray(self.clean_split["text"][i], dtype=np.float32),
            np.asarray(self.clean_split["audio"][i]),
            np.asarray(self.clean_split["vision"][i]),
            text_bert, self.stats, l_hat=int(item["l_hat"]), support_lengths=clean_lengths,
            use_modality_support=self.cfg.use_modality_support,
            standardize_text=self.standardize_text, emit_clean=True,
        )
        item["clean_x"] = clean["x_clean"]
        return item


class Attachment3Dataset:
    """附件3 推理集：逐文件读 ``data/test/对齐版本/附件3_*.pkl``（每文件 1 样本，无标签）。

    与训练数据的差异（已实测）：
      - **无 768 维 text 特征、无 raw_text、无标签**，只有 ``text_bert``/``audio``/``vision``；
        因此 ``masked_x`` 只含 ``audio``/``vision``，文本必须由 ``text_bert`` 走路线 B
        （冻结 BERT 前向）得到；
      - ``text_bert`` 存储为 **float32**，此处统一转 int64；
      - 无 clean 视图 → ``b_hat`` 由**观测**输入估计（``l_hat_source == "estimated_from_input_view"``，
        不可辨识性见实验报告）；``q_hat`` 由零游程推断（主口径 ``l_min=2``），
        **不得**再叠加任何脚本掩码。

    返回 dict 键：``index`` ``id``（文件名主干，如 ``附件3_01``）``split`` ``masked_x``（audio/vision）
    ``b`` ``a`` ``q_hat`` ``q_eff`` ``support`` ``lengths`` ``l_hat`` ``l_hat_estimated`` ``text_bert``。
    """

    def __init__(self, data_dir: str | Path, stats: dict, cfg: MaskConfig | None = None,
                 l_min: int | None = None, standardize_text: bool = False,
                 mask_cfg: MaskConfig | None = None):
        self.cfg = cfg or mask_cfg or MaskConfig()
        self.data_dir = Path(data_dir)
        self.stats = stats
        self.l_min = int(self.cfg.l_min if l_min is None else l_min)
        self.standardize_text = bool(standardize_text)
        self.files = sorted(self.data_dir.glob("附件3_*.pkl"))
        if not self.files:
            raise FileNotFoundError(f"{self.data_dir} 下未找到 附件3_*.pkl")
        self.ids = [p.stem for p in self.files]

    def __len__(self) -> int:
        return len(self.files)

    def _read(self, i: int) -> dict:
        with open(self.files[i], "rb") as fh:
            data = pickle.load(fh)
        payload = data["test"] if "test" in data else data
        return payload

    def __getitem__(self, i: int) -> dict:
        i = int(i)
        payload = self._read(i)
        text_bert = np.asarray(payload["text_bert"], dtype=np.int64)[0]
        audio = np.asarray(payload["audio"])[0]
        vision = np.asarray(payload["vision"])[0]
        out = normalize_with_avail(
            None,                                              # 附件3 无 768 维 text 特征
            audio, vision, text_bert, self.stats, l_min=self.l_min,
            use_modality_support=self.cfg.use_modality_support,
            standardize_text=self.standardize_text, emit_clean=False,
        )
        masked_x = {name: out["x"][name] for name in ("audio", "vision")}
        return {
            "index": i,
            "id": self.ids[i],
            "split": "attachment3",
            "masked_x": masked_x,
            "b": out["b"],
            "a": out["a"],
            "q_hat": out["q_hat"],
            "q_eff": out["q_eff"],
            "support": out["support"],
            "lengths": {"text": out["l_text"], "audio": out["l_audio"], "vision": out["l_vision"]},
            "l_hat": out["l_hat"],
            "l_hat_estimated": out["l_hat_estimated"],
            "l_min": self.l_min,
            "text_bert": text_bert,
        }
