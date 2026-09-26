"""问题二 阶段1：基础有效掩码 b、当前可用掩码 a、在线动态掩码 q 与推理期缺失推断。

掩码定义（冻结自 方案设计.md §2.1 / §4.1 / §4.2；模态顺序固定 ``[text, audio, vision]``）：

- **基础有效掩码** ``b_t = 1[t < L_hat]``，``L_hat = max(L_text, L_audio_last, L_vision_last)``

  - ``L_text = attention_mask.sum()``（``text_bert`` 第 1 通道）。**不得**对文本做零检测：
    BERT 最后一层在 ``[PAD]`` 位仍给出非零 hidden state（阶段 0 已实测）。
  - ``L_x_last``：该模态最后一个**非零**位置 + 1（clean 视图）。注意音频位置 0 在 train
    400/400 样本上全零、视觉位置 0 在 381/400 上全零，属特征提取伪影，**训练阶段不做零检测**。

- **当前可用掩码** ``a_mt = b_t · (1 - q_mt)``（train/valid：``q`` 为在线增广的已知真值）

  默认再叠加**模态级真实支持**（``use_modality_support=True``）：
  ``a_mt = b_t · support_mt · (1 - q_mt)``，``support_mt = 1[t < L_m]``，
  即"模态自身支持区间之外、但仍落在 b 内"的位置视为不可用。等价写法
  ``a = b & ~q_eff``、``q_eff = q | (b & ~support)``（见 :func:`q_effective`）。
  理由：这类位置在观测上不可用——音/视的尾部零填充若按 ``a = b & ~q`` 会被判为"可用"
  （值是 raw 0 经 z-score 后的 ``-μ/σ``），而附件 3 推理端的零游程推断会把同一段尾部零游程
  判为缺失，二者会不一致；文本侧 ``[L_text, L_hat)`` 是 ``[PAD]`` 行（非零，只能靠
  attention_mask 排除）。**实测**：本数据集 ``L_hat ≡ L_text``（train 3395/3395），故该门控
  实际只影响音/视尾部（64 样本抽查丢弃 audio 54 帧、vision 77 帧、text 0 帧）。关闭该开关即
  退回严格冻结公式 ``a = b & ~q``（见 :class:`MaskConfig.use_modality_support`）。

- **推理期缺失推断**（附件 3，无 clean 视图）
  ``q_hat_mt = 1[连续零游程长度 ≥ L_min]``（默认 ``L_min = 2``；``L_min ∈ {1,2,3}`` 仅作
  敏感性分析），``b_hat = 1[t < L_hat]``（``L_hat`` 由**观测**输入估计），
  ``a = b_hat · (1 - q_hat)``。文本侧 ``q_hat_text = b_hat & ~support_text``（仍由
  attention_mask 决定，不做零检测）。

顺序红线：零游程检测与 ``L_hat`` 估计都必须发生在**标准化之前**——标准化会把 ``0`` 变成
``-μ/σ ≠ 0``，先标准化再零检测会把全部缺失帧误判为有效。唯一入口见
:func:`dataset.normalize_with_avail`。

环境红线：本机 ``scholarflow`` 环境 numpy 1.26.4 在 BLAS ``dot`` 路径
（``x @ y``、``np.linalg.norm(整阵)``）会硬崩溃（无 traceback，exit=127）。本模块一律使用
显式规约（``np.sum(x * x, dtype=np.float64)``），不要改回 ``dot`` / ``einsum`` 大阵路径。
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

MODALITIES: tuple[str, ...] = ("text", "audio", "vision")
T_DEFAULT = 50
DEFAULT_L_MIN = 2
POSITION_MODES: tuple[str, ...] = ("front", "middle", "back", "random")


@dataclass
class MaskConfig:
    """在线动态掩码协议与推理推断阈值（方案设计.md §4.2）。

    除 ``p_lomo`` 外，dataclass 默认值与 ``configs/default.yaml`` 一致（调用方一律从 yaml 构造）。
    ``p_lomo`` 的 dataclass 默认保留 0.05：**主协议已在 ``configs/default.yaml`` 里置 0**（题面只
    要求"部分连续时段不可用"；整模态缺失降级为 §6.4 的单独 stress test），而这里保留非零默认值
    是为了让该分支仍被 ``checks_stage1`` 的 C2 抽样检查覆盖、并可直接用于 stress test 采样。
    """

    k_min: int = 1
    k_max: int = 3
    p_lomo: float = 0.05          # 整模态缺失极端样本（r=1）概率（主协议 configs/default.yaml 已置 0）
    p_shared: float = 0.5         # 共享同一区间的概率，否则各缺失模态独立采样区间
    r_min: float = 0.10
    r_max: float = 0.50
    position_modes: tuple = POSITION_MODES
    l_min: int = DEFAULT_L_MIN    # 附件3 零游程推断阈值（敏感性：1/2/3）
    mask_prob: float = 0.5        # 每样本进入在线掩码的概率（≈50% 干净 + 50% 掩码；
                                  # 干净样本 q≡0，叠加支持门控时 a ≡ b & support，关闭时 a ≡ b）
    use_modality_support: bool = True  # 是否把模态自身支持区间之外（b 内）视为不可用
    t_len: int = T_DEFAULT
    modalities: tuple = MODALITIES     # 只读声明；掩码行序与它绑定，配置里不得改动

    def __post_init__(self) -> None:
        if not 1 <= int(self.k_min) <= int(self.k_max) <= len(MODALITIES):
            raise ValueError(f"需满足 1 <= k_min <= k_max <= {len(MODALITIES)}，实际 "
                             f"k_min={self.k_min}, k_max={self.k_max}")
        for name, value in (("p_lomo", self.p_lomo), ("p_shared", self.p_shared),
                            ("mask_prob", self.mask_prob)):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} 应在 [0, 1] 内，实际 {value}")
        if not 0.0 < float(self.r_min) <= float(self.r_max) <= 1.0:
            raise ValueError(f"需满足 0 < r_min <= r_max <= 1，实际 r_min={self.r_min}, "
                             f"r_max={self.r_max}")
        if int(self.l_min) < 1:
            raise ValueError(f"l_min 应 >= 1，实际 {self.l_min}")
        self.modalities = tuple(self.modalities)
        if self.modalities != MODALITIES:
            raise ValueError(f"modalities 必须严格等于 {MODALITIES}（掩码行序与之绑定），"
                             f"实际 {self.modalities}")
        self.position_modes = tuple(self.position_modes)
        unknown = [p for p in self.position_modes if p not in POSITION_MODES]
        if unknown or not self.position_modes:
            raise ValueError(f"position_modes 只能取 {POSITION_MODES} 的非空子集，实际 "
                             f"{self.position_modes}")


# --------------------------------------------------------------------------------------
# 基础有效掩码 b 与 L_hat
# --------------------------------------------------------------------------------------
def attention_length(text_bert: np.ndarray) -> np.ndarray:
    """``text_bert`` ``(N,3,T)`` -> ``(N,)`` 的 ``L_text = attention_mask.sum()``。

    兼容 ``int64``（aligned_50.pkl）与 ``float32``（附件3 pkl，实测为 float32）两种存储。
    """
    tb = np.asarray(text_bert)
    if tb.ndim != 3 or tb.shape[1] != 3:
        raise ValueError(f"text_bert 应为 (N,3,T)，实际 {tb.shape}")
    return np.sum(tb[:, 1] > 0, axis=1).astype(np.int64)


def last_nonzero_length(x: np.ndarray) -> np.ndarray:
    """``(N,T,d)`` 或 ``(T,d)`` -> 最后一个非零位置 + 1（无任何非零则 0）。

    用逐帧显式比较（``np.all(x == 0, axis=-1)``），不经过 BLAS。
    """
    arr = np.asarray(x)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"输入应为 (N,T,d) 或 (T,d)，实际 {arr.shape}")
    nonzero = ~np.all(arr == 0, axis=-1)                     # (N,T) True=非零
    positions = np.arange(arr.shape[1])[None, :]
    masked = np.where(nonzero, positions, -1)
    return (np.max(masked, axis=1) + 1).astype(np.int64)      # (N,)


def modality_lengths_batch(text_bert: np.ndarray, audio: np.ndarray,
                           vision: np.ndarray) -> np.ndarray:
    """批量各模态支撑长度 ``(N,3) int64``：``[L_text, L_audio_last, L_vision_last]``。

    调用方需保证 ``audio/vision`` 来自 **clean（或观测）视图**；用于 ``support_lengths``
    时必须与 ``l_hat`` 同源同视图，否则掩码抹掉支撑会造成低估。
    """
    return np.stack([attention_length(text_bert),
                     last_nonzero_length(audio),
                     last_nonzero_length(vision)], axis=1).astype(np.int64)


def modality_lengths(text_bert: np.ndarray, audio: np.ndarray, vision: np.ndarray) -> tuple:
    """单样本版：``text_bert (3,T)``、``audio/vision (T,d)`` -> ``(L_text, L_a, L_v)``。"""
    return tuple(int(x) for x in modality_lengths_batch(
        np.asarray(text_bert)[None, ...], np.asarray(audio)[None, ...],
        np.asarray(vision)[None, ...])[0])


def l_hat_batch(text_bert: np.ndarray, audio: np.ndarray, vision: np.ndarray) -> np.ndarray:
    """批量 ``L_hat = max(L_text, L_audio_last, L_vision_last)`` -> ``(N,) int64``。

    注意：调用方需保证 ``audio/vision`` 是 **clean 视图**。附件 3 无 clean 视图，用观测
    输入代入同一函数即得估计量 ``b_hat``（不可辨识性见实验报告）。
    """
    return np.max(modality_lengths_batch(text_bert, audio, vision), axis=1).astype(np.int64)


def l_hat_from_arrays(text_bert: np.ndarray, audio: np.ndarray, vision: np.ndarray) -> int:
    """单样本版 :func:`l_hat_batch`：``text_bert`` ``(3,T)``、``audio/vision`` ``(T,d)``。"""
    return int(l_hat_batch(np.asarray(text_bert)[None, ...],
                           np.asarray(audio)[None, ...],
                           np.asarray(vision)[None, ...])[0])


def b_mask(l_hat: int, t_len: int = T_DEFAULT) -> np.ndarray:
    """``b_t = 1[t < L_hat]``，返回 ``(T,) bool``（``L_hat`` 自动夹到 ``[0, T]``）。"""
    b = np.zeros(int(t_len), dtype=bool)
    n = int(min(max(int(l_hat), 0), int(t_len)))
    b[:n] = True
    return b


def b_masks(l_hats: np.ndarray, t_len: int = T_DEFAULT) -> np.ndarray:
    """批量 ``b_t``：``(N,) L_hat`` -> ``(N,T) bool``。"""
    l_hats = np.asarray(l_hats, dtype=np.int64).reshape(-1)
    idx = np.arange(int(t_len))[None, :]
    return idx < np.clip(l_hats, 0, int(t_len))[:, None]


def modality_support(l_text: int, l_audio: int, l_vision: int,
                     t_len: int = T_DEFAULT) -> np.ndarray:
    """各模态 clean 视图的真实支持区间 ``support_mt = 1[t < L_m]``，返回 ``(3,T) bool``。

    模态顺序 ``[text, audio, vision]``；``L_text`` 取自 attention_mask，``L_x_last`` 取自
    最后一个非零位置（调用方负责用 clean 视图计算）。
    """
    sup = np.zeros((len(MODALITIES), int(t_len)), dtype=bool)
    for i, length in enumerate((l_text, l_audio, l_vision)):
        n = int(min(max(int(length), 0), int(t_len)))
        sup[i, :n] = True
    return sup


# --------------------------------------------------------------------------------------
# 当前可用掩码 a 与有效不可用掩码 q_eff
# --------------------------------------------------------------------------------------
def a_mask_from_q(b: np.ndarray, q: np.ndarray, support: np.ndarray | None = None) -> np.ndarray:
    """``a_mt``，返回 ``(3,T) bool``。

    ``support=None`` 时严格实现冻结公式 ``a = b & ~q``；
    给定 ``support``（``(3,T)``，见 :func:`modality_support`）时实现
    ``a = b & support & ~q``，即模态自身支持区间之外（b 内）的位置视为不可用。
    两种情形都满足 ``a ⊆ b`` 与 ``a ∩ q = ∅``。
    """
    b = np.asarray(b, dtype=bool).reshape(-1)
    q = np.asarray(q, dtype=bool)
    if q.shape != (len(MODALITIES), b.shape[0]):
        raise ValueError(f"q 应为 (3,{b.shape[0]})，实际 {q.shape}")
    a = b[None, :] & ~q
    if support is not None:
        support = np.asarray(support, dtype=bool)
        if support.shape != q.shape:
            raise ValueError(f"support 应与 q 同形 {q.shape}，实际 {support.shape}")
        a = a & support
    return a


def q_effective(q: np.ndarray, b: np.ndarray, support: np.ndarray | None = None) -> np.ndarray:
    """有效不可用掩码 ``q_eff = q | (b & ~support)``，返回 ``(3,T) bool``。

    恒等式：``a_mask_from_q(b, q, support) == b & ~q_effective(q, b, support)``。
    ``q`` 本身仍是"人工遮蔽真值"（用于重建损失目标），``q_eff`` 只是把"模态自然不可用"
    一并折进来，不要用它当重建目标。
    """
    b = np.asarray(b, dtype=bool).reshape(-1)
    q_eff = np.asarray(q, dtype=bool).copy()
    if q_eff.shape != (len(MODALITIES), b.shape[0]):
        raise ValueError(f"q 应为 (3,{b.shape[0]})，实际 {q_eff.shape}")
    q_eff &= b[None, :]
    if support is not None:
        support = np.asarray(support, dtype=bool)
        q_eff = q_eff | (b[None, :] & ~support)
    return q_eff


# --------------------------------------------------------------------------------------
# 推理期缺失推断：连续零游程
# --------------------------------------------------------------------------------------
def zero_run_masks(x: np.ndarray, l_min: int = DEFAULT_L_MIN) -> np.ndarray:
    """批量零游程判定：``(N,T,d)`` -> ``(N,T) bool``，True = 该帧属于长度 ``≥ l_min`` 的连续零游程。

    实现：位置 ``t`` 所在零游程为 ``[last_nonzero(t)+1, next_nonzero(t)-1]``，
    长度 ``next_nonzero - last_nonzero - 1 ≥ l_min``。全程为逐元素比较与
    ``np.maximum.accumulate``，不经过 BLAS。
    """
    arr = np.asarray(x)
    if arr.ndim != 3:
        raise ValueError(f"输入应为 (N,T,d)，实际 {arr.shape}")
    l_min = int(l_min)
    if l_min < 1:
        raise ValueError(f"l_min 应 >= 1，实际 {l_min}")
    zero = np.all(arr == 0, axis=-1)                          # (N,T)
    n, t_len = zero.shape
    if t_len == 0:
        return np.zeros_like(zero)
    if l_min == 1:
        return zero
    idx = np.arange(t_len)
    # last_nz[t] = 最后一个 (<=t) 非零位置（无则 -1），用前向 cummax
    last_nz = np.maximum.accumulate(np.where(zero, -1, idx), axis=1)            # (N,T)
    # next_nz[t] = 第一个 (>=t) 非零位置（无则 t_len）：
    # 反转后求前缀内最后一个非零的**反转下标**，再映回原下标（空集时 -1 → t_len）
    rev_last = np.maximum.accumulate(np.where(zero[:, ::-1], -1, idx), axis=1)
    next_nz = (t_len - 1) - rev_last[:, ::-1]                                  # (N,T)
    # 位置 t 所在零游程长度 = next_nz - last_nz - 1（t 为非零时该值为 -1，必不命中）
    run_len = next_nz - last_nz - 1
    return zero & (run_len >= l_min)


def zero_run_mask(x: np.ndarray, l_min: int = DEFAULT_L_MIN) -> np.ndarray:
    """单样本版 :func:`zero_run_masks`：``(T,d)`` -> ``(T,) bool``。"""
    return zero_run_masks(np.asarray(x)[None, ...], l_min)[0]


def infer_q_hat(audio: np.ndarray, vision: np.ndarray, b_hat: np.ndarray,
                support: np.ndarray, l_min: int = DEFAULT_L_MIN) -> np.ndarray:
    """附件 3 推理期缺失推断，返回 ``(3,T) bool`` 的 ``q_hat``。

    - 音频/视觉：``q_hat = 1[连续零游程长度 ≥ l_min] & b_hat``；
    - 文本：``q_hat_text = b_hat & ~support_text``（由 attention_mask 决定，**不做零检测**）。

    输入必须是**标准化之前**的观测特征（标准化后零帧会变成 ``-μ/σ``）。
    """
    audio = np.asarray(audio)
    vision = np.asarray(vision)
    b_hat = np.asarray(b_hat, dtype=bool).reshape(-1)
    support = np.asarray(support, dtype=bool)
    t_len = b_hat.shape[0]
    q = np.zeros((len(MODALITIES), t_len), dtype=bool)
    q[1] = zero_run_mask(audio, l_min) & b_hat
    q[2] = zero_run_mask(vision, l_min) & b_hat
    q[0] = b_hat & ~support[0]
    return q


def a_mask_inference(audio: np.ndarray, vision: np.ndarray, b_hat: np.ndarray,
                     support: np.ndarray, l_min: int = DEFAULT_L_MIN) -> np.ndarray:
    """附件 3 推理期 ``a``（``(3,T) bool``）= ``b_hat & ~q_hat``，见 :func:`infer_q_hat`。"""
    q_hat = infer_q_hat(audio, vision, b_hat, support, l_min)
    return a_mask_from_q(b_hat, q_hat, support)


# --------------------------------------------------------------------------------------
# 在线动态掩码
# --------------------------------------------------------------------------------------
def _interval_length(l_hat: int, r: float) -> int:
    """``L = min(L_hat, max(1, round(r·L_hat)))``（与 prepare_data.py 的取值约定一致）。"""
    return int(min(int(l_hat), max(1, int(round(float(r) * int(l_hat))))))


def _pick_start(l_hat: int, length: int, mode: str, rng: np.random.Generator) -> int:
    """区间起点 ``s``：前部/中部/后部/随机；中部令区间中心对准 ``L_hat/2`` 并夹到可行域。"""
    hi = int(l_hat) - int(length)
    if hi < 0:
        raise ValueError(f"区间长度 {length} 超过 L_hat={l_hat}")
    if mode == "front":
        return 0
    if mode == "back":
        return hi
    if mode == "middle":
        return int(min(max(int(round(int(l_hat) / 2 - int(length) / 2)), 0), hi))
    if mode == "random":
        return int(rng.integers(0, hi + 1))
    raise ValueError(f"未知位置模式 {mode!r}")


def sample_online_mask(l_hat: int, rng: np.random.Generator,
                       cfg: MaskConfig | None = None,
                       t_len: int | None = None) -> tuple[np.ndarray, dict]:
    """在线动态掩码增广协议（方案设计.md §4.2），返回 ``(q, meta)``。

    ``q``：``(3, T) bool``，模态顺序固定 ``[text, audio, vision]``，True = 该帧被人工遮蔽。
    ``meta``：本次采样的完整真值记录，键为
      ``l_hat, t_len, skipped, is_lomo, K, modalities, construction, position_mode,
      r, start, end_exclusive, length, missing_rate, full_span``
      （``r/start/end_exclusive/length/missing_rate/full_span`` 为按模态名的 dict，
      仅含被选模态 ``S``）。

    采样顺序（固定，便于确定性复现）：
      1) ``is_lomo ~ Bernoulli(p_lomo)``；
      2) ``K ~ U{k_min..k_max}``，``S`` 从 ``C(3,K)`` 均匀抽取（按 MODALITIES 顺序枚举）；
      3) ``shared ~ Bernoulli(p_shared)``，``position_mode`` 从 ``position_modes`` 等概率抽取；
      4) 每个模态（共享模式下只采一次）取 ``r ~ U(r_min,r_max)``，``L = min(L_hat,max(1,round(r·L_hat)))``；
      5) 起点：front→0；back→``L_hat-L``；middle→``round(L_hat/2-L/2)`` 夹到 ``[0,L_hat-L]``；
         random→``U{0..L_hat-L}``。
      ``is_lomo=True`` 时强制 ``r=1``（``L=L_hat``, ``s=0``，整模态缺失），此时 ``full_span`` 为真；
      ``independent`` 模式下每个模态分别重采样 ``r`` 与 ``s``（位置模式仍共用）。

    ``L_hat = 0`` 时不产生任何掩码（``meta["skipped"]=True``），``q`` 全 False。
    """
    cfg = cfg or MaskConfig()
    T = int(t_len if t_len is not None else cfg.t_len)
    if int(l_hat) > T:
        raise ValueError(f"L_hat={l_hat} 超过时序长度 T={T}（L_hat 由 b_mask 夹到 [0,T]，"
                         "超出说明调用方未把数据对齐到 T 帧）")
    q = np.zeros((len(MODALITIES), T), dtype=bool)
    meta: dict = {
        "l_hat": int(l_hat), "t_len": T, "skipped": bool(int(l_hat) <= 0),
        "is_lomo": False, "K": 0, "modalities": (), "construction": None,
        "position_mode": None, "r": {}, "start": {}, "end_exclusive": {},
        "length": {}, "missing_rate": {}, "full_span": {},
    }
    if meta["skipped"]:
        return q, meta

    is_lomo = bool(rng.random() < float(cfg.p_lomo))
    k = int(rng.integers(int(cfg.k_min), int(cfg.k_max) + 1))
    combos = list(combinations(range(len(MODALITIES)), k))
    sel = combos[int(rng.integers(0, len(combos)))]
    shared = bool(rng.random() < float(cfg.p_shared))
    mode = str(cfg.position_modes[int(rng.integers(0, len(cfg.position_modes)))])

    meta["is_lomo"] = is_lomo
    meta["K"] = k
    meta["modalities"] = tuple(MODALITIES[i] for i in sel)
    meta["construction"] = "shared" if shared else "independent"
    meta["position_mode"] = mode

    def _record(m: int, r: float, s: int, length: int) -> None:
        name = MODALITIES[m]
        end = s + length
        q[m, s:end] = True
        meta["r"][name] = float(r)
        meta["start"][name] = int(s)
        meta["end_exclusive"][name] = int(end)
        meta["length"][name] = int(length)
        meta["missing_rate"][name] = float(length) / float(l_hat)
        meta["full_span"][name] = bool(length >= int(l_hat))

    if shared:
        r = 1.0 if is_lomo else float(rng.uniform(float(cfg.r_min), float(cfg.r_max)))
        length = _interval_length(l_hat, r)
        start = 0 if is_lomo else _pick_start(l_hat, length, mode, rng)
        for m in sel:
            _record(m, r, start, length)
    else:
        for m in sel:
            r = 1.0 if is_lomo else float(rng.uniform(float(cfg.r_min), float(cfg.r_max)))
            length = _interval_length(l_hat, r)
            start = 0 if is_lomo else _pick_start(l_hat, length, mode, rng)
            _record(m, r, start, length)
    return q, meta


def online_masks_batch(l_hats: np.ndarray, seeds, cfg: MaskConfig | None = None,
                       t_len: int | None = None) -> tuple[np.ndarray, list[dict]]:
    """批量包装：``(N,) L_hat`` + 每样本种子序列 -> ``(N,3,T) q`` 与 ``meta`` 列表。"""
    cfg = cfg or MaskConfig()
    T = int(t_len if t_len is not None else cfg.t_len)
    l_hats = np.asarray(l_hats, dtype=np.int64).reshape(-1)
    seeds = list(seeds)
    if len(seeds) != l_hats.shape[0]:
        raise ValueError(f"seeds 数 {len(seeds)} 与 L_hat 数 {l_hats.shape[0]} 不一致")
    q = np.zeros((l_hats.shape[0], len(MODALITIES), T), dtype=bool)
    metas: list[dict] = []
    for i, (l_hat, seed) in enumerate(zip(l_hats, seeds)):
        seed_seq = np.random.SeedSequence(np.atleast_1d(seed).astype(np.int64).tolist())
        rng = np.random.default_rng(seed_seq)
        qi, mi = sample_online_mask(int(l_hat), rng, cfg, t_len=T)
        q[i] = qi
        metas.append(mi)
    return q, metas
