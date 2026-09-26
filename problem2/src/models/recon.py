"""跨模态增强表示 + 轻量 MLP 重建解码器（MR-Net ④，方案设计.md §3.4；仅训练使用）。

.. code-block:: text

    H̃_m = H_m + CrossAttn(Q=H_m, K=V=[H_j]_{j≠m}, key_padding_mask=~a_j)
    X̂_m = MLP(H̃_m)
    L_rec = Σ_m [ Σ_{t: q=1}  mean_d SmoothL1(X̂_{m,t}, X^clean_{m,t})  / (Σ_t q_{m,t} + ε) ]

``q`` 是**人工遮蔽真值**（在线增广返回），不含 padding、也不含模态自然不可用；
``records.csv`` 不参与（静态 benchmark 只评测，不训练）。

**口径说明（逐位置标量的定义）**：设计稿写作 ``Σ_t q·SmoothL1(x̂_t, x_t) / Σ_t q``，其中逐位置标量
``SmoothL1(x̂_t, x_t)`` 对特征维**取均值**（即 ``reduction='mean'``：按命中**元素数**归一）。
理由：三模态特征维为 768/74/35，若按特征维求和，``L_rec`` 的规模会随 ``d_m`` 线性放大（差 20 倍以上），
text 通道会压垮 ``λ_r`` 的权重；取均值后 ``L_rec`` 是"命中位置上的平均逐元素误差"，与维度无关。

- 配对模态**全部**不可用时 ``CrossAttn`` 按行跳过，``H̃_m == H_m``（逐位相等，见
  :class:`problem2.src.models.cross_attention.MaskedCrossAttention`）；
- 干净样本 ``q ≡ 0``：此时 ``L_rec ≡ 0``，不产生梯度（不做额外前向）；
- 重建只增训练期参数与算力，推理时**不参与**（:class:`MRNet` 的 ``compute_recon`` 开关）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cross_attention import MaskedCrossAttention


class CrossModalReconstruction(nn.Module):
    """逐模态：跨模态增强表示 + MLP 解码器（输出该模态原始特征维）。"""

    def __init__(self, dims: dict, d_model: int = 128, nhead: int = 4, num_layers: int = 1,
                 dropout: float = 0.1, hidden: int = 256):
        super().__init__()
        self.modalities = tuple(dims)
        self.dims = {m: int(dims[m]) for m in self.modalities}
        self.cross = nn.ModuleDict({
            m: MaskedCrossAttention(d_model, nhead, num_layers, dropout) for m in self.modalities
        })
        self.decoders = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(d_model, int(hidden)), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(int(hidden), self.dims[m]),
            )
            for m in self.modalities
        })

    def forward(self, h: dict, a: dict, mask_key_padding: bool = True
                ) -> tuple[dict, dict, dict]:
        """``h``/``a``：{模态名 -> (B,T,d_model)} / {模态名 -> (B,T) bool 可用}。

        ``mask_key_padding=False``（F2 消融开关，默认 ``True`` = F0v2 行为）：配对模态的
        ``key_padding_mask`` 不再传入，缺失位置也参与跨模态增强（此时不会有"配对模态全不可用"
        的整行跳过，见 ``MaskedCrossAttention``）。

        返回 ``(x_hat, h_tilde, skipped)``：``x_hat``/``h_tilde`` 为按模态名的 dict，
        ``skipped`` 为按模态名的"配对模态全不可用"样本数（int，用于日志计数）。
        """
        x_hat, h_tilde, skipped = {}, {}, {}
        for m in self.modalities:
            partners = [j for j in self.modalities if j != m]
            if not partners:
                h_tilde[m] = h[m]
                skipped[m] = int(h[m].size(0))
            else:
                kv = torch.cat([h[j] for j in partners], dim=1)
                kpm = torch.cat([~a[j] for j in partners], dim=1) if mask_key_padding else None
                h_tilde[m], skip = self.cross[m](h[m], kv, kpm)
                skipped[m] = int(skip.sum())
            x_hat[m] = self.decoders[m](h_tilde[m])
        return x_hat, h_tilde, skipped


def masked_recon_loss(x_hat: dict, target: dict, q: torch.Tensor) -> tuple[torch.Tensor, int]:
    """只在 ``q_{m,t}=1`` 的位置计算 SmoothL1，按命中元素数归一后逐模态求和。

    等价于设计稿的 ``Σ_m Σ_t q·SmoothL1(x̂_t,x_t)/(Σ_t q)``，其中逐位置标量对特征维取均值
    （见模块 docstring 的口径说明）。

    ``x_hat``/``target``：{模态名 -> (B,T,d_m)}；``q``：(B,3,T) bool（人工遮蔽真值）。
    返回 ``(loss, n_pos)``，``n_pos`` 为参与计算的位置总数（干净样本为 0，loss ≡ 0）。
    """
    if not x_hat:
        raise ValueError("x_hat 为空")
    first = next(iter(x_hat.values()))
    total = first.new_zeros(())
    n_pos = 0
    for i, m in enumerate(x_hat):
        if m not in target:
            raise KeyError(f"缺少模态 {m!r} 的 clean 目标特征")
        sel = q[:, i]                                   # (B,T) bool
        n_sel = int(sel.sum())
        if n_sel == 0:
            continue
        n_elem = n_sel * int(x_hat[m].size(-1))
        diff = F.smooth_l1_loss(x_hat[m][sel], target[m][sel], reduction="sum", beta=1.0)
        total = total + diff / float(n_elem)            # 逐位置标量 = 对特征维取均值
        n_pos += n_sel
    return total, n_pos
