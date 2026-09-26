"""缺失感知编码器（MR-Net ①，方案设计.md §3.2）。

实现链路的输入层：

.. code-block:: text

    h_m = W·x_m + pos + a_m·e_valid + (b_m - a_m)·e_missing + (1 - b_m)·e_pad

- ``a_m``：**逐模态**当前可用掩码（True=可用）；``b_m``：**逐模态**基础有效掩码（模态自身
  支持区间 ``1[t < L_m]``，clean 视图计算）。模型侧一律取数据集的 ``support`` 字段
  （``(B,3,T)``），**不用**全局 ``b``（``1[t < L_hat]`` 口径）——二者语义不同，见
  :func:`problem2.src.dataset.normalize_with_avail` 的返回值说明。
- self-attention 的 ``key_padding_mask = ~a_m``：缺失帧与 padding 帧都不被他人 attend；
  缺失帧**自身作为 query 的输出保留**（供重建分支 §3.4 使用；池化与重建损失都不取这些位置）。
- ``e_pad`` 默认取 **0（不增参数）**：padding 位置的 query 输出不进入任何损失或池化路径
  （池化按 ``a_m``、重建损失按 ``q ⊆ 逐模态支撑内``），可学习 ``e_pad`` 的梯度恒为 0，
  是死参数；三状态仍成立（``e_valid`` / ``e_missing`` / 0 三者互不相同）。
- **all-missing 分支（P0）**：若某模态 ``Σ_t a_{m,t} = 0``，**跳过** self-attention，
  该模态 token 表示直接取可学习的 ``e_null``（逐模态各一个），pooled 表示也取 ``e_null``。
  绝不把整条 ``key_padding_mask`` 置为全 True：部分实现下 softmax 全为 ``-inf`` 会产出 NaN。
- **消融开关 ``missing_aware_embed``（F2，默认 ``True`` = F0v2 行为）**：置 ``False`` 时不再
  构造/使用三状态可用性嵌入，输入退化为 ``h_m = W·x_m + pos``（等价于"直接把标准化后的 x
  送 encoder"）。此时 ``e_valid``/``e_missing``/``e_pad`` 三个参数**不注册**（不占参数量、
  不接梯度），但 ``e_null`` 与 all-missing 跳转分支**必须保留**——那是数值兜底（防 attention
  全掩码 NaN），不是"缺失感知机制增益"。同理 ``mask_key_padding``（默认 ``True``）置 ``False``
  时 self-attention 不传 ``src_key_padding_mask``：缺失/padding 帧不再被屏蔽，但 all-missing
  行仍走 ``e_null`` 分支。

与 problem3 ``ModalityEncoder`` 的结构口径一致：``d_model=128``、4 头、2 层、pre-LN、
``dim_feedforward=4·d``，只多出可用性嵌入与 all-missing 分支。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MissingAwareEncoder(nn.Module):
    """单模态编码器：``(B, T, d_in)`` + ``a``/``b`` 掩码 -> ``(B, T, d_model)``。"""

    def __init__(self, input_dim: int, d_model: int = 128, nhead: int = 4, num_layers: int = 2,
                 max_len: int = 50, dropout: float = 0.1, learnable_pad_embedding: bool = False,
                 name: str = "modality", missing_aware_embed: bool = True,
                 mask_key_padding: bool = True):
        super().__init__()
        self.name = str(name)
        self.max_len = int(max_len)
        self.learnable_pad_embedding = bool(learnable_pad_embedding)
        self.missing_aware_embed = bool(missing_aware_embed)
        self.mask_key_padding = bool(mask_key_padding)
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        # 三状态可用性嵌入（逐模态）：valid / missing / pad（missing_aware_embed=False 时整体关闭）
        if self.missing_aware_embed:
            self.e_valid = nn.Parameter(torch.zeros(1, 1, d_model))
            self.e_missing = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.e_valid, std=0.02)
            nn.init.trunc_normal_(self.e_missing, std=0.02)
            if self.learnable_pad_embedding:
                self.e_pad = nn.Parameter(torch.zeros(1, 1, d_model))
                nn.init.trunc_normal_(self.e_pad, std=0.02)
            else:  # e_pad ≡ 0，不占参数（见模块 docstring）
                self.register_buffer("e_pad", torch.zeros(1, 1, d_model), persistent=False)
        # all-missing 分支的 null embedding（逐模态一个；同时用作 pooled 表示 z_m）
        # 保留理由：数值兜底（attention 全掩码 → NaN），与上面的缺失感知消融开关无关
        self.e_null = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.e_null, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True)
        # norm_first=True 本就无法走 nested tensor 快路径，显式关闭以避免每次构造都告警
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(num_layers),
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, a: torch.Tensor,
                b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x (B,T,d_in)``、``a``/``b`` ``(B,T) bool`` -> ``(H (B,T,d_model), all_missing (B,) bool)``。

        ``all_missing[i] = (Σ_t a[i,t] == 0)``：该模态整段不可用，跳过 self-attention。
        """
        if x.dim() != 3 or a.shape != b.shape or a.shape[0] != x.size(0) or a.shape[1] != x.size(1):
            raise ValueError(f"形状不匹配：x={tuple(x.shape)}, a={tuple(a.shape)}, b={tuple(b.shape)}")
        t_len = x.size(1)
        if t_len > self.max_len:
            raise ValueError(f"序列长度 {t_len} 超过 max_len={self.max_len}")

        a = a.to(torch.bool)
        b = b.to(torch.bool)
        h = self.proj(x) + self.pos[:, :t_len]
        if self.missing_aware_embed:      # 消融开关：关闭则不加任何可用性嵌入（等价于直接送 x）
            valid = a.unsqueeze(-1).to(h.dtype)
            missing = (b & ~a).unsqueeze(-1).to(h.dtype)
            pad = (~b).unsqueeze(-1).to(h.dtype)
            h = h + valid * self.e_valid + missing * self.e_missing + pad * self.e_pad

        all_missing = ~a.any(dim=1)                       # (B,)
        out = h.new_zeros(h.shape)
        keep = ~all_missing
        if bool(keep.any()):
            # 消融开关 mask_key_padding=False：缺失/padding 帧不再被 self-attention 屏蔽
            kpm = ~a[keep] if self.mask_key_padding else None
            out[keep] = self.norm(self.encoder(h[keep], src_key_padding_mask=kpm))
        n_all_missing = int(all_missing.sum())
        if n_all_missing:
            out[all_missing] = self.e_null.expand(n_all_missing, t_len, -1)
        return out, all_missing
