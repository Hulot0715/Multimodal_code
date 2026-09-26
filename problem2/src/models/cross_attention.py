"""Mask-aware cross-attention（MR-Net ②，方案设计.md §3.3）。

两条用法共用同一个模块：

1. **主路径**：``Q=H_text``、``K=V=[H_audio, H_vision]``、``key_padding_mask=~a``
   （音频/视觉的掩码在 KV 维拼接，见 :meth:`MRNet.forward`）；
2. **重建分支**：``Q=H_m``、``K=V=[H_j]_{j≠m}``（§3.4 的跨模态增强表示）；
3. **可选 learned fusion query（F0-b）**：``Q=q_f``、``K=V=H_m``。

数值红线（P0）：若某行的 KV **全部**被屏蔽，注意力 softmax 在整行上都是 ``-inf``，会产出
NaN。本模块按行检测该情形并**跳过**注意力（``out == query``，逐位相等）。因此
``H̃_m = out`` 天然满足方案设计 §3.4 的"配对模态全不可用时 ``H̃_m = H_m``"。

``need_weights=False``：torch 2.x 走 SDPA 高效路径，不显式物化 ``L×L`` 注意力矩阵
（8 GB 显存可行的前提，与 problem3 口径一致）。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MaskedCrossAttention(nn.Module):
    """``out = Q + Σ_l Attn_l(Q, KV, KV; kpm)``；KV 全屏蔽的行原样返回 ``Q``。"""

    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        self.attns = nn.ModuleList([
            nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            for _ in range(int(num_layers))
        ])

    def forward(self, query: torch.Tensor, kv: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """``query (B,Lq,d)``、``kv (B,Lkv,d)``、``key_padding_mask (B,Lkv)`` True=屏蔽。

        返回 ``(out (B,Lq,d), skip (B,) bool)``；``skip`` 为 True 的行表示 KV 全不可用，
        该行 ``out == query``（逐位相等，含残差形式）。
        """
        if kv.size(0) != query.size(0):
            raise ValueError(f"batch 不一致：query={tuple(query.shape)}, kv={tuple(kv.shape)}")
        skip = (torch.zeros(query.size(0), dtype=torch.bool, device=query.device)
                if key_padding_mask is None else key_padding_mask.to(torch.bool).all(dim=1))
        out = query
        for attn in self.attns:
            if bool(skip.any()):
                step = torch.zeros_like(out)
                keep = ~skip
                if bool(keep.any()):
                    sub_mask = None if key_padding_mask is None else key_padding_mask[keep]
                    # autocast 下 MultiheadAttention 输出 bf16，而 query 可能是 fp32（位置编码为 fp32）
                    step[keep] = attn(out[keep], kv[keep], kv[keep],
                                      key_padding_mask=sub_mask, need_weights=False)[0].to(out.dtype)
                out = out + step
            else:
                o = attn(out, kv, kv, key_padding_mask=key_padding_mask,
                         need_weights=False)[0]
                out = out + o.to(out.dtype)
        return out, skip
