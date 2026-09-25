"""CrossAttentionBlock：MultiheadAttention + 残差 + LayerNorm，保留注意力权重供解释模块使用。

注意力矩阵形状 (B, heads, Lq, Lkv)：默认 Q 为文本（Lq=50），KV 为音频/视觉（Lkv=500），
规模 (B,4,50,500) 约 12.8MB，显存可承受；这与 self-attention 的 (B,4,500,500) 不同，可以
安全地 need_weights=True。
"""
import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.attns = nn.ModuleList([
            nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

    def forward(self, query: torch.Tensor, kv: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None):
        """query: (B, Lq, d)，kv: (B, Lkv, d)；key_padding_mask: (B, Lkv) True=屏蔽。

        返回 (out (B, Lq, d), attn (B, heads, Lq, Lkv))。
        """
        out, attn = query, None
        for attn_layer, norm in zip(self.attns, self.norms):
            o, attn = attn_layer(
                out, kv, kv,
                key_padding_mask=key_padding_mask,
                need_weights=True,
                average_attn_weights=False,  # 保留多头以便解释分析
            )
            out = norm(out + o)
        return out, attn
