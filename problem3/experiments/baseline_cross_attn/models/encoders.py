"""ModalityEncoder：输入投影 + 可学习位置编码 + TransformerEncoder。

mask 约定：key_padding_mask 为 PyTorch 约定（True=屏蔽），由调用方对有效帧 mask 取反后传入。
need_weights 始终为 False，保证 torch 2.x 走 SDPA 高效路径（不显式物化 L×L 注意力矩阵，
是 8GB 显存可行的前提，见方案设计.md 1.5 节）。
"""
import torch
import torch.nn as nn


class ModalityEncoder(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 2, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, L, input_dim)；key_padding_mask: (B, L) True=屏蔽。返回 (B, L, d_model)。"""
        h = self.proj(x) + self.pos[:, : x.size(1)]
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        return self.norm(h)
