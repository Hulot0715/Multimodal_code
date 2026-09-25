"""DynamicGatedFusion：逐样本、逐模态的门控动态加权融合。

门控权重 w = softmax(MLP(concat(z_1..z_k))) ∈ (B, k)，每行和为 1，
即解释模块输出的"模态贡献度"。fusion_mode='mean' 时退化为固定平均（E3 消融）。
"""
import torch
import torch.nn as nn


def masked_mean(h: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """对序列维做 mask 加权平均。h: (B, L, d)；mask: (B, L) True=有效，None 表示全部有效。"""
    if mask is None:
        return h.mean(dim=1)
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class DynamicGatedFusion(nn.Module):
    def __init__(self, d_model: int = 128, num_modalities: int = 3, mode: str = "gated"):
        super().__init__()
        assert mode in ("gated", "mean")
        self.mode = mode
        self.num_modalities = num_modalities
        self.gate = nn.Sequential(
            nn.Linear(d_model * num_modalities, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_modalities),
        )
        self.out = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))

    def forward(self, zs: list[torch.Tensor]):
        """zs: k 个 (B, d) 模态级向量。返回 (z_fuse (B, d), w (B, k))。"""
        zcat = torch.cat(zs, dim=-1)
        if self.mode == "gated":
            w = torch.softmax(self.gate(zcat), dim=-1)
        else:
            w = torch.full((zcat.size(0), len(zs)), 1.0 / len(zs),
                           device=zcat.device, dtype=zcat.dtype)
        z = sum(w[:, i: i + 1] * z for i, z in enumerate(zs))
        return self.out(z), w
