"""可用性感知动态融合（MR-Net ③，方案设计.md §3.5）。

.. code-block:: text

    z_m = masked_mean(H_m, a_m)                    # 缺失帧不参与池化
    g   = [z_t; z_a; z_v; u_t; u_a; u_v; r_L]
    s   = MLP(g)
    g_m = 1[Σ_t a_{m,t} > 0]                       # 硬屏蔽：物理上不存在的信息不参与融合
    s'_m = s_m (g_m=1) / -inf (g_m=0)
    w   = softmax(s'),  z = Σ_m w_m z_m

- ``u_m = Σ_t a_{m,t} / (L_m + ε)``：逐模态相对可用率，``L_m`` 为该模态**自身支撑长度**
  （模型侧由 ``support`` 求和得到，与 ``masks.modality_lengths`` 的定义一致）；
- ``r_L = L_hat / T``：长度比，``L_hat = max_m L_m``（由 ``support`` 求和取 max 得到）；把
  "句子短"与"缺失严重"分开（P1）；
- **三模态全缺失 safeguard**：``Σ_m g_m = 0`` 时跳过融合（``w ≡ 0``、``z ≡ 0``），由
  :class:`MRNet` 输出全局先验，并计数。此时不会出现 softmax 全 ``-inf`` 的 NaN。

消融开关（F2；默认值 = F0v2 行为，均不改变数值路径）
--------------------------------------------------
- ``use_availability=True``（默认）：门控输入 ``g = [z_t;z_a;z_v;u_t;u_a;u_v;r_L]``；
  置 ``False`` 则 ``g = [z_t;z_a;z_v]``（不含逐模态可用率 ``u_m`` 与长度比 ``r_L``），
  即"看不到缺失情况"的普通融合；
- ``hard_mask=True``（默认）：对 ``g_m=0`` 的模态 ``s'_m = -inf``（softmax 后 ``w_m`` 严格为 0）；
  置 ``False`` 退化为普通 softmax（不可用模态仍可能分到权重，其 ``z_m`` 为 all-missing 时的
  ``e_null``，故数值仍有限）。
- 与上面两个开关无关、**必须保留**：``safe = avail.any(dim=1)`` 的 safeguard 分支——三模态全缺失
  时 ``w ≡ 0``、``z ≡ 0``，由 :class:`MRNet` 用全局先验替代输出。这是数值兜底（无可用模态时
  门控输入不可信），不是"缺失感知机制增益"。
"""
from __future__ import annotations

import torch
import torch.nn as nn


def masked_mean(h: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """序列维掩码均值：``h (B,L,d)``、``mask (B,L) bool`` True=有效（None 表示全有效）。

    分母 ``clamp(min=1)``：整行被屏蔽时返回 0 向量（该行必然走 all-missing/safeguard 分支，
    其 pooled 表示由调用方替换为 ``e_null`` 或全局先验）。
    """
    if mask is None:
        return h.mean(dim=1)
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class AvailabilityAwareFusion(nn.Module):
    """``(z_m, a_m) -> (z_fuse, w, safe)``；``safe=False`` 表示三模态全缺失。

    消融开关（默认 = F0v2 行为）：``use_availability``（门控输入是否含 ``u_m``/``r_L``）、
    ``hard_mask``（是否对不可用模态做 ``-inf`` 硬屏蔽，见模块 docstring）。
    """

    def __init__(self, d_model: int = 128, num_modalities: int = 3, dropout: float = 0.1,
                 use_availability: bool = True, hard_mask: bool = True):
        super().__init__()
        self.num_modalities = int(num_modalities)
        self.use_availability = bool(use_availability)
        self.hard_mask = bool(hard_mask)
        # z_* + （可选）u_* + r_L
        in_dim = d_model * self.num_modalities + (
            self.num_modalities + 1 if self.use_availability else 0)
        self.gate = nn.Sequential(
            nn.Linear(in_dim, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, self.num_modalities),
        )

    def forward(self, zs: list[torch.Tensor], avail: torch.Tensor,
                u: torch.Tensor, r_l: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``zs``：k 个 ``(B,d)``；``avail (B,k) bool``（== g_m）；``u (B,k)``；``r_l (B,)``。

        ``use_availability=False`` 时 ``u``/``r_l`` 被忽略（调用方仍照常传入，签名不变）。

        返回 ``(z (B,d), w (B,k), safe (B,) bool)``。``safe`` 为 False 的行 ``w ≡ 0``、
        ``z ≡ 0``，语义为"无任何可用模态，请用全局先验"。``safe`` 为 True 的行满足
        ``w.sum() == 1``；``hard_mask=True`` 时不可用模态 ``w == 0``（严格 0，``exp(-inf) == 0``），
        ``hard_mask=False`` 时不可用模态也可分到权重（普通 softmax）。
        """
        if len(zs) != self.num_modalities:
            raise ValueError(f"需要 {self.num_modalities} 个模态向量，实际 {len(zs)}")
        avail = avail.to(torch.bool)
        if avail.shape != (zs[0].size(0), self.num_modalities):
            raise ValueError(f"avail 应为 {(zs[0].size(0), self.num_modalities)}，实际 {tuple(avail.shape)}")
        parts = [*zs]
        if self.use_availability:
            parts += [u.to(zs[0].dtype), r_l.to(zs[0].dtype).unsqueeze(-1)]
        g = torch.cat(parts, dim=-1)
        logits = self.gate(g)                                        # (B,k)
        safe = avail.any(dim=1)                                      # (B,)
        w = torch.zeros_like(logits)
        if bool(safe.any()):
            if self.hard_mask:
                masked = logits[safe].masked_fill(~avail[safe], float("-inf"))
            else:
                masked = logits[safe]                                # 普通 softmax（无硬屏蔽）
            w[safe] = torch.softmax(masked, dim=-1).to(w.dtype)
        z_stack = torch.stack(zs, dim=1)                             # (B,k,d)
        z = (w.unsqueeze(-1) * z_stack).sum(dim=1)
        return z, w, safe
