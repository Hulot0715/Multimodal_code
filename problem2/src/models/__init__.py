"""问题二阶段 2：MR-Net（缺失鲁棒多模态情感网络）模型定义。

链路：``X_m -> Missing-Aware Encoder -> Masked Cross Attention -> Availability-Aware Fusion``
-> ``{Regression, Classification}``，训练额外挂轻量 MLP 重建（``recon.py``）。

模块划分（与 方案设计.md §3 一一对应）：

======================  ==========================================================
``encoders``            ① 缺失感知编码器（三状态可用性嵌入 + all-missing 分支）
``cross_attention``     ② mask-aware cross-attention（KV 全屏蔽时按行跳过，绝不 NaN）
``fusion``              ③ 可用性感知融合（u_m / r_L 门控 + 硬屏蔽 + 全缺失 safeguard）
``recon``               ④ 跨模态增强表示 + MLP 重建解码器（仅训练）
``model``               MR-Net 总装 + 双头 + 损失（含 L_con / L_pc 开关项）
======================  ==========================================================
"""
from .encoders import MissingAwareEncoder
from .cross_attention import MaskedCrossAttention
from .fusion import AvailabilityAwareFusion, masked_mean
from .recon import CrossModalReconstruction, masked_recon_loss
from .model import (MRNet, MRNetConfig, ClassificationHead, RegressionHead,
                    clip_predictions, global_b_from_support)

__all__ = [
    "MissingAwareEncoder", "MaskedCrossAttention", "AvailabilityAwareFusion", "masked_mean",
    "CrossModalReconstruction", "MRNet", "MRNetConfig", "ClassificationHead", "RegressionHead",
    "clip_predictions", "global_b_from_support", "masked_recon_loss",
]
