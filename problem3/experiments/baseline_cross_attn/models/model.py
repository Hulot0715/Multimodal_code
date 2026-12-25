"""MultimodalEmotionNet：单模态编码 -> Cross Attention -> Dynamic Fusion -> 双头预测。

forward 返回 (pred, cls_logits, explain_dict)；explain_dict 键：
- modality_weight: (B, k) 门控权重（模态贡献度），modality_names: 对应模态名
- attn_a2t / attn_v2t: (B, heads, 50, 500) cross-attention 权重（启用时）
- attn_t2a / attn_t2v: (B, heads, 500, 50) 反向交互权重（use_reverse_cross=True 时）

消融开关（见 src/config.py ModelConfig）：
- modalities: 使用的模态子集（E1 单模态）
- use_cross: False 时跳过 cross-attention 直接融合编码表示（E2）
- fusion_mode: "gated" / "mean"（E3）
- use_reverse_cross: 反向交互（E5）
"""
import torch
import torch.nn as nn

from .cross_attention import CrossAttentionBlock
from .encoders import ModalityEncoder
from .fusion import DynamicGatedFusion, masked_mean
from .heads import ClassificationHead, RegressionHead


class MultimodalEmotionNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.modalities = list(cfg.modalities)
        d = cfg.d_model

        dims = {"text": cfg.text_dim, "audio": cfg.audio_dim, "vision": cfg.vision_dim}
        lens = {"text": cfg.text_len, "audio": cfg.audio_len, "vision": cfg.vision_len}
        self.encoders = nn.ModuleDict({
            m: ModalityEncoder(dims[m], d, cfg.nhead, cfg.enc_layers, lens[m], cfg.dropout)
            for m in self.modalities
        })

        # cross-attention 以文本为语义锚点（Q=Ht），需要文本模态在场
        self.use_cross = cfg.use_cross and "text" in self.modalities
        self.cross_kv = [m for m in ("audio", "vision")
                         if m in self.modalities and m != "text"]
        if self.use_cross:
            self.cross_fwd = nn.ModuleDict({
                m: CrossAttentionBlock(d, cfg.nhead, cfg.cross_layers, cfg.dropout)
                for m in self.cross_kv
            })
            self.use_reverse = cfg.use_reverse_cross
            if self.use_reverse:
                self.cross_rev = nn.ModuleDict({
                    m: CrossAttentionBlock(d, cfg.nhead, cfg.cross_layers, cfg.dropout)
                    for m in self.cross_kv
                })

        self.fusion = DynamicGatedFusion(d, len(self.modalities), cfg.fusion_mode)
        self.reg_head = RegressionHead(d, dropout=cfg.dropout)
        self.cls_head = ClassificationHead(d, dropout=cfg.dropout)

    def forward(self, text=None, audio=None, vision=None,
                audio_mask=None, vision_mask=None, text_mask=None):
        """mask 约定：text_mask / audio_mask / vision_mask 为 True=有效（dataset 约定），
        本方法内部统一取反为 PyTorch 的 key_padding_mask（True=屏蔽）。

        text_mask 仅在 cfg.use_text_mask=True（E_textmask 条件实验）时生效：文本编码器
        加 src_key_padding_mask，且对文本位置的池化改 masked mean。默认 False 时
        text_mask 被忽略 → E0 前向逐位不变。"""
        cfg = self.cfg
        if cfg.use_text_mask and "text" in self.modalities and text_mask is None:
            raise ValueError("use_text_mask=True 时必须传入 text_mask")
        feats = {"text": text, "audio": audio, "vision": vision}
        valid_masks = {"text": text_mask if cfg.use_text_mask else None,
                       "audio": audio_mask, "vision": vision_mask}

        # 1) 单模态编码
        H, kpm = {}, {}
        for m in self.modalities:
            vm = valid_masks[m]
            kpm[m] = ~vm if vm is not None else None  # True=屏蔽
            H[m] = self.encoders[m](feats[m], kpm[m])

        # 2) cross-attention：文本为锚点，音频/视觉向文本对齐
        explain = {}
        z = {}
        if self.use_cross:
            for m in self.cross_kv:
                H_cross, attn = self.cross_fwd[m](H["text"], H[m], kpm[m])
                explain[f"attn_{m[0]}2t"] = attn          # (B, heads, 50, 500)
                if self.use_reverse:
                    H_rev, attn_rev = self.cross_rev[m](H[m], H["text"], kpm["text"])
                    explain[f"attn_t2{m[0]}"] = attn_rev  # (B, heads, 500, 50)
                    z[m] = masked_mean(H_rev, valid_masks[m])
                else:
                    # Q 为文本位置，池化同样受 text mask 约束（None 时等价 .mean(dim=1)）
                    z[m] = masked_mean(H_cross, valid_masks["text"])
            z["text"] = masked_mean(H["text"], valid_masks["text"])
        else:
            for m in self.modalities:
                z[m] = masked_mean(H[m], valid_masks[m])

        # 3) 动态门控融合
        zs = [z[m] for m in self.modalities]
        z_fuse, w = self.fusion(zs)
        explain["modality_weight"] = w
        explain["modality_names"] = list(self.modalities)

        # 4) 双头预测
        pred = self.reg_head(z_fuse)
        cls_logits = self.cls_head(z_fuse)
        return pred, cls_logits, explain
