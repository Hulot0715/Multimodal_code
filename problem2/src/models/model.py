"""MR-Net 总装（问题二阶段 2，方案设计.md §3.1/§3.6/§3.8）。

.. code-block:: text

    X_m ─①缺失感知编码器─> H_m ─②mask-aware cross-attn─> ③可用性感知融合 ─> 双头
                          └─④跨模态增强 + MLP 重建（仅训练，λ_r·L_rec）

主路径的跨模态交互口径（**设计决定，需与论文一致**）：② 的 ``Q=H_text``、
``K=V=[H_audio,H_vision]``，输出为**文本 token 维**的注意力结果，故残差后只更新文本表示
``H_text ← LN(H_text + Attn(H_text, [H_a,H_v]))``；音频/视觉的 pooled 表示仍取自各自的编码器
输出（训练期它们通过 ④ 的跨模态增强表示获得对方信息，F0-b 的 learned fusion query 开启时
则在推理期也获得）。该口径与 problem3 baseline（``Q=H_text``）一致，且完全保留了"文本亦可能
局部缺失"时的信息通路：文本整段缺失时其 token 表示是 ``e_null``，仍可作为 query 去聚合
音频/视觉的可用信息。

其它冻结口径：
- 回归头输出 **raw**，forward 内**绝不 clamp**（越界梯度不为 0）；评价/提交用
  :func:`clip_predictions` 截到 ``[-3,3]``（§3.6、R-13）；
- 三模态全缺失 safeguard：跳过融合，回归输出 ``y_mean + prior_bias``（全局先验，仍为 raw），
  分类输出可学习 ``cls_prior``，并计数（§3.5）；
- 损失 ``L = L_reg + λ_c·L_CE + λ_r·L_rec + λ_s·L_con + λ_p·L_pc``，其中 ``λ_s/λ_p`` 仅作消融，
  默认 0（§3.8）；
- ``L_con`` 用 clean–masked 表示一致性（stop-grad 在 clean 侧），需要额外一次 clean 前向，
  故仅在 ``λ_s > 0`` 时执行（§3.7 的成本声明）；
- **F2 消融开关**（``MRNetConfig`` 的 ``missing_aware_embed`` / ``mask_key_padding`` /
  ``gate_use_availability`` / ``hard_mask``，默认全 ``True`` = 上面的 F0v2 行为）只增不减地
  关闭缺失嵌入、注意力屏蔽与门控的可用性输入和硬屏蔽；数值兜底（逐模态 all-missing 取 ``e_null``、三模态全缺失取
  全局先验）在任何开关组合下都保留，见 ``encoders``/``fusion`` 模块 docstring。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..masks import MODALITIES
from .cross_attention import MaskedCrossAttention
from .encoders import MissingAwareEncoder
from .fusion import AvailabilityAwareFusion, masked_mean
from .recon import CrossModalReconstruction, masked_recon_loss


@dataclass
class MRNetConfig:
    """MVP 模型冻结超参（方案设计.md §1.5/§3；F0 主线）。

    消融开关：``use_fusion_query``（F0-b，默认关闭）、``use_cross``（F4，去 cross-attention）、
    ``learnable_pad_embedding``（默认 False，``e_pad ≡ 0``，见 ``encoders`` 模块 docstring）。
    ``lambda_con`` / ``lambda_pc`` 只在此处留有默认值 0；实际权重由 ``TrainConfig`` 给出。

    **F2 消融开关（默认值 = F0v2 现有行为，即全部 ``True``）**：
    ``missing_aware_embed`` / ``mask_key_padding`` / ``gate_use_availability`` / ``hard_mask``。
    四项全置 ``False`` 为 F2，保留掩码池化、普通动态门控和重建分支：
    编码器不加 ``e_valid``/``e_missing``/``e_pad`` 且不屏蔽缺失帧、cross-attn 不传
    ``key_padding_mask``、门控输入只有 ``[z_t;z_a;z_v]`` 且用普通 softmax。**与这些开关无关、
    必须保留**的是数值兜底：逐模态 all-missing 仍走可学习 ``e_null`` 并跳过 attention，
    三模态全缺失仍跳过融合、输出全局先验（见 ``encoders``/``fusion`` 模块 docstring）。
    """

    modalities: tuple = MODALITIES
    text_dim: int = 768
    audio_dim: int = 74
    vision_dim: int = 35
    t_len: int = 50
    d_model: int = 128
    nhead: int = 4
    enc_layers: int = 2
    cross_layers: int = 1
    dropout: float = 0.1
    learnable_pad_embedding: bool = False
    use_cross: bool = True
    use_fusion_query: bool = False
    recon_hidden: int = 256
    soft_polarity_k: float = 2.0
    soft_polarity_tau: float = 0.5
    # ---- F2 消融开关（默认 True = F0v2 行为不变）----------------------------------------
    missing_aware_embed: bool = True    # False → 编码器不带 e_valid/e_missing/e_pad（直接送 x）
    mask_key_padding: bool = True       # False → self-attn / cross-attn 不传 key_padding_mask
    gate_use_availability: bool = True  # False → 门控输入只用 [z_t;z_a;z_v]（不含 u_m/r_L）
    hard_mask: bool = True              # False → 门控不做 -inf 硬屏蔽（普通 softmax）

    def __post_init__(self) -> None:
        self.modalities = tuple(self.modalities)
        if self.modalities != MODALITIES:
            raise ValueError(f"modalities 必须严格等于 {MODALITIES}（掩码行序与之绑定），"
                             f"实际 {self.modalities}")
        if int(self.d_model) % int(self.nhead):
            raise ValueError(f"d_model={self.d_model} 必须能被 nhead={self.nhead} 整除")

    def dims(self) -> dict:
        return {"text": int(self.text_dim), "audio": int(self.audio_dim),
                "vision": int(self.vision_dim)}


class RegressionHead(nn.Module):
    """情感强度回归头：输出 **raw**（无界，forward 内不 clamp）。"""

    def __init__(self, d_model: int = 128, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


class ClassificationHead(nn.Module):
    """三分类头（Negative:0 / Neutral:1 / Positive:2）。"""

    def __init__(self, d_model: int = 128, hidden: int = 64, num_classes: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, num_classes))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def global_b_from_support(support: torch.Tensor) -> torch.Tensor:
    """由逐模态支撑 ``(B,3,T)`` 得到全局基础有效掩码 ``b_t = 1[t < max_m L_m]``（分析量 r_L 用）。"""
    l_hat = support.sum(dim=-1).max(dim=-1).values                       # (B,)
    idx = torch.arange(support.size(-1), device=support.device)[None, :]
    return idx < l_hat[:, None]


def clip_predictions(pred):
    """评价/提交口径：回归输出截到 ``[-3,3]``；支持 ``torch.Tensor`` 与 numpy 数组。"""
    if isinstance(pred, torch.Tensor):
        return pred.clamp(-3.0, 3.0)
    return np.clip(np.asarray(pred, dtype=np.float64), -3.0, 3.0)


def strength_to_polarity(pred) -> np.ndarray:
    """由强度得到硬极性标签：``<0 -> 0`` / ``==0 -> 1`` / ``>0 -> 2``（赛题标签约定）。"""
    p = np.asarray(pred, dtype=np.float64)
    return np.where(p < 0, 0, np.where(p > 0, 2, 1)).astype(np.int64)


def agreement_rate(pred_clip, cls_logits) -> float:
    """回归–分类一致率 ``Agreement = 1/N Σ 1[sign(ŷ) == argmax 极性]``（§3.6，无条件报告）。"""
    pol = strength_to_polarity(pred_clip)
    cls = np.asarray(cls_logits).argmax(axis=1)
    if pol.shape != cls.shape:
        raise ValueError(f"形状不一致：pred {pol.shape}, logits {cls.shape}")
    return float(np.mean(pol == cls))


def cosine_consistency(z_miss: torch.Tensor, z_clean: torch.Tensor,
                       valid: torch.Tensor | None = None) -> torch.Tensor:
    """``L_con = 1 - cos(z^miss, sg(z^clean))``（§3.7）；``valid`` 行才参与平均。"""
    cos = F.cosine_similarity(z_miss, z_clean.detach(), dim=-1, eps=1e-8)
    if valid is not None:
        cos = cos[valid.to(torch.bool)]
    if cos.numel() == 0:
        return z_miss.new_zeros(())
    return 1.0 - cos.mean()


def soft_polarity_kl(pred_raw: torch.Tensor, logits: torch.Tensor, k: float = 2.0,
                     tau: float = 0.5) -> torch.Tensor:
    """``L_pc = KL(p_soft ‖ softmax(logits))``（§3.6；软极性由截断后的强度构造，仅作消融）。"""
    y = pred_raw.clamp(-3.0, 3.0)
    p_neg = torch.sigmoid(-float(k) * (y + float(tau)))
    p_pos = torch.sigmoid(float(k) * (y - float(tau)))
    p_neu = (1.0 - p_neg - p_pos).clamp(min=0.0)
    p = torch.stack([p_neg, p_neu, p_pos], dim=-1)
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return F.kl_div(F.log_softmax(logits.float(), dim=-1), p, reduction="batchmean")


class MRNet(nn.Module):
    """缺失鲁棒多模态情感网络（MVP 主线，F0）。"""

    def __init__(self, cfg: MRNetConfig | None = None):
        super().__init__()
        self.cfg = cfg or MRNetConfig()
        c = self.cfg
        self.modalities = tuple(c.modalities)
        dims = c.dims()
        self.encoders = nn.ModuleDict({
            m: MissingAwareEncoder(dims[m], c.d_model, c.nhead, c.enc_layers, c.t_len,
                                   c.dropout, c.learnable_pad_embedding, name=m,
                                   missing_aware_embed=c.missing_aware_embed,
                                   mask_key_padding=c.mask_key_padding)
            for m in self.modalities
        })
        # ② 主路径：Q=H_text，K=V=[H_audio, H_vision]
        self.use_cross = bool(c.use_cross) and "text" in self.modalities
        self.cross_kv = tuple(m for m in ("audio", "vision") if m in self.modalities)
        if self.use_cross and self.cross_kv:
            self.cross_main = MaskedCrossAttention(c.d_model, c.nhead, c.cross_layers, c.dropout)
            self.cross_main_norm = nn.LayerNorm(c.d_model)
        # ② 可选 learned fusion query（F0-b，默认关闭）
        self.use_fusion_query = bool(c.use_fusion_query)
        if self.use_fusion_query:
            self.fusion_query = nn.Parameter(torch.zeros(1, 1, c.d_model))
            nn.init.trunc_normal_(self.fusion_query, std=0.02)
            self.fusion_query_attn = MaskedCrossAttention(c.d_model, c.nhead, 1, c.dropout)
            self.fusion_query_norm = nn.LayerNorm(c.d_model)
        # ③ 可用性感知融合
        self.fusion = AvailabilityAwareFusion(c.d_model, len(self.modalities), c.dropout,
                                              use_availability=c.gate_use_availability,
                                              hard_mask=c.hard_mask)
        # 双头
        self.reg_head = RegressionHead(c.d_model, dropout=c.dropout)
        self.cls_head = ClassificationHead(c.d_model, dropout=c.dropout)
        # ④ 重建（仅训练）
        self.recon = CrossModalReconstruction(dims, c.d_model, c.nhead, c.cross_layers,
                                              c.dropout, c.recon_hidden)
        # 三模态全缺失 safeguard 的全局先验
        self.register_buffer("y_mean", torch.zeros(()))
        self.prior_bias = nn.Parameter(torch.zeros(()))
        self.cls_prior = nn.Parameter(torch.zeros(3))

    # ----------------------------------------------------------------------------------
    def set_global_prior(self, y_mean: float) -> None:
        """写入训练集回归标签均值（safeguard 的全局先验，checkpoint 内随 buffer 保存）。"""
        with torch.no_grad():
            self.y_mean.fill_(float(y_mean))

    def forward(self, x: dict, a: torch.Tensor, support: torch.Tensor, *,
                compute_recon: bool = False) -> dict:
        """前向。

        参数
        ----
        x：{模态名 -> ``(B,T,d_m)``}；缺模态会报 KeyError（附件3 的文本由 BERT 缓存提供）；
        a：``(B,3,T) bool`` 当前可用掩码（True=可用）；
        support：``(B,3,T) bool`` **逐模态**基础有效掩码（clean 视图，模态自身支撑区间）；
        compute_recon：是否跑 ④ 重建分支（训练 True，评测/推理 False）。

        返回 dict：
        ``pred`` raw 回归输出 ``(B,)``；``cls_logits`` ``(B,3)``；``w`` 路由权重 ``(B,3)``；
        ``z`` 融合表示 ``(B,d)``；``z_mod`` {模态名 -> ``(B,d)``}；``h``/``h_eff`` 编码/交互后表示；
        ``all_missing`` ``(B,3) bool``；``safeguard`` ``(B,) bool``；``x_hat``/``h_tilde``
        （``compute_recon=False`` 时为 None）；``counts`` 各类 all-missing 计数。
        """
        mods = self.modalities
        a = a.to(torch.bool)
        support = support.to(torch.bool)
        b_size, n_mod, t_len = a.shape
        if n_mod != len(mods):
            raise ValueError(f"a 的模态维应为 {len(mods)}，实际 {n_mod}")
        if support.shape != a.shape:
            raise ValueError(f"support 应与 a 同形 {tuple(a.shape)}，实际 {tuple(support.shape)}")
        for m in mods:
            if m not in x:
                raise KeyError(f"缺少模态 {m!r} 的输入特征")
            if x[m].shape != (b_size, t_len, self.cfg.dims()[m]):
                raise ValueError(f"{m} 特征形状应为 {(b_size, t_len, self.cfg.dims()[m])}，"
                                 f"实际 {tuple(x[m].shape)}")

        a_m = {m: a[:, i] for i, m in enumerate(mods)}
        b_m = {m: support[:, i] for i, m in enumerate(mods)}

        # ① 缺失感知编码（含 all-missing 分支）
        h, all_missing = {}, {}
        for m in mods:
            h[m], all_missing[m] = self.encoders[m](x[m], a_m[m], b_m[m])
        all_missing_mat = torch.stack([all_missing[m] for m in mods], dim=1)      # (B,3)
        avail = ~all_missing_mat
        counts = {"n_all_missing": {m: int(all_missing[m].sum()) for m in mods},
                  "n_all_modalities_missing": int((~avail.any(dim=1)).sum()),
                  "n_cross_skip_main": 0, "n_cross_skip_recon": {}}

        # ② mask-aware cross attention（主路径：文本为 query）
        h_eff = dict(h)
        if self.use_cross and self.cross_kv:
            kv = torch.cat([h[m] for m in self.cross_kv], dim=1)
            # mask_key_padding=False（F2）：KV 不再按缺失位置屏蔽（缺失位置参与的注意力全开）
            kpm = (torch.cat([~a_m[m] for m in self.cross_kv], dim=1)
                   if self.cfg.mask_key_padding else None)
            out, skip = self.cross_main(h["text"], kv, kpm)
            h_eff["text"] = self.cross_main_norm(out)
            counts["n_cross_skip_main"] = int(skip.sum())

        # ② 可选 learned fusion query（F0-b）：c_m 与主路径输出相加后进入门控
        if self.use_fusion_query:
            for i, m in enumerate(mods):
                q = self.fusion_query.expand(b_size, 1, -1)
                c, _ = self.fusion_query_attn(q, h[m], ~a_m[m])
                upd = self.fusion_query_norm(h[m] + c)
                h_eff[m] = torch.where(avail[:, i].view(b_size, 1, 1), upd, h[m])

        # ③ 可用性感知池化 + 门控（硬屏蔽 + 全缺失 safeguard）
        z_mod_list, z_mod = [], {}
        for i, m in enumerate(mods):
            pooled = masked_mean(h_eff[m], a_m[m])
            pooled = torch.where(all_missing[m].unsqueeze(-1),
                                 self.encoders[m].e_null.squeeze(0).expand(b_size, -1), pooled)
            z_mod[m] = pooled
            z_mod_list.append(pooled)
        l_m = support.sum(dim=-1).to(torch.float32)                    # (B,3) 逐模态支撑长度
        u = a.sum(dim=-1).to(torch.float32) / (l_m + 1e-6)             # 相对可用率 u_m
        r_l = l_m.max(dim=1).values / float(t_len)                     # 长度比 r_L = L_hat / T
        z_fuse, w, safe = self.fusion(z_mod_list, avail, u, r_l)

        # ④ 双头（safeguard 行输出全局先验）
        pred_raw = self.reg_head(z_fuse)
        logits = self.cls_head(z_fuse)
        if not bool(safe.all()):
            prior_pred = (self.y_mean + self.prior_bias).expand_as(pred_raw).to(pred_raw.dtype)
            prior_logits = self.cls_prior.unsqueeze(0).expand_as(logits).to(logits.dtype)
            pred_raw = torch.where(safe, pred_raw, prior_pred)
            logits = torch.where(safe.unsqueeze(-1), logits, prior_logits)

        x_hat, h_tilde = None, None
        if compute_recon:
            x_hat, h_tilde, skipped = self.recon(h, a_m,
                                                  mask_key_padding=self.cfg.mask_key_padding)
            counts["n_cross_skip_recon"] = skipped

        return {"pred": pred_raw, "cls_logits": logits, "w": w, "z": z_fuse,
                "z_mod": z_mod, "h": h, "h_eff": h_eff, "all_missing": all_missing_mat,
                "safeguard": ~safe, "x_hat": x_hat, "h_tilde": h_tilde, "counts": counts}

    # ----------------------------------------------------------------------------------
    def loss_components(self, fwd: dict, y: torch.Tensor, y_cls: torch.Tensor, *,
                        train_cfg, q: torch.Tensor | None = None,
                        clean_x: dict | None = None, clean_support: torch.Tensor | None = None
                        ) -> tuple[torch.Tensor, dict]:
        """``L = L_reg + λ_c·CE + λ_r·L_rec + λ_s·L_con + λ_p·L_pc``（§3.8）。

        ``fwd`` 为 masked 视图前向结果；``clean_x``/``clean_support`` 给出 clean 视图
        （仅在 ``λ_s > 0`` 时使用，用于 §3.7 的一致性项）。
        返回 ``(total, parts)``，``parts`` 中各项为标量 tensor（含 ``n_rec_positions`` 计数）。
        """
        lam_c = float(getattr(train_cfg, "lambda_cls", 0.0))
        lam_r = float(getattr(train_cfg, "lambda_rec", 0.0))
        lam_s = float(getattr(train_cfg, "lambda_con", 0.0))
        lam_p = float(getattr(train_cfg, "lambda_pc", 0.0))

        parts: dict = {}
        reg = F.mse_loss(fwd["pred"], y)
        total = reg
        parts["loss_reg"] = reg

        if lam_c > 0.0:
            parts["loss_cls"] = F.cross_entropy(fwd["cls_logits"], y_cls)
            total = total + lam_c * parts["loss_cls"]
        else:
            parts["loss_cls"] = fwd["pred"].new_zeros(())

        n_pos = 0
        if lam_r > 0.0 and q is not None and clean_x is not None and fwd.get("x_hat") is not None:
            rec, n_pos = masked_recon_loss(fwd["x_hat"], clean_x, q)
            parts["loss_rec"] = rec
            total = total + lam_r * rec
        else:
            parts["loss_rec"] = fwd["pred"].new_zeros(())
        parts["n_rec_positions"] = n_pos

        if lam_s > 0.0 and clean_x is not None and clean_support is not None:
            clean_fwd = self.forward(clean_x, clean_support, clean_support, compute_recon=False)
            valid = (~fwd["safeguard"]) & (~clean_fwd["safeguard"])
            parts["loss_con"] = cosine_consistency(fwd["z"], clean_fwd["z"], valid=valid)
            total = total + lam_s * parts["loss_con"]
        else:
            parts["loss_con"] = fwd["pred"].new_zeros(())

        if lam_p > 0.0:
            parts["loss_pc"] = soft_polarity_kl(fwd["pred"], fwd["cls_logits"],
                                                self.cfg.soft_polarity_k,
                                                self.cfg.soft_polarity_tau)
            total = total + lam_p * parts["loss_pc"]
        else:
            parts["loss_pc"] = fwd["pred"].new_zeros(())

        return total, parts
