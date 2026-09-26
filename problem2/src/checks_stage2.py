"""问题二 阶段 2 自检脚本（MR-Net 数值与语义红线）。

用法（在 ``problem2/`` 目录下、conda 环境 ``multimodal``）::

    python -m src.checks_stage2                 # 全部合成检查（CPU，数秒）
    python -m src.checks_stage2 --skip-backward # 跳过含反向传播的检查（更快）

退出码：全部 PASS 返回 0，任一 FAIL 返回 1（供门禁使用）。

检查清单
  C1 all-missing 不产生 NaN：整模态缺失样本下输出全部有限；该模态 token 表示与 pooled 表示
     都等于可学习 ``e_null``；路由权重 ``w_m = 0``；同时验证 backward 无 NaN。
  C2 硬屏蔽：8 种可用性组合下不可用模态权重**严格为 0**，可用行 ``Σw = 1``，三模态全缺失行
     ``w ≡ 0``。
  C3 回归输出不 clamp：训练路径 raw 可 >3 / <-3（人工放大回归头偏置），forward 输出与回归头
     原始输出逐位一致；评价路径 :func:`clip_predictions` 才截到 [-3,3]。
  C4 三模态全缺失 safeguard：输出等于全局先验（``y_mean + prior_bias`` 与 ``cls_prior``），
     融合被跳过（``w ≡ 0``），计数正确，重建分支也有限。
  C5 早停分数数值鲁棒：``Corr = NaN`` 时 ``S_val`` 仍有限且有界于 [0,1]（端到端用常数预测
     触发 ``np.corrcoef`` 的 NaN，并检查 MAE 越界夹取）。
  C6 消融开关：``use_fusion_query=True``（F0-b）与 ``use_cross=False``（F4）两条路径输出有限、
     权重语义不变。
  C7 重建：``L_rec`` 只在 ``q=1`` 位置计算、按位置数归一、``q≡0`` 时为 0、非 q 位置改动不影响
     损失；配对模态全不可用时 ``H̃_m == H_m``（逐位相等）；``e_null`` 能通过重建分支获得梯度。
  C8 可用性嵌入：``e_pad ≡ 0`` 且不占参数（死参数论证）；padding 位置不进入 pooled 表示——
     改动 pad 位置特征后 ``z``/``pred``/``w`` 逐位不变。
  C9 端到端合成拟合：含 ``L_reg + λ_c·L_CE + λ_r·L_rec`` 的 12 步 AdamW，损失显著下降且梯度
     全部有限。
  C10 附件3 文本缓存（若已生成）：形状 ``(30,50,768) float32``、id 顺序与数据集一致。
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parents[1]          # problem2/
PROJECT_ROOT = ROOT.parent
for _p in (str(PROJECT_ROOT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # python -m src.checks_stage2
    from .masks import MODALITIES
    from .models.fusion import masked_mean
    from .models.model import (MRNet, MRNetConfig, agreement_rate, clip_predictions,
                               global_b_from_support, strength_to_polarity)
    from .models.recon import masked_recon_loss
    from .train import joint_score
except ImportError:  # python src/checks_stage2.py
    from src.masks import MODALITIES
    from src.models.fusion import masked_mean
    from src.models.model import (MRNet, MRNetConfig, agreement_rate, clip_predictions,
                                  global_b_from_support, strength_to_polarity)
    from src.models.recon import masked_recon_loss
    from src.train import joint_score

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from problem3.src.metrics import compute_all  # noqa: E402


class Reporter:
    """极简 PASS/FAIL 收集器（与 checks_stage1 同风格，不引入 pytest）。"""

    def __init__(self) -> None:
        self.results: list[tuple[str, bool, str]] = []

    def info(self, msg: str) -> None:
        print(f"      · {msg}")

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        ok = bool(ok)
        self.results.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        return ok

    def run(self, name: str, fn, **kwargs) -> None:
        try:
            fn(self, **kwargs)
        except Exception as exc:  # noqa: BLE001 - 单条检查失败不应中断整个脚本
            self.results.append((name, False, f"{type(exc).__name__}: {exc}"))
            print(f"  [FAIL] {name} — 异常 {type(exc).__name__}: {exc}")
            traceback.print_exc()

    def summary(self) -> int:
        n_fail = sum(1 for _, ok, _ in self.results if not ok)
        print("\n=== 汇总 ===")
        print(f"  检查项 {len(self.results)} 个：PASS {len(self.results) - n_fail}，FAIL {n_fail}")
        if n_fail:
            print("  失败项：")
            for name, ok, detail in self.results:
                if not ok:
                    print(f"    - {name} — {detail}")
        return 1 if n_fail else 0


# --------------------------------------------------------------------------------------
# 合成输入与工具
# --------------------------------------------------------------------------------------
def tiny_cfg(**kw) -> MRNetConfig:
    """小尺寸模型（CPU 秒级），结构与 F0 主线完全一致。"""
    base = dict(text_dim=16, audio_dim=8, vision_dim=6, t_len=8,
                d_model=32, nhead=4, enc_layers=2, cross_layers=1, recon_hidden=16)
    base.update(kw)
    return MRNetConfig(**base)


def synth_inputs(cfg: MRNetConfig, avail: np.ndarray, seed: int = 0,
                 support_len: int | None = None) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """由 ``(B,3) bool`` 可用性表构造输入。

    ``support`` = 每模态前 ``support_len`` 个位置（默认 ``T-2``）；``avail`` 为 False 的模态整段
    不可用（模拟整模态缺失）。不可用位置的特征置 0（与 ``normalize_with_avail`` 的第 (5) 步一致）。
    """
    avail = np.asarray(avail, dtype=bool)
    b_size = avail.shape[0]
    t_len = cfg.t_len
    sup_len = int(support_len if support_len is not None else t_len - 2)
    gen = torch.Generator().manual_seed(int(seed))
    dims = cfg.dims()
    support = torch.zeros(b_size, len(MODALITIES), t_len, dtype=torch.bool)
    support[:, :, :sup_len] = True
    a = support.clone()
    for i in range(len(MODALITIES)):
        a[~torch.as_tensor(avail[:, i]), i] = False
    x = {}
    for i, m in enumerate(MODALITIES):
        xi = torch.randn(b_size, t_len, dims[m], generator=gen)
        xi = xi * a[:, i].unsqueeze(-1).to(xi.dtype)      # 不可用位置置 0
        x[m] = xi
    return x, a, support


def make_q(cfg: MRNetConfig, b_size: int, mods=(0, 1, 2), positions=(1, 2)) -> torch.Tensor:
    """人工遮蔽真值 ``q (B,3,T)``：给定模态的给定位置置 True。"""
    q = torch.zeros(b_size, len(MODALITIES), cfg.t_len, dtype=torch.bool)
    for m in mods:
        for t in positions:
            q[:, m, t] = True
    return q


def all_finite(*tensors) -> bool:
    for t in tensors:
        if t is None:
            continue
        if not bool(torch.isfinite(t.float()).all()):
            return False
    return True


# --------------------------------------------------------------------------------------
# C1 all-missing 不产生 NaN
# --------------------------------------------------------------------------------------
def check_c1(rep: Reporter, backward: bool = True) -> None:
    cfg = tiny_cfg()
    model = MRNet(cfg).eval()
    avail = np.array([[False, True, True],      # text 整段缺失
                      [False, True, True],
                      [True, True, True],
                      [True, False, False]], dtype=bool)   # 后两行正常
    x, a, support = synth_inputs(cfg, avail, seed=1)
    q = make_q(cfg, x["text"].size(0))
    fwd = model(x, a, support, compute_recon=True)
    e_null = model.encoders["text"].e_null
    h_text = fwd["h"]["text"]
    z_text = fwd["z_mod"]["text"]
    am_text = fwd["all_missing"][:, 0]

    ok_finite = all_finite(fwd["pred"], fwd["cls_logits"], fwd["w"], fwd["z"],
                           *fwd["x_hat"].values())
    ok_null_h = bool(torch.allclose(h_text[am_text], e_null.squeeze(0).unsqueeze(0).expand(
        int(am_text.sum()), cfg.t_len, -1), atol=1e-7))
    ok_null_z = bool(torch.allclose(z_text[am_text], e_null.squeeze(0).expand(
        int(am_text.sum()), -1), atol=1e-7))
    ok_w0 = bool((fwd["w"][fwd["all_missing"]] == 0).all())
    ok_flag = bool(am_text[0]) and bool(am_text[1]) and not bool(am_text[2])
    ok_no_nan_mask = bool(not torch.isnan(h_text).any())
    ok_pool_zero = bool(torch.allclose(masked_mean(h_text[am_text], a[am_text, 0]),
                                       torch.zeros(int(am_text.sum()), cfg.d_model)))
    rep.check("C1 整模态缺失：输出有限、token/pooled 表示 = e_null、w_m=0、attention 无 NaN",
              ok_finite and ok_null_h and ok_null_z and ok_w0 and ok_flag and ok_no_nan_mask
              and ok_pool_zero,
              f"n_all_missing(text)={int(am_text.sum())}/{x['text'].size(0)}，"
              f"h==e_null={ok_null_h}, z==e_null={ok_null_z}, w_不可用==0={ok_w0}, "
              f"masked_mean 全缺失行==0={ok_pool_zero}")

    if backward:
        model.train()
        y = torch.zeros(x["text"].size(0))
        y_cls = torch.zeros(x["text"].size(0), dtype=torch.long)
        fwd2 = model(x, a, support, compute_recon=True)
        loss, parts = model.loss_components(fwd2, y, y_cls, train_cfg=_train_cfg(),
                                            q=q, clean_x=x, clean_support=support)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        ok_grad = bool(grads) and all(bool(torch.isfinite(g.float()).all()) for g in grads)
        rep.check("C1b 整模态缺失下 backward 不产生 NaN/Inf 梯度（含重建分支）",
                  ok_grad and np.isfinite(float(loss)),
                  f"loss={float(loss):.4f}, 有梯度的参数张量 {len(grads)} 个，全部有限={ok_grad}")


# --------------------------------------------------------------------------------------
# C2 硬屏蔽
# --------------------------------------------------------------------------------------
def check_c2(rep: Reporter) -> None:
    cfg = tiny_cfg()
    model = MRNet(cfg).eval()
    avail = np.array([[bool(i & 1), bool(i & 2), bool(i & 4)] for i in range(8)], dtype=bool)
    x, a, support = synth_inputs(cfg, avail, seed=2)
    fwd = model(x, a, support, compute_recon=False)
    w = fwd["w"]
    am = fwd["all_missing"]
    ok_zero = bool((w[am] == 0).all())                       # 不可用模态严格 0
    safe = ~fwd["safeguard"]
    ok_sum = bool(torch.allclose(w[safe].sum(dim=1), torch.ones(int(safe.sum()))))
    ok_unsafe = bool((w[~safe].abs().sum() == 0).all())      # 三模态全缺失行 w ≡ 0
    rep.check("C2 不可用模态权重严格为 0、可用行 Σw=1、三模态全缺失行 w≡0",
              ok_zero and ok_sum and ok_unsafe,
              f"8 种组合：w[不可用]==0 {ok_zero}；Σw==1 {ok_sum}（全缺失行 {int((~safe).sum())} 个 "
              f"→ w≡0 {ok_unsafe}）；示例 w[0]={w[0].tolist()}")

    wk = model.encoders["text"].e_valid
    rep.check("C2b 三状态嵌入互不相同（e_valid ≠ e_missing ≠ e_pad）",
              not bool(torch.allclose(model.encoders["text"].e_missing, wk))
              and not bool(torch.allclose(model.encoders["text"].e_missing, torch.zeros_like(wk))),
              f"e_missing 与 e_valid 的 L2 距离="
              f"{float((model.encoders['text'].e_missing - wk).norm()):.5f}")


# --------------------------------------------------------------------------------------
# C3 训练路径不 clamp、评价路径才 clip
# --------------------------------------------------------------------------------------
def check_c3(rep: Reporter) -> None:
    cfg = tiny_cfg()
    model = MRNet(cfg).eval()
    with torch.no_grad():                                   # 人工放大回归头偏置，制造越界 raw
        model.reg_head.net[-1].bias.fill_(10.0)
    avail = np.ones((4, 3), dtype=bool)
    x, a, support = synth_inputs(cfg, avail, seed=3)
    fwd = model(x, a, support, compute_recon=False)
    pred = fwd["pred"]
    head_raw = model.reg_head(fwd["z"])
    clipped = clip_predictions(pred)
    ok_equal = bool(torch.allclose(pred, head_raw, atol=1e-6))
    ok_out = bool(float(pred.max()) > 3.0)
    ok_clip = bool(float(clipped.max()) <= 3.0) and bool((clipped == 3.0).all())
    ok_diff = not bool(torch.allclose(pred, clipped))
    rep.check("C3 训练路径回归输出可越界（raw 未被 clamp），评价路径才 clip 到 [-3,3]",
              ok_equal and ok_out and ok_clip and ok_diff,
              f"raw ∈ [{float(pred.min()):.3f}, {float(pred.max()):.3f}]（>3 成立={ok_out}），"
              f"forward 输出 == 回归头原始输出={ok_equal}，"
              f"clip 后 ∈ [{float(clipped.min()):.3f}, {float(clipped.max()):.3f}]，raw≠clip={ok_diff}")

    # 反向：偏置置 -10 → raw < -3
    with torch.no_grad():
        model.reg_head.net[-1].bias.fill_(-10.0)
    fwd2 = model(x, a, support, compute_recon=False)
    rep.check("C3b raw < -3 侧同样不被 clamp",
              float(fwd2["pred"].min()) < -3.0
              and bool((clip_predictions(fwd2["pred"]) == -3.0).all()),
              f"raw min={float(fwd2['pred'].min()):.3f}")


# --------------------------------------------------------------------------------------
# C4 三模态全缺失 safeguard
# --------------------------------------------------------------------------------------
def check_c4(rep: Reporter) -> None:
    cfg = tiny_cfg()
    model = MRNet(cfg).eval()
    model.set_global_prior(0.7)
    with torch.no_grad():
        model.prior_bias.fill_(-0.2)
        model.cls_prior.copy_(torch.tensor([1.0, 2.0, 3.0]))
    avail = np.zeros((3, 3), dtype=bool)                    # 三模态全缺失
    x, a, support = synth_inputs(cfg, avail, seed=4)
    fwd = model(x, a, support, compute_recon=True)
    prior = float(model.y_mean + model.prior_bias)
    ok_prior = bool(torch.allclose(fwd["pred"], torch.full_like(fwd["pred"], prior), atol=1e-6))
    ok_logits = bool(torch.allclose(fwd["cls_logits"],
                                    model.cls_prior.unsqueeze(0).expand_as(fwd["cls_logits"]),
                                    atol=1e-6))
    ok_safe = bool(fwd["safeguard"].all()) and int(fwd["counts"]["n_all_modalities_missing"]) == 3
    ok_w = bool((fwd["w"].abs().sum() == 0))
    ok_am = bool(fwd["all_missing"].all())
    ok_finite = all_finite(fwd["pred"], fwd["cls_logits"], fwd["z"], *fwd["x_hat"].values())
    rep.check("C4 三模态全缺失 safeguard：输出全局先验、融合被跳过、计数正确、无异常",
              ok_prior and ok_logits and ok_safe and ok_w and ok_am and ok_finite,
              f"y_mean+prior_bias={prior:.4f}（pred 逐位相等={ok_prior}），"
              f"logits==cls_prior={ok_logits}，safeguard 计数={int(fwd['safeguard'].sum())}/3，"
              f"w≡0={ok_w}，输出有限={ok_finite}")

    # 混合 batch：全缺失行用先验，可用行走正常融合
    avail2 = np.array([[True, True, False], [False, False, False]], dtype=bool)
    x2, a2, s2 = synth_inputs(cfg, avail2, seed=5)
    fwd2 = model(x2, a2, s2, compute_recon=False)
    rep.check("C4b 混合 batch：仅全缺失行取先验，其余行仍由融合决定",
              bool(fwd2["safeguard"][1]) and not bool(fwd2["safeguard"][0])
              and bool(torch.allclose(fwd2["pred"][1], torch.tensor(prior), atol=1e-6))
              and not bool(torch.allclose(fwd2["pred"][0], torch.tensor(prior), atol=1e-6)),
              f"pred={[round(float(v), 4) for v in fwd2['pred']]} (先验={prior:.4f})")


# --------------------------------------------------------------------------------------
# C5 早停分数在 Corr=NaN 时有限
# --------------------------------------------------------------------------------------
def check_c5(rep: Reporter) -> None:
    s, nan = joint_score({"MAE": 1.0, "Corr": float("nan"), "Acc3": 0.5, "F1_macro": 0.4})
    expect = 0.25 * ((1 - 1.0 / 6) + 0.5 + 0.5 + 0.4)
    ok1 = np.isfinite(s) and nan and abs(s - expect) < 1e-12 and 0.0 <= s <= 1.0
    rep.check("C5 Corr=NaN 时 S_val 有限、有界且按 0 计（corr_nan=True）",
              ok1, f"S_val={s:.6f}（期望 {expect:.6f}）, corr_nan={nan}")

    # 端到端：常数预测 -> np.corrcoef 为 NaN（RuntimeWarning）
    pred = np.full(6, 0.25)
    label = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    logits = np.tile(np.array([[0.6, 0.3, 0.1]]), (6, 1))
    with np.errstate(invalid="ignore"):
        metrics = compute_all(clip_predictions(pred), label, logits, np.zeros(6, dtype=int))
    s2, nan2 = joint_score(metrics)
    rep.check("C5b 端到端：常数预测使 Corr=NaN，S_val 仍有限且 ∈ [0,1]",
              np.isnan(metrics["Corr"]) and nan2 and np.isfinite(s2) and 0.0 <= s2 <= 1.0,
              f"Corr={metrics['Corr']}, MAE={metrics['MAE']:.4f}, S_val={s2:.6f}")

    s3, _ = joint_score({"MAE": 6.5, "Corr": float("inf"), "Acc3": 0.0, "F1_macro": 0.0})
    s4, _ = joint_score({"MAE": -1.0, "Corr": -1.5, "Acc3": 1.0, "F1_macro": 1.0})
    rep.check("C5c 越界输入（MAE>6 / Corr=±Inf / MAE<0）下 S_val 仍 ∈ [0,1]",
              np.isfinite(s3) and 0.0 <= s3 <= 1.0 and np.isfinite(s4) and 0.0 <= s4 <= 1.0,
              f"S(MAE=6.5,Corr=Inf)={s3:.6f}, S(MAE=-1,Corr=-1.5)={s4:.6f}")


# --------------------------------------------------------------------------------------
# C6 消融开关
# --------------------------------------------------------------------------------------
def check_c6(rep: Reporter) -> None:
    avail = np.array([[False, True, True], [True, True, True], [False, False, False]], dtype=bool)
    out = {}
    for tag, kw in (("fusion_query", dict(use_fusion_query=True)),
                    ("no_cross", dict(use_cross=False)),
                    ("both_off", dict(use_cross=False, use_fusion_query=False))):
        cfg = tiny_cfg(**kw)
        model = MRNet(cfg).eval()
        x, a, support = synth_inputs(cfg, avail, seed=6)
        fwd = model(x, a, support, compute_recon=True)
        am = fwd["all_missing"]
        ok = (all_finite(fwd["pred"], fwd["cls_logits"], fwd["w"], fwd["z"])
              and bool((fwd["w"][am] == 0).all())
              and bool(torch.allclose(fwd["w"][~fwd["safeguard"]].sum(dim=1),
                                      torch.ones(int((~fwd["safeguard"]).sum())))))
        out[tag] = (ok, f"pred[:2]={[round(float(v), 4) for v in fwd['pred'][:2]]}")
        rep.check(f"C6 {tag}：输出有限、硬屏蔽语义不变（F0-b / F4 开关可用）",
                  ok, out[tag][1])


# --------------------------------------------------------------------------------------
# C7 重建
# --------------------------------------------------------------------------------------
def check_c7(rep: Reporter) -> None:
    cfg = tiny_cfg()
    model = MRNet(cfg).eval()
    b_size, t_len = 3, cfg.t_len
    x_hat = {m: torch.randn(b_size, t_len, cfg.dims()[m]) for m in MODALITIES}
    target = {m: torch.randn(b_size, t_len, cfg.dims()[m]) for m in MODALITIES}
    q = torch.zeros(b_size, len(MODALITIES), t_len, dtype=torch.bool)
    q[:, 0, 1:3] = True
    q[:, 1, 4] = True
    loss, n_pos = masked_recon_loss(x_hat, target, q)
    ref = (F.smooth_l1_loss(x_hat["text"][q[:, 0]], target["text"][q[:, 0]], reduction="mean", beta=1.0)
           + F.smooth_l1_loss(x_hat["audio"][q[:, 1]], target["audio"][q[:, 1]],
                              reduction="mean", beta=1.0))
    # 非 q 位置任意改动不影响损失
    target2 = {m: t.clone() for m, t in target.items()}
    target2["text"][~q[:, 0]] += 100.0
    target2["vision"] += 100.0
    loss2, _ = masked_recon_loss(x_hat, target2, q)
    q0 = torch.zeros_like(q)
    loss0, n0 = masked_recon_loss(x_hat, target, q0)
    rep.check("C7 L_rec 只在 q=1 位置、按命中元素数归一（与维度无关）、q≡0 时为 0",
              abs(float(loss) - float(ref)) < 1e-5 and n_pos == 9
              and abs(float(loss2) - float(loss)) < 1e-6
              and float(loss0) == 0.0 and n0 == 0,
              f"L_rec={float(loss):.6f}（手算参照 {float(ref):.6f}），命中位置 {n_pos}，"
              f"非 q 位置改动后 Δ={abs(float(loss2) - float(loss)):.2e}，q≡0 → {float(loss0):.6f}")

    # 维度无关性：三模态逐元素误差相同（0 vs 1）时，损失应与 d_m=16/8/6 无关（否则 text 768 维压垮 λ_r）
    xh = {"text": torch.zeros(1, 2, 16), "audio": torch.zeros(1, 2, 8),
          "vision": torch.zeros(1, 2, 6)}
    tg = {m: torch.ones_like(v) for m, v in xh.items()}
    qd = torch.zeros(1, 3, 2, dtype=torch.bool)
    qd[0, :, 0] = True
    l_dim, n_dim = masked_recon_loss(xh, tg, qd)
    expect_dim = 3 * float(F.smooth_l1_loss(torch.zeros(1), torch.ones(1), beta=1.0))
    rep.check("C7d L_rec 与特征维无关（逐位置标量对特征维取均值）",
              abs(float(l_dim) - expect_dim) < 1e-6 and n_dim == 3,
              f"d=16/8/6 且逐元素误差均为 1 时 L_rec={float(l_dim):.6f}（期望 {expect_dim:.6f}）")

    # 配对模态全不可用 -> H̃_m == H_m（逐位相等）
    avail = np.array([[True, False, False], [True, True, True]], dtype=bool)
    x, a, support = synth_inputs(cfg, avail, seed=7)
    fwd = model(x, a, support, compute_recon=True)
    h, ht = fwd["h"], fwd["h_tilde"]
    ok_text = bool(torch.equal(ht["text"][:1], h["text"][:1]))          # 第 0 行 a/v 全缺失
    ok_audio = not bool(torch.allclose(ht["audio"][1:2], h["audio"][1:2]))
    ok_shape = all(fwd["x_hat"][m].shape == (2, t_len, cfg.dims()[m]) for m in MODALITIES)
    ok_skip = int(fwd["counts"]["n_cross_skip_recon"]["text"]) == 1
    rep.check("C7b 配对模态全不可用时 H̃_m == H_m（逐位）；x_hat 形状与输入一致",
              ok_text and ok_audio and ok_shape and ok_skip,
              f"H̃_text[:1]==H_text[:1]={ok_text}，可用行的 H̃_audio≠H_audio={ok_audio}，"
              f"skip 计数={fwd['counts']['n_cross_skip_recon']}，x_hat 形状={dict((m, tuple(v.shape)) for m, v in fwd['x_hat'].items())}")

    # e_null 通过重建分支获得梯度（全模态缺失时 pooling/融合被屏蔽，只有重建能给 e_null 梯度）
    model.train()
    avail2 = np.array([[False, True, True]], dtype=bool)
    x2, a2, s2 = synth_inputs(cfg, avail2, seed=8)
    q2 = make_q(cfg, 1, mods=(0,), positions=(1, 2, 3))
    fwd2 = model(x2, a2, s2, compute_recon=True)
    loss2, _ = model.loss_components(fwd2, torch.zeros(1), torch.zeros(1, dtype=torch.long),
                                     train_cfg=_train_cfg(lam_c=0.0), q=q2,
                                     clean_x=x2, clean_support=s2)
    model.zero_grad(set_to_none=True)
    (0.0 * fwd2["pred"].sum() + loss2).backward()
    g = model.encoders["text"].e_null.grad
    ok_grad = g is not None and float(g.abs().sum()) > 0.0 and bool(torch.isfinite(g).all())
    rep.check("C7c e_null 经重建分支获得非零有限梯度（无死参数）",
              ok_grad,
              f"|∂L/∂e_null|₁={float(g.abs().sum()) if g is not None else 0.0:.3e}")


# --------------------------------------------------------------------------------------
# C8 三状态嵌入与 padding 无关性
# --------------------------------------------------------------------------------------
def check_c8(rep: Reporter) -> None:
    cfg = tiny_cfg()
    model = MRNet(cfg).eval()
    named = dict(model.named_parameters())
    has_pad_param = any(k.endswith("e_pad") for k in named)
    enc = model.encoders["audio"]
    ok_zero = bool(torch.equal(enc.e_pad, torch.zeros_like(enc.e_pad)))
    rep.check("C8 e_pad ≡ 0 且不占可训练参数（padding 位置无梯度通路，故不做可学习向量）",
              ok_zero and not has_pad_param,
              f"e_pad 全零={ok_zero}，可训练参数中含 e_pad={has_pad_param}")

    avail = np.ones((2, 3), dtype=bool)
    x, a, support = synth_inputs(cfg, avail, seed=9, support_len=cfg.t_len - 3)
    a[0, 2, 0] = False                                     # 视觉位置 0 不可用（真实缺失）
    x["vision"][0, 0] = 0.0
    fwd = model(x, a, support, compute_recon=False)
    x2 = {m: t.clone() for m, t in x.items()}
    pad = ~support[:, 2]                                   # 视觉 padding 位置
    x2["vision"][pad] += 7.5                               # 改动 pad 位置特征
    fwd2 = model(x2, a, support, compute_recon=False)
    ok_z = bool(torch.allclose(fwd["z"], fwd2["z"], atol=1e-6))
    ok_pred = bool(torch.allclose(fwd["pred"], fwd2["pred"], atol=1e-6))
    ok_w = bool(torch.allclose(fwd["w"], fwd2["w"], atol=1e-6))
    z_manual = (fwd["h_eff"]["vision"][0] * a[0, 2].unsqueeze(-1)).sum(0) / a[0, 2].sum()
    ok_pool = bool(torch.allclose(fwd["z_mod"]["vision"][0], z_manual, atol=1e-6))
    rep.check("C8b padding 位置不进入 pooled 表示：改动 pad 特征后 z / pred / w 逐位不变",
              ok_z and ok_pred and ok_w and ok_pool,
              f"Δz={float((fwd['z'] - fwd2['z']).abs().max()):.2e}，"
              f"Δpred={float((fwd['pred'] - fwd2['pred']).abs().max()):.2e}，"
              f"z_vision == masked_mean 手算={ok_pool}")


# --------------------------------------------------------------------------------------
# C9 端到端合成拟合
# --------------------------------------------------------------------------------------
def _train_cfg(lam_c: float = 0.3, lam_r: float = 0.2, lam_s: float = 0.0,
               lam_p: float = 0.0):
    from dataclasses import dataclass

    @dataclass
    class _T:
        lambda_cls: float = lam_c
        lambda_rec: float = lam_r
        lambda_con: float = lam_s
        lambda_pc: float = lam_p
    return _T()


def check_c9(rep: Reporter) -> None:
    torch.manual_seed(11)
    cfg = tiny_cfg()
    model = MRNet(cfg)
    model.train()
    # 目标：由文本模态前两帧的均值决定（可学），并叠加少量音频/视觉信号
    b_size, t_len = 24, cfg.t_len
    avail = np.array([[bool(rng & 1), bool(rng & 2), bool(rng & 4)] for rng in range(b_size)],
                     dtype=bool)
    x, a, support = synth_inputs(cfg, avail, seed=11)
    y = (x["text"][:, 0, 0] * 0.8 + 0.2 * x["audio"][:, 1, 0]).detach()
    y_cls = torch.where(y > 0, torch.ones_like(y, dtype=torch.long),
                        torch.zeros_like(y, dtype=torch.long) + 2)
    y_cls[y.abs() < 0.05] = 1
    q = make_q(cfg, b_size, mods=(0, 1, 2), positions=(0, 1, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    losses, parts_log = [], []
    for _ in range(12):
        fwd = model(x, a, support, compute_recon=True)
        loss, parts = model.loss_components(fwd, y, y_cls, train_cfg=_train_cfg(),
                                           q=q, clean_x=x, clean_support=support)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not all(bool(torch.isfinite(g).all()) for g in grads):
            raise RuntimeError("梯度出现 NaN/Inf")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(float(loss))
        parts_log.append({k: float(v) for k, v in parts.items() if k != "n_rec_positions"})
    ok_down = losses[-1] < losses[0] * 0.7 and np.isfinite(losses).all()
    rep.check("C9 端到端合成拟合：12 步 AdamW 后总损失显著下降且梯度全部有限",
              ok_down,
              f"loss: {losses[0]:.4f} -> {losses[-1]:.4f}（末/首={losses[-1] / losses[0]:.3f}）；"
              f"末步分解 " + ", ".join(f"{k}={v:.4f}" for k, v in parts_log[-1].items()))

    # 指标辅助函数一致性
    pred_clip = np.array([-1.5, 0.0, 2.0])
    ok_pol = np.array_equal(strength_to_polarity(pred_clip), np.array([0, 1, 2]))
    logits = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.05, 0.05, 0.9]])
    ok_agr = abs(agreement_rate(pred_clip, logits) - 1.0) < 1e-12
    logits2 = np.array([[0.1, 0.1, 0.8], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1]])
    ok_agr2 = abs(agreement_rate(pred_clip, logits2) - 1.0 / 3) < 1e-12
    gb = global_b_from_support(torch.tensor([[[1, 1, 0], [1, 1, 1], [1, 0, 0]]], dtype=torch.bool))
    rep.check("C9c Agreement / 极性映射 / global_b 辅助函数正确",
              ok_pol and ok_agr and ok_agr2 and bool(gb.all(dim=0).all()),
              f"极性={strength_to_polarity(pred_clip).tolist()}，全对时 Agreement={agreement_rate(pred_clip, logits):.4f}，"
              f"错两例时={agreement_rate(pred_clip, logits2):.4f}")


# --------------------------------------------------------------------------------------
# C10 附件3 文本缓存
# --------------------------------------------------------------------------------------
def check_c10(rep: Reporter, cache_dir: Path) -> None:
    text_path, ids_path = cache_dir / "text.npy", cache_dir / "ids.json"
    if not text_path.exists() or not ids_path.exists():
        rep.info(f"未发现附件3文本缓存 {text_path}（请先跑 precompute_attachment3_text，跳过 C10）")
        return
    text = np.load(text_path)
    with open(ids_path, encoding="utf-8") as fh:
        ids = json.load(fh)
    ok = (text.shape == (30, 50, 768) and text.dtype == np.float32 and len(ids) == 30
          and np.isfinite(text).all() and all(str(i).startswith("附件3_") for i in ids))
    rep.check("C10 附件3 文本缓存：形状 (30,50,768) float32、id 有序且有限",
              ok, f"shape={tuple(text.shape)}, dtype={text.dtype}, n_ids={len(ids)}, "
                  f"首尾={ids[0]}/{ids[-1]}")


# --------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Problem 2 Phase 2 self-check")
    p.add_argument("--skip-backward", action="store_true", help="跳过含反向传播的检查（更快）")
    p.add_argument("--cache-dir", default=str(ROOT / "data" / "cache_attachment3"))
    p.add_argument("--save-report", default=None, help="可选：把检查结果写成 json")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.manual_seed(0)
    rep = Reporter()
    print("=== 问题二 阶段2 自检（MR-Net 数值与语义红线）===")
    print(f"  python={sys.version.split()[0]}, torch={torch.__version__}, numpy={np.__version__}, "
          f"cwd={Path.cwd()}")
    print(f"  模态顺序={MODALITIES}, 小尺寸配置={tiny_cfg()}")
    rep.run("C1 all-missing 不产生 NaN", check_c1, backward=not args.skip_backward)
    rep.run("C2 硬屏蔽", check_c2)
    rep.run("C3 训练路径不 clamp", check_c3)
    rep.run("C4 三模态全缺失 safeguard", check_c4)
    rep.run("C5 早停分数鲁棒性", check_c5)
    rep.run("C6 消融开关", check_c6)
    rep.run("C7 重建", check_c7)
    rep.run("C8 可用性嵌入 / padding 无关性", check_c8)
    rep.run("C9 端到端合成拟合", check_c9)
    rep.run("C10 附件3 文本缓存", check_c10, cache_dir=Path(args.cache_dir))
    code = rep.summary()
    if args.save_report:
        Path(args.save_report).write_text(
            json.dumps([{"name": n, "pass": ok, "detail": d} for n, ok, d in rep.results],
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  报告已写入 {args.save_report}")
    print(f"退出码={code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
