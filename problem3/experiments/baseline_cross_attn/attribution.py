"""扰动式模态归因（Phase C1：Mean-Replacement Modality Perturbation）。

数学定义（执行方案 §4–§8 + 2026-09-25 用户修订）：
- w_m       门控路由权重（routing weight）——只描述模型内部融合行为，不称贡献度；
- Δ_m^reg   = ŷ(x) − ŷ(x_{m←ref_m})                     （带符号，另存绝对值）
- C_m^reg   = |Δ_m^reg| / Σ_j |Δ_j^reg|
             修订 3：Σ|Δ| > eps 时严格除以 Σ|Δ|（分母不加 eps）；
                      Σ|Δ| ≤ eps 时 C 全 0 且 status = degenerate；
- c*        = argmax_k o_k(x)——原输入的预测类，扰动后固定不变；
- g(x)      = o_{c*}(x) − max_{k≠c*} o_k(x)——logit margin（不解释 softmax 概率）；
- Δ_m^cls   = g(x) − g(x_{m←ref_m})（signed margin drop，修订 5 的主口径）；
- C_m^cls   同 C_m^reg 口径归一化。

reference（修订 1）：
- audio / vision：z-score 后的 0 向量 ≈ 训练均值（Mean-Replacement）；
- text：未做标准化、0 无均值语义 → 用 train split 的 per-position empirical
  mean (50, 768)（compute_text_train_mean，由调用方计算后传入）。

tie / degenerate（修订 4）：
- degenerate：Σ|Δ| ≤ eps → C 全 0，main modality 置空；
- tie：C 或 w 的最大值并列 → 不参与 main modality / Top-1 agreement / Spearman；
- 一致性统计只报「诊断性一致性」（修订 8）：gate 的 audio/vision 分支是
  text-conditioned cross-modal branch，w 与 C 语义不同构，不构成 gate=贡献度的证据。

红线（执行方案 §0 / §5）：
- 禁止 all-key-masked LOMO：扰动只替换特征张量，mask 逐位保持原样（单测覆盖）；
- 不改模型 / 不重训练；全部计算在 model.eval() + torch.no_grad() + fp32 下进行。
"""
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

MODALITIES = ("text", "audio", "vision")
TEXT_SHAPE = (50, 768)


# --------------------------------------------------------------------------- #
# reference 构造
# --------------------------------------------------------------------------- #
def compute_text_train_mean(cache_dir: str | Path) -> np.ndarray:
    """train split text.npy (mmap) → per-position empirical mean (50, 768)，float32。

    只使用 train split（修订 1：防泄漏）；供 text 模态的 mean-replacement reference。
    """
    p = Path(cache_dir) / "train" / "text.npy"
    arr = np.load(p, mmap_mode="r")
    mean = np.mean(arr, axis=0, dtype=np.float64).astype(np.float32)
    if mean.shape != TEXT_SHAPE:
        raise ValueError(f"text_train_mean 形状异常: {mean.shape}（应为 {TEXT_SHAPE}）")
    if not np.isfinite(mean).all():
        raise ValueError("text_train_mean 含 NaN/Inf")
    return mean


def make_modality_reference(batch_tensor: torch.Tensor, modality: str,
                            text_ref: np.ndarray | None) -> torch.Tensor:
    """构造某模态的整批替换张量：(B, L, D)，与 batch_tensor 同 device/dtype。

    text → text_ref 广播（train 均值）；audio/vision → 全 0（z-score 后均值）。
    """
    if modality == "text":
        if text_ref is None:
            raise ValueError("text 模态必须提供 text_ref（train per-position mean）")
        ref = torch.from_numpy(np.ascontiguousarray(text_ref)).to(
            device=batch_tensor.device, dtype=batch_tensor.dtype)
        return ref.unsqueeze(0).expand(batch_tensor.shape[0], -1, -1).clone()
    return torch.zeros_like(batch_tensor)


# --------------------------------------------------------------------------- #
# 目标函数
# --------------------------------------------------------------------------- #
def classification_target(logits: torch.Tensor, c_star: torch.Tensor) -> torch.Tensor:
    """g = o_{c*} − max_{k≠c*} o_k（逐样本）。

    c_star 必须由**原始输入**的 logits 计算并在扰动前向中固定不变（执行方案 §6）。
    """
    o = logits.float()
    rows = torch.arange(o.shape[0], device=o.device)
    o_c = o[rows, c_star]
    o_other = o.clone()
    o_other[rows, c_star] = -float("inf")
    return o_c - o_other.max(dim=1).values


# --------------------------------------------------------------------------- #
# 归一化与 argmax/tie
# --------------------------------------------------------------------------- #
def normalize_contribution(deltas: dict, eps: float):
    """修订 3：Σ|Δ| > eps → C_m = |Δ_m|/Σ|Δ|（严格相除）；否则全 0 + degenerate。

    返回 (contrib: dict[str, float], status: "ok" | "degenerate")。
    """
    absd = {m: abs(float(deltas[m])) for m in MODALITIES}
    s = sum(absd.values())
    if s > eps:
        return {m: absd[m] / s for m in MODALITIES}, "ok"
    return {m: 0.0 for m in MODALITIES}, "degenerate"


def pick_main(values: dict, tie_tol: float = 1e-12):
    """argmax + tie 检测（修订 4）。返回 (main: str | "", is_tie: bool)。

    最大值并列（容差 tie_tol）→ ("", True)，调用方须将该样本从 main modality /
    agreement / Spearman 中剔除。全零输入同样判 tie。
    """
    vals = list(float(v) for v in values.values())
    if not vals:
        return "", True
    mx = max(vals)
    if sum(1 for v in vals if abs(v - mx) <= tie_tol) > 1:
        return "", True
    for m, v in values.items():
        if abs(float(v) - mx) <= tie_tol:
            return m, False
    return "", True


def per_sample_spearman(w: np.ndarray, c: np.ndarray):
    """单样本 3 点 Spearman 秩相关（诊断性；3 点仅 6 种排列，只作描述统计）。"""
    rho = spearmanr(np.asarray(w, dtype=np.float64),
                    np.asarray(c, dtype=np.float64)).statistic
    return float(rho) if np.isfinite(rho) else None


# --------------------------------------------------------------------------- #
# 批量归因前向（C1 核心）
# --------------------------------------------------------------------------- #
def attribution_forward(model, batch: dict, device, text_ref: np.ndarray | None,
                        eps: float) -> list[dict]:
    """对一个 batch 完成 C1 归因：1 次原始前向 + 每模态 1 次替换前向（batch 化）。

    红线实现：扰动只发生在特征张量（make_modality_reference），audio_mask /
    vision_mask 逐位原样传入——绝不出现 all-key-masked（C1.2）。

    返回逐样本 dict 列表（字段与 modality_contribution_{split}.csv 对齐）：
      预测列 / routing_w_* + main_routing_modality /
      delta_reg_* + abs_delta_reg_* + contrib_reg_* + main_..._reg + status_reg /
      delta_cls_* + contrib_cls_* + main_..._cls + status_cls /
      p_max / tie 标记 / 一致性列（top1_agree_*、spearman_*、valid_*）。
    """
    model.eval()
    t = {k: batch[k].to(device) for k in
         ("text", "audio", "vision", "audio_mask", "vision_mask")}
    if "text_mask" in batch:
        t["text_mask"] = batch["text_mask"].to(device)
    with torch.no_grad():
        pred0, logits0, ex = model(t["text"], t["audio"], t["vision"],
                                   t["audio_mask"], t["vision_mask"], text_mask=t.get("text_mask"))
        c_star = logits0.float().argmax(dim=1)
        g0 = classification_target(logits0, c_star)
        names = list(ex["modality_names"])
        w_all = ex["modality_weight"].float().cpu().numpy()   # (B, M) 已 softmax
        probs = torch.softmax(logits0.float(), dim=1).cpu().numpy()

        delta_reg = {m: (pred0.float() - _perturbed_forward(
            model, t, m, text_ref)[0].float()).cpu().numpy() for m in MODALITIES}
        delta_cls = {}
        for m in MODALITIES:
            _, logits_p = _perturbed_forward(model, t, m, text_ref)
            g_p = classification_target(logits_p, c_star)     # c* 固定（修订 5 同源）
            delta_cls[m] = (g0 - g_p).cpu().numpy()

    rows = []
    for i in range(len(pred0)):
        w_i = {m: float(w_all[i][names.index(m)]) for m in MODALITIES}
        main_w, tie_w = pick_main(w_i)
        dr = {m: float(delta_reg[m][i]) for m in MODALITIES}
        dc = {m: float(delta_cls[m][i]) for m in MODALITIES}
        c_reg, status_reg = normalize_contribution(dr, eps)
        c_cls, status_cls = normalize_contribution(dc, eps)
        main_reg, tie_reg = pick_main(c_reg)
        main_cls, tie_cls = pick_main(c_cls)
        # 修订 4：degenerate / tie 样本不参与 main modality、agreement、Spearman
        valid_reg = (status_reg == "ok") and (not tie_reg) and (not tie_w)
        valid_cls = (status_cls == "ok") and (not tie_cls) and (not tie_w)
        w_vec = np.array([w_i[m] for m in MODALITIES])
        cr_vec = np.array([c_reg[m] for m in MODALITIES])
        cc_vec = np.array([c_cls[m] for m in MODALITIES])
        row = {
            "id": batch["id"][i],
            "label": round(float(batch["label"][i]), 4) if "label" in batch else "",
            "pred": round(float(pred0[i]), 6),
            "cls_pred_idx": int(c_star[i]),
            "p_max": round(float(probs[i].max()), 6),
            # routing（w 只称路由权重，执行方案 §4）
            "routing_w_text": round(w_i["text"], 6),
            "routing_w_audio": round(w_i["audio"], 6),
            "routing_w_vision": round(w_i["vision"], 6),
            "main_routing_modality": main_w if not tie_w else "",
            "tie_w": int(tie_w),
            # 回归贡献（signed Δ + abs + 归一化 C）
            "delta_reg_text": round(dr["text"], 6),
            "delta_reg_audio": round(dr["audio"], 6),
            "delta_reg_vision": round(dr["vision"], 6),
            "abs_delta_reg_text": round(abs(dr["text"]), 6),
            "abs_delta_reg_audio": round(abs(dr["audio"]), 6),
            "abs_delta_reg_vision": round(abs(dr["vision"]), 6),
            "contrib_reg_text": round(c_reg["text"], 6),
            "contrib_reg_audio": round(c_reg["audio"], 6),
            "contrib_reg_vision": round(c_reg["vision"], 6),
            "main_contributing_modality_reg": main_reg if valid_reg else "",
            "status_reg": status_reg,
            "tie_reg": int(tie_reg),
            # 分类贡献（signed margin drop）
            "delta_cls_text": round(dc["text"], 6),
            "delta_cls_audio": round(dc["audio"], 6),
            "delta_cls_vision": round(dc["vision"], 6),
            "contrib_cls_text": round(c_cls["text"], 6),
            "contrib_cls_audio": round(c_cls["audio"], 6),
            "contrib_cls_vision": round(c_cls["vision"], 6),
            "main_contributing_modality_cls": main_cls if valid_cls else "",
            "status_cls": status_cls,
            "tie_cls": int(tie_cls),
            # 诊断性一致性列（修订 8：仅诊断，不作 gate=贡献度的证据）
            "top1_agree_reg": int(valid_reg and main_w == main_reg) if valid_reg else "",
            "top1_agree_cls": int(valid_cls and main_w == main_cls) if valid_cls else "",
            "spearman_reg": round(per_sample_spearman(w_vec, cr_vec), 6)
                            if valid_reg else "",
            "spearman_cls": round(per_sample_spearman(w_vec, cc_vec), 6)
                            if valid_cls else "",
            "valid_reg": int(valid_reg),
            "valid_cls": int(valid_cls),
        }
        rows.append(row)
    return rows


def _perturbed_forward(model, t: dict, modality: str, text_ref):
    """单模态替换前向：只替换特征张量，mask 原样（红线 C1.2）。

    返回 (pred, logits)。batch 内所有样本替换同一模态（batch 化，口径与逐样本一致）。
    """
    with torch.no_grad():
        x = dict(t)
        x[modality] = make_modality_reference(t[modality], modality, text_ref)
        pred, logits, _ = model(x["text"], x["audio"], x["vision"],
                                x["audio_mask"], x["vision_mask"], text_mask=x.get("text_mask"))
    return pred, logits


# --------------------------------------------------------------------------- #
# Phase C2：Integrated Gradients（含 completeness 交叉验证）
# --------------------------------------------------------------------------- #
def integrated_gradients(model, t: dict, modality: str, text_ref,
                         target: str, steps: int, c_star=None) -> dict:
    """单样本（B=1）IG，baseline 与 C1 的 Δ_m 严格同构。

    path：仅模态 m 从 ref_m 插值到 x_m（其他模态保持原值）：
        x_m(r) = ref_m + ((r-1/2)/K)(x_m − ref_m),  r = 1..K   （中点 Riemann）
        IG_m = (x_m − ref_m) ⊙ (1/K) Σ_r ∂f/∂x_m |_{x_m(r)}
    求积规则：**中点法（二阶精度）**。实测右端点 Riemann 在 K=32 时 completeness
    相对误差中位 ≈9%（O(1/K) 一阶收敛）；同 32 步中点法降至 <0.5%（2026-09-25
    attach4 抽样实验，5 样本 × {right32, mid32, right128, mid64}）。
    reference：text=train per-position mean（修订 1）；audio/vision=0（z-score 均值）。
    目标：target="regression" → f=ŷ；"cls" → f=g(x)（logit margin，c* 由原始输入固定）。

    completeness（C2 硬验收，执行方案修订 7）：
        Σ_{k,d} IG_m ≈ f(x) − f(x_{m←ref_m}) = Δ_m
    实现：端点 f(x)/f(ref) 在同一函数内现算并随结果返回，供逐样本核对。

    约束：model.eval() + 默认 fp32（不启用 autocast）；torch.autograd.grad 只对
    插值点求导，不在参数上累积梯度（单测断言 p.grad is None）。
    """
    model.eval()
    x = t[modality]                                        # (1, L, D)
    ref = make_modality_reference(x, modality, text_ref)
    diff = x.detach() - ref

    def _f(xm: torch.Tensor) -> torch.Tensor:
        inputs = dict(t)
        inputs[modality] = xm
        pred, logits, _ = model(inputs["text"], inputs["audio"], inputs["vision"],
                                inputs["audio_mask"], inputs["vision_mask"], text_mask=inputs.get("text_mask"))
        if target == "regression":
            return pred[0]
        if c_star is None:
            raise ValueError("cls 目标必须提供 c_star（原始输入的预测类）")
        return classification_target(logits, c_star)[0]

    with torch.no_grad():
        f_x = float(_f(x.detach()))
        f_base = float(_f(ref))

    total = torch.zeros_like(x)
    for r in range(1, steps + 1):
        a = (r - 0.5) / steps          # 中点 Riemann（二阶精度）
        xm = (ref + a * diff).detach().requires_grad_(True)
        g = torch.autograd.grad(_f(xm), xm)[0]
        total += g.detach()
    ig = diff * total / steps
    return {"ig": ig.cpu().numpy(),                       # (1, L, D)
            "ig_sum": float(ig.sum().item()),
            "f_x": f_x, "f_base": f_base}


def frame_importance(ig: np.ndarray, valid_len: int, saliency_eps: float):
    """帧级重要度 S_k = ||IG_k||_1（第 k 帧 IG 向量 L1），有效帧内归一化。

    修订同源（A3/C2.4）：S 总量 < saliency_eps → evidence_status=insufficient，
    不输出 Top-k。返回 (S 归一化分布, top5_mass, argmax_frame, status)。
    """
    s = np.abs(np.asarray(ig, dtype=np.float64)[0]).sum(axis=-1)   # (L,)
    s[valid_len:] = 0.0
    tot = float(s.sum())
    if tot < saliency_eps:
        return np.zeros_like(s), 0.0, -1, "insufficient"
    d = s / tot
    k = min(5, valid_len)
    return d, round(float(np.sort(d)[-k:].sum()), 6), int(np.argmax(d)), "ok"


# --------------------------------------------------------------------------- #
# Phase C3（v2，2026-09-25 P0 修正）：基于有效长度的 Top-vs-Random Deletion
# --------------------------------------------------------------------------- #
def occlusion_windows(L_eff: int, window_ratio: float, stride: int | None = None):
    """固定 stride 的等长连续窗口网格，**严格限制在 [0, L_eff) 有效段内**。

    r = max(1, floor(window_ratio·L_eff))。v1 的 P0 bug：窗口误建在 padded 长度
    500 上，而 test 的 audio/vision 有效长度中位仅 ≈135/83——单窗实际占有效序列
    18.5%/30.1%、Top 两窗删除有效帧 37%/60%，且 Random 会抽到 padding 窗口，
    严重偏离 5% window + 10% deletion 协议（v1 结果已标 padded_length_invalid）。
    stride 默认 = r（不重叠网格）；尾部不足一窗时最后一窗对齐到 [L_eff-r, L_eff)，
    尾窗可能与前窗重叠（网格性质），调用方以**帧并集**如实计数删除帧——
    Top 与 Random 使用同一网格，删除预算始终对称。
    返回 (starts, r, stride)，全部窗口满足 s+r ≤ L_eff。
    """
    if L_eff <= 0:
        return [], max(1, int(window_ratio * 1)), stride or 1
    r = max(1, int(window_ratio * L_eff))
    stride = stride or r
    starts = list(range(0, max(L_eff - r, 0) + 1, stride))
    if starts and starts[-1] + r < L_eff:
        starts[-1] = L_eff - r
    return sorted(set(starts)), r, stride


def _target_eval(model, t: dict, modality: str, xm, target: str, c_star):
    """遮挡/替换后的目标值：regression → ŷ；cls → margin（c* 固定）。"""
    d = dict(t)
    d[modality] = xm
    pred, logits, _ = model(d["text"], d["audio"], d["vision"],
                            d["audio_mask"], d["vision_mask"], text_mask=d.get("text_mask"))
    if target == "regression":
        return float(pred[0].item())
    return float(classification_target(logits, c_star)[0].item())


def faithfulness_test(model, t: dict, modality: str, frame_scores, text_ref,
                      target: str, valid_len: int, window_ratio: float,
                      top_ratio: float, random_runs: int, seed: int,
                      c_star=None) -> dict:
    """Top-vs-Random deletion（v2：窗口基于 L_eff；执行方案 §10–§11 + 修订 5/6）。

    - 窗口网格：occlusion_windows(valid_len, ...)——等长、连续、固定 stride、
      严格位于有效段；Top 与 Random 从**同一有效窗口集合**中选相同数量窗口（修订 6）；
    - frame_scores：窗口排序依据（(L,) 帧分数组；sensitivity 变体用 L1 IG 帧分，
      supportive 变体用 positive signed IG 帧分），窗口得分 = 窗口内帧分之和；
    - 口径：signed drop g(x)−g(x_del) 与 |Δ| 双记录，主口径由调用方按 variant 选取
      （regression / cls-sensitivity → abs；cls-supportive → signed，修订 5）；
    - 有效帧预算列：deleted_valid_frames_top（帧并集）、deleted_valid_ratio_top、
      random_deleted_valid_ratio_mean（同一网格下应与 top 一致——预算对称自检）；
    - FaithfulnessGain = D_top − E[D_rand]；gain ≤ 0 不得表述为强关键证据；
    - 扰动仅在窗口内置 reference（mask 逐位不变）；no_grad + eval。
    """
    model.eval()
    starts, r, stride = occlusion_windows(valid_len, window_ratio)
    if not starts:
        raise ValueError(f"valid_len={valid_len} 无法构造窗口")
    ref = make_modality_reference(t[modality], modality, text_ref)
    sal = np.asarray(frame_scores, dtype=np.float64)

    def f_del(idxs) -> float:
        xm = t[modality].clone()
        for s in idxs:
            xm[:, s:s + r] = ref[:, s:s + r]
        return _target_eval(model, t, modality, xm, target, c_star)

    def deleted_frames(idxs) -> set:
        return {f for i in idxs for f in range(starts[i], starts[i] + r)}

    with torch.no_grad():
        f_x = _target_eval(model, t, modality, t[modality], target, c_star)
        win_scores = np.array([sal[s:s + r].sum() for s in starts])
        n_sel = max(1, int(round(top_ratio * len(starts))))
        top_idx = np.argsort(-win_scores)[:n_sel].tolist()
        f_top = f_del(top_idx)
        rng = np.random.default_rng(seed)
        rand = np.array([f_del(rng.choice(len(starts), size=n_sel,
                                          replace=False).tolist())
                         for _ in range(random_runs)])

    top_frames = deleted_frames(top_idx)
    rand_ratios = [len(deleted_frames(rng.choice(len(starts), size=n_sel,
                                                 replace=False).tolist())) / valid_len
                   for _ in range(random_runs)]
    d_top = f_x - f_top                     # signed drop（>0 = 输出/margin 下降）
    d_rand = f_x - rand                     # (R,) signed drops
    return {
        "valid_len": valid_len, "window_r": r, "stride": stride,
        "n_windows": len(starts), "n_selected": n_sel,
        "sel_ratio": round(n_sel / len(starts), 4),
        "top_windows": "|".join(str(starts[i]) for i in sorted(top_idx)),
        "f_x": round(f_x, 6), "f_top_deleted": round(float(f_top), 6),
        "d_top_signed": round(float(d_top), 6),
        "d_top_abs": round(abs(float(d_top)), 6),
        "d_rand_mean_signed": round(float(d_rand.mean()), 6),
        "d_rand_mean_abs": round(float(np.abs(d_rand).mean()), 6),
        "d_rand_std_abs": round(float(np.abs(d_rand).std()), 6),
        "faithfulness_gain_signed": round(float(d_top - d_rand.mean()), 6),
        "faithfulness_gain_abs": round(float(abs(d_top) - np.abs(d_rand).mean()), 6),
        "deleted_valid_frames_top": len(top_frames),
        "deleted_valid_ratio_top": round(len(top_frames) / valid_len, 4),
        "random_deleted_valid_ratio_mean": round(float(np.mean(rand_ratios)), 4),
        "rand_runs": random_runs,
    }
