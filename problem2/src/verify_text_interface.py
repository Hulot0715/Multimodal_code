"""阶段 0：验证「text_bert → text(N,50,768)」接口一致性，决定 text_input = feature | bert_ids。

做三件事：
  1) tokenizer 复核：用本地 bert-base-uncased 重新编码 raw_text，与存储的 text_bert 逐位置比对；
  2) 特征复核：用存储的 input_ids 前向，遍历全部 hidden state（embeddings + 12 层）与「带/不带 attention mask」
     两种口径，与存储的 text 特征逐位置比对余弦相似度，钉死原始特征的确切配方；
  3) 结构审计：统计各模态有效长度、尾部零填充与内部零区间（为 b_t / L̂ 定义提供实测依据）。

产物：--out 目录下的 phase0_text_interface.json、phase0_text_interface.csv、phase0_summary.md。
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

MODALITY_KEYS = ("audio", "vision")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Problem 2 Phase 0: text interface consistency check")
    p.add_argument("--pkl", default="data/train/aligned_50.pkl")
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=256, help="抽样样本数（0 表示全量）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=50)
    p.add_argument("--allow-download", action="store_true", help="允许联网下载 tokenizer/模型（默认只用本地缓存）")
    p.add_argument("--out", default="outputs/phase0")
    return p.parse_args(argv)


def load_split(path: str, split: str):
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    if split not in data:
        raise SystemExit(f"split {split!r} not found; available: {list(data)}")
    return data[split]


def zero_mask(x: np.ndarray) -> np.ndarray:
    """(T, d) -> (T,) 布尔，True 表示该位置全零。"""
    return np.abs(x).sum(axis=-1) == 0


def last_nonzero_and_gaps(x: np.ndarray) -> tuple[int, int]:
    """返回（最后一个非零位置 + 1，最后一个非零位置之前的零区间个数）。"""
    zm = zero_mask(x)
    nz = np.flatnonzero(~zm)
    if nz.size == 0:
        return 0, 0
    last = int(nz[-1]) + 1
    gaps, run = 0, 0
    for t in range(last):
        if zm[t]:
            run += 1
        elif run:
            gaps += 1
            run = 0
    return last, gaps


# 环境注意：本机 `scholarflow` 环境的 numpy 1.26.4 在 BLAS `dot` 路径（如 `np.linalg.norm(整阵)`、
# `x @ y`）上会**硬崩溃**（无 traceback，进程直接退出，exit=127；`multimodal` 的 numpy 2.2.6 正常）。
# 因此本模块所有范数与内积一律用显式规约实现，并保留 float64 累加精度，切勿改回 `np.linalg.norm(整阵)`。
def _l2_rows(x: np.ndarray) -> np.ndarray:
    """逐行 L2 范数（显式规约，避开 BLAS dot）。"""
    x = np.asarray(x, dtype=np.float32)
    return np.sqrt(np.sum(x * x, axis=-1, dtype=np.float64))


def _l2_all(x: np.ndarray) -> float:
    """整阵范数（显式规约，避开 BLAS dot）。"""
    x = np.asarray(x, dtype=np.float32)
    return float(np.sqrt(np.sum(x * x, dtype=np.float64)))


def row_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N, T, d) 两组特征逐位置余弦，返回 (N, T)。"""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    ab = np.sum(a * b, axis=-1, dtype=np.float64)
    return ab / np.clip(_l2_rows(a) * _l2_rows(b), 1e-12, None)


def rel_l2(a: np.ndarray, b: np.ndarray, idx) -> float:
    """在选定位置上计算 ||a-b||/||b||（整体拼接口径）。"""
    d = a[idx] - b[idx]
    return _l2_all(d) / max(_l2_all(b[idx]), 1e-12)


def tokenizer_check(tokenizer, raw_texts, stored, max_length):
    enc = tokenizer(
        list(raw_texts),
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_token_type_ids=True,
        return_attention_mask=True,
    )
    ids = np.asarray(enc["input_ids"], dtype=np.int64)
    am = np.asarray(enc["attention_mask"], dtype=np.int64)
    tt = np.asarray(enc.get("token_type_ids", np.zeros_like(ids)), dtype=np.int64)
    s_ids, s_am, s_tt = stored[:, 0], stored[:, 1], stored[:, 2]

    id_match = (ids == s_ids)
    am_match = (am == s_am)
    tt_match = (tt == s_tt)
    return {
        "id_match_rate": float(id_match.mean()),
        "id_match_rate_in_valid": float(id_match[s_am.astype(bool)].mean()) if s_am.any() else float("nan"),
        "attention_mask_match_rate": float(am_match.mean()),
        "token_type_ids_match_rate": float(tt_match.mean()),
        "reencoded_mask_len_mean": float(am.sum(1).mean()),
        "stored_mask_len_mean": float(s_am.sum(1).mean()),
        "example_mismatch": None
        if id_match.all()
        else {
            "sample": int(np.argmax(~id_match.all(axis=1))),
            "position": int(np.argmax(~id_match[np.argmax(~id_match.all(axis=1))])),
            "reencoded_id": int(ids[np.argmax(~id_match.all(axis=1))][np.argmax(~id_match[np.argmax(~id_match.all(axis=1))])]),
            "stored_id": int(s_ids[np.argmax(~id_match.all(axis=1))][np.argmax(~id_match[np.argmax(~id_match.all(axis=1))])]),
        },
    }


def aggregate(cos_valid: np.ndarray, cos_pad: np.ndarray, rel: float) -> dict:
    per_sample = np.nanmedian(cos_valid, axis=1)
    out = {
        "cos_valid_median": float(np.nanmedian(per_sample)),
        "cos_valid_p1": float(np.nanpercentile(per_sample, 1)),
        "cos_valid_p5": float(np.nanpercentile(per_sample, 5)),
        "cos_valid_all_median": float(np.nanmedian(cos_valid)),
        "cos_valid_min_position": float(np.nanmin(cos_valid)),
        "frac_samples_median_ge_0.999": float(np.mean(per_sample >= 0.999)),
        "rel_l2": rel,
    }
    if cos_pad.size and np.isfinite(cos_pad).any():
        pad_per_sample = np.nanmedian(cos_pad, axis=1)
        out["cos_pad_median"] = float(np.nanmedian(cos_per_sample_safe(pad_per_sample)))
    else:
        out["cos_pad_median"] = None
    return out


def cos_per_sample_safe(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)] if np.isfinite(x).any() else np.zeros_like(x)


def forward_hidden(model, ids, am, batch_size, device):
    """返回 dict[hidden_index] -> (N, T, d) 的 numpy 数组，hidden_index 0=embeddings。"""
    import torch

    outs = {}
    n = ids.shape[0]
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        with torch.no_grad():
            res = model(
                input_ids=torch.as_tensor(ids[s:e], dtype=torch.long, device=device),
                attention_mask=torch.as_tensor(am[s:e], dtype=torch.long, device=device),
                output_hidden_states=True,
            )
        for li, hs in enumerate(res.hidden_states):
            outs.setdefault(li, []).append(hs.float().cpu().numpy())
    return {li: np.concatenate(v, axis=0) for li, v in outs.items()}


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    split = load_split(args.pkl, args.split)
    n_total = int(split["text"].shape[0])
    n = n_total if args.n <= 0 else min(args.n, n_total)
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(n_total, size=n, replace=False))

    text = np.asarray(split["text"], dtype=np.float32)[idx]
    bert = np.asarray(split["text_bert"], dtype=np.int64)[idx]
    raw = np.asarray(split["raw_text"])[idx]
    ids, stored_am = bert[:, 0], bert[:, 1]

    report = {
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "model": args.model,
            "local_files_only": not args.allow_download,
        },
        "data": {
            "pkl": args.pkl,
            "split": args.split,
            "n_total": n_total,
            "n_sampled": n,
            "seed": args.seed,
        },
    }

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=not args.allow_download)
    model = AutoModel.from_pretrained(args.model, local_files_only=not args.allow_download)
    model.eval().to(args.device)

    report["tokenizer_check"] = tokenizer_check(tokenizer, raw, bert, args.max_length)
    print("[tokenizer] id_match_rate=%.4f mask_match=%.4f tt_match=%.4f"
          % (report["tokenizer_check"]["id_match_rate"],
             report["tokenizer_check"]["attention_mask_match_rate"],
             report["tokenizer_check"]["token_type_ids_match_rate"]))

    variants = {
        "masked": stored_am,
        "unmasked": np.ones_like(stored_am),
    }
    hidden = {name: forward_hidden(model, ids, am, args.batch_size, args.device) for name, am in variants.items()}
    n_hidden = len(hidden["masked"])
    print("[forward] hidden states per variant: %d (0=embeddings, 1..%d=layers)" % (n_hidden, n_hidden - 1))

    valid_bool = stored_am.astype(bool)
    pad_bool = ~valid_bool
    # 位置维度掩码（(N,T)）用于按位置聚合
    results = []
    per_sample_rows = []
    for name, per_layer in hidden.items():
        for li in sorted(per_layer):
            feat = per_layer[li]
            cos = row_cos(feat, text)
            cos_valid = np.where(valid_bool, cos, np.nan)
            cos_pad = np.where(pad_bool, cos, np.nan)
            rel = rel_l2(feat, text, valid_bool)
            agg = aggregate(cos_valid, cos_pad, rel)
            agg.update({"variant": name, "hidden_index": li})
            results.append(agg)
    results.sort(key=lambda r: -(r["cos_valid_median"] or -1))
    best = results[0]
    report["feature_check_top"] = results[:6]
    report["feature_check_all"] = results

    print("[feature] top-3 by cos_valid_median:")
    for r in results[:3]:
        print("   variant=%-8s hidden=%-2d cos_valid_med=%.5f p1=%.5f pad_med=%s rel_l2=%.4g"
              % (r["variant"], r["hidden_index"], r["cos_valid_median"], r["cos_valid_p1"],
                 ("%.4f" % r["cos_pad_median"]) if r["cos_pad_median"] is not None else "nan", r["rel_l2"]))

    tok_ok = report["tokenizer_check"]["id_match_rate"] >= 0.99
    if tok_ok and best["cos_valid_median"] >= 0.999:
        verdict, why = "ROUTE_A", "tokenizer 与特征均可复现（cos≥0.999）"
    elif tok_ok and best["cos_valid_median"] >= 0.99:
        verdict, why = "ROUTE_A_MARGINAL", "tokenizer 一致但特征仅近似复现（0.99≤cos<0.999），需人工复核"
    else:
        verdict, why = "ROUTE_B", "tokenizer 或特征无法复现，文本分支应改吃 input_ids + 冻结 BERT"
    report["verdict"] = {
        "route": verdict,
        "reason": why,
        "recipe": {"variant": best["variant"], "hidden_index": best["hidden_index"],
                   "cos_valid_median": best["cos_valid_median"]},
    }
    print("[verdict] %s — %s (best: variant=%s hidden=%d cos=%.5f)"
          % (verdict, why, best["variant"], best["hidden_index"], best["cos_valid_median"]))

    # 逐样本明细（用最佳组合）
    feat_best = hidden[best["variant"]][best["hidden_index"]]
    cos_best = row_cos(feat_best, text)
    audit = {"L_text": [], "L_audio": [], "L_vision": [], "L_hat": [], "av_interior_gaps": 0,
             "text_tail_zero_samples": 0}
    for j in range(n):
        L_t = int(stored_am[j].sum())
        L_a, g_a = last_nonzero_and_gaps(np.asarray(split["audio"][idx[j]], dtype=np.float64))
        L_v, g_v = last_nonzero_and_gaps(np.asarray(split["vision"][idx[j]], dtype=np.float64))
        audit["L_text"].append(L_t)
        audit["L_audio"].append(L_a)
        audit["L_vision"].append(L_v)
        audit["L_hat"].append(max(L_t, L_a, L_v))
        audit["av_interior_gaps"] += int(g_a > 0) + int(g_v > 0)
        if zero_mask(text[j][L_t:]).all() if L_t < 50 else False:
            audit["text_tail_zero_samples"] += 1
        per_sample_rows.append({
            "sample_index": int(idx[j]),
            "L_text": L_t, "L_audio": L_a, "L_vision": L_v, "L_hat": max(L_t, L_a, L_v),
            "cos_valid_median": float(np.nanmedian(cos_best[j][valid_bool[j]])) if valid_bool[j].any() else float("nan"),
            "cos_pad_median": float(np.nanmedian(cos_best[j][pad_bool[j]])) if pad_bool[j].any() else float("nan"),
        })

    def describe(key):
        v = np.asarray(audit[key], dtype=float)
        return {"mean": float(v.mean()), "median": float(np.median(v)),
                "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                "min": float(v.min()), "max": float(v.max())}

    report["structure_audit"] = {
        "L_text": describe("L_text"), "L_audio": describe("L_audio"),
        "L_vision": describe("L_vision"), "L_hat": describe("L_hat"),
        "samples_with_av_interior_zero_gaps": int(audit["av_interior_gaps"]),
        "samples_with_zeroed_text_tail": int(audit["text_tail_zero_samples"]),
        "note": "text 的 padding 行非零（未施加 mask 前向），故 L_text 取自 attention_mask；音频/视觉长度取最后一个非零位置。",
    }
    print("[audit] L_text med=%.0f  L_audio med=%.0f  L_vision med=%.0f  L_hat med=%.0f  A/V 内部零区间样本数=%d"
          % (report["structure_audit"]["L_text"]["median"], report["structure_audit"]["L_audio"]["median"],
             report["structure_audit"]["L_vision"]["median"], report["structure_audit"]["L_hat"]["median"],
             report["structure_audit"]["samples_with_av_interior_zero_gaps"]))

    with open(os.path.join(args.out, "phase0_text_interface.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    import csv

    with open(os.path.join(args.out, "phase0_text_interface.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_sample_rows[0]))
        w.writeheader()
        w.writerows(per_sample_rows)

    with open(os.path.join(args.out, "phase0_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("# 阶段 0：文本接口一致性验证结果\n\n")
        fh.write("- 数据：`%s` split=%s，抽样 %d / %d（seed=%d）\n" % (args.pkl, args.split, n, n_total, args.seed))
        fh.write("- 环境：transformers %s / torch %s / %s\n\n" % (transformers.__version__, torch.__version__, args.model))
        fh.write("## 结论：**%s**\n\n%s\n\n" % (verdict, why))
        fh.write("| 检查项 | 结果 |\n|---|---|\n")
        tc = report["tokenizer_check"]
        fh.write("| tokenizer 逐位置 id 一致率 | %.4f |\n" % tc["id_match_rate"])
        fh.write("| attention_mask 一致率 | %.4f |\n" % tc["attention_mask_match_rate"])
        fh.write("| token_type_ids 一致率 | %.4f |\n\n" % tc["token_type_ids_match_rate"])
        fh.write("| variant | hidden | cos_valid 中位 | p1 | pad 中位 | rel_L2 |\n|---|---|---|---|---|---|\n")
        for r in results[:6]:
            fh.write("| %s | %d | %.5f | %.5f | %s | %.4g |\n" % (
                r["variant"], r["hidden_index"], r["cos_valid_median"], r["cos_valid_p1"],
                ("%.4f" % r["cos_pad_median"]) if r["cos_pad_median"] is not None else "nan", r["rel_l2"]))
        fh.write("\n## 结构审计\n\n| 量 | 中位 | p5 | p95 |\n|---|---|---|---|\n")
        for key in ("L_text", "L_audio", "L_vision", "L_hat"):
            d = report["structure_audit"][key]
            fh.write("| %s | %.0f | %.0f | %.0f |\n" % (key, d["median"], d["p5"], d["p95"]))

    print("[done] 产物写入 %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
