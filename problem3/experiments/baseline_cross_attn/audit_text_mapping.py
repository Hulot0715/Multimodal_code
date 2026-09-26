"""Phase T0：Text Evidence Mapping Audit（只审计，不改 E0、不接 mask 进模型）。

回答执行方案 Phase T 的三个前置问题：
  1. text[:,j,:] (50,768) 与 text_bert token j 是否一一对应；
  2. tokenizer 是什么（不硬编码假设，用「re-encode raw_text == pkl ids」实证）；
  3. [CLS]/[SEP]/[PAD] 如何处理（定义证据候选域 V_t = mask=1 且非 special token）。

产物（outputs/text_evidence_v1/）：
  - T0_mapping_audit.json        审计结论 + 全部统计
  - T0_extract_{split}.npz       紧凑提取：ids / raw_text / text_bert(N,3,50)（供 T1+ 复用，免再载 2.9GB pkl）

工程边界：只读 pkl 与缓存；不改模型 / 不改 src / 不触碰 outputs/default。
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # problem3/ 为项目根

from src.config import load_config
from src.utils import get_logger

ROJECT_ROOT = Path(__file__).resolve().parents[2]  # = problem3/
ATTACH_DIR_DEFAULT = ROJECT_ROOT / "data" / "test" / "未对齐版本"

SPLITS = ("train", "valid", "test")
CLS_ID, SEP_ID, PAD_ID = 101, 102, 0  # 仅作"期望值"用于一致性检查，不作为假设前提


def normalize_text_bert(tb: np.ndarray) -> np.ndarray:
    """(N,3,L)/(N,L,3)/(3,L)/(L,3) 归一化为 (N,3,L)。按「第一维=N、其余两维中等于 3 的轴为通道轴」。"""
    tb = np.asarray(tb)
    if tb.ndim == 2:  # 单样本 (3,L)
        tb = tb[None]
    if tb.ndim != 3:
        raise ValueError(f"text_bert 非 3 维: {tb.shape}")
    n = tb.shape[0]
    if tb.shape[1] == 3:
        return tb
    if tb.shape[2] == 3:
        return np.ascontiguousarray(tb.transpose(0, 2, 1))
    raise ValueError(f"无法定位通道轴（期望某维=3）: {tb.shape}")


def text_pad_stats(text: np.ndarray, lengths: np.ndarray) -> dict:
    """text (N,50,768)：有效区/填充区的逐行范数统计（判断 padding 是否为零）。"""
    norm = np.linalg.norm(text, axis=2)  # (N, L)
    idx = np.arange(text.shape[1])[None, :] < lengths[:, None]
    pad_nonzero_rows = int(((norm > 0) & ~idx).any(axis=1).sum())
    return {
        "valid_norm_mean": float(norm[idx].mean()),
        "pad_nonzero_rows": pad_nonzero_rows,
        "pad_norm_max": float(norm[~idx].max()) if (~idx).any() else 0.0,
    }


def audit_split(d: dict, name: str, log) -> dict:
    """对一个 split 做结构审计，返回统计 dict（不返回大数组）。"""
    keys = sorted(d.keys())
    out = {"split": name, "pkl_keys": keys}

    # ---- text_bert 结构 ----
    if "text_bert" not in d:
        out["text_bert_present"] = False
        return out
    tb = normalize_text_bert(np.asarray(d["text_bert"]))
    ids, mask, seg = tb[:, 0, :].astype(np.int64), tb[:, 1, :].astype(np.int64), tb[:, 2, :].astype(np.int64)
    n, L = ids.shape
    lt = mask.sum(axis=1)
    out.update(text_bert_present=True, text_bert_shape=str(tb.shape), text_bert_dtype=str(np.asarray(d["text_bert"]).dtype),
               n_samples=int(n), seq_len=int(L),
               valid_len_stats={"min": int(lt.min()), "median": float(np.median(lt)), "p90": float(np.percentile(lt, 90)),
                                 "max": int(lt.max()), "mean": float(lt.mean())},
               n_truncated_to_max=int((lt == L).sum()))

    # ---- PAD/CLS/SEP 一致性（期望值核验，不是假设）----
    pad_pos = mask == 0
    out["pad_id_zero_consistent"] = bool(np.all(ids[pad_pos] == PAD_ID) and np.all(~(ids == PAD_ID)[~pad_pos]))
    out["cls_at_pos0_rate"] = float((ids[:, 0] == CLS_ID).mean())
    out["sep_at_last_valid_rate"] = float((ids[np.arange(n), lt - 1] == SEP_ID).mean())
    out["seg_all_zero_rate"] = float((seg == 0).mean())
    out["mask_contiguous_prefix_rate"] = float(np.mean([(mask[i] == (np.arange(L) < lt[i])).all() for i in range(n)]))

    # ---- raw_text 与 ids ----
    raw = [str(t) for t in d["raw_text"]]
    out["raw_text_present"] = True
    out["raw_text_len_words_median"] = float(np.median([len(r.split()) for r in raw]))
    # 词数 vs 有效 token 数（去 CLS/SEP 后）
    out["token_minus2_vs_words_median_gap"] = float(np.median(lt - 2 - np.array([len(r.split()) for r in raw])))
    return out


def tokenizer_verification(d: dict, tk, log, k_check: int = 200, seed: int = 42) -> dict:
    """实证 tokenizer：re-encode raw_text 的 ids 是否逐位等于 pkl ids。"""
    tb = normalize_text_bert(np.asarray(d["text_bert"]))
    ids, mask = tb[:, 0, :].astype(np.int64), tb[:, 1, :].astype(np.int64)
    lt = mask.sum(axis=1)
    raw = [str(t) for t in d["raw_text"]]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(raw), size=min(k_check, len(raw)), replace=False)
    exact = 0
    prefix = 0
    for i in idx:
        enc = tk(raw[i], truncation=True, max_length=ids.shape[1])["input_ids"]
        ref = ids[i, : lt[i]]
        if list(enc) == list(ref):
            exact += 1
        elif list(enc[: min(len(enc), len(ref))]) == list(ref[: min(len(enc), len(ref))]):
            prefix += 1
    return {"n_checked": int(len(idx)),
            "reencode_exact_match_rate": exact / len(idx),
            "reencode_prefix_match_rate": (exact + prefix) / len(idx),
            "tokenizer_name": tk.name_or_path}


def reencode_feature_check(d: dict, log, k_check: int = 64, seed: int = 42) -> dict:
    """text(50,768) ↔ token 对应的强验证：用缓存的 bert-base-uncased 重新前向，
    比较各层 hidden 与 pkl text 特征的逐位置余弦。"""
    from transformers import BertModel
    tb = normalize_text_bert(np.asarray(d["text_bert"]))
    ids, mask = tb[:, 0], tb[:, 1].astype(np.int64)
    lt = mask.sum(axis=1)
    text = np.asarray(d["text"], dtype=np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ids), size=min(k_check, len(ids)), replace=False)

    model = BertModel.from_pretrained("bert-base-uncased")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    with torch.no_grad():
        batch_ids = torch.from_numpy(ids[idx].astype(np.int64)).to(device)
        batch_mask = torch.from_numpy(mask[idx].astype(np.int64)).to(device)
        hidden = model(input_ids=batch_ids, attention_mask=batch_mask, output_hidden_states=True).hidden_states
        ref = torch.from_numpy(text[idx]).to(device)  # (k, 50, 768)

        # 逐层余弦（只在有效 token 位置上平均）
        layer_cos = []
        for h in hidden:  # 13 层（含 embedding）
            a = torch.nn.functional.normalize(h, dim=-1)
            b = torch.nn.functional.normalize(ref, dim=-1)
            pos = torch.from_numpy(mask[idx].astype(bool)).to(device)
            layer_cos.append(float(((a * b).sum(-1))[pos].mean()))
    best = int(np.argmax(layer_cos))
    return {"n_checked": int(len(idx)), "layer_cosine_by_layer": [round(c, 4) for c in layer_cos],
            "best_layer": best, "best_layer_cos": layer_cos[best],
            "verdict": "feature_pos_matches_bert_hidden" if layer_cos[best] > 0.99 else "layer_not_identified"}


def audit_attach4(attach_dir: Path) -> dict:
    files = sorted(attach_dir.glob("*.pkl"))
    rows = []
    for f in files:
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        rec = {"file": f.name, "keys": sorted(d.keys())}
        if "text_bert" in d:
            tb = normalize_text_bert(np.asarray(d["text_bert"]))
            ids, mask = tb[0, 0].astype(np.int64), tb[0, 1].astype(np.int64)
            rec.update(text_bert_shape=str(tb.shape), valid_len=int(mask.sum()),
                       cls_pos0=bool(ids[0] == CLS_ID), sep_last=bool(ids[mask.sum() - 1] == SEP_ID))
            text = np.asarray(d["text"], dtype=np.float32)
            lt = int(mask.sum())
            rec["text_pad_nonzero"] = bool(np.abs(text[lt:]).max() > 0) if lt < text.shape[0] else False
        rows.append(rec)
    return {"n_files": len(files), "samples": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "configs" / "default.yaml"))
    ap.add_argument("--pkl", default=None, help="默认取 data config 的 unaligned pkl")
    ap.add_argument("--attach-dir", default=str(ATTACH_DIR_DEFAULT))
    ap.add_argument("--output-name", default="text_evidence_v1")
    ap.add_argument("--skip-reencode-feature", action="store_true", help="跳过 BERT 重前向对照（离线不可用时）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pkl_path = Path(args.pkl) if args.pkl else (ROJECT_ROOT / cfg.data.pkl_path)
    out_dir = Path(__file__).parent / "outputs" / args.output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("T0_audit")
    log.info("T0 Mapping Audit 开始：pkl=%s", pkl_path)

    report: dict = {"pkl": str(pkl_path), "splits": {}, "attach4": None,
                    "tokenizer_verification": {}, "reencode_feature_check": None}

    from transformers import BertTokenizer
    tk = BertTokenizer.from_pretrained("bert-base-uncased")

    log.info("加载原始 pkl（约 2.9GB，需要几分钟）...")
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)
    log.info("pkl 顶层 split: %s", list(raw.keys()))

    for split in SPLITS:
        d = raw[split]
        log.info("[%s] 结构审计...", split)
        rep = audit_split(d, split, log)
        rep["text_pad_check"] = text_pad_stats(np.asarray(d["text"], dtype=np.float32),
                                               normalize_text_bert(np.asarray(d["text_bert"]))[:, 1].sum(1))
        report["splits"][split] = rep
        log.info("[%s] text_bert=%s L_t(med/max)=%.0f/%d, pad_id一致=%s CLS@0=%.3f SEP@last=%.3f",
                 split, rep.get("text_bert_shape"), rep["valid_len_stats"]["median"],
                 rep["valid_len_stats"]["max"], rep["pad_id_zero_consistent"],
                 rep["cls_at_pos0_rate"], rep["sep_at_last_valid_rate"])

        # 紧凑提取（T1+ 复用）
        tb = normalize_text_bert(np.asarray(d["text_bert"]))
        np.savez_compressed(out_dir / f"T0_extract_{split}.npz",
                            ids=np.asarray([str(s) for s in d["id"]]),
                            raw_text=np.asarray([str(t) for t in d["raw_text"]]),
                            token_ids=tb[:, 0].astype(np.int32),
                            attn_mask=tb[:, 1].astype(np.int8),
                            seg_ids=tb[:, 2].astype(np.int8))
        log.info("[%s] 提取已保存 T0_extract_%s.npz", split, split)

        log.info("[%s] tokenizer 验证（re-encode 200 条）...", split)
        report["tokenizer_verification"][split] = tokenizer_verification(d, tk, log)

    if not args.skip_reencode_feature:
        log.info("BERT 重前向对照（train 抽样 64 条，逐层余弦）...")
        try:
            report["reencode_feature_check"] = reencode_feature_check(raw["train"], log)
        except Exception as e:  # 离线权重缺失等
            report["reencode_feature_check"] = {"error": str(e)}
            log.warning("重前向对照失败：%s", e)

    log.info("附件4（%s）审计...", args.attach_dir)
    report["attach4"] = audit_attach4(Path(args.attach_dir))

    # ---- 汇总结论 ----
    tks = report["tokenizer_verification"]
    exact_all = all(v["reencode_exact_match_rate"] == 1.0 for v in tks.values())
    rfc = report["reencode_feature_check"] or {}
    report["verdicts"] = {
        "q1_feature_pos_to_token": ("confirmed" if rfc.get("verdict") == "feature_pos_matches_bert_hidden"
                                    else "structural_only" if rfc.get("error") else rfc.get("verdict", "n/a")),
        "q2_tokenizer": ("bert-base-uncased_confirmed" if exact_all
                         else "partial_or_mismatch（见 tokenizer_verification）"),
        "q3_special_tokens": "V_t = {j: mask=1, token_id not in [101,102,0]}（PAD/CLS/SEP 全排除）",
    }
    (out_dir / "T0_mapping_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("审计完成：%s", out_dir / "T0_mapping_audit.json")


if __name__ == "__main__":
    main()
