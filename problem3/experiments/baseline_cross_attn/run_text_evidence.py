"""Phase T1：文本局部证据主方法 = Word/Phrase Input Perturbation + BERT Re-encoding + Frozen E0。

方法（区别于 C1 式特征替换）：
  1. 在 token-id 层删除完整 word / 2–3 word phrase（## 续接 token 随词整体删除）；
  2. 用冻结 bert-base-uncased 按 T1_precheck 确认的协议
     BERT(ids, attention_mask=前缀 mask).last_hidden_state 重新编码完整 50×768；
  3. 输入完全不变的 E0（不加 text mask）；
  4. regression: Δ_signed = ŷ − ŷ_del（signed/abs）；classification: 固定原 c*，
     margin drop = g(x) − g(x_del)（signed/abs）。
  5. C1 式 last-hidden-state train-mean replacement 仅作 diagnostic consistency
     （对每样本 Top 单元并算，不作为 raw-text evidence 主定义）。

产物（outputs/text_evidence_v1/）：
  text_evidence_t1_detail_{split}.csv   全部扰动单元明细
  text_evidence_t1_{split}.csv          逐样本 Top 汇总（word/phrase × reg/cls）
  text_evidence_t1_summary.json         协议 + 统计 + 诊断一致性

边界：E0 冻结只读；train/valid/test 缓存只读；不写 outputs/default 与 attribution_v1。
"""
import argparse
import csv
import glob
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.dataset import MOSEIDataset, load_unlabeled_sample
from src.utils import get_logger

from experiments.baseline_cross_attn.attribution import compute_text_train_mean
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet

OUT_DIR = Path(__file__).parent / "outputs" / "text_evidence_v1"
BERT_CHUNK, E0_CHUNK = 64, 32
INSUFF_EPS = 1e-3  # 全部单元效应低于该值 → insufficient
CLS_NAMES = ("Negative", "Neutral", "Positive")

DETAIL_FIELDS = ["id", "level", "word_start", "word_end", "tok_start", "tok_end",
                 "char_start", "char_end", "n_tokens", "phrase", "raw_phrase",
                 "y_del", "delta_reg_signed", "delta_reg_abs",
                 "g_del", "margin_drop_signed", "margin_drop_abs"]

SUMMARY_FIELDS = ["id", "raw_text", "text_valid_len", "text_untruncated_len", "n_words",
                  "n_units", "text_truncated", "truncation_boundary_partial",
                  "pred", "cls_pred_idx", "cls_pred_name", "evidence_status",
                  "top_reg_phrase", "top_reg_raw_phrase", "top_reg_span",
                  "top_reg_char_start", "top_reg_char_end",
                  "top_reg_delta_signed", "top_reg_effect_abs",
                  "top_reg_word", "top_reg_word_delta_signed", "top_reg_word_effect_abs",
                  "top_cls_support_phrase", "top_cls_support_raw_phrase", "top_cls_support_span",
                  "top_cls_support_char_start", "top_cls_support_char_end",
                  "top_cls_margin_drop",
                  "top_cls_sens_phrase", "top_cls_sens_raw_phrase", "top_cls_sens_span",
                  "top_cls_sens_char_start", "top_cls_sens_char_end",
                  "top_cls_sens_abs",
                  "diag_c1_delta_reg", "diag_c1_margin_drop"]


def word_spans_offsets(offsets: list[tuple[int, int]], valid_len: int) -> list[tuple[int, int, int, int]]:
    """按 raw-text 字符 offset 定义 lexical word（修正 ## 规则对 contraction 的误拆）。

    规则：相邻内容 token 的字符区间**无间隙**（start[j] == end[j-1]，如 don/'/t、
    词后紧贴标点）→ 属于同一 lexical word；有空格间隙 → 新词。
    返回 [(tok_start, tok_end, char_start, char_end)]（token 闭开、字符闭开）。
    """
    spans = []
    start_tok, char_s, prev_end = None, None, None
    for j in range(1, valid_len - 1):  # 跳过 [CLS] 与末位 [SEP]（offset=(0,0)）
        cs, ce = offsets[j]
        if cs == 0 and ce == 0:
            continue
        if prev_end is None or cs > prev_end:
            if start_tok is not None:
                spans.append((start_tok, j, char_s, prev_end))
            start_tok, char_s = j, cs
        prev_end = ce
    if start_tok is not None:
        spans.append((start_tok, valid_len - 1, char_s, prev_end))
    return spans


def pieces_to_phrase(pieces: list[str], spans: list[tuple[int, int, int, int]], ws: int, we: int) -> str:
    """第 ws..we 个词的 WordPiece 拼接（词内 ## 拼接、词间空格）——保留为诊断列。"""
    words = []
    for s, e, _, _ in spans[ws:we]:
        words.append("".join(p[2:] if p.startswith("##") else p for p in pieces[s:e]))
    return " ".join(words)


def build_units(spans: list[tuple[int, int, int, int]]) -> list[dict]:
    units = []
    for i, (ts, te, cs, ce) in enumerate(spans):
        units.append({"level": "word", "ws": i, "we": i + 1, "ts": ts, "te": te, "cs": cs, "ce": ce})
    for k in (2, 3):
        for i in range(len(spans) - k + 1):
            units.append({"level": f"phrase{k}", "ws": i, "we": i + k,
                          "ts": spans[i][0], "te": spans[i + k - 1][1],
                          "cs": spans[i][2], "ce": spans[i + k - 1][3]})
    return units


def delete_and_reencode(units, ids_row: np.ndarray, valid_len: int, bert, tk_pad_id: int, device):
    """对每个 unit：删除 [ts,te) token → 重排前缀 + 补 PAD → BERT 重编码。返回 (U,50,768)。"""
    out = np.zeros((len(units), ids_row.shape[0], 768), dtype=np.float32)
    new_ids_list, new_mask_list = [], []
    for u in units:
        keep = np.concatenate([ids_row[:u["ts"]], ids_row[u["te"]:valid_len]])
        new = np.full(ids_row.shape[0], tk_pad_id, dtype=np.int64)
        new[: len(keep)] = keep
        mask = np.zeros(ids_row.shape[0], dtype=np.int64)
        mask[: len(keep)] = 1
        new_ids_list.append(new)
        new_mask_list.append(mask)
    ids_t = torch.from_numpy(np.stack(new_ids_list)).to(device)
    mask_t = torch.from_numpy(np.stack(new_mask_list)).to(device)
    with torch.no_grad():
        for a in range(0, len(units), BERT_CHUNK):
            hid = bert(input_ids=ids_t[a:a + BERT_CHUNK],
                       attention_mask=mask_t[a:a + BERT_CHUNK]).last_hidden_state
            out[a:a + BERT_CHUNK] = hid.float().cpu().numpy()
    return out


def e0_forward(model, text_np, audio, vision, am, vm, device):
    """分块 E0 前向：text_np (U,50,768)；其余 (1,...) 广播。返回 pred (U,), logits (U,3)。"""
    preds, logits = [], []
    audio_b = audio.expand(text_np.shape[0], -1, -1)
    vision_b = vision.expand(text_np.shape[0], -1, -1)
    am_b = am.expand(text_np.shape[0], -1)
    vm_b = vm.expand(text_np.shape[0], -1)
    with torch.no_grad():
        for a in range(0, text_np.shape[0], E0_CHUNK):
            t = torch.from_numpy(text_np[a:a + E0_CHUNK]).to(device)
            p, o, _ = model(t, audio_b[a:a + E0_CHUNK], vision_b[a:a + E0_CHUNK],
                            am_b[a:a + E0_CHUNK], vm_b[a:a + E0_CHUNK])
            preds.append(p.float().reshape(-1).cpu())
            logits.append(o.float().cpu())
    return torch.cat(preds).numpy(), torch.cat(logits).numpy()


def margin(logits: np.ndarray, c_star: int) -> np.ndarray:
    others = np.delete(logits, c_star, axis=1)
    return logits[:, c_star] - others.max(axis=1)


def load_items(cfg, out_dir: Path, split: str):
    """统一数据源：返回 [(id, item, raw_text, token_ids, attn_mask)]。

    train/valid/test 走缓存 + T0_extract；attach4 走逐样本 pkl（T3）。
    """
    out = []
    if split == "attach4":
        stats_path = Path(cfg.data.cache_dir) / "stats.npz"
        for f in sorted(glob.glob(str(Path(cfg.data.test_dir) / "*.pkl"))):
            s = load_unlabeled_sample(f, stats_path)
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            tb = np.asarray(d["text_bert"])
            if tb.ndim == 2:
                tb = tb[None]
            out.append((s["id"], s, s["raw_text"],
                        tb[0, 0].astype(np.int64), tb[0, 1].astype(np.int64)))
        return out
    ds = MOSEIDataset(cfg.data.cache_dir, split)
    ext = np.load(out_dir / f"T0_extract_{split}.npz", allow_pickle=False)
    id2row = {str(x): i for i, x in enumerate(ext["ids"])}
    for i in range(len(ds)):
        it = ds[i]
        r = id2row[it["id"]]
        out.append((it["id"], it, ds.raw_texts[i],
                    ext["token_ids"][r].astype(np.int64), ext["attn_mask"][r].astype(np.int64)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).parent / "configs" / "default.yaml"))
    ap.add_argument("--splits", default="valid,test")
    ap.add_argument("--output-name", default="text_evidence_v1")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(__file__).parent / "outputs" / args.output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("T1")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)

    # ---- 冻结 E0（只读）----
    ckpt_path = Path(__file__).parent / "outputs" / "default" / "checkpoints" / "best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MultimodalEmotionNet(cfg.model).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    for p in model.parameters():
        p.requires_grad_(False)
    log.info("E0 已加载（epoch=%s，只读）", ckpt.get("epoch"))

    # ---- 冻结 BERT（fast tokenizer：需要 offset mapping 定义 lexical word）----
    from transformers import BertModel, BertTokenizerFast
    tk = BertTokenizerFast.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased").to(device).eval()
    for p in bert.parameters():
        p.requires_grad_(False)
    pad_id = tk.pad_token_id

    # ---- C1 诊断 reference：train 逐位置均值（与 C1 完全同源）----
    text_ref = compute_text_train_mean(cfg.data.cache_dir)  # (50,768) float32
    log.info("C1 诊断 reference 已加载：%s", text_ref.shape)

    for split in args.splits.split(","):
        items = load_items(cfg, out_dir, split)
        detail_rows, summary_rows = [], []

        for sid, item, raw_text, ids_row, attn_row in tqdm(items, desc=f"T1-{split}"):
            valid_len = int(attn_row.sum())
            pieces = tk.convert_ids_to_tokens(ids_row[:valid_len].tolist())
            # lexical word 由 raw-text 字符 offset 定义（contraction/词后紧贴标点不误拆）
            offsets = tk(raw_text, truncation=True, max_length=ids_row.shape[0],
                         return_offsets_mapping=True)["offset_mapping"]
            spans = word_spans_offsets(offsets, valid_len)
            # 严格截断定义：无截断 tokenize 的完整 token 长度 > 50
            full_len = len(tk(raw_text, truncation=False)["input_ids"])
            text_truncated = bool(full_len > ids_row.shape[0])
            # 末端 partial lexical word 检测：截断样本中最后一个可见内容 token 的
            # char end 之后若紧跟非空白字符（如 gr→grads、family→family,），
            # 说明截断发生在 surface lexical unit 内部 → 该末端 unit 移出候选池
            truncation_boundary_partial = False
            if text_truncated and spans:
                e_last = offsets[valid_len - 2][1]  # L_t-1 是 [SEP]
                if e_last < len(raw_text) and not raw_text[e_last].isspace():
                    truncation_boundary_partial = True
                    spans = spans[:-1]
            units = build_units(spans) if len(spans) >= 1 else []  # 必须在裁剪之后构建

            audio = item["audio"].unsqueeze(0).to(device)
            vision = item["vision"].unsqueeze(0).to(device)
            am, vm = item["audio_mask"].unsqueeze(0).to(device), item["vision_mask"].unsqueeze(0).to(device)

            # 原始输入（缓存特征 → 与冻结预测完全一致）
            y0, o0 = e0_forward(model, item["text"].unsqueeze(0).numpy(), audio, vision, am, vm, device)
            y0, o0 = y0[0], o0[0]
            c_star = int(o0.argmax())
            g0 = float(margin(o0[None, :], c_star)[0])

            if not units:
                summary_rows.append({"id": sid, "raw_text": raw_text,
                                     "evidence_status": "short_text"})
                continue

            text_pert = delete_and_reencode(units, ids_row, valid_len, bert, pad_id, device)
            y_del, o_del = e0_forward(model, text_pert, audio, vision, am, vm, device)
            g_del = margin(o_del, c_star)

            sample_rows = []
            for u, yd, gd in zip(units, y_del, g_del):
                sample_rows.append({
                    "id": sid, "level": u["level"], "word_start": u["ws"], "word_end": u["we"],
                    "tok_start": u["ts"], "tok_end": u["te"], "n_tokens": u["te"] - u["ts"],
                    "char_start": u["cs"], "char_end": u["ce"],
                    "phrase": pieces_to_phrase(pieces, spans, u["ws"], u["we"]),
                    "raw_phrase": raw_text[u["cs"]:u["ce"]],
                    "y_del": round(float(yd), 6),
                    "delta_reg_signed": round(float(y0 - yd), 6),
                    "delta_reg_abs": round(abs(float(y0 - yd)), 6),
                    "g_del": round(float(gd), 6),
                    "margin_drop_signed": round(float(g0 - gd), 6),
                    "margin_drop_abs": round(abs(float(g0 - gd)), 6),
                })

            detail_rows.extend(sample_rows)
            ph = [r for r in sample_rows if r["level"] != "word"]
            wd = [r for r in sample_rows if r["level"] == "word"]
            pool_ph = ph if ph else wd  # 单词样本（无 phrase）回退到 word 级
            top_reg = max(pool_ph, key=lambda r: r["delta_reg_abs"])
            top_reg_w = max(wd, key=lambda r: r["delta_reg_abs"])
            top_sup = max(pool_ph, key=lambda r: r["margin_drop_signed"])
            top_sens = max(pool_ph, key=lambda r: r["margin_drop_abs"])
            max_eff = max(top_reg["delta_reg_abs"], top_sens["margin_drop_abs"])
            status = "insufficient" if max_eff < INSUFF_EPS else "ok"

            # C1 式特征替换诊断（同一 top 单元，非主定义）
            def c1_diag(unit):
                t2 = item["text"].unsqueeze(0).numpy().copy()
                t2[0, unit["ts"]:unit["te"], :] = text_ref[unit["ts"]:unit["te"], :]
                y2, o2 = e0_forward(model, t2, audio, vision, am, vm, device)
                g2 = float(margin(o2, c_star)[0])
                return round(float(y0 - y2[0]), 6), round(float(g0 - g2), 6)

            sup_unit = next(u for u in units if u["ts"] == top_sup["tok_start"] and u["te"] == top_sup["tok_end"])
            d_reg, d_mg = c1_diag(sup_unit)

            summary_rows.append({
                "id": sid, "raw_text": raw_text, "text_valid_len": valid_len,
                "text_untruncated_len": full_len,
                "n_words": len(spans), "n_units": len(units),
                "text_truncated": text_truncated,
                "truncation_boundary_partial": truncation_boundary_partial,
                "pred": round(float(y0), 6), "cls_pred_idx": c_star,
                "cls_pred_name": CLS_NAMES[c_star], "evidence_status": status,
                "top_reg_phrase": top_reg["phrase"],
                "top_reg_raw_phrase": top_reg["raw_phrase"],
                "top_reg_span": f'{top_reg["tok_start"]}-{top_reg["tok_end"]}',
                "top_reg_char_start": top_reg["char_start"],
                "top_reg_char_end": top_reg["char_end"],
                "top_reg_delta_signed": top_reg["delta_reg_signed"],
                "top_reg_effect_abs": top_reg["delta_reg_abs"],
                "top_reg_word": top_reg_w["raw_phrase"],
                "top_reg_word_delta_signed": top_reg_w["delta_reg_signed"],
                "top_reg_word_effect_abs": top_reg_w["delta_reg_abs"],
                "top_cls_support_phrase": top_sup["phrase"],
                "top_cls_support_raw_phrase": top_sup["raw_phrase"],
                "top_cls_support_span": f'{top_sup["tok_start"]}-{top_sup["tok_end"]}',
                "top_cls_support_char_start": top_sup["char_start"],
                "top_cls_support_char_end": top_sup["char_end"],
                "top_cls_margin_drop": top_sup["margin_drop_signed"],
                "top_cls_sens_phrase": top_sens["phrase"],
                "top_cls_sens_raw_phrase": top_sens["raw_phrase"],
                "top_cls_sens_span": f'{top_sens["tok_start"]}-{top_sens["tok_end"]}',
                "top_cls_sens_char_start": top_sens["char_start"],
                "top_cls_sens_char_end": top_sens["char_end"],
                "top_cls_sens_abs": top_sens["margin_drop_abs"],
                "diag_c1_delta_reg": d_reg, "diag_c1_margin_drop": d_mg,
            })

        with open(out_dir / f"text_evidence_t1_detail_{split}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=DETAIL_FIELDS)
            w.writeheader()
            w.writerows(detail_rows)
        with open(out_dir / f"text_evidence_t1_{split}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            w.writeheader()
            w.writerows(summary_rows)
        n_ins = sum(r.get("evidence_status") == "insufficient" for r in summary_rows)
        n_tr = sum(bool(r.get("text_truncated")) for r in summary_rows)
        log.info("[%s] 样本 %d，明细 %d 行，insufficient %d，truncated %d",
                 split, len(summary_rows), len(detail_rows), n_ins, n_tr)

    log.info("T1 完成（T2/T3 未开始，等待审阅）")


if __name__ == "__main__":
    main()
