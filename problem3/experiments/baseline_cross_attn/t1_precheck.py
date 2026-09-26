"""T1 前置只读验收（不加载 E0、不改任何产物）：
  ① 全量 raw_text → bert-base-uncased re-tokenization 与 pkl token ids exact-match
     （train/valid/test 用 T0_extract_*.npz，attach4 直接读单样本 pkl）；
  ② 用已确认的 bert-base-uncased 重编码若干样本，在全部 50 positions（含 PAD）
     比较 pkl text 特征：报告 max_abs_diff / cosine，并同时给出
     「带 attention_mask」与「不带 attention_mask」两种重编码口径——
     以此实证原始 text 特征的生成协议，决定 T1 的 re-encode 口径。

产物：outputs/text_evidence_v1/T1_precheck.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.utils import get_logger

OUT_DIR = Path(__file__).parent / "outputs" / "text_evidence_v1"
SPLITS = ("train", "valid", "test")


def retokenize_exact_match(extract_dir: Path, attach_dir: Path, tk, log) -> dict:
    out = {}
    for split in SPLITS:
        z = np.load(extract_dir / f"T0_extract_{split}.npz", allow_pickle=False)
        raw, ids, mask = z["raw_text"], z["token_ids"], z["attn_mask"]
        lt = mask.sum(1)
        n, n_exact = len(raw), 0
        bad = []
        for i in range(n):
            enc = tk(str(raw[i]), truncation=True, max_length=ids.shape[1])["input_ids"]
            if list(enc) == list(ids[i, : lt[i]]):
                n_exact += 1
            elif len(bad) < 3:
                bad.append(str(raw[i])[:80])
        out[split] = {"n": int(n), "exact": int(n_exact), "rate": n_exact / n, "examples_mismatch": bad}
        log.info("[① %s] %d/%d exact (%.4f)", split, n_exact, n, n_exact / n)

    files = sorted(attach_dir.glob("*.pkl"))
    n_exact, bad = 0, []
    for f in files:
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        tb = np.asarray(d["text_bert"])
        if tb.ndim == 2:
            tb = tb[None]
        ids, mask = tb[0, 0].astype(np.int64), tb[0, 1]
        lt = int(mask.sum())
        enc = tk(str(d["raw_text"]), truncation=True, max_length=ids.shape[0])["input_ids"]
        if list(enc) == list(ids[:lt]):
            n_exact += 1
        else:
            bad.append(f.name)
    out["attach4"] = {"n": len(files), "exact": n_exact, "rate": n_exact / len(files), "mismatch_files": bad}
    log.info("[① attach4] %d/%d exact", n_exact, len(files))
    return out


def full_position_check(cache_dir: Path, extract_dir: Path, model, device, k=32, seed=42) -> dict:
    """② 全 50 位置（含 PAD）重编码对照：带 mask / 不带 mask 两口径。"""
    from src.dataset import MOSEIDataset
    ds = MOSEIDataset(cache_dir, "train")
    z = np.load(extract_dir / "T0_extract_train.npz", allow_pickle=False)
    id2row = {str(s): i for i, s in enumerate(z["ids"])}
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=k, replace=False)

    ids_all, ref_all = [], []
    for i in idx:
        item = ds[int(i)]
        ids_all.append(z["token_ids"][id2row[item["id"]]])
        ref_all.append(item["text"].numpy())
    ids_t = torch.from_numpy(np.stack(ids_all).astype(np.int64)).to(device)
    ref = torch.from_numpy(np.stack(ref_all)).to(device)
    mask_t = (ids_t != 0).long()

    res = {}
    with torch.no_grad():
        for tag, m in (("with_mask", mask_t), ("no_mask", torch.ones_like(mask_t))):
            hid = model(input_ids=ids_t, attention_mask=m).last_hidden_state
            diff = (hid - ref).abs().max().item()
            cos = torch.nn.functional.normalize(hid, dim=-1) * torch.nn.functional.normalize(ref, dim=-1)
            cos = cos.sum(-1)
            valid_pos = mask_t.bool()
            res[tag] = {
                "max_abs_diff_all50": float(diff),
                "mean_cosine_all50": float(cos.mean()),
                "mean_cosine_valid_positions": float(cos[valid_pos].mean()),
                "mean_cosine_pad_positions": float(cos[~valid_pos].mean()) if (~valid_pos).any() else None,
                "max_abs_diff_valid": float((hid - ref).abs()[valid_pos].max()),
                "max_abs_diff_pad": float((hid - ref).abs()[~valid_pos].max()) if (~valid_pos).any() else None,
            }
    return res


def main() -> None:
    cfg = load_config(Path(__file__).parent / "configs" / "default.yaml")
    log = get_logger("T1_precheck")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from transformers import BertTokenizer, BertModel
    tk = BertTokenizer.from_pretrained("bert-base-uncased")

    log.info("① 全量 re-tokenization exact-match（train/valid/test/attach4）...")
    retok = retokenize_exact_match(OUT_DIR, Path(cfg.data.test_dir), tk, log)

    log.info("② 全 50 位置重编码对照（train 抽样 32 条，带/不带 mask 双口径）...")
    model = BertModel.from_pretrained("bert-base-uncased").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    fpc = full_position_check(Path(cfg.data.cache_dir), OUT_DIR, model, device)

    # 判定原始特征生成协议：哪一口径在全 50 位置 max_abs_diff ≈ 0
    wm, nm = fpc["with_mask"], fpc["no_mask"]
    if wm["max_abs_diff_all50"] < 1e-4:
        proto = "attention_mask_used（带 mask 重编码在含 PAD 的全部 50 位逐位一致）"
    elif nm["max_abs_diff_all50"] < 1e-4:
        proto = "no_mask（原始特征未传 attention_mask）"
    else:
        proto = "neither（两种口径均不逐位一致，见分区域统计）"
    all_exact = all(v["rate"] == 1.0 for v in retok.values())

    report = {"retokenize_full": retok, "full_position_check": fpc, "n_checked": 32,
              "original_encoding_protocol": proto,
              "verdicts": {
                  "precheck_1_full_exact_match": "PASS" if all_exact else "FAIL",
                  "precheck_2_position_fidelity": proto,
                  "t1_reencode_protocol": "BERT(ids, attention_mask=prefix_mask) last_hidden_state"
                  if wm["max_abs_diff_all50"] < 1e-4 else "待定（见 full_position_check）",
              }}
    (OUT_DIR / "T1_precheck.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("验收结论：① %s ② %s", report["verdicts"]["precheck_1_full_exact_match"], proto)


if __name__ == "__main__":
    main()
