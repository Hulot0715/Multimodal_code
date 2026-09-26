"""阶段 2 前置：在 **scholarflow** 环境重算附件 3 的 768 维文本特征（ROUTE_A）。

为什么需要本脚本（环境隔离）：训练/评测环境 ``multimodal`` **没有** ``transformers``，
而附件 3 只提供 ``text_bert``（token ids），不提供训练所用的 ``(50,768)`` 文本特征。
因此本脚本在 ``scholarflow``（transformers 4.48.3、模型与 tokenizer 走本机 HF 缓存、
``local_files_only=True``）内用**阶段 0 已验证配方**把 30 条附件 3 样例的文本特征重算为
``(30,50,768) float32``，写成 ``{text.npy, ids.json, meta.json}`` 缓存；
:mod:`src.predict_attachment3` 直接读缓存，**不在 multimodal 环境里 import transformers**。

阶段 0 配方（``problem2/outputs/phase0/phase1`` 实测，见 ``verify_text_interface.py``）：

- tokenizer：``max_length=50, padding='max_length', truncation=True``（附件 3 无 raw_text，
  其 ``text_bert`` 本身就是该配方产物，故直接使用存储的 ``input_ids`` / ``attention_mask``）；
- 特征：``BertModel(...).last_hidden_state``（**最后一层**），前向时**传入 attention_mask**。
  阶段 0 在 train 抽样 200 条上实测：有效位置余弦中位 1.00000、相对 L2 误差 1.724e-06；
  不传 attention_mask 的次优口径只有 0.88813。

用法（在 ``problem2/`` 下）::

    /d/Anaconda3/envs/scholarflow/python.exe -m src.precompute_attachment3_text
    # 可选：复核配方（读 aligned_50.pkl 抽样比对，耗尽内存前请确保可用内存 > 3 GB）
    /d/Anaconda3/envs/scholarflow/python.exe -m src.precompute_attachment3_text --verify-n 16

红线：``scholarflow`` 的 numpy 1.26.4 在 BLAS ``dot`` 路径硬崩溃（exit=127），本脚本一律用
显式规约（``np.sum(a*b, axis=-1, dtype=np.float64)``），不要改成 ``x @ y`` / ``np.linalg.norm(整阵)``。
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parents[1]          # problem2/
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 50
PREFIX = "附件3_"


def list_attachment3(data_dir: Path) -> list[Path]:
    return sorted(p for p in data_dir.iterdir() if p.name.startswith(PREFIX) and p.suffix == ".pkl")


def read_text_bert(path: Path) -> np.ndarray:
    """读单条附件 3 pkl -> ``text_bert (3,50) int64``。"""
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    payload = data["test"] if "test" in data else data
    tb = np.asarray(payload["text_bert"])
    tb = tb[0] if tb.ndim == 3 else tb
    if tb.shape != (3, MAX_LENGTH):
        raise ValueError(f"{path.name} 的 text_bert 应为 (3,{MAX_LENGTH})，实际 {tb.shape}")
    return tb.astype(np.int64)


def encode(model, torch, ids: np.ndarray, am: np.ndarray, device: str, batch: int) -> np.ndarray:
    """``input_ids/attention_mask`` -> ``last_hidden_state`` ``(N,50,768) float32``。"""
    outs = []
    with torch.no_grad():
        for s in range(0, ids.shape[0], batch):
            e = min(ids.shape[0], s + batch)
            res = model(input_ids=torch.as_tensor(ids[s:e], dtype=torch.long, device=device),
                        attention_mask=torch.as_tensor(am[s:e], dtype=torch.long, device=device))
            outs.append(res.last_hidden_state.float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐位置余弦（显式规约，避开 BLAS dot）；返回 ``(N,T)``。"""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    ab = np.sum(a * b, axis=-1, dtype=np.float64)
    na = np.sqrt(np.sum(a * a, axis=-1, dtype=np.float64))
    nb = np.sqrt(np.sum(b * b, axis=-1, dtype=np.float64))
    return ab / np.clip(na * nb, 1e-12, None)


def verify_recipe(model, torch, device: str, pkl: str, n: int, batch: int) -> dict:
    """抽样复核：用存储 input_ids 重算 train 的 text 特征并比对（阶段 0 口径的回归检查）。"""
    with open(pkl, "rb") as fh:
        split = pickle.load(fh)["train"]
    total = int(np.asarray(split["text"]).shape[0])
    idx = np.sort(np.random.default_rng(42).choice(total, size=min(n, total), replace=False))
    bert = np.asarray(split["text_bert"], dtype=np.int64)[idx]
    ref = np.asarray(split["text"], dtype=np.float32)[idx]
    feat = encode(model, torch, bert[:, 0], bert[:, 1], device, batch)
    cos = cos_rows(feat, ref)
    valid = bert[:, 1].astype(bool)
    per_sample = np.array([np.median(cos[j][valid[j]]) if valid[j].any() else np.nan
                           for j in range(len(idx))])
    # 相对 L2（整体拼接口径，显式规约）
    d = feat[valid] - ref[valid]
    rel = float(np.sqrt(np.sum(d * d, dtype=np.float64)) /
                max(float(np.sqrt(np.sum(ref[valid] * ref[valid], dtype=np.float64))), 1e-12))
    return {"pkl": str(pkl), "n_checked": int(len(idx)), "seed": 42,
            "cos_valid_median": float(np.nanmedian(per_sample)),
            "cos_valid_min": float(np.nanmin(per_sample)),
            "rel_l2_valid": rel,
            "frac_samples_median_ge_0.999": float(np.mean(per_sample >= 0.999))}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Recompute attachment-3 text features (ROUTE_A)")
    p.add_argument("--data-dir", default=str(ROOT / "data" / "test" / "对齐版本"))
    p.add_argument("--out-dir", default=str(ROOT / "data" / "cache_attachment3"))
    p.add_argument("--model", default=MODEL_NAME)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--allow-download", action="store_true",
                   help="允许联网下载（默认只用本机 HF 缓存 local_files_only=True）")
    p.add_argument("--verify-pkl", default=None,
                   help="可选：抽样复核配方的 aligned_50.pkl 路径（需额外 ~3 GB 内存）")
    p.add_argument("--verify-n", type=int, default=16)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch
    import transformers
    from transformers import AutoModel

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    files = list_attachment3(data_dir)
    if not files:
        raise SystemExit(f"{data_dir} 下未找到 {PREFIX}*.pkl")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[env] python={sys.version.split()[0]} torch={torch.__version__} "
          f"transformers={transformers.__version__} numpy={np.__version__}")
    print(f"[data] {len(files)} 个附件3 文件：{files[0].name} ... {files[-1].name}")

    model = AutoModel.from_pretrained(args.model, local_files_only=not args.allow_download)
    model.eval().to(args.device)

    ids_list, am_list, ids_json = [], [], []
    for path in files:
        tb = read_text_bert(path)
        ids_list.append(tb[0])
        am_list.append(tb[1])
        ids_json.append(path.stem)
    ids = np.stack(ids_list, axis=0)
    am = np.stack(am_list, axis=0)
    print(f"[input] ids={ids.shape} attention_mask.sum 中位={int(np.median(am.sum(axis=1)))}")

    text = encode(model, torch, ids, am, args.device, int(args.batch_size))
    if text.shape != (len(files), MAX_LENGTH, 768):
        raise SystemExit(f"特征形状异常：{text.shape}")
    if not np.isfinite(text).all():
        raise SystemExit("特征中出现 NaN/Inf")
    np.save(out_dir / "text.npy", text)
    with open(out_dir / "ids.json", "w", encoding="utf-8") as fh:
        json.dump(ids_json, fh, ensure_ascii=False, indent=2)

    check = {"env": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "transformers": transformers.__version__, "numpy": np.__version__,
                     "model": args.model, "local_files_only": not args.allow_download},
             "recipe": {"tokenizer": "max_length=50, padding='max_length', truncation=True "
                                    "（附件3 直接使用存储的 input_ids/attention_mask）",
                        "feature": "BertModel(...).last_hidden_state（padding 位置保留 BERT 原值，"
                                   "下游按 attention_mask 置 0）",
                        "attention_mask_passed": True},
             "output": {"text_npy": str(out_dir / "text.npy"), "shape": list(text.shape),
                        "dtype": str(text.dtype), "ids_json": str(out_dir / "ids.json"),
                        "n_ids": len(ids_json), "finite": True,
                        "abs_mean": float(np.mean(np.abs(text), dtype=np.float64))}}
    if args.verify_pkl:
        print(f"[verify] 抽样复核配方（{args.verify_n} 条，seed=42）...")
        check["verify"] = verify_recipe(model, torch, args.device, args.verify_pkl,
                                        int(args.verify_n), int(args.batch_size))
        print(f"[verify] cos_valid 中位={check['verify']['cos_valid_median']:.5f} "
              f"最小={check['verify']['cos_valid_min']:.5f} "
              f"rel_L2={check['verify']['rel_l2_valid']:.3e}")
    with open(out_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(check, fh, ensure_ascii=False, indent=2)
    print(f"[done] text.npy {text.shape} {text.dtype} -> {out_dir}")
    print(f"[done] ids.json（{len(ids_json)} 个，首尾 {ids_json[0]} / {ids_json[-1]}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
