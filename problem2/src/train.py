"""阶段 2 训练入口：MR-Net（F0 主线）训练、masked/clean 双视图验证、联合早停。

用法（在 ``problem2/`` 下、conda ``multimodal`` 环境；两种调用方式均可）::

    python -m src.train --config configs/default.yaml --run-name f0          # 正式 F0
    python -m src.train --config configs/default.yaml --run-name f0 --epochs 2   # 2 epoch 冒烟

产物目录 ``outputs/<run_name>[_ovr]/``：

====================  ============================================================
``checkpoints/best.pt``  最优模型（state_dict + 模型/数据配置快照 + epoch + 验证指标）
``logs/train.log``       训练日志（含每个 epoch 的四项指标与损失分解）
``logs/history.csv``     逐 epoch 指标（train / valid-masked / valid-clean + S_val + corr_nan）
``config_resolved.json`` 实际生效配置（含命令行覆盖）
``summary.json``         最优 epoch 与最终指标
====================  ============================================================

覆盖参数（``--epochs`` / ``--batch-size`` / ``--lr`` / ``--use-fusion-query`` / ``--no-cross`` /
``--lambda-con`` / ``--lambda-pc`` / ``--seed``）会给输出目录加 ``_ovr`` 后缀，**绝不覆盖正式目录**
（目标目录已存在时停止，请指定新的 ``--run-name``）。

冻结口径（方案设计.md §5）：
- AdamW（lr 1e-4、wd 1e-4）、batch 32、grad clip 5.0、seed 42、bf16 AMP、max epochs 50；
- 训练分布 = 约 50% 干净 + 50% 在线掩码（``mask_prob=0.5``，每 epoch 重采样）；
- valid 用**固定掩码视图**（``mask_prob=1.0`` 且固定 ``EVAL_MASK_EPOCH``），保证跨 epoch、跨模型
  可比；clean valid 平行记录（``mask_prob=0.0``）；
- 早停主选 ``S_val^masked``，``Corr`` 为 NaN 时按 0 计并在 ``history.csv`` 记 ``corr_nan=True``；
  patience 8；``S_val = 0.25·[(1-MAE/6) + (Corr+1)/2 + Acc3 + F1_macro]``（预测先 clip 到 [-3,3]）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

try:  # Windows 上 Git Bash 管道默认用 GBK 编码，中文输出会乱码；强制 UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001 - 某些环境不支持 reconfigure，保持默认即可
    pass

try:  # python -m src.train
    from .config import load_config
    from .dataset import MissingDataset, build_train_stats, collate_missing
    from .models.model import MRNet, MRNetConfig, agreement_rate, clip_predictions
except ImportError:  # python src/train.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.config import load_config
    from src.dataset import MissingDataset, build_train_stats, collate_missing
    from src.models.model import MRNet, MRNetConfig, agreement_rate, clip_predictions

ROOT = Path(__file__).resolve().parents[1]          # problem2/
PROJECT_ROOT = ROOT.parent                          # 仓库根（problem3 只读引用）
for _p in (str(PROJECT_ROOT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402

from problem3.src.runs import training_dir
from problem3.src.metrics import compute_all  # noqa: E402
from problem3.src.utils import count_params, get_logger, set_seed  # noqa: E402

# valid 的固定掩码视图：所有 epoch、所有模型都用同一套 online q（由 (seed, epoch, index) 派生）
EVAL_MASK_EPOCH = 100000
METRIC_KEYS = ("MAE", "Corr", "Acc3", "F1_macro", "MSE", "F1_weighted", "Acc2", "F1_2")
LOSS_KEYS = ("loss", "loss_reg", "loss_cls", "loss_rec", "loss_con", "loss_pc")


def joint_score(metrics: dict) -> tuple[float, bool]:
    """四项归一化联合早停分数 ``S_val``（§5.2）。

    ``S = 0.25·[(1 - MAE/6) + (Corr+1)/2 + Acc3 + F1_macro]``（回归先 clip 到 [-3,3]，由调用方
    保证）。``Corr`` 为 NaN/Inf 时按 0 计，返回 ``corr_nan=True``；MAE 夹到 [0,6] 保证
    ``S ∈ [0,1]`` 有界（C5 数值鲁棒性）。
    """
    mae = float(metrics["MAE"])
    corr = float(metrics["Corr"])
    corr_nan = not np.isfinite(corr)
    c = 0.0 if corr_nan else float(min(max(corr, -1.0), 1.0))
    mae = float(min(max(mae, 0.0), 6.0))
    acc = float(metrics["Acc3"])
    f1 = float(metrics["F1_macro"])
    s = 0.25 * ((1.0 - mae / 6.0) + (c + 1.0) / 2.0 + acc + f1)
    return float(s), bool(corr_nan)


def reserve_run_dir(base_name: str, overridden: bool) -> Path:
    return training_dir(ROOT / "outputs", base_name + ("_ovr" if overridden else ""))


def batch_to_tensors(batch: dict, device) -> dict:
    """``collate_missing`` 的 numpy batch -> torch（含 clean 视图与逐模态 support）。"""
    def tt(arr):
        return torch.from_numpy(np.ascontiguousarray(arr))

    x = {m: tt(batch["masked_x"][m]).float().to(device, non_blocking=True)
         for m in batch["masked_x"]}
    support = tt(batch["support"]).to(device, non_blocking=True)
    out = {
        "x": x,
        "a": tt(batch["a"]).to(device, non_blocking=True),
        "support": support,
        "b": tt(batch["b"]).to(device, non_blocking=True),
        "q": tt(batch["q"]).to(device, non_blocking=True),
        "y": tt(batch["regression_label"]).float().to(device, non_blocking=True),
        "y_cls": tt(batch["classification_label"]).long().to(device, non_blocking=True),
        "ids": list(batch["id"]),
    }
    clean = batch.get("clean_x")
    if clean:
        out["clean_x"] = {m: tt(clean[m]).float().to(device, non_blocking=True) for m in clean}
        out["clean_support"] = support          # clean 视图的逐模态 base-valid 掩码即 support
    else:
        out["clean_x"], out["clean_support"] = None, None
    return out


def run_epoch(model, loader, optimizer, cfg, device, *, train: bool) -> dict:
    """单 epoch：返回损失分解 + 四项指标（回归按评价口径 clip）。"""
    model.train(train)
    with_aux = bool(cfg.train.lambda_rec > 0)
    tot = {k: torch.zeros((), device=device, dtype=torch.float64) for k in LOSS_KEYS}
    n_samples = 0
    n_rec_pos = 0
    counts = {"n_all_missing_text": 0, "n_all_missing_audio": 0, "n_all_missing_vision": 0,
              "n_all_modalities_missing": 0, "n_cross_skip_main": 0}
    preds, labels, logits_all, cls_labels = [], [], [], []
    weights_all, safeguard_all = [], []
    ids_all: list[str] = []
    raw_absmax = 0.0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, desc="train" if train else "valid", leave=False):
            b = batch_to_tensors(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=bool(train and cfg.train.amp and device.type == "cuda")):
                fwd = model(b["x"], b["a"], b["support"], compute_recon=with_aux)
                loss, parts = model.loss_components(
                    fwd, b["y"], b["y_cls"], train_cfg=cfg.train, q=b["q"],
                    clean_x=b["clean_x"], clean_support=b["clean_support"])
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                optimizer.step()

            bs = int(b["y"].size(0))
            n_samples += bs
            tot["loss"] += loss.detach().double() * bs
            for k in LOSS_KEYS[1:]:
                tot[k] += parts[k].detach().double() * bs
            n_rec_pos += int(parts.get("n_rec_positions", 0))
            c = fwd["counts"]
            for m in ("text", "audio", "vision"):
                counts[f"n_all_missing_{m}"] += int(c["n_all_missing"][m])
            counts["n_all_modalities_missing"] += int(c["n_all_modalities_missing"])
            counts["n_cross_skip_main"] += int(c["n_cross_skip_main"])

            preds.append(fwd["pred"].detach().float().cpu())
            logits_all.append(fwd["cls_logits"].detach().float().cpu())
            weights_all.append(fwd["w"].detach().float().cpu())
            safeguard_all.append(fwd["safeguard"].detach().cpu())
            labels.append(b["y"].cpu())
            cls_labels.append(b["y_cls"].cpu())
            ids_all.extend(b["ids"])
            raw_absmax = max(raw_absmax, float(fwd["pred"].detach().float().abs().max()))

    pred_raw = torch.cat(preds).numpy()
    label = torch.cat(labels).numpy()
    logits = torch.cat(logits_all).numpy()
    cls_label = torch.cat(cls_labels).numpy()
    pred_clip = clip_predictions(pred_raw)              # 评价口径：clip 到 [-3,3]
    metrics = compute_all(pred_clip, label, logits, cls_label)
    metrics["Agreement"] = agreement_rate(pred_clip, logits)
    for k in LOSS_KEYS:
        metrics[k] = float(tot[k].item() / max(n_samples, 1))
    metrics["n_rec_positions"] = n_rec_pos
    metrics["raw_absmax"] = raw_absmax
    metrics.update(counts)
    metrics["arrays"] = {"pred_raw": pred_raw, "pred_clip": pred_clip, "logits": logits,
                         "label": label, "cls_label": cls_label, "ids": list(ids_all),
                         "w": torch.cat(weights_all).numpy(),
                         "safeguard": torch.cat(safeguard_all).numpy().astype(bool)}
    return metrics


def _fmt(m: dict) -> str:
    return (f"loss {m['loss']:.4f} | 主口径 MAE {m['MAE']:.4f} Corr {m['Corr']:.4f} "
            f"Acc3 {m['Acc3']:.4f} F1_macro {m['F1_macro']:.4f} | Agreement {m['Agreement']:.4f}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Problem 2 Stage 2: MR-Net training (F0)")
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--run-name", default=None, help="输出目录名（默认取 config 文件名主干）")
    p.add_argument("--epochs", type=int, default=None, help="覆盖 train.epochs")
    p.add_argument("--batch-size", type=int, default=None, help="覆盖 train.batch_size")
    p.add_argument("--lr", type=float, default=None, help="覆盖 train.lr")
    p.add_argument("--lambda-con", type=float, default=None, help="覆盖 train.lambda_con（F0 默认 0）")
    p.add_argument("--lambda-pc", type=float, default=None, help="覆盖 train.lambda_pc（F0 默认 0）")
    p.add_argument("--use-fusion-query", action="store_true", help="F0-b：启用 learned fusion query")
    p.add_argument("--no-cross", action="store_true", help="F4 预留：关闭主路径 cross-attention")
    p.add_argument("--seed", type=int, default=None, help="覆盖 seed")
    p.add_argument("--device", default=None, help="cuda / cpu（默认自动）")
    p.add_argument("--log-every", type=int, default=0, help=">0 时每 N 个 epoch 打一次耗时摘要")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (Path.cwd() / cfg_path) if cfg_path.exists() else (ROOT / cfg_path)
    cfg_path = cfg_path.resolve()
    os.chdir(ROOT)                                   # 配置内路径均相对 problem2/
    cfg = load_config(cfg_path)
    if args.seed is not None:
        cfg.seed = int(args.seed)
    overridden = args.seed is not None
    for key, val in (("epochs", args.epochs), ("batch_size", args.batch_size), ("lr", args.lr),
                     ("lambda_con", args.lambda_con), ("lambda_pc", args.lambda_pc)):
        if val is not None:
            setattr(cfg.train, key, val)
            overridden = True
    if args.use_fusion_query or args.no_cross:
        overridden = True

    run_name = args.run_name or cfg_path.stem
    run_dir = reserve_run_dir(run_name, overridden)
    for sub in ("checkpoints", "logs"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    logger = get_logger("train", str(run_dir / "logs" / "train.log"))
    set_seed(cfg.seed)
    device = torch.device(args.device) if args.device else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    model_cfg = MRNetConfig(t_len=int(cfg.mask.t_len))
    model_cfg.use_fusion_query = bool(args.use_fusion_query)
    model_cfg.use_cross = not bool(args.no_cross)
    # F2 结构消融开关（config 的 model 节；默认全 True = F0v2 行为，见 configs/f2_mask_only.yaml）
    for _k in ("missing_aware_embed", "mask_key_padding", "gate_use_availability", "hard_mask"):
        setattr(model_cfg, _k, bool(getattr(cfg.model, _k)))

    logger.info("run_dir=%s (config=%s, overridden=%s)", run_dir, cfg_path, overridden)
    logger.info("device=%s | 冻结口径 d=%d h=%d enc=%d cross=%d | fusion_query=%s cross=%s | "
                "λ_c=%.2f λ_r=%.2f λ_con=%.2f λ_pc=%.2f | mask_prob=%.2f patch=%d",
                device, model_cfg.d_model, model_cfg.nhead, model_cfg.enc_layers,
                model_cfg.cross_layers, model_cfg.use_fusion_query, model_cfg.use_cross,
                cfg.train.lambda_cls, cfg.train.lambda_rec, cfg.train.lambda_con,
                cfg.train.lambda_pc, cfg.mask.mask_prob, cfg.train.early_stop_patience)
    logger.info("结构开关（F2）：missing_aware_embed=%s mask_key_padding=%s "
                "gate_use_availability=%s hard_mask=%s",
                model_cfg.missing_aware_embed, model_cfg.mask_key_padding,
                model_cfg.gate_use_availability, model_cfg.hard_mask)

    # ---- 数据：train（在线掩码混合）+ 固定掩码 valid + clean valid -------------------------
    stats = build_train_stats(cfg.data.pkl_path, cfg.data.stats_split, cfg.normalize.std_eps)
    logger.info("统计量：音频 %d 帧 / 视觉 %d 帧（clean 有效帧）",
                stats["audio"]["n_frames"], stats["vision"]["n_frames"])
    ds_kw = dict(seed=cfg.seed, standardize_text=cfg.normalize.standardize_text)
    train_ds = MissingDataset(cfg.data.pkl_path, "train", stats, cfg=cfg.mask, **ds_kw)
    ds_kw["seed"] = cfg.eval_mask_seed
    valid_masked_ds = MissingDataset(cfg.data.pkl_path, "valid", stats, cfg=cfg.mask,
                                     mask_prob=1.0, **ds_kw)
    valid_clean_ds = MissingDataset(cfg.data.pkl_path, "valid", stats, cfg=cfg.mask,
                                    mask_prob=0.0, **ds_kw)
    valid_masked_ds.set_epoch(EVAL_MASK_EPOCH)
    loader_kw = dict(batch_size=int(cfg.train.batch_size), num_workers=int(cfg.train.num_workers),
                     pin_memory=True, collate_fn=collate_missing)
    train_ld = DataLoader(train_ds, shuffle=True, **loader_kw)
    valid_masked_ld = DataLoader(valid_masked_ds, shuffle=False, **loader_kw)
    valid_clean_ld = DataLoader(valid_clean_ds, shuffle=False, **loader_kw)
    logger.info("数据：train %d / valid %d（masked 视图固定 epoch=%d，mask_prob=1.0）",
                len(train_ds), len(valid_masked_ds), EVAL_MASK_EPOCH)

    model = MRNet(model_cfg).to(device)
    y_prior = float(np.asarray(train_ds.regression_labels, dtype=np.float64).mean())
    model.set_global_prior(y_prior)
    logger.info("模型参数量 %.2f M | 全局先验 y_mean=%.4f",
                count_params(model) / 1e6, y_prior)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr),
                                 weight_decay=float(cfg.train.weight_decay))

    history: list[dict] = []
    best = {"S_val_masked": -1.0, "epoch": 0}
    bad_epochs = 0
    epochs = int(cfg.train.epochs)
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)                       # 在线掩码每 epoch 重采样
        tr = run_epoch(model, train_ld, optimizer, cfg, device, train=True)
        va = run_epoch(model, valid_masked_ld, optimizer, cfg, device, train=False)
        vc = run_epoch(model, valid_clean_ld, optimizer, cfg, device, train=False)
        tr.pop("arrays", None); va.pop("arrays", None); vc.pop("arrays", None)
        s_masked, nan_masked = joint_score(va)
        s_clean, nan_clean = joint_score(vc)
        row = {"epoch": epoch, "lr": float(cfg.train.lr), "time_s": round(time.time() - t0, 2)}
        row.update({f"train_{k}": tr[k] for k in LOSS_KEYS})
        row.update({f"train_{k}": tr[k] for k in
                    ("MAE", "Corr", "Acc3", "F1_macro", "Agreement", "raw_absmax",
                     "n_rec_positions", "n_all_missing_text", "n_all_missing_audio",
                     "n_all_missing_vision", "n_all_modalities_missing")})
        for tag, m in (("valid_masked", va), ("valid_clean", vc)):
            row.update({f"{tag}_{k}": m[k] for k in
                        ("MAE", "Corr", "Acc3", "F1_macro", "Agreement", "loss")})
        row["valid_masked_n_all_missing_text"] = va["n_all_missing_text"]
        row["valid_masked_n_all_missing_audio"] = va["n_all_missing_audio"]
        row["valid_masked_n_all_missing_vision"] = va["n_all_missing_vision"]
        row["valid_masked_n_all_modalities_missing"] = va["n_all_modalities_missing"]
        row["S_val_masked"] = s_masked
        row["S_val_clean"] = s_clean
        row["corr_nan_masked"] = bool(nan_masked)
        row["corr_nan_clean"] = bool(nan_clean)
        row["is_best"] = bool(s_masked > best["S_val_masked"])
        history.append(row)

        logger.info("epoch %02d | train %s | %.1fs", epoch, _fmt(tr), time.time() - t0)
        logger.info("           valid-masked %s | S=%.5f%s", _fmt(va), s_masked,
                    " (Corr=NaN→0)" if nan_masked else "")
        logger.info("           valid-clean  %s | S=%.5f%s", _fmt(vc), s_clean,
                    " (Corr=NaN→0)" if nan_clean else "")
        logger.info("           all-missing 计数 train(模态和=%d, 三模态全缺失=%d) "
                    "valid-masked(模态和=%d, 三模态全缺失=%d)",
                    sum(tr[k] for k in ("n_all_missing_text", "n_all_missing_audio",
                                        "n_all_missing_vision")), tr["n_all_modalities_missing"],
                    sum(va[k] for k in ("n_all_missing_text", "n_all_missing_audio",
                                        "n_all_missing_vision")), va["n_all_modalities_missing"])

        with open(run_dir / "logs" / "history.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(history)

        if s_masked > best["S_val_masked"]:
            best = {"S_val_masked": s_masked, "epoch": epoch, "corr_nan": bool(nan_masked),
                    "valid_masked": va, "valid_clean": vc, "S_val_clean": s_clean}
            bad_epochs = 0
            torch.save({
                "model_state": model.state_dict(),
                "model_config": asdict(model_cfg),
                "config_path": str(cfg_path),
                "config_snapshot": asdict(cfg),
                "epoch": epoch,
                "s_val_masked": s_masked,
                "s_val_clean": s_clean,
                "valid_metrics": va,
                "valid_clean_metrics": vc,
                "y_mean": y_prior,
            }, run_dir / "checkpoints" / "best.pt")
            logger.info("  -> 保存最优 checkpoint（S_val^masked=%.5f, epoch=%d）", s_masked, epoch)
        else:
            bad_epochs += 1
            if bad_epochs >= int(cfg.train.early_stop_patience):
                logger.info("早停触发（patience=%d，最优 epoch=%d S=%.5f）",
                            cfg.train.early_stop_patience, best["epoch"], best["S_val_masked"])
                break

    summary = {
        "run_dir": str(run_dir),
        "config": str(cfg_path),
        "overridden": overridden,
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "best_S_val_masked": best["S_val_masked"],
        "best_S_val_clean": best.get("S_val_clean"),
        "best_valid_masked": best.get("valid_masked"),
        "best_valid_clean": best.get("valid_clean"),
        "total_time_s": round(time.time() - t_start, 1),
        "device": str(device),
        "model_config": asdict(model_cfg),
        "train_config": asdict(cfg.train),
        "y_mean": y_prior,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    with open(run_dir / "config_resolved.json", "w", encoding="utf-8") as fh:
        json.dump({"config": asdict(cfg), "model_config": asdict(model_cfg),
                   "overridden": overridden, "run_dir": str(run_dir)},
                  fh, ensure_ascii=False, indent=2)
    logger.info("训练完成：epochs_run=%d, best epoch=%d, S_val^masked=%.5f, 用时 %.1f min",
                len(history), best["epoch"], best["S_val_masked"],
                summary["total_time_s"] / 60.0)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("best_valid_masked", "best_valid_clean")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
