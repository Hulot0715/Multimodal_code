"""训练入口：训练循环（MSE + λ·CE，bf16 AMP）、valid MAE 早停、保存 checkpoint。

用法（在 problem3/ 目录下，multimodal 环境）：
    python experiments/baseline_cross_attn/train.py \
        --config experiments/baseline_cross_attn/configs/default.yaml

产物目录为 outputs/<配置名>/（消融实验用不同 yaml 即自动隔离）：
    checkpoints/best.pt   最优模型（含 config 快照、epoch、valid 指标）
    logs/train.log        训练日志
    logs/history.csv      每 epoch 的 train/valid 指标
    figures/loss_curve.png 训练曲线
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# 允许以脚本方式运行时找到 src 包（problem3/ 为项目根）
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.dataset import MOSEIDataset
from src.metrics import compute_all
from src.utils import count_params, get_logger, set_seed

from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet


def run_epoch(model, loader, optimizer, cfg, device, train: bool):
    model.train() if train else model.eval()
    # 累加全部留在 GPU 上（detach 后），epoch 末统一取回 CPU：避免每 batch 的
    # loss.item() + 4 次 .cpu() 共 5 个 device 同步点，使 CPU 能持续向 GPU 排队。
    # float64 标量累加保持与原 double 累加逐位一致（GPU 增量 < 1 MB）
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    preds, labels, cls_preds, cls_labels = [], [], [], []
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss()
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, desc="train" if train else "valid", leave=False):
            text = batch["text"].to(device)
            audio = batch["audio"].to(device)
            vision = batch["vision"].to(device)
            am = batch["audio_mask"].to(device)
            vm = batch["vision_mask"].to(device)
            tm = batch["text_mask"].to(device)  # E_textmask 用；E0 下被 model 忽略
            y = batch["label"].to(device).float()
            y_cls = batch["cls_label"].to(device)

            # 仅训练阶段启用 bf16：验证/评测统一走 fp32，保证选模口径与
            # evaluate.py 的评测口径一致（bf16 下指标会有 1e-4~1e-3 偏差）
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(train and cfg.train.amp and device == "cuda")):
                pred, logits, _ = model(text, audio, vision, am, vm, text_mask=tm)
                loss = mse(pred.float(), y)
                if cfg.train.lambda_cls > 0:
                    loss = loss + cfg.train.lambda_cls * ce(logits.float(), y_cls)

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                optimizer.step()

            total_loss += loss.detach().double() * len(y)
            preds.append(pred.detach().float())
            labels.append(y)
            cls_preds.append(logits.detach().float())
            cls_labels.append(y_cls)

    preds = torch.cat(preds).cpu().numpy()
    labels = torch.cat(labels).cpu().numpy()
    metrics = compute_all(preds, labels,
                          torch.cat(cls_preds).cpu().numpy(), torch.cat(cls_labels).cpu().numpy())
    metrics["loss"] = total_loss.item() / len(labels)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    # L2：常用超参的命令行覆盖（冒烟测试/消融微调用，无需复制 yaml）
    parser.add_argument("--epochs", type=int, default=None, help="覆盖 train.epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖 train.batch_size")
    parser.add_argument("--lr", type=float, default=None, help="覆盖 train.lr")
    args = parser.parse_args()

    cfg = load_config(args.config)
    for key, val in (("epochs", args.epochs), ("batch_size", args.batch_size), ("lr", args.lr)):
        if val is not None:
            setattr(cfg.train, key, val)
            print(f"[override] train.{key} = {val}")
    set_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    exp_dir = Path(__file__).resolve().parent
    # 有命令行覆盖时产物目录加 _ovr 后缀，避免冒烟跑覆盖正式训练的 best.pt
    run_name = Path(args.config).stem + (
        "_ovr" if any(v is not None for v in (args.epochs, args.batch_size, args.lr)) else "")
    run_dir = exp_dir / "outputs" / run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    logger = get_logger("train", str(run_dir / "logs" / "train.log"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("device=%s, config=%s, run_dir=%s", device, args.config, run_dir)

    train_ds = MOSEIDataset(cfg.data.cache_dir, "train")
    valid_ds = MOSEIDataset(cfg.data.cache_dir, "valid")
    # E_textmask 前置：开了 text mask 就必须真的拿到 mask，否则会静默退化成无 mask 训练
    if cfg.model.use_text_mask and train_ds.text_masks is None:
        raise FileNotFoundError(
            "cfg.model.use_text_mask=True 但 data/cache/{split}/text_mask.npy 不存在；"
            "请先运行 experiments/baseline_cross_attn/make_text_mask.py")
    train_ld = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                          num_workers=cfg.train.num_workers, pin_memory=True)
    valid_ld = DataLoader(valid_ds, batch_size=cfg.train.batch_size, shuffle=False,
                          num_workers=cfg.train.num_workers, pin_memory=True)

    model = MultimodalEmotionNet(cfg.model).to(device)
    logger.info("模型参数量: %.2f M", count_params(model) / 1e6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                                  weight_decay=cfg.train.weight_decay)

    best_mae, bad_epochs, history = float("inf"), 0, []
    for epoch in range(1, cfg.train.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_ld, optimizer, cfg, device, train=True)
        va = run_epoch(model, valid_ld, optimizer, cfg, device, train=False)
        history.append({"epoch": epoch,
                        **{f"train_{k}": v for k, v in tr.items()},
                        **{f"valid_{k}": v for k, v in va.items()}})
        logger.info(
            "epoch %02d | train %.4f valid %.4f | 主口径 MAE %.4f Corr %.4f "
            "Acc3 %.4f F1_macro %.4f | 附注 F1_w %.4f Acc2 %.4f | %.1fs",
            epoch, tr["loss"], va["loss"], va["MAE"], va["Corr"],
            va.get("Acc3", float("nan")), va.get("F1_macro", float("nan")),
            va.get("F1_weighted", float("nan")), va["Acc2"], time.time() - t0)

        if va["MAE"] < best_mae:
            best_mae, bad_epochs = va["MAE"], 0
            torch.save({"model_state": model.state_dict(),
                        "config_path": args.config,
                        "epoch": epoch,
                        "valid_metrics": va},
                       run_dir / "checkpoints" / "best.pt")
            logger.info("  -> 保存最优 checkpoint (valid MAE %.4f)", best_mae)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.train.early_stop_patience:
                logger.info("早停触发 (patience=%d)", cfg.train.early_stop_patience)
                break

    with open(run_dir / "logs" / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # 训练曲线
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ep = [h["epoch"] for h in history]
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["valid_loss"] for h in history], label="valid")
    ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(ep, [h["valid_MAE"] for h in history], label="valid MAE")
    ax[1].plot(ep, [h["valid_Corr"] for h in history], label="valid Corr")
    ax[1].set_title("valid metrics"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(run_dir / "figures" / "loss_curve.png", dpi=150)
    logger.info("训练完成，最优 valid MAE %.4f，产物目录 %s", best_mae, run_dir)


if __name__ == "__main__":
    main()
