"""阶段1 baseline 冻结验证：只读复现 E0 test 指标并冻结逐样本预测基准。

用途（docs/problem3_agent_execution_plan.md §1.4 + 阶段1补充要求）：
1. 只读加载 E0 checkpoint（outputs/default/checkpoints/best.pt），在 test split
   （727 条）复跑推理，验证指标与冻结基准 outputs/default/test_metrics.json 一致；
2. 将 727 条样本的 id / pred / cls_logits / cls_pred 冻结为只读 npz
   （float32 原精度），作为后续 Phase A 等一切「声明不改变模型」改动的
   逐样本回归比较基准（np.array_equal / allclose(atol=1e-7)）；
3. 全部产物只写入 outputs/runs/ 下的新目录，绝不写入 outputs/default/
   与 results/leaderboard.csv。

用法（problem3/ 目录下，multimodal 环境）：
    python experiments/baseline_cross_attn/verify_baseline.py \
        --config experiments/baseline_cross_attn/configs/default.yaml
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# 允许以脚本方式运行时找到 src 包（problem3/ 为项目根）
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.runs import check_model_config, new_run
from src.dataset import MOSEIDataset
from src.metrics import compute_all
from src.utils import get_logger, set_seed

# 复用 evaluate.py 的推理函数，保证与正式评测完全同一代码路径
from experiments.baseline_cross_attn.evaluate import CLS_NAMES, predict_split
from experiments.baseline_cross_attn.models.model import MultimodalEmotionNet

# 执行方案 §1.1 的 E0 冻结基准（4 位小数口径）
DOC_BASELINE = {"MAE": 0.6348, "Corr": 0.6639, "Acc3": 0.6836, "F1_macro": 0.6163}
METRIC_KEYS = ("MAE", "Corr", "Acc3", "F1_macro", "MSE", "F1_weighted", "Acc2", "F1_2")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def git_commit(repo: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unavailable"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="默认只读使用 outputs/default/checkpoints/best.pt")
    parser.add_argument("--compare-frozen", action="store_true",
                        help="Phase A 等阶段验收：与阶段1冻结基准逐样本比较 "
                             "pred/cls_logits/cls_pred（np.array_equal 优先，allclose(1e-7) 兜底），"
                             "结果写 phase_a_regression.json，不重写只读冻结 npz")
    parser.add_argument("--reference", type=Path, help="--compare-frozen 时指定只读参考 npz")
    args = parser.parse_args()
    if args.reference and not args.compare_frozen:
        parser.error("--reference 与 --compare-frozen 一起使用")

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    exp_dir = Path(__file__).resolve().parent
    default_dir = exp_dir / "outputs" / "default"
    ckpt_path = Path(args.checkpoint) if args.checkpoint \
        else default_dir / "checkpoints" / "best.pt"
    out_dir = new_run(exp_dir / "outputs", "baseline", "verify", ckpt_path, cfg)
    logger = get_logger("verify_baseline", str(out_dir / "verify_baseline.log"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    check_model_config(ckpt, cfg.model)
    model = MultimodalEmotionNet(cfg.model).to(device)
    model.load_state_dict(ckpt["model_state"])
    logger.info("checkpoint=%s (epoch %s, valid MAE %.4f) [只读]",
                ckpt_path, ckpt["epoch"], ckpt["valid_metrics"]["MAE"])

    # 1) test split 复跑推理（与 evaluate.py 完全同路径：fp32 / shuffle=False / seed）
    test_ds = MOSEIDataset(cfg.data.cache_dir, "test", require_text_mask=cfg.model.use_text_mask)
    if len(test_ds) != 727:
        logger.error("数据完整性失败：test n=%d（应为 727），STOP", len(test_ds))
        sys.exit(2)
    test_ld = DataLoader(test_ds, batch_size=cfg.train.batch_size, shuffle=False,
                         num_workers=cfg.train.num_workers)
    pred, label, cls_logits, cls_label = predict_split(model, test_ld, device)
    cls_pred = cls_logits.argmax(axis=1)
    metrics = compute_all(pred, label, cls_logits, cls_label)
    logger.info("test n=%d | MAE %.6f Corr %.6f Acc3 %.6f F1_macro %.6f",
                len(label), metrics["MAE"], metrics["Corr"],
                metrics["Acc3"], metrics["F1_macro"])

    # 2) 冻结逐样本基准（float32 原精度，npz 为主、CSV 供人工核对）。
    #    --compare-frozen 模式下不重写只读冻结 npz，只做逐样本比较。
    reference = args.reference or exp_dir / "outputs" / "baseline_verify" / "frozen_test_reference.npz"
    npz_path = reference if args.compare_frozen else out_dir / "frozen_test_reference.npz"
    if not args.compare_frozen:
        np.savez(npz_path,
                 ids=np.asarray(test_ds.ids),
                 pred=pred.astype(np.float32),
                 cls_logits=cls_logits.astype(np.float32),
                 cls_pred=cls_pred.astype(np.int64),
                 label=label.astype(np.float32),
                 cls_label=cls_label.astype(np.int64))
        with open(out_dir / "frozen_test_reference.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "pred", "cls_pred_idx", "cls_pred", "label", "cls_label"])
            for i in range(len(test_ds.ids)):
                w.writerow([test_ds.ids[i], f"{pred[i]:.6f}", int(cls_pred[i]),
                            CLS_NAMES[int(cls_pred[i])], f"{label[i]:.6f}",
                            int(cls_label[i])])

    # 2b) Phase A 等阶段验收：与阶段1冻结基准逐样本回归比较
    regression = None
    if args.compare_frozen:
        fz = np.load(npz_path, allow_pickle=False)
        ids_same = bool(np.array_equal(np.asarray(test_ds.ids), fz["ids"]))
        pred_exact = bool(np.array_equal(pred, fz["pred"]))
        logits_exact = bool(np.array_equal(cls_logits, fz["cls_logits"]))
        clspred_same = bool(np.array_equal(cls_pred, fz["cls_pred"]))
        pred_close = bool(np.allclose(pred, fz["pred"], atol=1e-7, rtol=0))
        logits_close = bool(np.allclose(cls_logits, fz["cls_logits"], atol=1e-7, rtol=0))
        pred_maxdiff = float(np.abs(pred.astype(np.float64) - fz["pred"].astype(np.float64)).max())
        logits_maxdiff = float(np.abs(cls_logits.astype(np.float64)
                                      - fz["cls_logits"].astype(np.float64)).max())
        regression = {
            "reference": str(npz_path),
            "ids_order_equal": ids_same,
            "pred_array_equal": pred_exact, "logits_array_equal": logits_exact,
            "cls_pred_equal": clspred_same,
            "pred_allclose_1e-7": pred_close, "logits_allclose_1e-7": logits_close,
            "pred_max_abs_diff": pred_maxdiff, "logits_max_abs_diff": logits_maxdiff,
            "PASS": bool(ids_same and clspred_same
                         and ((pred_exact and logits_exact) or (pred_close and logits_close))),
        }
        logger.info("[回归比较] ids_order=%s | pred %s (max|Δ|=%.3e) | logits %s (max|Δ|=%.3e) "
                    "| cls_pred %s → %s",
                    ids_same,
                    "exact" if pred_exact else ("close" if pred_close else "FAIL"), pred_maxdiff,
                    "exact" if logits_exact else ("close" if logits_close else "FAIL"),
                    logits_maxdiff, clspred_same,
                    "PASS" if regression["PASS"] else "FAIL")

    # 3) 与冻结基准逐项对比（同机同代码应逐位一致；容差 1e-6 兜底浮点抖动）
    with open(default_dir / "test_metrics.json", encoding="utf-8") as f:
        frozen = json.load(f)
    comparison, all_pass = {}, True
    for k in METRIC_KEYS:
        diff = abs(metrics[k] - frozen[k])
        ok = diff <= 1e-6
        comparison[k] = {"new": round(metrics[k], 6), "frozen": frozen[k],
                         "abs_diff": diff, "pass": ok}
        all_pass &= ok
    doc_check = {k: {"rounded": round(metrics[k], 4), "doc": v,
                     "pass": round(metrics[k], 4) == v}
                 for k, v in DOC_BASELINE.items()}
    doc_pass = all(v["pass"] for v in doc_check.values())

    env = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "seed": cfg.seed,
        "git_commit": git_commit(Path(__file__).resolve().parents[3]),
    }
    result = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt["epoch"],
        "n_test": int(len(label)),
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
        "frozen_metrics_file": str(default_dir / "test_metrics.json"),
        "comparison_vs_frozen": comparison,
        "comparison_vs_doc_baseline": doc_check,
        "per_sample_regression": regression,
        "env": env,
        "sha256": {
            "best.pt": sha256_of(ckpt_path),
            "best.pt_size_bytes": ckpt_path.stat().st_size,
            "predictions.csv": sha256_of(default_dir / "predictions.csv"),
            "test_metrics.json": sha256_of(default_dir / "test_metrics.json"),
            "frozen_test_reference.npz": sha256_of(npz_path),
        },
        "PASS": bool(all_pass and doc_pass
                     and (regression is None or regression["PASS"])),
    }
    report_name = "phase_a_regression.json" if args.compare_frozen else "verify_metrics.json"
    with open(out_dir / report_name, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 4) npz 设为只读（Windows 只读属性），防止后续阶段误改冻结基准
    #    （--compare-frozen 模式未写入，属性保持只读）
    if not args.compare_frozen:
        os.chmod(npz_path, 0o444)

    if not args.compare_frozen:
        logger.info("冻结基准已写入 %s（npz 只读）", npz_path)
    logger.info("与冻结 test_metrics.json 逐项对比: %s | 与文档基准(4位小数)对比: %s",
                "PASS" if all_pass else "FAIL", "PASS" if doc_pass else "FAIL")
    if not result["PASS"]:
        logger.error("%s 验收 FAIL，立即停止并回滚",
                     "Phase A 回归" if args.compare_frozen else "阶段1")
        sys.exit(1)
    logger.info("%s 验收 PASS", "Phase A 回归" if args.compare_frozen else "阶段1")


if __name__ == "__main__":
    main()
