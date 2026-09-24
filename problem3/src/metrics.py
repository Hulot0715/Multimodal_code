"""统一评测指标：MAE / MSE / Pearson Corr / Acc-2 / F1 / Acc-3。

口径约定（所有实验必须一致，禁止在实验目录内另写）：
- 回归指标直接用预测连续值与 label 原值计算；
- Acc-2 / F1：剔除 label==0 的中性样本后按符号二分类（pred>=0 为正）；
- Acc-3：使用分类头 logits 的 argmax 与 annotation 派生标签（Negative:0, Neutral:1, Positive:2）比较。
"""
import numpy as np
from sklearn.metrics import f1_score


def regression_metrics(pred: np.ndarray, label: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    label = np.asarray(label, dtype=np.float64).reshape(-1)
    return {
        "MAE": float(np.mean(np.abs(pred - label))),
        "MSE": float(np.mean((pred - label) ** 2)),
        "Corr": float(np.corrcoef(pred, label)[0, 1]),
    }


def binary_metrics(pred: np.ndarray, label: np.ndarray) -> dict:
    """二分类（正/负），剔除真实标签为 0 的中性样本。"""
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    label = np.asarray(label, dtype=np.float64).reshape(-1)
    keep = label != 0
    pred_bin = (pred[keep] >= 0).astype(int)
    true_bin = (label[keep] > 0).astype(int)
    return {
        "Acc2": float(np.mean(pred_bin == true_bin)),
        "F1": float(f1_score(true_bin, pred_bin, average="binary", zero_division=0)),
    }


def acc3(cls_pred: np.ndarray, cls_label: np.ndarray) -> float:
    """三分类准确率：cls_pred 为 logits (N,3) 或类别索引 (N,)。"""
    cls_pred = np.asarray(cls_pred)
    if cls_pred.ndim == 2:
        cls_pred = cls_pred.argmax(axis=1)
    cls_label = np.asarray(cls_label).reshape(-1)
    return float(np.mean(cls_pred.reshape(-1) == cls_label))


def compute_all(pred, label, cls_pred=None, cls_label=None) -> dict:
    """汇总全部指标；分类头输出缺失时跳过 Acc-3。"""
    out = {}
    out.update(regression_metrics(pred, label))
    out.update(binary_metrics(pred, label))
    if cls_pred is not None and cls_label is not None:
        out["Acc3"] = acc3(cls_pred, cls_label)
    return out
