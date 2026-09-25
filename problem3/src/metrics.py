"""统一评测指标：赛题四项为主口径，其余指标降为附注。

赛题要求（主口径，依据赛题原文「分类任务（情感极性）采用准确率、F1值评价，
回归任务（情感强度）采用平均绝对误差、皮尔逊相关系数评价」）：
- 回归：MAE、Pearson 相关系数 Corr——直接用预测连续值与 label 原值计算；
- 分类：Accuracy（Acc3）与 F1（F1_macro 为主、F1_weighted 附注）——走分类头
  logits 的 argmax，与 annotation 派生标签（Negative:0, Neutral:1, Positive:2）比较。

附注口径（非赛题要求，仅供对照，不得替代主指标）：
- MSE：回归辅助参考；
- Acc2 / F1_2：剔除 label==0 中性样本的二分类指标，对应 MSA 文献惯例
  （05_Zhu_2025 附录 B 的 negative/positive 口径）。

口径约定：所有实验必须调用本模块，禁止在实验目录内另写。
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


def classification_metrics(cls_pred: np.ndarray, cls_label: np.ndarray) -> dict:
    """三分类主口径：Accuracy + F1（macro 为主，weighted 附注；固定 3 类，缺类记 0）。

    micro-F1 在单标签多分类下恒等于 Accuracy，故不单独上报。
    """
    cls_pred = np.asarray(cls_pred)
    if cls_pred.ndim == 2:
        cls_pred = cls_pred.argmax(axis=1)
    cls_pred = cls_pred.reshape(-1)
    cls_label = np.asarray(cls_label).reshape(-1)
    return {
        "Acc3": float(np.mean(cls_pred == cls_label)),
        "F1_macro": float(f1_score(cls_label, cls_pred, average="macro",
                                   labels=[0, 1, 2], zero_division=0)),
        "F1_weighted": float(f1_score(cls_label, cls_pred, average="weighted",
                                      labels=[0, 1, 2], zero_division=0)),
    }


def binary_metrics(pred: np.ndarray, label: np.ndarray) -> dict:
    """附注口径：正负二分类，剔除真实标签为 0 的中性样本（文献对照用）。"""
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    label = np.asarray(label, dtype=np.float64).reshape(-1)
    keep = label != 0
    pred_bin = (pred[keep] >= 0).astype(int)
    true_bin = (label[keep] > 0).astype(int)
    return {
        "Acc2": float(np.mean(pred_bin == true_bin)),
        "F1_2": float(f1_score(true_bin, pred_bin, average="binary", zero_division=0)),
    }


def compute_all(pred, label, cls_pred=None, cls_label=None) -> dict:
    """汇总全部指标，返回字典按「主口径四项在前、附注指标在后」排列。

    主口径：MAE / Corr（回归），Acc3 / F1_macro（分类）；
    附注：MSE、F1_weighted、Acc2、F1_2。
    分类头输出缺失时跳过分类指标（纯回归模式）。
    """
    reg = regression_metrics(pred, label)
    cls = classification_metrics(cls_pred, cls_label) \
        if (cls_pred is not None and cls_label is not None) else None

    out = {"MAE": reg["MAE"], "Corr": reg["Corr"]}
    if cls is not None:
        out["Acc3"] = cls["Acc3"]
        out["F1_macro"] = cls["F1_macro"]
    out["MSE"] = reg["MSE"]
    if cls is not None:
        out["F1_weighted"] = cls["F1_weighted"]
    out.update(binary_metrics(pred, label))
    return out
