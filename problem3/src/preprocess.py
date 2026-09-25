"""预处理：读 pkl -> float32 -> train split 统计量 z-score -> 分目录缓存（.npy mmap 友好）。

一次性运行（所有实验共用）：
    cd problem3 && python -m src.preprocess
    # 对齐版本（E4 消融用，序列长 50，自动识别）：
    python -m src.preprocess --pkl data/train/aligned_50.pkl --cache-dir data/cache_aligned

要点：
- id 对齐：pkl 的 id 格式为 "{video_id}$_${clip_id}"，与 label.xlsx 的
  (video_id, clip_id, mode) 匹配；不匹配的样本数为 0 才继续；
- 标准化统计量只用 train split 的有效帧（排除零填充），valid/test 复用；
- 标准化后将填充帧重新置零，保持"零填充 + mask"语义；
- 序列长度与特征维度从数据中自动识别（未对齐 500 / 对齐 50 均兼容，见报告 E2）；
- meta.npz 额外保存 raw_text（赛题要求关键证据可对应至原始文本片段，见报告 D2）。
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import get_logger, lengths_to_mask

logger = get_logger("preprocess")

CLS_MAP = {"Negative": 0, "Neutral": 1, "Positive": 2}
SPLITS = ("train", "valid", "test")
FEATURE_DIMS = {"text": 768, "audio": 74, "vision": 35}  # 序列长自动识别，特征维固定


def load_label_table(label_path: str | Path) -> dict:
    """label.xlsx -> {id: (label, cls_label)}，id 格式 "{video_id}$_${clip_id}"。"""
    df = pd.read_excel(label_path)
    table = {}
    for _, row in df.iterrows():
        key = f"{row['video_id']}$_${int(row['clip_id'])}"
        table[key] = (float(row["label"]), CLS_MAP[str(row["annotation"])])
    return table


def get_lengths(split: dict, feat_key: str, len_key: str) -> np.ndarray:
    """取有效帧长度。

    unaligned 版本有 audio_lengths / vision_lengths 字段；
    aligned 版本三模态已对齐到统一长度、**不含 length 字段**，此时全部位置有效，
    用序列全长填充（mask 全 True）。这是 E2 的真实成因，详见报告 9.3 节。
    """
    if len_key in split:
        return np.asarray(split[len_key]).astype(np.int64)
    n, seq_len = split[feat_key].shape[0], split[feat_key].shape[1]
    return np.full(n, seq_len, dtype=np.int64)


def masked_stats(feat: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按有效帧（排除零填充）计算逐维均值/方差，feat: (N, L, D)。"""
    mask = lengths_to_mask(lengths, feat.shape[1])  # (N, L) True=有效
    w = mask[..., None].astype(np.float64)
    n = w.sum()
    mean = (feat.astype(np.float64) * w).sum(axis=(0, 1)) / n
    var = (((feat.astype(np.float64) - mean) * w) ** 2).sum(axis=(0, 1)) / n
    std = np.maximum(np.sqrt(var), 1e-8)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(feat: np.ndarray, lengths: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """z-score 标准化，填充帧重新置零。"""
    out = (feat - mean) / std
    mask = lengths_to_mask(lengths, feat.shape[1])
    out[~mask] = 0.0
    return out.astype(np.float32)


def get_lengths(d: dict, feat_key: str, len_key: str) -> np.ndarray:
    """取有效长度数组；aligned 版本无该字段，视为全部帧有效（= 序列长度）。"""
    if len_key in d:
        return np.asarray(d[len_key]).astype(np.int64)
    n, seq_len = d[feat_key].shape[0], d[feat_key].shape[1]
    return np.full(n, seq_len, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", default="data/train/unaligned_50.pkl")
    parser.add_argument("--label", default="label.xlsx")
    parser.add_argument("--cache-dir", default="data/cache")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    label_table = load_label_table(args.label)
    logger.info("label.xlsx: %d 条标签", len(label_table))

    logger.info("加载 %s（约 2.9GB，需要几分钟）...", args.pkl)
    with open(args.pkl, "rb") as f:
        raw = pickle.load(f)
    logger.info("pkl 顶层 split: %s", list(raw.keys()))

    # 第一遍：train split 计算标准化统计量（仅有效帧）
    tr = raw["train"]
    audio_mean, audio_std = masked_stats(tr["audio"], get_lengths(tr, "audio", "audio_lengths"))
    vision_mean, vision_std = masked_stats(tr["vision"], get_lengths(tr, "vision", "vision_lengths"))
    np.savez(cache_dir / "stats.npz",
             audio_mean=audio_mean, audio_std=audio_std,
             vision_mean=vision_mean, vision_std=vision_std)
    logger.info("标准化统计量已保存（仅 train 有效帧）")

    # 第二遍：逐 split 对齐标签、转 float32、标准化、写缓存
    for split in SPLITS:
        d = raw[split]
        n = len(d["id"])
        labels = np.zeros(n, dtype=np.float32)
        cls_labels = np.zeros(n, dtype=np.int64)
        unmatched = 0
        for i, sid in enumerate(d["id"]):
            hit = label_table.get(str(sid))
            if hit is None:
                unmatched += 1
            else:
                labels[i], cls_labels[i] = hit
        logger.info("[%s] 样本数 %d，id 未匹配 %d", split, n, unmatched)
        assert unmatched == 0, f"{split} 有 {unmatched} 个样本未匹配到标签"

        audio_len = get_lengths(d, "audio", "audio_lengths")
        vision_len = get_lengths(d, "vision", "vision_lengths")
        text = d["text"].astype(np.float32)
        audio = standardize(d["audio"].astype(np.float32), audio_len, audio_mean, audio_std)
        vision = standardize(d["vision"].astype(np.float32), vision_len, vision_mean, vision_std)

        # 序列长度从数据自动识别（未对齐 500 / 对齐 50 均兼容），特征维度固定
        for name, arr in (("text", text), ("audio", audio), ("vision", vision)):
            assert arr.shape[0] == n and arr.shape[2] == FEATURE_DIMS[name], (name, arr.shape)
        logger.info("[%s] 序列长度 text=%d audio=%d vision=%d", split,
                    text.shape[1], audio.shape[1], vision.shape[1])
        for name, arr in (("text", text), ("audio", audio), ("vision", vision), ("labels", labels)):
            assert not np.isnan(arr).any(), f"{split}/{name} 含 NaN"

        split_dir = cache_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        # 大数组单独存 .npy（支持真正的 mmap，且 worker 可按行读取）；
        # 注意不要用 np.savez：zip 成员无法 mmap，每次取一行都会解压整个数组
        np.save(split_dir / "text.npy", text)
        np.save(split_dir / "audio.npy", audio)
        np.save(split_dir / "vision.npy", vision)
        np.savez(split_dir / "meta.npz",
                 ids=np.asarray([str(s) for s in d["id"]]),
                 raw_text=np.asarray([str(t) for t in d["raw_text"]]),  # 关键证据回溯用（赛题问题3）
                 audio_lengths=audio_len, vision_lengths=vision_len,
                 # 三模态序列长度：aligned=(50,50,50)、unaligned=(50,500,500)
                 seq_lens=np.asarray([text.shape[1], audio.shape[1], vision.shape[1]], dtype=np.int64),
                 labels=labels, cls_labels=cls_labels)
        logger.info("[%s] 缓存已写入 %s", split, split_dir)
        del raw[split]  # 逐 split 释放内存

    logger.info("预处理完成")


if __name__ == "__main__":
    main()
