"""工具：set_seed / get_logger / mask 生成 / 参数量统计。"""
import logging
import os
import random
import sys

import numpy as np


def set_seed(seed: int = 42) -> None:
    """固定全部随机种子，保证同机可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """控制台（+可选文件）日志，utf-8 输出避免 Windows GBK 乱码。"""
    logger = logging.getLogger(f"{name}:{os.path.abspath(log_file)}" if log_file else name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def lengths_to_mask(lengths: np.ndarray, max_len: int) -> np.ndarray:
    """有效长度数组 -> 布尔掩码 (N, max_len)，True=有效帧。

    注意：传给 PyTorch 注意力的 src_key_padding_mask / key_padding_mask
    约定相反（True=屏蔽），传参时需取反 ~mask。
    """
    lengths = np.asarray(lengths).reshape(-1)
    return np.arange(max_len)[None, :] < lengths[:, None]


def count_params(model) -> int:
    """统计可训练参数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
