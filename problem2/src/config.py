"""配置加载：yaml -> 嵌套 dataclass（与 problem3/src/config.py 同风格：未知键报错）。

``mask`` 节直接复用 :class:`masks.MaskConfig`，保证在线增广协议只有一处定义。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .masks import MaskConfig


@dataclass
class DataConfig:
    pkl_path: str = "data/train/aligned_50.pkl"
    static_mask_pkl: str = "随机掩码后的数据集/aligned_50_static_shared_mask.pkl"
    static_mask_csv: str = "随机掩码后的数据集/static_shared_mask_records.csv"
    attachment3_dir: str = "data/test/对齐版本"
    stats_split: str = "train"


@dataclass
class NormalizeConfig:
    """预处理入口的标准化开关（顺序红线见 dataset.normalize_with_avail）。"""
    standardize_text: bool = False
    std_eps: float = 1.0e-6


@dataclass
class ModelConfig:
    """MR-Net 结构消融开关（F2；**默认值 = F0v2 现有行为**，即全部 True）。

    四项同时置 ``False`` 得到 F2「随机置零增强 + 普通动态门控」：
    ``missing_aware_embed=False`` 编码器不带 ``e_valid``/``e_missing``/``e_pad``；
    ``mask_key_padding=False`` self-attn/cross-attn 不屏蔽缺失位置；
    ``gate_use_availability=False`` 门控输入只有 ``[z_t;z_a;z_v]``；
    ``hard_mask=False`` 门控不做 ``-inf`` 硬屏蔽。
    F2 保留可学习门控、掩码池化、重建分支及 all-missing 数值兜底。
    详见 ``models/model.py::MRNetConfig``。
    """
    missing_aware_embed: bool = True
    mask_key_padding: bool = True
    gate_use_availability: bool = True
    hard_mask: bool = True


@dataclass
class TrainConfig:
    """阶段1 不使用的占位训练超参（方案设计.md §3.8/§5.1）。"""
    batch_size: int = 32
    epochs: int = 50
    lr: float = 1.0e-4
    weight_decay: float = 1.0e-4
    lambda_cls: float = 0.3
    lambda_rec: float = 0.2
    lambda_con: float = 0.2
    lambda_pc: float = 0.0
    early_stop_patience: int = 8
    grad_clip: float = 5.0
    amp: bool = True
    num_workers: int = 0  # Windows spawn 下必须为 0（problem3 实测 4 worker 使 epoch 5.6s→41s）


@dataclass
class Config:
    seed: int = 42
    eval_mask_seed: int = 42  # 固定在线验证/评测视图，独立于训练 seed
    data: DataConfig = field(default_factory=DataConfig)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def load_config(path: str | Path) -> Config:
    """读取 yaml：未知节/未知键报 KeyError，缺失键用 dataclass 默认值。"""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = Config()
    section_map = {
        "data": cfg.data,
        "normalize": cfg.normalize,
        "mask": cfg.mask,
        "model": cfg.model,
        "train": cfg.train,
    }
    for key, value in raw.items():
        if key in ("seed", "eval_mask_seed"):
            setattr(cfg, key, int(value))
            continue
        if key not in section_map:
            raise KeyError(f"未知配置节: {key}")
        obj = section_map[key]
        valid = set(obj.__dataclass_fields__)
        for k, v in (value or {}).items():
            if k not in valid:
                raise KeyError(f"配置节 {key} 中的未知键: {k}")
            setattr(obj, k, v)
        post_init = getattr(obj, "__post_init__", None)
        if callable(post_init):
            post_init()  # MaskConfig 需要重新校验/归一化 position_modes
    return cfg
