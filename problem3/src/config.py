"""配置加载：yaml -> 嵌套 dataclass。"""
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    pkl_path: str = "data/train/unaligned_50.pkl"
    label_path: str = "label.xlsx"
    cache_dir: str = "data/cache"
    test_dir: str = "data/test/未对齐版本"  # 无标签逐样本 pkl，供最终推理


@dataclass
class ModelConfig:
    text_dim: int = 768
    audio_dim: int = 74
    vision_dim: int = 35
    text_len: int = 50
    audio_len: int = 500
    vision_len: int = 500
    d_model: int = 128
    nhead: int = 4
    enc_layers: int = 2
    cross_layers: int = 1
    dropout: float = 0.1
    use_reverse_cross: bool = False  # E5 消融开关：是否启用 t->a / t->v 反向交互
    modalities: tuple = ("text", "audio", "vision")  # E1 消融：单模态时只保留一个
    use_cross: bool = True           # E2 消融：False 时跳过 cross-attention 直接融合
    fusion_mode: str = "gated"       # E3 消融："gated" 动态门控 / "mean" 固定平均


@dataclass
class TrainConfig:
    batch_size: int = 32
    epochs: int = 50
    lr: float = 1.0e-4
    weight_decay: float = 1.0e-4
    lambda_cls: float = 0.3  # 分类损失权重；0 为纯回归
    early_stop_patience: int = 8
    grad_clip: float = 5.0
    amp: bool = True  # bf16 混合精度（40 系原生支持，无需 GradScaler）
    num_workers: int = 0  # 缓存为 .npy + 惰性 mmap（worker 间共享不复制）；数据侧已足够快，默认单进程


@dataclass
class ExplainConfig:
    num_case_samples: int = 5  # 导出 attention map 的案例数


@dataclass
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)


def load_config(path: str | Path) -> Config:
    """读取 yaml，未知键报错，缺失键用默认值。"""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = Config()
    section_map = {
        "data": (cfg.data, DataConfig),
        "model": (cfg.model, ModelConfig),
        "train": (cfg.train, TrainConfig),
        "explain": (cfg.explain, ExplainConfig),
    }
    for key, value in raw.items():
        if key == "seed":
            cfg.seed = int(value)
            continue
        if key not in section_map:
            raise KeyError(f"未知配置节: {key}")
        obj, cls = section_map[key]
        valid = {f for f in cls.__dataclass_fields__}
        for k, v in (value or {}).items():
            if k not in valid:
                raise KeyError(f"配置节 {key} 中的未知键: {k}")
            setattr(obj, k, v)
    return cfg
