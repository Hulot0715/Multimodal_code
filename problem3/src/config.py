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
    # Phase E 条件实验 E_textmask：文本编码器加 src_key_padding_mask + 文本池化改 masked mean。
    # 默认 False → E0 前向逐位不变（valid_masks["text"]=None，z_text 仍为 50 位置无掩码平均）。
    use_text_mask: bool = False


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
    num_workers: int = 0  # 必须保持 0：实测 Windows spawn 下 4 worker 使 epoch 耗时 5.6s→41s
    # （.npy mmap 多进程随机读页 + IPC 开销），单进程最快，勿开


@dataclass
class ExplainConfig:
    num_case_samples: int = 5  # 导出 attention map 的案例数
    # Phase A3：有效帧显著度总量 |s| 之和低于该值 → evidence_status=insufficient，
    # 禁止对全零显著度强制 argsort 输出 Top-k（执行方案 §2 A3）
    saliency_eps: float = 1.0e-10


@dataclass
class AttributionConfig:
    """Phase C1：扰动式模态归因（执行方案 §4-§8 + 2026-09-25 修订）。

    eps：Σ|Δ_m| ≤ eps 时 contribution 全 0 且 status=degenerate（修订 3：
    大于 eps 时严格除以 Σ|Δ|，分母不加 eps）；
    use_text_train_mean：text 的替换 reference 使用 train split 的 per-position
    empirical mean (50,768)（修订 1：text 未做 z-score，零向量无均值语义）。
    """
    eps: float = 1.0e-12
    use_text_train_mean: bool = True


@dataclass
class IntegratedGradientsConfig:
    """Phase C2：IG（eval + FP32 + autograd.grad；text 暂不接入）。"""
    steps: int = 32


@dataclass
class OcclusionConfig:
    """Phase C3：temporal occlusion 与 Top-vs-Random deletion（修订 6：
    Top 与 Random 匹配相同数量、相同长度的连续窗口；stride 固定）。"""
    window_ratio: float = 0.05
    top_ratio: float = 0.1
    random_runs: int = 20


@dataclass
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)
    attribution: AttributionConfig = field(default_factory=AttributionConfig)
    integrated_gradients: IntegratedGradientsConfig = field(default_factory=IntegratedGradientsConfig)
    occlusion: OcclusionConfig = field(default_factory=OcclusionConfig)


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
        "attribution": (cfg.attribution, AttributionConfig),
        "integrated_gradients": (cfg.integrated_gradients, IntegratedGradientsConfig),
        "occlusion": (cfg.occlusion, OcclusionConfig),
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
