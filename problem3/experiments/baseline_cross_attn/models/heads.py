"""预测头：回归头（情感强度 [-3,3]）与三分类头（Negative/Neutral/Positive）。"""
import torch
import torch.nn as nn


class RegressionHead(nn.Module):
    def __init__(self, d_model: int = 128, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """(B, d) -> (B,)"""
        return self.net(z).squeeze(-1)


class ClassificationHead(nn.Module):
    def __init__(self, d_model: int = 128, hidden: int = 64, num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """(B, d) -> (B, 3) logits"""
        return self.net(z)
