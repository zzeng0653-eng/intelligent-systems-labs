"""Модель: полносвязная сеть 64 -> n_layers x hidden (ReLU, dropout) -> 10."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_features: int = 64, n_layers: int = 1, hidden: int = 64,
                 dropout: float = 0.0, n_classes: int = 10) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for _ in range(int(n_layers)):
            layers.append(nn.Linear(prev, int(hidden)))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            prev = int(hidden)
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.net(x)


def build_model(cfg: dict) -> MLP:
    model_cfg = cfg["model"]
    return MLP(
        in_features=64,
        n_layers=model_cfg["n_layers"],
        hidden=model_cfg["hidden"],
        dropout=model_cfg["dropout"],
        n_classes=10,
    )
