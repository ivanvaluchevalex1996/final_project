"""MLP для dnn_titanic / dnn_train (ширины скрытых слоёв — cfg.DNN_HIDDEN_SIZES)."""

from __future__ import annotations

import torch.nn as nn


class TitanicMLP(nn.Module):
    """
    DNN_HIDDEN_SIZES = [64, 32] → вход → Linear(64) → ReLU → Dropout → Linear(32) → … → Linear(1).
    Один элемент [64] → один скрытый слой.
    """

    def __init__(self, cfg, in_features: int, out_features: int = 1):
        super().__init__()
        hiddens: list[int] = list(cfg.DNN_HIDDEN_SIZES)
        if not hiddens:
            raise ValueError("DNN_HIDDEN_SIZES не может быть пустым")

        blocks: list[nn.Module] = []
        prev = in_features
        for width in hiddens:
            blocks.append(nn.Linear(prev, width))
            blocks.append(nn.ReLU())
            blocks.append(nn.Dropout(p=cfg.DNN_DROPOUT))
            prev = width
        blocks.append(nn.Linear(prev, out_features))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)