"""MLP для dnn_titanic / dnn_train (один скрытый слой: cfg.DNN_HIDDEN_SIZES[0])."""

from __future__ import annotations

import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, cfg, in_features: int, out_features: int = 1):
        super().__init__()
        hidden = cfg.DNN_HIDDEN_SIZES[0]
        self.layer_1 = nn.Linear(in_features, hidden)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(p=cfg.DNN_DROPOUT)
        self.layer_2 = nn.Linear(hidden, out_features)

    def forward(self, x):
        x = self.layer_1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.layer_2(x)
        return x