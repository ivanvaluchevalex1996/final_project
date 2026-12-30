"""
Запуск MLP CV и/или сабмита вне ноутбука.

В dnn/config.py выставь DNN_RUN_MODE ("cv" | "submit" | "both"), из корня проекта:
  python -m dnn.dnn_run
или Run в IDE на dnn/dnn_run.py (ниже — подстановка корня в sys.path).
"""

from __future__ import annotations

import sys
from pathlib import Path

# для запуска по кнопке run python file
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import pandas as pd
import torch

from dnn import config as cfg
from dnn import dnn_train


def _load_train(cfg_module):
    train = pd.read_csv(cfg_module.TRAIN_PATH)
    train["Alone"] = (train["SibSp"] + train["Parch"] == 0).astype(int)
    feature_cols = cfg_module.NUMERIC_FEATURES + cfg_module.CATEGORICAL_FEATURES
    X_all = train[feature_cols]
    y_all = train[cfg_module.TARGET]
    return train, feature_cols, X_all, y_all


def fit(cfg_module) -> None:
    mode = cfg_module.DNN_RUN_MODE
    if mode not in ("cv", "submit", "both"):
        raise ValueError(
            f"Unknown DNN_RUN_MODE: {mode!r}. Допустимо: 'cv', 'submit', 'both'."
        )

    torch.manual_seed(cfg_module.SEED)
    device = dnn_train.resolve_device(cfg_module)
    train, feature_cols, X_all, y_all = _load_train(cfg_module)

    print(cfg_module.DNN_EXPERIMENT_NAME, "→", cfg_module.DNN_SUBMISSION_PATH)
    print(f"DNN_RUN_MODE={mode!r}")

    if mode in ("cv", "both"):
        dnn_train.run_mlp_cv(cfg_module, X_all, y_all, device)

    if mode in ("submit", "both"):
        dnn_train.run_mlp_submit(cfg_module, train, feature_cols, device)


if __name__ == "__main__":
    fit(cfg)