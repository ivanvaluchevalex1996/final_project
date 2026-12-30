"""CV и full-train сабмит для MLP (Titanic). Ноутбук dnn_titanic или dnn_run."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, TensorDataset

from dnn.dnn_model import TitanicMLP
from preprocessing import make_preprocess

if TYPE_CHECKING:
    from dnn import config as cfg_module


def resolve_device(cfg) -> torch.device:
    if cfg.DNN_DEVICE is not None:
        return torch.device(cfg.DNN_DEVICE)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            pred = (logits.squeeze(-1) > 0).float()
            correct += (pred == yb).sum().item()
            n += yb.size(0)
    return correct / n if n else 0.0


def _make_scheduler(cfg, optimizer):
    if cfg.DNN_LR_SCHEDULER_STEP is None:
        return None
    return StepLR(
        optimizer,
        step_size=cfg.DNN_LR_SCHEDULER_STEP,
        gamma=cfg.DNN_LR_SCHEDULER_GAMMA,
    )


def train_with_early_stopping(
    cfg,
    model: nn.Module,
    train_loader: DataLoader,
    es_loader: DataLoader,
    device: torch.device,
    fold: int | None = None,
) -> None:
    """Обучение с ES по inner loader; веса лучшей эпохи — в model (load_state_dict)."""
    opt = torch.optim.Adam(
        model.parameters(),
        lr=cfg.DNN_LR,
        weight_decay=cfg.DNN_WEIGHT_DECAY,
    )
    criterion = nn.BCEWithLogitsLoss()
    scheduler = _make_scheduler(cfg, opt)
    patience = cfg.DNN_PATIENCE if cfg.DNN_PATIENCE is not None else 5

    bad = 0
    best_es_loss = float("inf")
    best_state = None
    prefix = f"fold {fold} " if fold is not None else ""

    for epoch in range(cfg.DNN_EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits.squeeze(-1), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        es_losses = []
        with torch.no_grad():
            for xb_es, yb_es in es_loader:
                xb_es, yb_es = xb_es.to(device), yb_es.to(device)
                logits = model(xb_es)
                es_losses.append(criterion(logits.squeeze(-1), yb_es).item())
        inner_loss = sum(es_losses) / len(es_losses)

        if inner_loss < best_es_loss - cfg.DNN_MIN_DELTA:
            best_es_loss = inner_loss
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"{prefix}↑ epoch {epoch + 1} inner_loss={inner_loss:.4f}")
        else:
            bad += 1
            if bad >= patience:
                print(f"{prefix}stop at epoch {epoch + 1} (patience={patience})")
                break

        if scheduler is not None:
            scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)


def train_fixed_epochs(
    cfg,
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
) -> None:
    opt = torch.optim.Adam(
        model.parameters(),
        lr=cfg.DNN_LR,
        weight_decay=cfg.DNN_WEIGHT_DECAY,
    )
    criterion = nn.BCEWithLogitsLoss()
    scheduler = _make_scheduler(cfg, opt)

    for _epoch in range(cfg.DNN_EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits.squeeze(-1), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if scheduler is not None:
            scheduler.step()


def _tensors(X_np, y_series) -> tuple[torch.Tensor, torch.Tensor]:
    X_t = torch.as_tensor(X_np, dtype=torch.float32)
    y_t = torch.as_tensor(y_series.to_numpy(dtype=np.float32))
    return X_t, y_t


def _fit_from_train_df(
    cfg,
    device: torch.device,
    X_train: pd.DataFrame,
    y_train,
    *X_extra: pd.DataFrame,
    fold: int | None = None,
) -> tuple[TitanicMLP, list[np.ndarray]]:
    """
    Один блок для CV и submit: prep, при ES — inner split + loaders + ES, иначе фикс. эпохи.
    X_extra — кадры для transform тем же prep (внешний val, test, …).
    """
    use_es = cfg.DNN_PATIENCE is not None
    prep = make_preprocess(cfg)

    if use_es:
        X_fit, X_es, y_fit, y_es = train_test_split(
            X_train,
            y_train,
            test_size=cfg.DNN_INNER_VAL_SIZE,
            random_state=cfg.SEED,
            stratify=y_train,
        )
        X_fit_np = prep.fit_transform(X_fit)
        X_es_np = prep.transform(X_es)
        extra_np = [prep.transform(X) for X in X_extra]
        model = TitanicMLP(cfg, X_fit_np.shape[1]).to(device)
        X_fit_t, y_fit_t = _tensors(X_fit_np, y_fit)
        X_es_t, y_es_t = _tensors(X_es_np, y_es)
        train_loader = DataLoader(
            TensorDataset(X_fit_t, y_fit_t),
            batch_size=cfg.DNN_BATCH_SIZE,
            shuffle=True,
        )
        es_loader = DataLoader(
            TensorDataset(X_es_t, y_es_t),
            batch_size=cfg.DNN_BATCH_SIZE,
            shuffle=False,
        )
        train_with_early_stopping(cfg, model, train_loader, es_loader, device, fold=fold)
        return model, extra_np

    X_train_np = prep.fit_transform(X_train)
    extra_np = [prep.transform(X) for X in X_extra]
    model = TitanicMLP(cfg, X_train_np.shape[1]).to(device)
    X_tr_t, y_tr_t = _tensors(X_train_np, y_train)
    train_loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=cfg.DNN_BATCH_SIZE,
        shuffle=True,
    )
    train_fixed_epochs(cfg, model, train_loader, device)
    return model, extra_np


def run_mlp_cv(
    cfg,
    X_all: pd.DataFrame,
    y_all: pd.Series,
    device: torch.device | None = None,
) -> tuple[list[float], float, float]:
    """StratifiedKFold; accuracy на внешнем val. Возвращает scores, mean, std."""
    device = device or resolve_device(cfg)
    cv = StratifiedKFold(n_splits=cfg.N_FOLDS, shuffle=cfg.SHUFFLE, random_state=cfg.SEED)
    scores: list[float] = []
    use_es = cfg.DNN_PATIENCE is not None

    print(
        f"CV tag={cfg.DNN_EXPERIMENT_TAG!r} es={use_es} "
        f"dropout={cfg.DNN_DROPOUT} wd={cfg.DNN_WEIGHT_DECAY} "
        f"scheduler={cfg.DNN_LR_SCHEDULER_STEP}"
    )

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X_all, y_all), start=1):
        X_tr, X_val = X_all.iloc[tr_idx], X_all.iloc[val_idx]
        y_tr, y_val = y_all.iloc[tr_idx], y_all.iloc[val_idx]

        model, (X_val_np,) = _fit_from_train_df(cfg, device, X_tr, y_tr, X_val, fold=fold)

        X_val_t, y_val_t = _tensors(X_val_np, y_val)
        val_loader = DataLoader(
            TensorDataset(X_val_t, y_val_t),
            batch_size=cfg.DNN_BATCH_SIZE,
            shuffle=False,
        )
        fold_acc = _accuracy(model, val_loader, device)
        scores.append(fold_acc)
        print(f"fold {fold}: accuracy = {fold_acc:.4f}")

    mean = float(np.mean(scores))
    std = float(np.std(scores))
    print(f"CV mean: {mean:.4f} ± {std:.4f}")
    return scores, mean, std


def run_mlp_submit(
    cfg,
    train_df: pd.DataFrame,
    feature_cols: list[str],
    device: torch.device | None = None,
    submission_path: Path | None = None,
) -> Path:
    """Full train (+ ES при DNN_PATIENCE) → predict test → CSV."""
    device = device or resolve_device(cfg)
    path = submission_path or cfg.DNN_SUBMISSION_PATH

    test = pd.read_csv(cfg.TEST_PATH)
    test["Alone"] = (test["SibSp"] + test["Parch"] == 0).astype(int)
    X_test = test[feature_cols]
    X_train_full = train_df[feature_cols]
    y_train_full = train_df[cfg.TARGET]

    model, (X_test_np,) = _fit_from_train_df(cfg, device, X_train_full, y_train_full, X_test)

    model.eval()
    with torch.no_grad():
        X_test_t = torch.as_tensor(X_test_np, dtype=torch.float32).to(device)
        survived = (model(X_test_t).squeeze(-1) > 0).long().cpu().numpy()

    out = pd.DataFrame({cfg.ID_COL: test[cfg.ID_COL], cfg.TARGET: survived})
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"saved {path}")
    return path