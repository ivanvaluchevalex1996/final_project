"""Локальный перебор гиперов RF (тот же prep + 10-fold CV, что main). Не для сабмита."""

from itertools import product

import config as cfg
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from main import build_pipeline


def load_xy():
    train = pd.read_csv(cfg.TRAIN_PATH)
    train["Alone"] = (train["SibSp"] + train["Parch"] == 0).astype(int)
    cols = cfg.NUMERIC_FEATURES + cfg.CATEGORICAL_FEATURES
    return train[cols], train[cfg.TARGET]


def cv_mean_silent(X, y, n_folds: int) -> float:
    cv = StratifiedKFold(n_splits=n_folds, shuffle=cfg.SHUFFLE, random_state=cfg.SEED)
    scores = []
    for tr_idx, val_idx in cv.split(X, y):
        pipe = build_pipeline(cfg)
        pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        scores.append(accuracy_score(y.iloc[val_idx], pipe.predict(X.iloc[val_idx])))
    return sum(scores) / len(scores)


def main():
    cfg.MODEL = "rf"
    X, y = load_xy()
    n_folds = cfg.N_FOLDS

    n_estimators_list = [100, 200, 300]
    max_depth_list = [5, 8, 10, None]
    min_samples_leaf_list = [2, 5, 10]
    max_features_list = ["sqrt", "log2"]

    rows = []
    total = (
        len(n_estimators_list)
        * len(max_depth_list)
        * len(min_samples_leaf_list)
        * len(max_features_list)
    )
    print(f"RF grid: {total} combos, {n_folds}-fold CV, SEED={cfg.SEED}\n")

    for i, (n_est, depth, leaf, mf) in enumerate(
        product(n_estimators_list, max_depth_list, min_samples_leaf_list, max_features_list),
        start=1,
    ):
        cfg.RF_N_ESTIMATORS = n_est
        cfg.RF_MAX_DEPTH = depth
        cfg.RF_MIN_SAMPLES_LEAF = leaf
        cfg.RF_MAX_FEATURES = mf
        mean = cv_mean_silent(X, y, n_folds)
        rows.append(
            {
                "cv_mean": mean,
                "n_estimators": n_est,
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "max_features": mf,
            }
        )
        if i % 12 == 0 or i == total:
            print(f"  progress {i}/{total} ...")

    rows.sort(key=lambda r: r["cv_mean"], reverse=True)
    baseline = next(
        (
            r
            for r in rows
            if r["n_estimators"] == 100
            and r["max_depth"] == 5
            and r["min_samples_leaf"] == 5
            and r["max_features"] == "sqrt"
        ),
        None,
    )

    print("\n--- rf v1 baseline (config) ---")
    if baseline:
        print(f"  CV mean = {baseline['cv_mean']:.4f}")

    print("\n--- top 12 by CV ---")
    for r in rows[:12]:
        d = "None" if r["max_depth"] is None else r["max_depth"]
        print(
            f"  {r['cv_mean']:.4f}  n={r['n_estimators']}  depth={d}  "
            f"leaf={r['min_samples_leaf']}  max_features={r['max_features']}"
        )

    best = rows[0]
    print("\n--- best combo ---")
    d = "None" if best["max_depth"] is None else best["max_depth"]
    print(
        f"  CV mean = {best['cv_mean']:.4f}\n"
        f"  RF_N_ESTIMATORS = {best['n_estimators']}\n"
        f"  RF_MAX_DEPTH = {d}\n"
        f"  RF_MIN_SAMPLES_LEAF = {best['min_samples_leaf']}\n"
        f"  RF_MAX_FEATURES = {best['max_features']!r}"
    )
    print("\n(reminder: CV↑ ≠ LB↑; tree v2 LB = 0.77751)")


if __name__ == "__main__":
    main()