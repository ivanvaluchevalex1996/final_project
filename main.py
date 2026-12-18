from sklearn.compose import ColumnTransformer
import config as cfg
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier


def make_numeric_transformer(cfg):
    """Шаги для числовых колонок в ColumnTransformer.

    logreg / dummy: достаточно imputer.
    knn: TODO — Pipeline: imputer → scaler (порядок важен).
    """
    if cfg.MODEL == "knn":
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])

    return SimpleImputer(strategy="median")


def make_categorical_transformer(cfg):
    """Категории: imputer → OHE (для всех моделей одинаково)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )


def make_preprocess(cfg):
    """Собирает ColumnTransformer из веток num + cat."""
    return ColumnTransformer(
        transformers=[
            ("num", make_numeric_transformer(cfg), cfg.NUMERIC_FEATURES),
            ("cat", make_categorical_transformer(cfg), cfg.CATEGORICAL_FEATURES),
        ],
    )


def make_model(cfg):
    """Классификатор по cfg.MODEL; гиперы — из config."""
    if cfg.MODEL == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if cfg.MODEL == "logreg":
        return LogisticRegression(max_iter=1000)
    if cfg.MODEL == "knn":
        return KNeighborsClassifier(n_neighbors=cfg.KNN_N_NEIGHBORS, weights=cfg.KNN_WEIGHTS, metric=cfg.KNN_METRIC)
    raise ValueError(f"Unknown MODEL: {cfg.MODEL!r}")


def build_pipeline(cfg):
    """Препроцессинг + модель (всё, что меняется между экспериментами)."""
    return Pipeline(
        [
            ("preprocess", make_preprocess(cfg)),
            ("model", make_model(cfg)),
        ]
    )


def fit(cfg):
    np.random.seed(cfg.SEED)
    print(f"Experiment: {cfg.EXPERIMENT_NAME} (MODEL={cfg.MODEL})")
    train = pd.read_csv(cfg.TRAIN_PATH)
    train["Alone"] = (train["SibSp"] + train["Parch"] == 0).astype(int)
    feature_cols = cfg.NUMERIC_FEATURES + cfg.CATEGORICAL_FEATURES
    X = train[feature_cols]
    y = train[cfg.TARGET]

    pipeline = build_pipeline(cfg)

    cv = StratifiedKFold(n_splits=cfg.N_FOLDS, shuffle=cfg.SHUFFLE, random_state=cfg.SEED)

    scores = []

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        pipeline.fit(X_tr, y_tr)
        preds = pipeline.predict(X_val)
        score = accuracy_score(y_val, preds)
        scores.append(score)
        print(f"fold {fold}: accuracy = {score:.4f}")

    print(f"CV mean: {sum(scores) / len(scores):.4f}")

    pipeline.fit(X, y)

    test = pd.read_csv(cfg.TEST_PATH)
    test["Alone"] = (test["SibSp"] + test["Parch"] == 0).astype(int)
    X_test = test[feature_cols]

    preds = pipeline.predict(X_test)

    test[cfg.TARGET] = preds

    cfg.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    test[[cfg.ID_COL, cfg.TARGET]].to_csv(cfg.SUBMISSION_PATH, index=False)
    print(f"Submission saved: {cfg.SUBMISSION_PATH}")


if __name__ == "__main__":
    fit(cfg)