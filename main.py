from sklearn.compose import ColumnTransformer
import config as cfg
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from utils import report_feature_diagnostics


def make_numeric_transformer(cfg):
    """Шаги для числовых колонок в ColumnTransformer.

    logreg / dummy: достаточно imputer.
    knn: Pipeline imputer → scaler (порядок важен).
    """
    if cfg.MODEL == "knn":
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])

    return SimpleImputer(strategy="median")


def make_categorical_transformer(cfg):
    """Категории: imputer → OHE или OrdinalEncoder (config.CAT_ENCODING, §2.4)."""
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ]
    encoding = cfg.CAT_ENCODING
    if encoding == "ohe":
        steps.append(("encoder", OneHotEncoder(handle_unknown="ignore")))
    elif encoding == "ordinal":
        steps.append(
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            )
        )
    else:
        raise ValueError(f"Unknown CAT_ENCODING: {encoding!r} (expected 'ohe' or 'ordinal')")
    return Pipeline(steps)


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
    if cfg.MODEL == "tree":
        return DecisionTreeClassifier(max_depth=cfg.TREE_MAX_DEPTH, random_state=cfg.SEED, min_samples_leaf=cfg.TREE_MIN_SAMPLES_LEAF)
    if cfg.MODEL == "rf":
        return RandomForestClassifier(
            n_estimators=cfg.RF_N_ESTIMATORS,
            max_depth=cfg.RF_MAX_DEPTH,
            min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
            max_features=cfg.RF_MAX_FEATURES,
            random_state=cfg.SEED,
        )
    raise ValueError(f"Unknown MODEL: {cfg.MODEL!r}")


def build_pipeline(cfg):
    """Препроцессинг + модель (всё, что меняется между экспериментами)."""
    return Pipeline(
        [
            ("preprocess", make_preprocess(cfg)),
            ("model", make_model(cfg)),
        ]
    )


def run_holdout(cfg, X_train, y_train):
    """Одно stratified разбиение train/val на train (оценка, не сабмит)."""
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=cfg.HOLDOUT_TEST_SIZE,
        random_state=cfg.SEED,
        stratify=y_train,
    )
    pipeline = build_pipeline(cfg)
    pipeline.fit(X_tr, y_tr)
    preds = pipeline.predict(X_val)
    return accuracy_score(y_val, preds)


def run_cv(cfg, X_train, y_train):
    """Stratified K-fold; возвращает список скоров по фолдам."""
    if cfg.N_FOLDS < 2:
        raise ValueError(
            f"StratifiedKFold: N_FOLDS must be >= 2, got {cfg.N_FOLDS}. "
            "Для одного split используй VALIDATION_MODE='holdout'."
        )
    cv = StratifiedKFold(n_splits=cfg.N_FOLDS, shuffle=cfg.SHUFFLE, random_state=cfg.SEED)
    scores = []
    for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
        pipeline = build_pipeline(cfg)
        pipeline.fit(X_tr, y_tr)
        preds = pipeline.predict(X_val)
        score = accuracy_score(y_val, preds)
        scores.append(score)
        print(f"fold {fold}: accuracy = {score:.4f}")
    return scores


def fit(cfg):
    np.random.seed(cfg.SEED)
    print(f"Experiment: {cfg.EXPERIMENT_NAME} (MODEL={cfg.MODEL}, CAT_ENCODING={cfg.CAT_ENCODING})")
    train = pd.read_csv(cfg.TRAIN_PATH)
    train["Alone"] = (train["SibSp"] + train["Parch"] == 0).astype(int)
    feature_cols = cfg.NUMERIC_FEATURES + cfg.CATEGORICAL_FEATURES
    report_feature_diagnostics(
        train,
        feature_cols,
        drop_features=cfg.DROP_FEATURES,
        numeric_features=cfg.NUMERIC_FEATURES,
        categorical_features=cfg.CATEGORICAL_FEATURES,
    )
    X_train = train[feature_cols]
    y_train = train[cfg.TARGET]

    mode = cfg.VALIDATION_MODE
    if mode not in ("cv", "holdout", "both"):
        raise ValueError(f"Unknown VALIDATION_MODE: {mode!r}")

    if mode in ("holdout", "both"):
        holdout_score = run_holdout(cfg, X_train, y_train)
        print(
            f"Hold-out accuracy (test_size={cfg.HOLDOUT_TEST_SIZE}): {holdout_score:.4f}"
        )

    if mode in ("cv", "both"):
        scores = run_cv(cfg, X_train, y_train)
        print(f"CV mean ({cfg.N_FOLDS}-fold): {sum(scores) / len(scores):.4f}")

    # Kaggle: новый pipeline (модели hold-out/CV выше не переиспользуем).
    # fit на всём train.csv; predict только на test.csv → submission.
    pipeline = build_pipeline(cfg)
    pipeline.fit(X_train, y_train)

    test = pd.read_csv(cfg.TEST_PATH)
    test["Alone"] = (test["SibSp"] + test["Parch"] == 0).astype(int)
    X_test = test[feature_cols]
    y_test = pipeline.predict(X_test)

    test[cfg.TARGET] = y_test

    cfg.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    test[[cfg.ID_COL, cfg.TARGET]].to_csv(cfg.SUBMISSION_PATH, index=False)
    print(f"Submission saved: {cfg.SUBMISSION_PATH}")


if __name__ == "__main__":
    fit(cfg)