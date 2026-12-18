from sklearn.compose import ColumnTransformer
import config as cfg
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def make_model(model_name: str):
    if model_name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if model_name == "logreg":
        return LogisticRegression(max_iter=1000)
    raise ValueError(f"Unknown MODEL: {model_name!r}")


def fit(cfg):
    np.random.seed(cfg.SEED)
    print(f"Experiment: {cfg.EXPERIMENT_NAME} (MODEL={cfg.MODEL})")
    train = pd.read_csv(cfg.TRAIN_PATH)
    train["Alone"] = (train["SibSp"] + train["Parch"] == 0).astype(int)
    feature_cols = cfg.NUMERIC_FEATURES + cfg.CATEGORICAL_FEATURES
    X = train[feature_cols]
    y = train[cfg.TARGET]
    num_cols = cfg.NUMERIC_FEATURES
    cat_cols = cfg.CATEGORICAL_FEATURES

    preprocess = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), num_cols),
        (
            "cat",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            cat_cols,
        ),
    ],
    )

    model = make_model(cfg.MODEL)

    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("model", model),
    ])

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
    


