"""Сборка sklearn-препроцессинга (num + cat) по config."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def make_numeric_transformer(cfg):
    """Imputer на все num; для knn поверх — StandardScaler."""
    imputer = SimpleImputer(strategy="median")
    if cfg.MODEL == "knn":
        return Pipeline([("imputer", imputer), ("scaler", StandardScaler())])
    return imputer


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
    """ColumnTransformer: num-ветка + cat-ветка."""
    return ColumnTransformer(
        transformers=[
            ("num", make_numeric_transformer(cfg), cfg.NUMERIC_FEATURES),
            ("cat", make_categorical_transformer(cfg), cfg.CATEGORICAL_FEATURES),
        ],
    )