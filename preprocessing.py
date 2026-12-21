"""Сборка sklearn-препроцессинга (num + cat) по config."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)


def make_fare_pipeline(cfg) -> Pipeline | None:
    """§2.5: imputer → QuantileTransformer или RobustScaler только для Fare.

    None — флаги выкл. или Fare убран из признаков (сырой Fare в общем imputer).
    """
    if not (cfg.FARE_QUANTILE_TRANSFORMER or cfg.FARE_ROBUST_TRANSFORMER):
        return None
    if cfg.FARE_QUANTILE_TRANSFORMER and cfg.FARE_ROBUST_TRANSFORMER:
        raise ValueError("Включите только один: FARE_QUANTILE_TRANSFORMER или FARE_ROBUST_TRANSFORMER")
    if "Fare" not in cfg.NUMERIC_FEATURES:
        return None

    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if cfg.FARE_QUANTILE_TRANSFORMER:
        steps.append(
            (
                "qt",
                QuantileTransformer(
                    n_quantiles=cfg.FARE_QUANTILE_N_QUANTILES,
                    output_distribution=cfg.FARE_QUANTILE_OUTPUT,
                    random_state=cfg.SEED,
                ),
            )
        )
    else:
        steps.append(("robust", RobustScaler()))
    return Pipeline(steps)


def make_numeric_transformer(cfg):
    """Imputer на num; knn + scaler. Опц. отдельная ветка Fare — make_fare_pipeline."""
    imputer = SimpleImputer(strategy="median")
    fare = make_fare_pipeline(cfg)

    if fare is not None:
        other = [c for c in cfg.NUMERIC_FEATURES if c != "Fare"]
        num: SimpleImputer | ColumnTransformer | Pipeline = (
            ColumnTransformer([("fare", fare, ["Fare"]), ("other", imputer, other)])
            if other
            else fare
        )
    else:
        num = imputer

    if cfg.MODEL == "knn":
        return Pipeline([("prep", num), ("scaler", StandardScaler())])
    return num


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