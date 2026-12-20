"""Вспомогательные функции пайплайна (фичи и диагностика перед обучением).

- ``resolve_model_features`` — из полного списка признаков в config собирает те, что пойдут
  в модель, с учётом ``DROP_FEATURES`` (A/B «убрали Fare / Pclass» для чеклиста §2.3).
- ``report_feature_diagnostics`` — перед CV печатает: есть ли константные колонки среди
  входов, активен ли эксперимент с drop, итоговые num/cat списки (сверка с config).
"""
import pandas as pd


def resolve_model_features(
    numeric_all: list[str],
    categorical_all: list[str],
    drop: list[str],
) -> tuple[list[str], list[str]]:
    """Собирает NUMERIC_FEATURES / CATEGORICAL_FEATURES после DROP_FEATURES."""
    drop_set = set(drop)
    unknown = drop_set - set(numeric_all) - set(categorical_all)
    if unknown:
        raise ValueError(f"DROP_FEATURES не в списках признаков: {sorted(unknown)}")
    numeric = [c for c in numeric_all if c not in drop_set]
    categorical = [c for c in categorical_all if c not in drop_set]
    if not numeric and not categorical:
        raise ValueError("После DROP_FEATURES не осталось признаков")
    return numeric, categorical


def report_feature_diagnostics(
    train: pd.DataFrame,
    feature_cols: list[str],
    *,
    drop_features: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
) -> None:
    """Чеклист §2.3: константы и лог текущего набора признаков (без изменения данных)."""
    nunique = train[feature_cols].nunique(dropna=False)
    constant = [col for col in feature_cols if nunique[col] <= 1]
    if constant:
        print(f"Constant features (nunique <= 1): {constant}")
    else:
        print("Constant features among model inputs: none")
    if drop_features:
        print(f"DROP_FEATURES (§2.3 experiment): {drop_features}")
    print(f"Using numeric: {numeric_features}; categorical: {categorical_features}")