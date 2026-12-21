from pathlib import Path
from utils import resolve_model_features

def make_experiment_name(competition: str, model: str, tag: str) -> str:
    return f"{competition}_{model}_{tag}"

# --- общее ---
SEED = 42

# --- задача ---
TASK = "classification"
TARGET = "Survived"
ID_COL = "PassengerId"
METRIC = "accuracy"

# --- данные (не коммитим data/, только пути) ---
DATA_DIR = Path("data/titanic")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SUBMISSION_DIR = Path("submissions")

# --- эксперимент (имя сабмита) ---
# Меняешь MODEL и/или EXPERIMENT_TAG — имя файла пересчитается само.
COMPETITION = "titanic"
EXPERIMENT_TAG = "v2"  # tree v2; §2.4: меняй CAT_ENCODING + tag для сравнения

# --- модель ---
# "dummy" | "logreg" | "knn" | "tree" | "rf"
MODEL = "tree"

EXPERIMENT_NAME = make_experiment_name(COMPETITION, MODEL, EXPERIMENT_TAG)
SUBMISSION_PATH = SUBMISSION_DIR / f"{EXPERIMENT_NAME}.csv"

# --- KNN (используется при MODEL == "knn") ---
# v3: k=15 как у v2, меняем только weights → distance (чеклист §4.3)
KNN_N_NEIGHBORS = 15
KNN_WEIGHTS = "distance"
KNN_METRIC = "minkowski"

# --- Decision Tree (используется при MODEL == "tree") ---
TREE_MAX_DEPTH = 5
TREE_MIN_SAMPLES_LEAF = 5

# --- Random Forest (используется при MODEL == "rf") ---
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 5  # как tree v2 — удобно сравнить с одним деревом
RF_MIN_SAMPLES_LEAF = 5
RF_MAX_FEATURES = "sqrt"

# --- валидация ---
# "cv" — только StratifiedKFold | "holdout" — один split train/val | "both" — сравнить в одном прогоне
VALIDATION_MODE = "cv"
N_FOLDS = 10  # для cv / both; минимум 2 (n_splits=1 в sklearn нельзя)
SHUFFLE = True
HOLDOUT_TEST_SIZE = 0.2  # доля val при holdout (stratify по TARGET)

# --- признаки (согласовано с EDA.ipynb) ---
NUMERIC_FEATURES_ALL = ["Pclass", "Fare", "Age", "Alone"]
CATEGORICAL_FEATURES_ALL = ["Sex", "Embarked"]

# Чеклист §2.3: одна (или несколько) колонок убрать из модели для A/B на том же MODEL/CV.
# Примеры: ["Fare"] или ["Pclass"] — не обе сразу для первого вывода. Пустой список = полный набор (как tree v2).
DROP_FEATURES: list[str] = []

DROP_COLUMNS = ["PassengerId", "Name", "Ticket", "Cabin", "SibSp", "Parch"]

# --- категории §2.4: "ohe" (база) | "ordinal" ---
CAT_ENCODING = "ohe"  # "ohe" | "ordinal" — §2.4

# --- Fare §2.5: transform только колонки Fare (не оба True сразу) ---
# Оба False = сырой Fare (tree v2).
FARE_QUANTILE_TRANSFORMER = False
FARE_ROBUST_TRANSFORMER = False
FARE_QUANTILE_N_QUANTILES = 100
FARE_QUANTILE_OUTPUT = "uniform"

NUMERIC_FEATURES, CATEGORICAL_FEATURES = resolve_model_features(
    NUMERIC_FEATURES_ALL,
    CATEGORICAL_FEATURES_ALL,
    DROP_FEATURES,
)