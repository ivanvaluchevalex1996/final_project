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

# --- Random Forest (используется при MODEL == "rf"), чеклист §4.5 ---
# v1 (journal #9): EXPERIMENT_TAG=v1 — n=100, depth=5, leaf=5, max_features=sqrt
# v2: EXPERIMENT_TAG=v2 — больше деревьев, без лимита depth, leaf=2, max_features=log2
RF_N_ESTIMATORS = 300
RF_MAX_DEPTH = None
RF_MIN_SAMPLES_LEAF = 2
RF_MAX_FEATURES = "log2"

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

NUMERIC_FEATURES, CATEGORICAL_FEATURES = resolve_model_features(
    NUMERIC_FEATURES_ALL,
    CATEGORICAL_FEATURES_ALL,
    DROP_FEATURES,
)