"""Настройки пайплайна. Меняй здесь пути, CV и модель — как в config.py у ментора."""

from pathlib import Path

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
EXPERIMENT_TAG = "v2"  # v2, v3 — новые фичи или гиперпараметры при том же MODEL

# --- модель ---
# "dummy" | "logreg" | "knn" | "tree" 
MODEL = "tree"

EXPERIMENT_NAME = make_experiment_name(COMPETITION, MODEL, EXPERIMENT_TAG)
SUBMISSION_PATH = SUBMISSION_DIR / f"{EXPERIMENT_NAME}.csv"

# --- KNN (используется при MODEL == "knn") ---
KNN_N_NEIGHBORS = 15
KNN_WEIGHTS = "uniform"  # "distance"
KNN_METRIC = "minkowski"  # см. sklearn KNeighborsClassifier

# --- Decision Tree (используется при MODEL == "tree") ---
TREE_MAX_DEPTH = 5
TREE_MIN_SAMPLES_LEAF = 5

# --- валидация ---
# "cv" — только StratifiedKFold | "holdout" — один split train/val | "both" — сравнить в одном прогоне
VALIDATION_MODE = "cv"
N_FOLDS = 10  # для cv / both; минимум 2 (n_splits=1 в sklearn нельзя)
SHUFFLE = True
HOLDOUT_TEST_SIZE = 0.2  # доля val при holdout (stratify по TARGET)

# --- признаки (согласовано с EDA.ipynb) ---
NUMERIC_FEATURES = ["Pclass", "Fare", "Age", "Alone"]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]

DROP_COLUMNS = ["PassengerId", "Name", "Ticket", "Cabin", "SibSp", "Parch"]