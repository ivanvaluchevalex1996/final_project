"""Настройки пайплайна. Меняй здесь пути, CV и модель — как в config.py у ментора."""

from pathlib import Path

# --- общее ---
SEED = 42
EXPERIMENT_NAME = "titanic_baseline_v1"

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
SUBMISSION_PATH = SUBMISSION_DIR / f"{EXPERIMENT_NAME}.csv"

# --- валидация ---
N_FOLDS = 5
SHUFFLE = True

# --- модель для первого прогона ---
# "dummy" — всегда предсказывать мажоритарный класс (нижняя планка)
# "logreg" — логистическая регрессия на препроцессинге из EDA
# MODEL = "logreg"
MODEL = "dummy"

# --- признаки (согласовано с EDA.ipynb) ---
NUMERIC_FEATURES = ["Pclass", "Fare", "Age", "Alone"]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]

DROP_COLUMNS = ["PassengerId", "Name", "Ticket", "Cabin", "SibSp", "Parch"]

