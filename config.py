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
EXPERIMENT_TAG = "v3"  # LGBM: inner val 20% + train_pipeline / fit_lgbm_with_early_stop (§4.6)

# --- модель ---
# "dummy" | "logreg" | "knn" | "tree" | "rf" | "gbm" | "catboost" | "lgbm" | "xgb"
MODEL = "lgbm"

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

# --- Gradient Boosting (используется при MODEL == "gbm"), sklearn; чеклист §4.6 — CatBoost ---
# Старт ближе к sklearn/теории бустинга: мелкие деревья, не копия rf v2.
GBM_N_ESTIMATORS = 300  # верхняя граница; early stop может остановить раньше
GBM_LEARNING_RATE = 0.1
GBM_MAX_DEPTH = 3
GBM_MIN_SAMPLES_LEAF = 5
GBM_MAX_FEATURES = None  # на каждом сплите все признаки; log2 — приём леса

# --- CatBoost (используется при MODEL == "catboost"), чеклист §4.6 ---
# v1: iterations=300, lr=0.1, depth=4 → CV 0.8316, LB 0.77272
# v2: мельче деревья, меньший lr; ES + refit full train → CV 0.8181, LB 0.78229
# v3: те же гиперы, простой pipeline.fit + eval_fraction → CV 0.8182, LB 0.78468
# eval_fraction: CatBoost сам отрезает долю train под early stopping, обычный pipeline.fit
CATBOOST_ITERATIONS = 500
CATBOOST_LEARNING_RATE = 0.05
CATBOOST_DEPTH = 3
CATBOOST_EARLY_STOPPING_ROUNDS = 30
CATBOOST_EVAL_FRACTION = 0.2

# --- LightGBM (используется при MODEL == "lgbm"), чеклист §4.6 ---
# v1: depth=3, leaves=7, lr=0.05; inner val 20% + early stopping → ~40 деревьев, CV 0.8148, LB 0.77751
# У LGBM нет eval_fraction: val для early stopping отдаёшь в fit сам (train_test_split + eval_X/eval_y).
LGBM_N_ESTIMATORS = 500
LGBM_LEARNING_RATE = 0.05
LGBM_MAX_DEPTH = 3
LGBM_NUM_LEAVES = 7
LGBM_MIN_CHILD_SAMPLES = 5
LGBM_EARLY_STOPPING_ROUNDS = 30
LGBM_ES_VAL_SIZE = 0.2

# --- XGBoost (используется при MODEL == "xgb"), чеклист §4.6 ---
# Старт как LGBM/CatBoost v3: depth=3, lr=0.05; inner val + early stopping в fit_xgb_with_early_stop.
XGB_N_ESTIMATORS = 500
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 3
XGB_MIN_CHILD_WEIGHT = 1
XGB_EARLY_STOPPING_ROUNDS = 30
XGB_ES_VAL_SIZE = 0.2

# --- валидация ---
# "cv" — StratifiedKFold | "holdout" — один stratified split train/val
VALIDATION_MODE = "cv"
N_FOLDS = 10  # для VALIDATION_MODE="cv"; минимум 2 (n_splits=1 в sklearn нельзя)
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
# MLP / PyTorch — каталог dnn/ (dnn/config.py, dnn_titanic.ipynb, python -m dnn.dnn_run)