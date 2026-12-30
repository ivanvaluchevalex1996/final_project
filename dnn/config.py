"""
Гиперы MLP и режим dnn_run. Пути, фичи, препроцессинг — из корневого config.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config as _classic

# --- общее с classic (preprocessing, данные, CV) ---
SEED = _classic.SEED
TARGET = _classic.TARGET
ID_COL = _classic.ID_COL
TRAIN_PATH = _ROOT / _classic.TRAIN_PATH
TEST_PATH = _ROOT / _classic.TEST_PATH
SUBMISSION_DIR = _ROOT / _classic.SUBMISSION_DIR
COMPETITION = _classic.COMPETITION
MODEL = _classic.MODEL
CAT_ENCODING = _classic.CAT_ENCODING
NUMERIC_FEATURES = _classic.NUMERIC_FEATURES
CATEGORICAL_FEATURES = _classic.CATEGORICAL_FEATURES
N_FOLDS = _classic.N_FOLDS
SHUFFLE = _classic.SHUFFLE

# --- MLP / DNN ---
DNN_RUN_MODE = "cv"  # "cv" | "submit" | "both"

DNN_EXPERIMENT_TAG = "v3"  # v1 | v2 | v3
DNN_EXPERIMENT_NAME = _classic.make_experiment_name(COMPETITION, "mlp", DNN_EXPERIMENT_TAG)
DNN_SUBMISSION_PATH = SUBMISSION_DIR / f"{DNN_EXPERIMENT_NAME}.csv"

# Каждое число — ширина своего скрытого слоя по порядку; [64] = один скрытый, [64, 32] = два.
DNN_HIDDEN_SIZES: list[int] = [64, 32]
DNN_LR = 1e-3
DNN_BATCH_SIZE = 32
DNN_EPOCHS = 50
DNN_DROPOUT = 0.2
DNN_WEIGHT_DECAY = 1e-4
DNN_LR_SCHEDULER_STEP: int | None = 15
DNN_LR_SCHEDULER_GAMMA = 0.5
DNN_PATIENCE: int | None = 5
DNN_MIN_DELTA = 1e-4
DNN_INNER_VAL_SIZE = 0.2
DNN_DEVICE: str | None = None