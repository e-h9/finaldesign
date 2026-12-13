"""项目级配置。"""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
DATA_PATH = DATA_DIR / "breast_cancer.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "diagnosis"

MODEL_FILES = {
    "logistic_regression": MODELS_DIR / "logistic_regression.joblib",
    "random_forest": MODELS_DIR / "random_forest.joblib",
}
METRICS_PATH = MODELS_DIR / "metrics.csv"
METADATA_PATH = MODELS_DIR / "metadata.json"

LABEL_NAMES = {
    0: "良性",
    1: "恶性",
}

