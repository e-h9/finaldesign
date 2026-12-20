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
# K-means 聚类器及其标准化器：训练时只在训练集拟合，预测时复用。
CLUSTER_FILE = MODELS_DIR / "kmeans.joblib"
CLUSTER_SCALER_FILE = MODELS_DIR / "kmeans_scaler.joblib"
CLUSTER_FEATURE = "cluster_label"  # 拼接进分类模型的第 31 个特征
N_CLUSTERS = 2
METRICS_PATH = MODELS_DIR / "metrics.csv"
# 测试集逐样本的真实标签与两模型预测概率，供 ROC 曲线等图表使用。
PREDICTIONS_PATH = MODELS_DIR / "predictions.csv"
# 不使用 K-means 的基线实验：仅用 30 个原始特征，与串联方案在同一划分下对比。
BASELINE_METRICS_PATH = MODELS_DIR / "baseline_metrics.csv"
BASELINE_PREDICTIONS_PATH = MODELS_DIR / "baseline_predictions.csv"
METADATA_PATH = MODELS_DIR / "metadata.json"

LABEL_NAMES = {
    0: "良性",
    1: "恶性",
}

