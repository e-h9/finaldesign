"""加载模型并对单个或多个新样本进行预测。"""

from __future__ import annotations

import json
from collections.abc import Mapping

import joblib
import pandas as pd

from .clustering import attach_cluster_feature
from .config import (
    CLUSTER_FILE,
    CLUSTER_FEATURE,
    CLUSTER_SCALER_FILE,
    LABEL_NAMES,
    METADATA_PATH,
    MODEL_FILES,
)


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError("模型元数据不存在，请先运行 `python -m src.train`")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def load_model(model_name: str):
    if model_name not in MODEL_FILES:
        raise ValueError(f"未知模型 {model_name!r}，可选值为 {sorted(MODEL_FILES)}")
    path = MODEL_FILES[model_name]
    if not path.exists():
        raise FileNotFoundError(f"模型文件不存在: {path}，请先运行 `python -m src.train`")
    return joblib.load(path)


def _to_feature_frame(sample, feature_columns: list[str]) -> pd.DataFrame:
    if isinstance(sample, Mapping):
        frame = pd.DataFrame([sample])
    elif isinstance(sample, pd.Series):
        frame = sample.to_frame().T
    elif isinstance(sample, pd.DataFrame):
        frame = sample.copy()
    else:
        raise TypeError("sample 必须是字典、Series 或 DataFrame")

    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"输入缺少特征列: {missing}")
    return frame[feature_columns].apply(pd.to_numeric, errors="raise")


def predict_dataframe(sample, model_name: str) -> pd.DataFrame:
    """补上聚类特征后，按训练时的特征顺序返回每行的预测类别和概率。

    用户只需提供 30 个原始特征；第 31 个聚类特征由训练时保存的
    K-means 聚类器自动计算，避免要求用户手工填写簇号。
    """

    metadata = load_metadata()
    columns = metadata["feature_columns"]
    cluster_feature = metadata.get("cluster_feature", CLUSTER_FEATURE)
    # 输入校验只针对原始特征，聚类特征由代码生成。
    base_columns = [column for column in columns if column != cluster_feature]
    base_frame = _to_feature_frame(sample, base_columns)

    if not CLUSTER_FILE.exists() or not CLUSTER_SCALER_FILE.exists():
        raise FileNotFoundError("聚类器文件不存在，请先运行 `python -m src.train`")
    cluster_scaler = joblib.load(CLUSTER_SCALER_FILE)
    cluster_model = joblib.load(CLUSTER_FILE)
    frame = attach_cluster_feature(base_frame, cluster_scaler, cluster_model)
    frame = frame[columns]

    model = load_model(model_name)
    predictions = model.predict(frame).astype(int)
    probabilities = model.predict_proba(frame)
    class_to_index = {int(label): index for index, label in enumerate(model.classes_)}
    malignant_probability = probabilities[:, class_to_index[1]]

    result = pd.DataFrame(
        {
            "prediction": predictions,
            "prediction_label": [LABEL_NAMES[int(value)] for value in predictions],
            "malignant_probability": malignant_probability,
        },
        index=frame.index,
    )
    return result


def predict_one(sample, model_name: str) -> dict:
    """预测单个样本并返回普通字典。"""

    result = predict_dataframe(sample, model_name).iloc[0]
    return {
        "prediction": int(result["prediction"]),
        "prediction_label": str(result["prediction_label"]),
        "malignant_probability": float(result["malignant_probability"]),
    }

