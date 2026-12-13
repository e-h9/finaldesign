"""训练逻辑回归和随机森林，并保存可供预测页面加载的模型。"""

from __future__ import annotations

import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    LABEL_NAMES,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_FILES,
    MODELS_DIR,
    RANDOM_STATE,
)
from .data import feature_columns, load_dataset, split_dataset
from .evaluate import evaluate_models


def build_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """创建两个最终分类模型。"""

    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def train_models(frame):
    """训练模型并返回模型、测试集和评估结果。"""

    X_train, X_test, y_train, y_test = split_dataset(frame)
    models = build_models()
    for model in models.values():
        model.fit(X_train, y_train)
    metrics = evaluate_models(models, X_test, y_test)
    return models, metrics, X_test, y_test


def save_models(models: dict[str, object], columns: list[str]) -> None:
    """保存模型、特征顺序和标签说明。"""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, MODEL_FILES[name])

    metadata = {
        "feature_columns": columns,
        "target_column": "diagnosis",
        "label_names": {str(key): value for key, value in LABEL_NAMES.items()},
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    frame = load_dataset()
    models, metrics, _, _ = train_models(frame)
    save_models(models, feature_columns(frame))
    metrics.to_csv(METRICS_PATH, encoding="utf-8-sig")

    print("模型训练完成")
    print(metrics.round(4).to_string())
    print(f"模型文件已保存到: {MODELS_DIR}")


if __name__ == "__main__":
    main()

