"""两阶段串联训练：先生成 K-means 聚类特征，再训练逻辑回归和随机森林。

保存分类器、聚类器及其标准化器，供 predict.py 复现同样的特征构造流程。
"""

from __future__ import annotations

import json

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .clustering import attach_cluster_feature, fit_cluster_feature
from .config import (
    CLUSTER_FILE,
    CLUSTER_FEATURE,
    CLUSTER_SCALER_FILE,
    LABEL_NAMES,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_FILES,
    PREDICTIONS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
)
from .data import feature_columns, load_dataset, split_dataset
from .evaluate import evaluate_models, prediction_table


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
    """两阶段训练：先拟合聚类器生成第 31 个特征，再训练两个分类器。

    K-means 只在训练集上 fit；测试集只用 transform 贴簇号，避免数据泄漏。
    """

    X_train, X_test, y_train, y_test = split_dataset(frame)

    cluster_scaler, cluster_model = fit_cluster_feature(X_train)
    X_train = attach_cluster_feature(X_train, cluster_scaler, cluster_model)
    X_test = attach_cluster_feature(X_test, cluster_scaler, cluster_model)

    models = build_models()
    for model in models.values():
        model.fit(X_train, y_train)
    metrics = evaluate_models(models, X_test, y_test)
    return models, metrics, cluster_scaler, cluster_model, X_test, y_test


def save_models(
    models: dict[str, object],
    columns: list[str],
    cluster_scaler,
    cluster_model,
) -> None:
    """保存分类器、聚类器、特征顺序和标签说明。"""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, MODEL_FILES[name])
    joblib.dump(cluster_scaler, CLUSTER_SCALER_FILE)
    joblib.dump(cluster_model, CLUSTER_FILE)

    metadata = {
        "feature_columns": columns,
        "cluster_feature": CLUSTER_FEATURE,
        "target_column": "diagnosis",
        "label_names": {str(key): value for key, value in LABEL_NAMES.items()},
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    frame = load_dataset()
    models, metrics, cluster_scaler, cluster_model, X_test, y_test = train_models(frame)
    columns = [*feature_columns(frame), CLUSTER_FEATURE]
    save_models(models, columns, cluster_scaler, cluster_model)
    metrics.to_csv(METRICS_PATH, encoding="utf-8-sig")
    prediction_table(models, X_test, y_test).to_csv(
        PREDICTIONS_PATH, encoding="utf-8-sig", index=False
    )

    print("模型训练完成")
    print(f"分类特征数: {len(columns)}（30 原始特征 + 1 聚类特征 {CLUSTER_FEATURE}）")
    print(metrics.round(4).to_string())
    print(f"模型文件已保存到: {MODELS_DIR}")
    print(f"测试集预测明细已保存到: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()

