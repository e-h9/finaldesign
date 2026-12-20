"""训练脚本：同时产出「K-means 串联方案」与「不使用 K-means 的基线方案」。

- 串联方案：先生成 K-means 聚类特征，再训练逻辑回归和随机森林，并保存分类器与
  聚类器供 predict.py 复现同样的特征构造流程。
- 基线方案：仅用 30 个原始特征训练同样的两个分类器，只保存评估指标与逐样本预测，
  供网页的基线对比页展示。两种方案共用同一份数据划分，保证对比公平。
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
    BASELINE_METRICS_PATH,
    BASELINE_PREDICTIONS_PATH,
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


def train_models(frame, split=None):
    """两阶段训练：先拟合聚类器生成第 31 个特征，再训练两个分类器。

    K-means 只在训练集上 fit；测试集只用 transform 贴簇号，避免数据泄漏。
    ``split`` 可传入与外部方案共用的数据划分，保证两种实验对比公平。
    """

    if split is None:
        split = split_dataset(frame)
    X_train, X_test, y_train, y_test = split

    cluster_scaler, cluster_model = fit_cluster_feature(X_train)
    X_train = attach_cluster_feature(X_train, cluster_scaler, cluster_model)
    X_test = attach_cluster_feature(X_test, cluster_scaler, cluster_model)

    models = build_models()
    for model in models.values():
        model.fit(X_train, y_train)
    metrics = evaluate_models(models, X_test, y_test)
    return models, metrics, cluster_scaler, cluster_model, X_test, y_test


def train_baseline_models(frame, split=None):
    """基线训练：不使用 K-means，仅用 30 个原始特征训练两个分类器。

    与串联方案共用同一份划分和同一组模型参数，唯一变量是是否加入聚类特征。
    """

    if split is None:
        split = split_dataset(frame)
    X_train, X_test, y_train, y_test = split

    models = build_models()
    for model in models.values():
        model.fit(X_train, y_train)
    metrics = evaluate_models(models, X_test, y_test)
    return models, metrics, X_test, y_test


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
    split = split_dataset(frame)

    # 方案一：K-means 聚类特征 + 原始特征（正式预测使用的模型）。
    models, metrics, cluster_scaler, cluster_model, X_test, y_test = train_models(
        frame, split
    )
    columns = [*feature_columns(frame), CLUSTER_FEATURE]
    save_models(models, columns, cluster_scaler, cluster_model)
    metrics.to_csv(METRICS_PATH, encoding="utf-8-sig")
    prediction_table(models, X_test, y_test).to_csv(
        PREDICTIONS_PATH, encoding="utf-8-sig", index=False
    )

    # 方案二：不使用 K-means 的基线，仅保存指标与预测明细用于网页对比。
    baseline_models, baseline_metrics, baseline_X_test, baseline_y_test = (
        train_baseline_models(frame, split)
    )
    baseline_metrics.to_csv(BASELINE_METRICS_PATH, encoding="utf-8-sig")
    prediction_table(baseline_models, baseline_X_test, baseline_y_test).to_csv(
        BASELINE_PREDICTIONS_PATH, encoding="utf-8-sig", index=False
    )

    print("模型训练完成")
    print(f"分类特征数: {len(columns)}（30 原始特征 + 1 聚类特征 {CLUSTER_FEATURE}）")
    print("[串联方案] 含 K-means 聚类特征")
    print(metrics.round(4).to_string())
    print("[基线方案] 不使用 K-means，仅 30 个原始特征")
    print(baseline_metrics.round(4).to_string())
    print(f"模型文件与评估结果已保存到: {MODELS_DIR}")
    print(f"测试集预测明细已保存到: {PREDICTIONS_PATH} / {BASELINE_PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()

