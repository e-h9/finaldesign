"""K-means 聚类：既为分类生成聚类特征，也提供无监督探索分析。

- fit_cluster_feature / attach_cluster_feature：为训练与预测生成第 31 个特征
  cluster_label（串联管线的第一阶段）。
- run_kmeans_exploration：对全量数据做轮廓系数、簇构成和异常候选分析，
  仅用于网页可视化，不参与分类。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import CLUSTER_FEATURE, N_CLUSTERS, RANDOM_STATE, TARGET_COLUMN
from .data import feature_columns, prepare_features_target


@dataclass
class ClusteringResult:
    """聚类探索的全部结果。"""

    scaler: StandardScaler
    model: KMeans
    labels: np.ndarray
    scaled_features: np.ndarray
    silhouette_by_k: dict[int, float]
    cluster_summary: pd.DataFrame
    outliers: pd.DataFrame


def fit_cluster_feature(
    X_train: pd.DataFrame,
    n_clusters: int = N_CLUSTERS,
    random_state: int = RANDOM_STATE,
) -> tuple[StandardScaler, KMeans]:
    """只在训练集上拟合标准化器和 K-means，返回供训练/预测共用的对象。

    测试集和新样本必须复用这两个对象做 transform，不能重新 fit，
    否则会造成数据泄漏并且聚类编号不一致。
    """

    scaler = StandardScaler()
    scaled = scaler.fit_transform(X_train)
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    model.fit(scaled)
    return scaler, model


def attach_cluster_feature(
    X: pd.DataFrame,
    scaler: StandardScaler,
    model: KMeans,
) -> pd.DataFrame:
    """用已拟合的聚类器给任意数据追加一列聚类标签。"""

    scaled = scaler.transform(X)
    labels = model.predict(scaled)
    augmented = X.copy()
    augmented[CLUSTER_FEATURE] = labels
    return augmented


def _silhouette_scores(
    scaled_features: np.ndarray,
    k_values: Iterable[int],
    random_state: int,
) -> dict[int, float]:
    scores: dict[int, float] = {}
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = model.fit_predict(scaled_features)
        scores[int(k)] = float(silhouette_score(scaled_features, labels))
    return scores


def run_kmeans_exploration(
    frame: pd.DataFrame,
    primary_k: int = 2,
    k_values: Iterable[int] = range(2, 7),
    anomaly_count: int = 10,
    random_state: int = RANDOM_STATE,
) -> ClusteringResult:
    """在标准化后的全部特征上运行 K-means。

    diagnosis 只在聚类完成后用于统计每个簇的标签构成，不参与聚类拟合。
    """

    X, _ = prepare_features_target(frame)
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(X)

    scores = _silhouette_scores(scaled_features, k_values, random_state)
    model = KMeans(n_clusters=primary_k, random_state=random_state, n_init=20)
    labels = model.fit_predict(scaled_features)

    analyzed = frame.copy()
    analyzed["cluster"] = labels
    distances = model.transform(scaled_features)[np.arange(len(labels)), labels]
    analyzed["center_distance"] = distances

    cluster_summary = (
        analyzed.groupby("cluster", as_index=False)
        .agg(
            sample_count=(TARGET_COLUMN, "size"),
            malignant_count=(TARGET_COLUMN, "sum"),
            malignant_rate=(TARGET_COLUMN, "mean"),
            mean_center_distance=("center_distance", "mean"),
        )
        .sort_values("cluster")
    )

    outlier_columns = ["cluster", "center_distance", TARGET_COLUMN, *feature_columns(frame)]
    outliers = (
        analyzed[outlier_columns]
        .sort_values("center_distance", ascending=False)
        .head(anomaly_count)
        .reset_index(names="sample_index")
    )

    return ClusteringResult(
        scaler=scaler,
        model=model,
        labels=labels,
        scaled_features=scaled_features,
        silhouette_by_k=scores,
        cluster_summary=cluster_summary,
        outliers=outliers,
    )

