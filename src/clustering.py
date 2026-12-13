"""K-means 无监督聚类探索和异常候选分析。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE, TARGET_COLUMN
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

