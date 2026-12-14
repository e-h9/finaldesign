"""监督分类模型评估。"""

from __future__ import annotations

from typing import Mapping

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(model, X_test, y_test) -> dict:
    """计算以恶性样本为正类的分类指标。"""

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def evaluate_models(models: Mapping[str, object], X_test, y_test) -> pd.DataFrame:
    """批量评估模型，返回适合保存和展示的表格。"""

    rows = []
    for name, model in models.items():
        rows.append({"model": name, **evaluate_classifier(model, X_test, y_test)})
    return pd.DataFrame(rows).set_index("model")


def prediction_table(models: Mapping[str, object], X_test, y_test) -> pd.DataFrame:
    """返回测试集逐样本的真实标签、各模型恶性概率与预测类别。

    供评估页绘制 ROC 曲线使用；概率列命名与模型名一致，便于前端扩展。
    """

    frame = pd.DataFrame({"y_true": y_test.to_numpy()})
    for name, model in models.items():
        frame[f"{name}_probability"] = model.predict_proba(X_test)[:, 1]
        frame[f"{name}_prediction"] = model.predict(X_test).astype(int)
    return frame

