"""Streamlit 交互页面。运行方式：streamlit run app.py"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.clustering import run_kmeans_exploration
from src.config import DATA_PATH, LABEL_NAMES, METRICS_PATH, TARGET_COLUMN
from src.data import feature_columns, load_dataset
from src.predict import predict_dataframe


st.set_page_config(
    page_title="乳腺肿瘤预测系统",
    page_icon="🩺",
    layout="wide",
)


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_dataset()


@st.cache_resource
def get_clustering_result(frame: pd.DataFrame):
    return run_kmeans_exploration(frame)


def show_clustering_tab(frame: pd.DataFrame) -> None:
    st.subheader("K-means 无监督探索")
    st.caption(
        "聚类只使用 30 个标准化特征，diagnosis 不参与拟合。本页对全量数据做探索分析；"
        "真正进入分类模型的第 31 个聚类特征，由训练阶段仅在训练集上拟合的 K-means 生成。"
    )

    result = get_clustering_result(frame)
    best_k, best_score = max(result.silhouette_by_k.items(), key=lambda item: item[1])
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("主聚类簇数", "2")
    metric_b.metric("最佳轮廓系数对应 k", str(best_k))
    metric_c.metric("对应轮廓系数", f"{best_score:.3f}")

    st.markdown("**k 值探索**")
    silhouette_frame = pd.DataFrame(
        {
            "k": list(result.silhouette_by_k),
            "silhouette_score": list(result.silhouette_by_k.values()),
        }
    ).set_index("k")
    st.bar_chart(silhouette_frame)

    st.markdown("**两个聚类簇的标签构成**")
    summary = result.cluster_summary.copy()
    summary["malignant_rate"] = summary["malignant_rate"].map(lambda value: f"{value:.1%}")
    summary["mean_center_distance"] = summary["mean_center_distance"].map(
        lambda value: f"{value:.2f}"
    )
    st.dataframe(summary, use_container_width=True)

    st.markdown("**距离簇中心较远的异常候选**")
    st.caption("中心距离较大只表示样本在特征空间中较偏离，不等于医学异常或诊断结论。")
    display_columns = ["sample_index", "cluster", "center_distance", TARGET_COLUMN]
    outliers = result.outliers[display_columns].copy()
    outliers[TARGET_COLUMN] = outliers[TARGET_COLUMN].map(LABEL_NAMES)
    st.dataframe(outliers, use_container_width=True)


def show_prediction_tab(frame: pd.DataFrame) -> None:
    st.subheader("乳腺肿瘤分类预测")
    st.caption("课程设计演示用途。模型输出不能替代医学诊断。")

    model_name = st.selectbox(
        "选择分类模型",
        options=["logistic_regression", "random_forest"],
        format_func=lambda value: {
            "logistic_regression": "逻辑回归",
            "random_forest": "随机森林",
        }[value],
    )
    input_mode = st.radio("输入方式", ["选择数据集样本", "上传 CSV"], horizontal=True)

    if input_mode == "选择数据集样本":
        index = st.number_input("样本行号", min_value=0, max_value=len(frame) - 1, value=0)
        initial = frame.loc[[int(index)], feature_columns(frame)].copy()
        edited = st.data_editor(initial, use_container_width=True, hide_index=True)
    else:
        uploaded = st.file_uploader("上传只包含 30 个特征列的 CSV", type=["csv"])
        if uploaded is None:
            st.info("请上传 CSV 文件，列名需要与 data/breast_cancer.csv 的特征列一致。")
            return
        edited = pd.read_csv(uploaded)
        st.dataframe(edited.head(), use_container_width=True)

    if st.button("开始预测", type="primary"):
        try:
            results = predict_dataframe(edited, model_name)
        except (FileNotFoundError, ValueError, TypeError) as error:
            st.error(str(error))
            return

        show = results.copy()
        show["malignant_probability"] = show["malignant_probability"].map(
            lambda value: f"{value:.1%}"
        )
        st.dataframe(show, use_container_width=True)
        if len(results) == 1:
            prediction = results.iloc[0]
            if int(prediction["prediction"]) == 1:
                st.warning(
                    f"预测结果：{prediction['prediction_label']}，恶性概率 "
                    f"{prediction['malignant_probability']:.1%}"
                )
            else:
                st.success(
                    f"预测结果：{prediction['prediction_label']}，恶性概率 "
                    f"{prediction['malignant_probability']:.1%}"
                )


def show_evaluation_tab() -> None:
    st.subheader("分类模型评估")
    if not METRICS_PATH.exists():
        st.info("尚未找到评估结果，请先运行 `python -m src.train`。")
        return

    metrics = pd.read_csv(METRICS_PATH, index_col="model")
    st.dataframe(metrics.style.format(precision=3), use_container_width=True)
    st.caption("recall 表示恶性样本召回率，specificity 表示良性样本特异度。")


def main() -> None:
    st.title("乳腺肿瘤预测系统")
    st.write(
        "两阶段管线：先用 K-means 生成聚类特征，再把它和原始特征一起送入"
        "逻辑回归与随机森林做良恶性分类。"
    )

    if not DATA_PATH.exists():
        st.error("找不到数据集，请先运行 `python -m src.data --export`。")
        return

    frame = get_dataset()
    tabs = st.tabs(["聚类探索", "肿瘤预测", "模型评估"])
    with tabs[0]:
        show_clustering_tab(frame)
    with tabs[1]:
        show_prediction_tab(frame)
    with tabs[2]:
        show_evaluation_tab()


if __name__ == "__main__":
    main()

