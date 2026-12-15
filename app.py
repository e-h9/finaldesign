"""Streamlit 交互页面。运行方式：streamlit run app.py"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_curve

from src.clustering import run_kmeans_exploration
from src.config import (
    DATA_PATH,
    LABEL_NAMES,
    METRICS_PATH,
    PREDICTIONS_PATH,
    TARGET_COLUMN,
)
from src.data import feature_columns, load_dataset
from src.predict import predict_dataframe

# 两模型在全部对比图中的固定配色：逻辑回归蓝、随机森林青。
MODEL_COLORS = {
    "逻辑回归": "#2E86AB",
    "随机森林": "#17A398",
}
MODEL_LABELS = {
    "logistic_regression": "逻辑回归",
    "random_forest": "随机森林",
}
METRIC_LABELS = {
    "accuracy": "准确率",
    "precision": "精确率",
    "recall": "召回率",
    "specificity": "特异度",
    "f1": "F1",
    "roc_auc": "AUC",
}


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


def build_silhouette_chart(silhouette_by_k: dict[int, float]) -> alt.Chart:
    """k 值探索柱状图；横轴为离散的 k，标签强制横排。"""

    frame = pd.DataFrame(
        {
            "k": [str(k) for k in silhouette_by_k],
            "轮廓系数": list(silhouette_by_k.values()),
        }
    )
    order = [str(k) for k in silhouette_by_k]
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "k:N",
                sort=order,
                title="聚类数 k",
                axis=alt.Axis(labelAngle=0, labelFontSize=12),
            ),
            y=alt.Y("轮廓系数:Q", title="轮廓系数"),
            tooltip=[
                alt.Tooltip("k:N", title="聚类数 k"),
                alt.Tooltip("轮廓系数:Q", format=".3f"),
            ],
        )
        .properties(height=240)
    )


def show_clustering_tab(frame: pd.DataFrame) -> None:
    st.subheader("K-means 无监督探索")
    st.caption(
        "一句话读懂本页：K-means 不看诊断答案，只按细胞核特征的相似度自动分组；"
        "分完后再把答案拿出来核对，看这些分组和良恶性对不对得上。"
        "本页是数据探索展示；真正进入分类模型的第 31 个聚类特征，"
        "由训练阶段仅在训练集上拟合的 K-means 生成。"
    )

    result = get_clustering_result(frame)
    best_k, best_score = max(result.silhouette_by_k.items(), key=lambda item: item[1])
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("主聚类簇数", "2")
    metric_b.metric("最佳轮廓系数对应 k", str(best_k))
    metric_c.metric("对应轮廓系数", f"{best_score:.3f}")
    st.caption(
        f"这三个数字的意思：程序最终把样本分成 2 堆；"
        f"它试过分成 2~6 堆，其中分 {best_k} 堆时得分最高（{best_score:.3f}），所以主分析采用 2 堆。"
    )

    st.markdown("**k 值探索 —— 分成几堆最合适**")
    st.altair_chart(build_silhouette_chart(result.silhouette_by_k), use_container_width=True)
    st.caption(
        "横轴是「分成几堆」，纵轴是评分（轮廓系数）。柱子越高，说明这种分法越合理："
        "同一堆内部越紧密、不同堆之间越分明。这里 k=2 明显最高，且分得越多越乱。"
    )

    st.markdown("**两个聚类簇的标签构成 —— 算法分的堆 vs 真实答案**")
    summary = result.cluster_summary.copy()
    summary["malignant_rate"] = summary["malignant_rate"].map(lambda value: f"{value:.1%}")
    summary["mean_center_distance"] = summary["mean_center_distance"].map(
        lambda value: f"{value:.2f}"
    )
    st.dataframe(summary, use_container_width=True)
    st.caption(
        "这是本页最关键的一张表：簇 0 里 92.6% 是恶性，簇 1 里只有 9.7% 是恶性。"
        "K-means 全程没看答案，光靠细胞核「长得像不像」就把良恶性基本分开了。"
        "「平均中心距离」指该堆样本平均离中心多远，越小表示抱得越紧。"
    )

    st.markdown("**距离簇中心较远的异常候选**")
    st.caption(
        "列出离自己那堆中心最远的 10 个样本，即「长得跟大家不太像」的样本；"
        "这只是特征空间上的偏离，不等于医学异常或诊断结论。"
        "例如 152 号样本距离最远（18.5），真实答案却是良性，说明它的细胞核形态长得像恶性。"
    )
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


def _color_scale():
    """按模型中文名映射到固定配色，保证三张图颜色一致。"""

    return alt.Scale(
        domain=list(MODEL_COLORS),
        range=list(MODEL_COLORS.values()),
    )


def build_roc_chart(predictions: pd.DataFrame, metrics: pd.DataFrame) -> alt.LayerChart:
    """同一坐标系突出对比两个模型的 ROC 曲线。

    曲线加粗、填充曲线下面积（即 AUC 的直观含义），并在图内直接标注各模型 AUC。
    """

    curves = []
    for name, label in MODEL_LABELS.items():
        probability = predictions[f"{name}_probability"]
        fpr, tpr, _ = roc_curve(predictions["y_true"], probability)
        curves.append(
            pd.DataFrame({"假阳性率": fpr, "真阳性率": tpr, "模型": label})
        )
    roc_frame = pd.concat(curves, ignore_index=True)

    base = alt.Chart(roc_frame).encode(
        x=alt.X("假阳性率:Q", scale=alt.Scale(domain=[0, 1]), title="假阳性率 FPR"),
        y=alt.Y("真阳性率:Q", scale=alt.Scale(domain=[0, 1]), title="真阳性率 TPR"),
        color=alt.Color("模型:N", scale=_color_scale(), title="模型"),
    )

    # 填充曲线下面积：面积越大即 AUC 越高，比单独一条线更直观。
    areas = base.mark_area(opacity=0.14)
    lines = base.mark_line(strokeWidth=3.5).encode(
        tooltip=[
            alt.Tooltip("模型:N"),
            alt.Tooltip("假阳性率:Q", format=".3f"),
            alt.Tooltip("真阳性率:Q", format=".3f"),
        ]
    )

    diagonal = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(strokeDash=[5, 4], color="#9AA0A6")
        .encode(x=alt.X("x:Q"), y=alt.Y("y:Q"))
    )

    # 图内右下空白处标注各模型 AUC，颜色与曲线对应。
    auc_rows = [
        {
            "x": 0.60,
            "y": 0.34 - index * 0.11,
            "模型": MODEL_LABELS[name],
            "文本": f"{MODEL_LABELS[name]}  AUC = {metrics.loc[name, 'roc_auc']:.4f}",
        }
        for index, name in enumerate(MODEL_LABELS)
        if name in metrics.index
    ]
    auc_labels = (
        alt.Chart(pd.DataFrame(auc_rows))
        .mark_text(align="left", dx=6, fontSize=13, fontWeight="bold")
        .encode(
            x=alt.X("x:Q"),
            y=alt.Y("y:Q"),
            text=alt.Text("文本:N"),
            color=alt.Color("模型:N", scale=_color_scale(), legend=None),
        )
    )

    return (diagonal + areas + lines + auc_labels).properties(
        title="两模型 ROC 曲线对比（越靠左上越好，阴影为曲线下面积）",
        width="container",
        height=430,
    )


def build_metric_dot_chart(metrics: pd.DataFrame) -> alt.LayerChart:
    """六项指标分组点图：纵轴从 0.92 起放大差距，点不受基线限制故不会消失。"""

    plot_metrics = list(METRIC_LABELS)
    long = (
        metrics.reset_index()
        .melt(id_vars="model", value_vars=plot_metrics, var_name="指标", value_name="得分")
        .assign(
            指标=lambda frame: frame["指标"].map(METRIC_LABELS),
            模型=lambda frame: frame["model"].map(MODEL_LABELS),
        )
    )
    order = list(METRIC_LABELS.values())
    # 用点代替柱状图：柱状图必须从 0 起画，抬高纵轴起点会把柱身裁掉、只剩数值标签；
    # 点图不受基线约束，纵轴可安全从 0.92 起放大差距。
    base = alt.Chart(long).encode(
        x=alt.X(
            "指标:N",
            sort=order,
            title=None,
            axis=alt.Axis(labelAngle=0, labelFontSize=12),
        ),
        y=alt.Y("得分:Q", scale=alt.Scale(domain=[0.92, 1.005]), title="得分"),
        xOffset="模型:N",
        color=alt.Color("模型:N", scale=_color_scale(), title="模型"),
    )
    points = base.mark_circle(filled=True, size=110).encode(
        tooltip=[
            alt.Tooltip("模型:N"),
            alt.Tooltip("指标:N"),
            alt.Tooltip("得分:Q", format=".4f"),
        ]
    )
    # 点上方标注具体数值。
    value_labels = base.mark_text(
        align="center", dy=-12, fontSize=11, fontWeight="bold"
    ).encode(text=alt.Text("得分:Q", format=".3f"))
    return (points + value_labels).properties(
        title="六项指标逐项对比（纵轴从 0.92 起，放大差距）",
        width="container",
        height=360,
    )


def build_confusion_chart(row: pd.Series, title: str) -> alt.LayerChart:
    """单个模型的混淆矩阵热力图，含格内数值标注。"""

    cells = pd.DataFrame(
        {
            "真实": ["良性", "良性", "恶性", "恶性"],
            "预测": ["良性", "恶性", "良性", "恶性"],
            "数量": [
                int(row["true_negative"]),
                int(row["false_positive"]),
                int(row["false_negative"]),
                int(row["true_positive"]),
            ],
        }
    )
    base = alt.Chart(cells).encode(
        x=alt.X(
            "预测:N",
            sort=["良性", "恶性"],
            title="预测类别",
            axis=alt.Axis(labelAngle=0, labelFontSize=12, titleFontSize=12),
        ),
        y=alt.Y(
            "真实:N",
            sort=["恶性", "良性"],
            title="真实类别",
            axis=alt.Axis(
                labelAngle=0,
                labelFontSize=12,
                titleFontSize=12,
                titleAngle=0,
                titleAlign="left",
                titleY=-18,
                titleX=-48,
            ),
        ),
    )
    heat = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color(
            "数量:Q",
            scale=alt.Scale(scheme="blues", domain=[0, 80]),
            title="样本数",
            legend=alt.Legend(titleOrient="top", orient="right", titleFontSize=12),
        )
    )
    labels = base.mark_text(fontSize=18, fontWeight="bold").encode(
        text=alt.Text("数量:Q"),
        color=alt.condition(
            alt.datum.数量 > 40, alt.value("white"), alt.value("#222222")
        ),
    )
    return (heat + labels).properties(title=title, width=260, height=220)


def show_evaluation_tab() -> None:
    st.subheader("分类模型评估")
    if not METRICS_PATH.exists():
        st.info("尚未找到评估结果，请先运行 `python -m src.train`。")
        return

    metrics = pd.read_csv(METRICS_PATH, index_col="model")

    st.markdown("#### ★ 两模型 ROC 曲线对比（核心）")
    st.caption("两个模型画在同一张图里：曲线越靠左上角越好，阴影面积即 AUC。")
    if PREDICTIONS_PATH.exists():
        predictions = pd.read_csv(PREDICTIONS_PATH)
        st.altair_chart(
            build_roc_chart(predictions, metrics), use_container_width=True
        )
    else:
        st.info("尚未找到逐样本预测数据，请重新运行 `python -m src.train`。")

    st.markdown("#### 六项指标逐项对比")
    st.caption("各指标得分都在 0.92 以上，纵轴从 0.92 起放大差距；每个点代表一个模型的得分，两模型横向错开排列，具体数值见点旁标签。")
    st.altair_chart(build_metric_dot_chart(metrics), use_container_width=True)

    st.markdown("#### 指标明细表")
    st.dataframe(metrics.style.format(precision=3), use_container_width=True)
    st.caption("recall 表示恶性样本召回率，specificity 表示良性样本特异度。")

    st.markdown("#### 混淆矩阵")
    st.caption("关注右下角漏诊（真实恶性却预测良性）与右上角误诊（真实良性却预测恶性）。")
    if all(name in metrics.index for name in MODEL_LABELS):
        col_a, col_b = st.columns(2)
        with col_a:
            st.altair_chart(
                build_confusion_chart(metrics.loc["logistic_regression"], "逻辑回归"),
                use_container_width=True,
            )
        with col_b:
            st.altair_chart(
                build_confusion_chart(metrics.loc["random_forest"], "随机森林"),
                use_container_width=True,
            )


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

