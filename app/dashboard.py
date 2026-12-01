import json

import numpy as np
import pandas as pd
import streamlit as st

import plotly.express as px
import plotly.graph_objects as go

from app.styles import research_notice

from app.research_data import (
    METRICS_ROOT,
    FIGURE_ROOT,
    load_internal_metrics,
    load_external_metrics,
    load_matched_metrics,
    load_confusion_matrix,
    load_roc_curves,
    load_statistical_results,
    load_application_benchmark,
    load_explainability_results
)

from src.model_registry import DEFAULT_MODEL


METRIC_NAMES = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "macro_f1": "Macro F1-score",
    "weighted_f1": "Weighted F1-score",
    "macro_roc_auc": "Macro ROC-AUC"
}

TEAL = "#0D9488"
NAVY = "#123E51"
BLUE = "#3978A5"
ORANGE = "#ED873B"


# --------------------------------------------------
# 1. Common dashboard utilities
# --------------------------------------------------

def show_metrics_table(df, metrics):

    columns = [
        "model", "images"
    ] + metrics

    table = df[columns].copy()

    for metric in metrics:

        table[metric] = table[metric] * 100

    table = table.rename(columns={
        "model": "Model",
        "images": "Images",
        **{
            metric: METRIC_NAMES[metric] + " (%)"
            for metric in metrics
        }
    })

    st.dataframe(
        table.round(2),
        hide_index=True,
        width="stretch"
    )


def show_model_selector(df, key):

    names = dict(
        zip(df["experiment"], df["model"])
    )

    experiments = list(names)

    return st.selectbox(
        "Select model",
        options=experiments,
        format_func=lambda value: names[value],
        index=(
            experiments.index(DEFAULT_MODEL)
            if DEFAULT_MODEL in experiments
            else 0
        ),
        key=key
    )


# --------------------------------------------------
# 2. Interactive confusion matrices
# --------------------------------------------------

def show_confusion_matrix(experiment, cohort):

    matrix, reference_names, predicted_names = (
        load_confusion_matrix(
            experiment,
            cohort
        )
    )

    row_totals = matrix.sum(
        axis=1,
        keepdims=True
    )

    percentages = np.divide(
        matrix * 100.0,
        row_totals,
        out=np.zeros_like(
            matrix,
            dtype=float
        ),
        where=row_totals != 0
    )

    annotations = [
        [
            f"{int(matrix[i, j])}<br>"
            f"({percentages[i, j]:.1f}%)"
            for j in range(matrix.shape[1])
        ]
        for i in range(matrix.shape[0])
    ]

    figure = go.Figure(
        data=go.Heatmap(
            z=percentages,
            x=predicted_names,
            y=reference_names,
            text=annotations,
            texttemplate="%{text}",
            textfont=dict(size=11),
            colorscale="Blues",
            zmin=0,
            zmax=100,
            customdata=matrix,
            colorbar=dict(
                title="Row %"
            ),
            hovertemplate=(
                "Reference: %{y}<br>"
                "Prediction: %{x}<br>"
                "Images: %{customdata}<br>"
                "Row percentage: %{z:.2f}%"
                "<extra></extra>"
            )
        )
    )

    figure.update_layout(
        title=f"{cohort} confusion matrix",
        xaxis_title="Predicted class",
        yaxis_title="Reference class",
        height=(
            600 if cohort == "Internal"
            else 440
        ),
        margin=dict(
            l=20, r=20, t=60, b=30
        )
    )

    figure.update_yaxes(
        autorange="reversed"
    )

    st.plotly_chart(
        figure,
        width="stretch"
    )

    st.caption(
        "Each cell shows the image count and "
        "percentage within its reference class."
    )


# --------------------------------------------------
# 3. Internal ROC curves
# --------------------------------------------------

def show_roc_chart(experiment):

    roc_df = load_roc_curves(
        experiment
    )

    figure = px.line(
        roc_df,
        x="fpr",
        y="tpr",
        color="class_name",
        title="Internal one-vs-rest ROC curves",
        labels={
            "fpr": "False positive rate",
            "tpr": "True positive rate",
            "class_name": "Disease category"
        }
    )

    figure.add_shape(
        type="line",
        x0=0, y0=0,
        x1=1, y1=1,
        line=dict(
            color="gray",
            dash="dash"
        )
    )

    figure.update_layout(
        height=520,
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.02])
    )

    st.plotly_chart(
        figure,
        width="stretch"
    )


# --------------------------------------------------
# 4. Model comparison page
# --------------------------------------------------

def show_model_comparison():

    st.title("Model Comparison")

    st.write(
        "Compare the seven trained architectures "
        "using verified experimental predictions."
    )

    research_notice()

    internal = load_internal_metrics()

    external = load_external_metrics()

    cohort = st.radio(
        "Evaluation cohort",
        ["Internal", "External"],
        horizontal=True,
        key="comparison_cohort"
    )

    if cohort == "Internal":

        df = internal

        st.caption(
            "655 held-out internal test images, "
            "nine reference and predicted classes."
        )

    else:

        df = external

        st.caption(
            "4,615 external primary images, four "
            "reference classes and nine predicted classes."
        )

    metric = st.selectbox(
        "Performance metric",
        options=list(METRIC_NAMES),
        format_func=lambda key: METRIC_NAMES[key],
        key="comparison_metric"
    )

    best = df.loc[
        df[metric].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Evaluated models",
        len(df)
    )

    col2.metric(
        "Highest observed score",
        f"{best[metric]:.2%}"
    )

    col3.metric(
        "Highest-scoring model",
        best["model"]
    )

    st.caption(
        "Highest observed score does not establish "
        "statistically significant superiority."
    )

    plot_df = df.copy()

    plot_df["score"] = (
        plot_df[metric] * 100
    )

    plot_df = plot_df.sort_values(
        "score",
        ascending=True
    )

    figure = px.bar(
        plot_df,
        x="score",
        y="model",
        orientation="h",
        text="score",
        color="experiment",
        color_discrete_map={
            DEFAULT_MODEL: TEAL
        },
        color_discrete_sequence=[BLUE]
    )

    figure.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False
    )

    figure.update_layout(
        height=430,
        showlegend=False,
        xaxis_title=METRIC_NAMES[metric] + " (%)",
        yaxis_title=None,
        xaxis=dict(range=[0, 110])
    )

    st.plotly_chart(
        figure,
        width="stretch"
    )

    st.subheader("Complete performance comparison")

    show_metrics_table(
        df,
        list(METRIC_NAMES)
    )

    st.divider()

    st.subheader("Detailed model evaluation")

    experiment = show_model_selector(
        df,
        key="detailed_model"
    )

    show_confusion_matrix(
        experiment,
        cohort
    )

    if cohort == "Internal":

        show_roc_chart(experiment)

    st.divider()

    st.subheader("Local computational performance")

    benchmark = load_application_benchmark()

    latency_figure = px.bar(
        benchmark.sort_values(
            "mean_inference_ms"
        ),
        x="mean_inference_ms",
        y="model",
        orientation="h",
        text="mean_inference_ms",
        color_discrete_sequence=[TEAL],
        labels={
            "mean_inference_ms":
                "Mean CPU forward-pass latency (ms)",
            "model": "Model"
        }
    )

    latency_figure.update_traces(
        texttemplate="%{text:.2f} ms",
        textposition="outside"
    )

    latency_figure.update_layout(
        height=400,
        margin=dict(r=60)
    )

    st.plotly_chart(
        latency_figure,
        width="stretch"
    )

    st.caption(
        "Measured on the development laptop using "
        "27 sampled images per model. Excludes "
        "preprocessing and initial model loading."
    )

    st.dataframe(
        internal[[
            "model",
            "parameter_count",
            "checkpoint_size_mib"
        ]].round(2),
        hide_index=True,
        width="stretch"
    )


# --------------------------------------------------
# 5. Cross-dataset performance
# --------------------------------------------------

def show_generalization():

    matched = load_matched_metrics()

    metric = st.selectbox(
        "Cross-dataset comparison metric",
        [
            "accuracy",
            "macro_f1",
            "macro_recall",
            "macro_roc_auc"
        ],
        format_func=lambda key: METRIC_NAMES[key],
        key="generalization_metric"
    )

    matched["score"] = matched[metric] * 100

    figure = px.bar(
        matched,
        x="model",
        y="score",
        color="cohort",
        barmode="group",
        text="score",
        color_discrete_map={
            "Internal matched classes": BLUE,
            "External primary cohort": ORANGE
        },
        labels={
            "model": "Model",
            "score": METRIC_NAMES[metric] + " (%)",
            "cohort": "Evaluation cohort"
        }
    )

    figure.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    figure.update_layout(
        height=480,
        yaxis=dict(range=[0, 110]),
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    st.plotly_chart(
        figure,
        width="stretch"
    )

    st.caption(
        "Internal matched cohort: 534 images. "
        "External primary cohort: 4,615 images. "
        "Both use the same four reference categories "
        "while retaining all nine output classes."
    )

    st.warning(
        "All evaluated models demonstrated substantial "
        "external performance degradation."
    )

    with open(
        METRICS_ROOT / "majority_class_baseline.json",
        encoding="utf-8"
    ) as file:

        majority = json.load(file)

    st.metric(
        "External majority-class baseline accuracy",
        f"{majority['accuracy']:.2%}"
    )

    st.write(
        "The majority-class baseline predicts Healthy "
        "for every image. All seven trained models "
        "achieved lower external accuracy than this baseline."
    )


# --------------------------------------------------
# 6. Statistical analysis
# --------------------------------------------------

def show_statistics():

    intervals, paired = (
        load_statistical_results()
    )

    metric = st.selectbox(
        "Bootstrap metric",
        [
            "accuracy",
            "macro_f1",
            "macro_recall"
        ],
        format_func=lambda key: METRIC_NAMES[key],
        key="bootstrap_metric"
    )

    df = intervals.loc[
        intervals["metric"] == metric
    ].copy()

    df["estimate_percent"] = (
        df["point_estimate"] * 100
    )

    df["upper_error"] = (
        df["ci_upper"] - df["point_estimate"]
    ) * 100

    df["lower_error"] = (
        df["point_estimate"] - df["ci_lower"]
    ) * 100

    figure = go.Figure(
        go.Scatter(
            x=df["estimate_percent"],
            y=df["model"],
            mode="markers",
            marker=dict(
                color=TEAL,
                size=10
            ),
            error_x=dict(
                type="data",
                symmetric=False,
                array=df["upper_error"],
                arrayminus=df["lower_error"]
            )
        )
    )

    figure.update_layout(
        title="External 95% confidence intervals",
        xaxis_title=METRIC_NAMES[metric] + " (%)",
        yaxis_title=None,
        height=420
    )

    st.plotly_chart(
        figure,
        width="stretch"
    )

    st.caption(
        "5,000 patient-grouped bootstrap repetitions. "
        "Nominal percentile 95% confidence intervals."
    )

    st.subheader(
        "Paired Standard vs Improved Swin analysis"
    )

    paired_figure = (
        FIGURE_ROOT
        / "fig04_paired_swin_statistical_comparison.png"
    )

    st.image(
        str(paired_figure),
        width="stretch"
    )

    with st.expander("Original paired comparison results"):

        st.dataframe(
            paired,
            hide_index=True,
            width="stretch"
        )

    st.write(
        "The external accuracy improvement and lower "
        "cross-entropy loss favor Improved Swin at the "
        "nominal 95% confidence level. The macro F1 "
        "and macro recall difference intervals include zero."
    )

    st.caption(
        "Intervals describe fixed trained checkpoints. "
        "Training-run variability and multiple-comparison "
        "adjustment are not included."
    )


# --------------------------------------------------
# 7. Distribution shift
# --------------------------------------------------

def show_distribution_shift():

    st.subheader("Image distribution differences")

    st.image(
        str(
            FIGURE_ROOT
            / "fig06_dataset_distribution_shift.png"
        ),
        width="stretch"
    )

    st.caption(
        "Standardized mean differences quantify "
        "descriptive image-property differences between "
        "internal and external cohorts."
    )

    st.subheader("Reference class prevalence")

    st.image(
        str(
            FIGURE_ROOT
            / "fig07_reference_class_prevalence.png"
        ),
        width="stretch"
    )

    st.warning(
        "Image-property and class-prevalence differences "
        "are observed distribution shifts. They do not "
        "establish the causes of performance degradation."
    )


# --------------------------------------------------
# 8. Explainability research
# --------------------------------------------------

def show_explainability_research():

    background, faithfulness = (
        load_explainability_results()
    )

    st.subheader("Background activation analysis")

    st.dataframe(
        background,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Lower background activation does not necessarily "
        "indicate more faithful or clinically correct explanations."
    )

    st.subheader("Deletion-based faithfulness analysis")

    st.dataframe(
        faithfulness,
        hide_index=True,
        width="stretch"
    )

    st.warning(
        "The experiments do not establish consistently "
        "better explanation faithfulness for Improved Swin."
    )


# --------------------------------------------------
# 9. Research dashboard page
# --------------------------------------------------

def show_research_dashboard():

    st.title("Research Performance Dashboard")

    st.write(
        "Verified experimental results, external "
        "generalization and statistical analysis."
    )

    research_notice()

    external = load_external_metrics()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Models", len(external))
    col2.metric("Internal test images", 655)
    col3.metric("External primary images", 4615)
    col4.metric("Bootstrap repetitions", 5000)

    section = st.radio(
        "Research analysis",
        [
            "Generalization",
            "Statistical Analysis",
            "Distribution Shift",
            "Explainability Research"
        ],
        horizontal=True,
        key="research_section"
    )

    if section == "Generalization":

        show_generalization()

    elif section == "Statistical Analysis":

        show_statistics()

    elif section == "Distribution Shift":

        show_distribution_shift()

    elif section == "Explainability Research":

        show_explainability_research()