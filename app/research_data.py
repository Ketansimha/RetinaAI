from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

from src.model_registry import (
    CLASS_MAPPING,
    discover_models
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXTERNAL_ROOT = (
    PROJECT_ROOT
    / "backups/phase10_restored/external_validation"
)

METRICS_ROOT = (
    EXTERNAL_ROOT / "results/performance_metrics"
)

STATS_ROOT = (
    EXTERNAL_ROOT / "results/statistical_analysis"
)

REFERENCE_ROOT = EXTERNAL_ROOT / "internal_reference"

FIGURE_ROOT = EXTERNAL_ROOT / "figures/evaluation"

GRADCAM_ROOT = (
    PROJECT_ROOT
    / "backups/phase9_restored/gradcam"
)

VALIDATION_ROOT = (
    PROJECT_ROOT / "results/application_validation"
)

CLASS_NAMES = [
    name for name, label in sorted(
        CLASS_MAPPING.items(),
        key=lambda item: item[1]
    )
]

LABELS = list(range(9))

PRIMARY_LABELS = [1, 3, 4, 6]


@st.cache_data(show_spinner=False)
def load_internal_predictions(experiment):

    path = (
        REFERENCE_ROOT
        / experiment
        / "test_predictions.csv"
    )

    df = pd.read_csv(path)

    assert len(df) == 655
    assert df["image_path"].is_unique

    probabilities = df[
        [f"probability_{i}" for i in LABELS]
    ].to_numpy()

    assert probabilities.shape == (655, 9)
    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6
    )

    assert np.array_equal(
        df["predicted_label"].to_numpy(),
        probabilities.argmax(axis=1)
    )

    return df


@st.cache_data(show_spinner=False)
def load_internal_metrics():

    registry = discover_models()

    records = []

    for experiment, metadata in registry.items():

        df = load_internal_predictions(experiment)

        y_true = df["label"].to_numpy()

        y_pred = df["predicted_label"].to_numpy()

        y_prob = df[
            [f"probability_{i}" for i in LABELS]
        ].to_numpy()

        records.append({
            "experiment": experiment,
            "model": metadata["display_name"],
            "images": len(df),
            "accuracy": accuracy_score(
                y_true, y_pred
            ),
            "macro_precision": precision_score(
                y_true, y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            ),
            "macro_recall": recall_score(
                y_true, y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            ),
            "macro_f1": f1_score(
                y_true, y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            ),
            "weighted_f1": f1_score(
                y_true, y_pred,
                average="weighted",
                zero_division=0
            ),
            "macro_roc_auc": roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro",
                labels=LABELS
            ),
            "checkpoint_size_mib":
                metadata["size_mib"],
            "parameter_count":
                metadata["parameter_count"]
        })

    result = pd.DataFrame(records)

    assert len(result) == 7

    return result


@st.cache_data(show_spinner=False)
def load_external_metrics():

    df = pd.read_csv(
        METRICS_ROOT
        / "external_primary_model_comparison.csv"
    )

    assert len(df) == 7
    assert df["images"].eq(4615).all()

    return df


@st.cache_data(show_spinner=False)
def load_matched_metrics():

    internal = pd.read_csv(
        METRICS_ROOT
        / "internal_matched_model_comparison.csv"
    )

    external = load_external_metrics()

    internal = internal.assign(
        cohort="Internal matched classes"
    )

    external = external.assign(
        cohort="External primary cohort"
    )

    assert len(internal) == 7
    assert internal["images"].eq(534).all()

    return pd.concat(
        [internal, external],
        ignore_index=True
    )


@st.cache_data(show_spinner=False)
def load_confusion_matrix(experiment, cohort):

    if cohort == "Internal":

        df = load_internal_predictions(
            experiment
        )

        matrix = confusion_matrix(
            df["label"],
            df["predicted_label"],
            labels=LABELS
        )

        assert matrix.shape == (9, 9)
        assert matrix.sum() == 655

        return matrix, CLASS_NAMES, CLASS_NAMES

    path = (
        METRICS_ROOT
        / experiment
        / "external_primary_confusion_matrix.csv"
    )

    matrix = pd.read_csv(
        path,
        index_col=0
    ).to_numpy()

    assert matrix.shape == (4, 9)
    assert matrix.sum() == 4615

    reference_names = [
        CLASS_NAMES[i] for i in PRIMARY_LABELS
    ]

    return matrix, reference_names, CLASS_NAMES


@st.cache_data(show_spinner=False)
def load_roc_curves(experiment):

    df = load_internal_predictions(
        experiment
    )

    records = []

    for label in LABELS:

        binary_labels = (
            df["label"].to_numpy() == label
        ).astype(int)

        probabilities = df[
            f"probability_{label}"
        ].to_numpy()

        fpr, tpr, _ = roc_curve(
            binary_labels,
            probabilities
        )

        auc = roc_auc_score(
            binary_labels,
            probabilities
        )

        for x, y in zip(fpr, tpr):

            records.append({
                "class_name": (
                    f"{CLASS_NAMES[label]} "
                    f"(AUC {auc:.3f})"
                ),
                "fpr": float(x),
                "tpr": float(y)
            })

    return pd.DataFrame(records)


@st.cache_data(show_spinner=False)
def load_statistical_results():

    intervals = pd.read_csv(
        STATS_ROOT
        / "external_bootstrap_confidence_intervals.csv"
    )

    paired = pd.read_csv(
        STATS_ROOT
        / "paired_swin_external_comparison.csv"
    )

    assert len(intervals) == 28
    assert len(paired) == 4

    return intervals, paired


@st.cache_data(show_spinner=False)
def load_application_benchmark():

    return pd.read_csv(
        VALIDATION_ROOT
        / "inference_verification_summary.csv"
    )


@st.cache_data(show_spinner=False)
def load_explainability_results():

    background = pd.read_csv(
        GRADCAM_ROOT
        / "background_analysis"
        / "background_activation_summary.csv"
    )

    faithfulness = pd.read_csv(
        GRADCAM_ROOT
        / "faithfulness"
        / "faithfulness_summary.csv"
    )

    return background, faithfulness