
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    cohen_kappa_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_curve
)

from src.model_registry import (
    EXPERIMENT_IDS,
    CLASS_MAPPING
)


# ==========================================
# 1. RESEARCH DATA LOCATIONS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

EXTERNAL_ROOT = (
    ROOT
    / "backups/phase10_restored/external_validation"
)

METRICS_ROOT = (
    EXTERNAL_ROOT / "results/performance_metrics"
)

STATS_ROOT = (
    EXTERNAL_ROOT / "results/statistical_analysis"
)

REFERENCE_ROOT = (
    EXTERNAL_ROOT / "internal_reference"
)

GRADCAM_ROOT = (
    ROOT / "backups/phase9_restored/gradcam"
)

COLAB_ROOT = (
    ROOT
    / "backups/retinal_colab_trained_models"
    / "results/experiments"
)

KAGGLE_ROOT = (
    ROOT
    / "backups/retinal_kaggle_trained_models"
    / "results/experiments"
)

MODEL_ROOT = ROOT / "models/inference"

VALIDATION_ROOT = (
    ROOT / "results/application_validation"
)

OUTPUT_PATH = (
    ROOT / "webapp/data/research_results.json"
)


LABELS = list(range(9))

PRIMARY_LABELS = [1, 3, 4, 6]

CLASS_NAMES = [
    name
    for name, label in sorted(
        CLASS_MAPPING.items(),
        key=lambda item: item[1]
    )
]

MODEL_METRIC_COLUMNS = [
    "experiment",
    "model",
    "images",
    "correct_predictions",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "balanced_accuracy",
    "macro_specificity",
    "macro_roc_auc",
    "macro_average_precision",
    "cohen_kappa",
    "mcc",
    "out_of_scope_predictions",
    "out_of_scope_rate",
    "mean_cross_entropy_loss"
]

SOURCE_MANIFEST = {}


# ==========================================
# 2. FILE INTEGRITY AND SERIALIZATION
# ==========================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def record_source(path):

    path = Path(path)

    if not path.is_file():

        raise FileNotFoundError(path)

    relative_path = path.relative_to(ROOT).as_posix()

    SOURCE_MANIFEST[relative_path] = {
        "sha256": calculate_sha256(path),
        "size_bytes": path.stat().st_size
    }


def read_csv(path, **kwargs):

    path = Path(path)

    record_source(path)

    return pd.read_csv(path, **kwargs)


def read_json(path):

    path = Path(path)

    record_source(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def dataframe_records(df):

    # Converts missing numeric values to JSON null.
    # JSON does not support NaN or Infinity.

    return json.loads(
        df.to_json(
            orient="records",
            double_precision=15
        )
    )


def select_columns(df, columns, required=None):

    required = required or []

    missing = set(required) - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    available = [
        column
        for column in columns
        if column in df.columns
    ]

    return df[available].copy()


def verify_model_cohort(df, expected_images):

    assert len(df) == 7

    assert df["experiment"].is_unique

    assert set(df["experiment"]) == set(EXPERIMENT_IDS)

    assert df["images"].eq(expected_images).all()

    return df


# ==========================================
# 3. INTERNAL EVALUATION
# ==========================================

def export_internal_results():

    metrics = []

    matrices = {}

    roc_curves = {}

    training_histories = {}

    model_information = []

    for index, experiment in enumerate(EXPERIMENT_IDS):

        print("\nProcessing:", experiment)

        config = read_json(
            MODEL_ROOT
            / experiment
            / "model_config.json"
        )

        assert config["class_mapping"] == CLASS_MAPPING

        assert config["num_classes"] == 9

        df = read_csv(
            REFERENCE_ROOT
            / experiment
            / "test_predictions.csv"
        )

        assert len(df) == 655

        assert df["image_path"].is_unique

        y_true = df["label"].to_numpy()

        y_pred = df["predicted_label"].to_numpy()

        y_prob = df[
            [f"probability_{i}" for i in LABELS]
        ].to_numpy()

        assert set(y_true) == set(LABELS)

        assert y_prob.shape == (655, 9)

        assert np.isfinite(y_prob).all()

        assert np.allclose(
            y_prob.sum(axis=1),
            1.0,
            atol=1e-6
        )

        assert np.array_equal(
            y_pred,
            y_prob.argmax(axis=1)
        )

        # Original internal evaluation metrics.

        metrics.append({

            "experiment": experiment,

            "model": config["display_name"],

            "images": len(df),

            "correct_predictions": int(
                (y_true == y_pred).sum()
            ),

            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),

            "macro_precision": float(
                precision_score(
                    y_true,
                    y_pred,
                    labels=LABELS,
                    average="macro",
                    zero_division=0
                )
            ),

            "macro_recall": float(
                recall_score(
                    y_true,
                    y_pred,
                    labels=LABELS,
                    average="macro",
                    zero_division=0
                )
            ),

            "macro_f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=LABELS,
                    average="macro",
                    zero_division=0
                )
            ),

            "weighted_f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),

            "macro_roc_auc": float(
                roc_auc_score(
                    y_true,
                    y_prob,
                    multi_class="ovr",
                    average="macro",
                    labels=LABELS
                )
            ),

            "cohen_kappa": float(
                cohen_kappa_score(
                    y_true,
                    y_pred
                )
            ),

            "mcc": float(
                matthews_corrcoef(
                    y_true,
                    y_pred
                )
            )
        })

        # Internal confusion matrix.

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS
        )

        assert matrix.shape == (9, 9)

        assert matrix.sum() == 655

        matrices[experiment] = {
            "matrix": matrix.tolist(),
            "reference_classes": CLASS_NAMES,
            "predicted_classes": CLASS_NAMES,
            "images": 655
        }

        # Internal one-versus-rest ROC curves.

        curves = []

        for label in LABELS:

            binary_labels = (
                y_true == label
            ).astype(int)

            probabilities = y_prob[:, label]

            fpr, tpr, _ = roc_curve(
                binary_labels,
                probabilities
            )

            auc = roc_auc_score(
                binary_labels,
                probabilities
            )

            curves.append({
                "label": label,
                "class_name": CLASS_NAMES[label],
                "auc": float(auc),
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist()
            })

        roc_curves[experiment] = curves

        # Original training histories.
        # EXP01–03: Colab
        # EXP04–07: Kaggle

        training_root = (
            COLAB_ROOT
            if index < 3
            else KAGGLE_ROOT
        )

        history = read_csv(
            training_root
            / experiment
            / "training_history.csv"
        )

        assert not history.empty

        history_columns = [
            "epoch",
            "train_loss",
            "val_loss",
            "validation_loss",
            "train_acc",
            "val_acc",
            "train_accuracy",
            "val_accuracy",
            "validation_accuracy",
            "train_macro_f1",
            "val_macro_f1",
            "validation_macro_f1",
            "train_f1",
            "val_f1",
            "lr",
            "learning_rate"
        ]

        history = select_columns(
            history,
            history_columns,
            required=["epoch", "train_loss"]
        )

        assert (
            "val_loss" in history.columns
            or "validation_loss" in history.columns
        )

        training_histories[experiment] = {
            "environment": (
                "Google Colab"
                if index < 3
                else "Kaggle"
            ),
            "epochs": len(history),
            "best_epoch": config["best_epoch"],
            "history": dataframe_records(history)
        }

        model_information.append({

            "experiment": experiment,

            "display_name": config["display_name"],

            "architecture": config["architecture"],

            "num_classes": config["num_classes"],

            "image_size": config["image_size"],

            "parameter_count": config["parameter_count"],

            "best_epoch": config["best_epoch"],

            "dropout": config["dropout"],

            "gradcam_supported": index >= 5
        })

        print("  Internal metrics: PASSED")
        print("  Confusion matrix: PASSED")
        print("  ROC curves: PASSED")
        print("  Training history: PASSED")
        print("  Recorded epochs:", len(history))

    assert len(metrics) == 7

    return {
        "metrics": metrics,
        "confusion_matrices": matrices,
        "roc_curves": roc_curves,
        "training_histories": training_histories,
        "model_information": model_information
    }


# ==========================================
# 4. EXTERNAL EVALUATION
# ==========================================

def export_external_results():

    external = read_csv(
        METRICS_ROOT
        / "external_primary_model_comparison.csv"
    )

    matched = read_csv(
        METRICS_ROOT
        / "internal_matched_model_comparison.csv"
    )

    verify_model_cohort(external, 4615)

    verify_model_cohort(matched, 534)

    required = [
        "experiment",
        "model",
        "images",
        "accuracy",
        "macro_f1",
        "macro_recall",
        "macro_roc_auc"
    ]

    external = select_columns(
        external,
        MODEL_METRIC_COLUMNS,
        required
    )

    matched = select_columns(
        matched,
        MODEL_METRIC_COLUMNS,
        required
    )

    classwise = read_csv(
        METRICS_ROOT
        / "combined_classwise_metrics.csv"
    )

    classwise = select_columns(
        classwise,
        [
            "experiment",
            "model",
            "cohort",
            "label",
            "class_name",
            "support",
            "predicted_count",
            "true_positive",
            "true_negative",
            "false_positive",
            "false_negative",
            "precision",
            "recall",
            "f1_score",
            "specificity",
            "roc_auc",
            "average_precision"
        ],
        required=[
            "experiment",
            "cohort",
            "label",
            "class_name",
            "support"
        ]
    )

    majority_baseline = read_csv(
        METRICS_ROOT / "majority_class_report.csv"
    )

    majority_json = read_json(
        METRICS_ROOT / "majority_class_baseline.json"
    )

    matrices = {}

    for experiment in EXPERIMENT_IDS:

        matrix_df = read_csv(
            METRICS_ROOT
            / experiment
            / "external_primary_confusion_matrix.csv",
            index_col=0
        )

        matrix = matrix_df.to_numpy()

        assert matrix.shape == (4, 9)

        assert np.isfinite(matrix).all()

        assert (matrix >= 0).all()

        assert np.equal(matrix, matrix.astype(int)).all()

        assert matrix.sum() == 4615

        assert matrix.sum(axis=1).tolist() == [
            1384, 199, 2805, 227
        ]

        matrices[experiment] = {
            "matrix": matrix.astype(int).tolist(),
            "reference_classes": [
                CLASS_NAMES[label]
                for label in PRIMARY_LABELS
            ],
            "predicted_classes": CLASS_NAMES,
            "images": 4615
        }

    # Only approved aggregate metrics are retained
    # from the majority-class baseline files.

    baseline_columns = [
        "label",
        "class_name",
        "support",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_roc_auc",
        "precision",
        "recall",
        "f1_score",
        "specificity"
    ]

    baseline_summary = {
        key: value
        for key, value in majority_json.items()
        if key in baseline_columns
        and isinstance(value, (int, float, str, bool))
    }

    print("\nExternal evaluation: PASSED")

    print("Matched internal evaluation: PASSED")

    print("External confusion matrices: 7/7")

    return {
        "metrics": dataframe_records(external),
        "matched_internal_metrics": dataframe_records(
            matched
        ),
        "classwise_metrics": dataframe_records(
            classwise
        ),
        "confusion_matrices": matrices,
        "majority_baseline": baseline_summary,
        "majority_class_report": dataframe_records(
            select_columns(
                majority_baseline,
                baseline_columns
            )
        )
    }


# ==========================================
# 5. STATISTICAL ANALYSIS
# ==========================================

def export_statistical_results():

    intervals = read_csv(
        STATS_ROOT
        / "external_bootstrap_confidence_intervals.csv"
    )

    paired = read_csv(
        STATS_ROOT
        / "paired_swin_external_comparison.csv"
    )

    assert len(intervals) == 28

    assert len(paired) == 4

    assert intervals[
        "bootstrap_repetitions"
    ].eq(5000).all()

    assert intervals[
        "confidence_level"
    ].eq(0.95).all()

    assert (
        intervals["ci_lower"]
        <= intervals["ci_upper"]
    ).all()

    assert (
        paired["ci_lower"]
        <= paired["ci_upper"]
    ).all()

    intervals = select_columns(
        intervals,
        [
            "experiment",
            "model",
            "metric",
            "point_estimate",
            "bootstrap_mean",
            "bootstrap_std",
            "ci_lower",
            "ci_upper",
            "confidence_level",
            "bootstrap_repetitions"
        ]
    )

    paired = select_columns(
        paired,
        [
            "comparison",
            "metric",
            "standard_estimate",
            "improved_estimate",
            "observed_difference",
            "ci_lower",
            "ci_upper",
            "ci_contains_zero",
            "interpretation"
        ]
    )

    print("Statistical analysis: PASSED")

    return {
        "confidence_intervals": dataframe_records(
            intervals
        ),
        "paired_swin_comparison": dataframe_records(
            paired
        )
    }


# ==========================================
# 6. EXPLAINABILITY EVALUATION
# ==========================================

def export_explainability_results():

    background = read_csv(
        GRADCAM_ROOT
        / "background_analysis"
        / "background_activation_summary.csv"
    )

    faithfulness = read_csv(
        GRADCAM_ROOT
        / "faithfulness"
        / "faithfulness_summary.csv"
    )

    background = select_columns(
        background,
        [
            "analysis_group",
            "model",
            "heatmaps",
            "valid_measurements",
            "mean_background_area",
            "mean_background_activation",
            "median_background_activation",
            "mean_background_enrichment"
        ]
    )

    faithfulness = select_columns(
        faithfulness,
        [
            "model",
            "strategy",
            "samples",
            "mean_integrated_drop",
            "median_integrated_drop"
        ]
    )

    assert not background.empty

    assert not faithfulness.empty

    assert faithfulness["samples"].eq(27).all()

    print("Grad-CAM evaluation: PASSED")

    return {
        "background_activation": dataframe_records(
            background
        ),
        "faithfulness": dataframe_records(
            faithfulness
        )
    }


# ==========================================
# 7. APPLICATION PERFORMANCE BENCHMARK
# ==========================================

def export_application_benchmark():

    benchmark = read_csv(
        VALIDATION_ROOT
        / "inference_verification_summary.csv"
    )

    assert len(benchmark) == 7

    assert benchmark["images"].eq(27).all()

    benchmark = select_columns(
        benchmark,
        [
            "experiment",
            "model",
            "images",
            "matching_predictions",
            "prediction_agreement",
            "reference_sample_accuracy",
            "local_sample_accuracy",
            "mean_probability_difference",
            "maximum_probability_difference",
            "pixel_equivalence",
            "tensor_equivalence",
            "mean_preprocessing_ms",
            "mean_inference_ms",
            "median_inference_ms",
            "p95_inference_ms",
            "first_model_loading_ms",
            "status"
        ]
    )

    print("Application benchmark: PASSED")

    return dataframe_records(benchmark)


# ==========================================
# 8. BUILD PORTABLE RESEARCH DATASET
# ==========================================

def export_research_data():

    SOURCE_MANIFEST.clear()

    print("=" * 65)
    print("RETINAAI PORTABLE RESEARCH DATA EXPORT")
    print("=" * 65)

    internal = export_internal_results()

    external = export_external_results()

    statistics = export_statistical_results()

    explainability = export_explainability_results()

    benchmark = export_application_benchmark()

    data = {

        "schema_version": "1.0",

        "application": "RetinaAI",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "research_use_only": True,

        "clinical_validation": False,

        "overview": {
            "trained_models": 7,
            "classification_categories": 9,
            "original_dataset_images": 5335,
            "final_dataset_images": 4362,
            "training_images": 3058,
            "validation_images": 649,
            "internal_test_images": 655,
            "matched_internal_images": 534,
            "external_total_images": 4632,
            "external_primary_images": 4615,
            "external_exploratory_images": 17,
            "external_reference_classes": 4,
            "gradcam_supported_models": 2
        },

        "class_names": CLASS_NAMES,

        "internal": internal,

        "external": external,

        "statistics": statistics,

        "explainability": explainability,

        "application_benchmark": benchmark,

        "limitations": [

            "The application is intended for academic research only.",

            "Clinical diagnostic accuracy has not been validated.",

            "The external primary cohort has four reference categories while models retain nine output categories.",

            "External performance is substantially lower than matched internal performance.",

            "The Improved Swin model does not demonstrate statistically established overall superiority.",

            "Grad-CAM activation is not clinically validated lesion localization.",

            "Native Swin activation resolution is 7 by 7.",

            "The internal dataset lacks patient-level identifiers for fully patient-independent splitting.",

            "CPU and GPU inference agreement is not classification accuracy."
        ],

        "provenance": {
            "source_files": SOURCE_MANIFEST,
            "individual_prediction_records_exported": False,
            "raw_images_exported": False,
            "model_weights_exported": False,
            "retraining_performed": False
        }
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Strict JSON serialization.

    serialized = json.dumps(
        data,
        indent=2,
        ensure_ascii=False,
        allow_nan=False
    )

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        serialized,
        encoding="utf-8"
    )

    temporary_path.replace(OUTPUT_PATH)

    print("\n" + "=" * 65)
    print("RESEARCH EXPORT SUMMARY")
    print("=" * 65)

    print("Models:", len(internal["metrics"]))

    print(
        "Training histories:",
        len(internal["training_histories"])
    )

    print(
        "Internal confusion matrices:",
        len(internal["confusion_matrices"])
    )

    print(
        "External confusion matrices:",
        len(external["confusion_matrices"])
    )

    print(
        "ROC curve sets:",
        len(internal["roc_curves"])
    )

    print("Source files verified:", len(SOURCE_MANIFEST))

    print(
        "JSON size:",
        round(OUTPUT_PATH.stat().st_size / 1024, 2),
        "KiB"
    )

    print("Output:", OUTPUT_PATH)

    print("SHA-256:", calculate_sha256(OUTPUT_PATH))

    print("Raw images exported: NO")

    print("Individual prediction records exported: NO")

    print("Retraining performed: NO")

    print("\nPORTABLE RESEARCH EXPORT COMPLETED!")


if __name__ == "__main__":

    export_research_data()
