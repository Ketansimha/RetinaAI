
import json

from pathlib import Path
from functools import lru_cache


ROOT = Path(__file__).resolve().parents[2]

RESEARCH_PATH = (
    ROOT / "webapp/data/research_results.json"
)


REQUIRED_SECTIONS = {
    "schema_version",
    "application",
    "overview",
    "class_names",
    "internal",
    "external",
    "statistics",
    "explainability",
    "application_benchmark",
    "limitations",
    "provenance"
}


def validate_research_data(data):

    missing = REQUIRED_SECTIONS - set(data)

    if missing:

        raise ValueError(
            f"Missing research sections: {sorted(missing)}"
        )

    if data["schema_version"] != "1.0":

        raise ValueError(
            "Unsupported research schema version."
        )

    assert data["research_use_only"] is True

    assert data["clinical_validation"] is False

    assert len(data["class_names"]) == 9

    assert len(data["internal"]["metrics"]) == 7

    assert len(data["external"]["metrics"]) == 7

    assert len(
        data["external"]["matched_internal_metrics"]
    ) == 7

    experiments = {
        row["experiment"]
        for row in data["internal"]["metrics"]
    }

    assert len(experiments) == 7

    for row in data["internal"]["metrics"]:

        assert row["images"] == 655

        assert 0 <= row["accuracy"] <= 1

        assert 0 <= row["macro_f1"] <= 1

    for row in data["external"]["metrics"]:

        assert row["images"] == 4615

        assert 0 <= row["accuracy"] <= 1

        assert 0 <= row["macro_f1"] <= 1

    for row in data["external"]["matched_internal_metrics"]:

        assert row["images"] == 534

    for experiment in experiments:

        internal = data["internal"][
            "confusion_matrices"
        ][experiment]["matrix"]

        external = data["external"][
            "confusion_matrices"
        ][experiment]["matrix"]

        assert len(internal) == 9

        assert all(
            len(row) == 9
            for row in internal
        )

        assert sum(
            sum(row) for row in internal
        ) == 655

        assert len(external) == 4

        assert all(
            len(row) == 9
            for row in external
        )

        assert sum(
            sum(row) for row in external
        ) == 4615

        curves = data["internal"][
            "roc_curves"
        ][experiment]

        assert len(curves) == 9

        for curve in curves:

            assert len(curve["fpr"]) == len(
                curve["tpr"]
            )

            assert 0 <= curve["auc"] <= 1

        history = data["internal"][
            "training_histories"
        ][experiment]

        assert history["epochs"] == len(
            history["history"]
        )

        assert history["epochs"] > 0

    assert len(
        data["statistics"]["confidence_intervals"]
    ) == 28

    assert len(
        data["statistics"]["paired_swin_comparison"]
    ) == 4

    assert len(
        data["application_benchmark"]
    ) == 7

    provenance = data["provenance"]

    assert provenance["raw_images_exported"] is False

    assert (
        provenance["individual_prediction_records_exported"]
        is False
    )

    assert provenance["model_weights_exported"] is False

    assert provenance["retraining_performed"] is False

    return True


@lru_cache(maxsize=1)
def load_research_data():

    if not RESEARCH_PATH.is_file():

        raise FileNotFoundError(
            "Portable research data is unavailable."
        )

    data = json.loads(
        RESEARCH_PATH.read_text(
            encoding="utf-8"
        )
    )

    validate_research_data(data)

    print("=" * 65)
    print("RETINAAI RESEARCH DATA SERVICE")
    print("=" * 65)

    print("Research schema:", data["schema_version"])

    print(
        "Available experiments:",
        len(data["internal"]["metrics"])
    )

    print("Research validation: PASSED")

    return data


def get_research_overview():

    data = load_research_data()

    return {

        "schema_version": data["schema_version"],

        "generated_at": data["generated_at"],

        "overview": data["overview"],

        "class_names": data["class_names"],

        "models": data["internal"]["model_information"],

        "limitations": data["limitations"],

        "research_use_only": True,

        "clinical_validation": False
    }


def get_model_comparison():

    data = load_research_data()

    return {

        "internal": data["internal"]["metrics"],

        "external": data["external"]["metrics"],

        "matched_internal": data["external"][
            "matched_internal_metrics"
        ],

        "majority_baseline": data["external"][
            "majority_baseline"
        ]
    }


def get_confusion_matrix(experiment, cohort):

    data = load_research_data()

    if cohort not in {"internal", "external"}:

        raise ValueError("Invalid evaluation cohort.")

    matrices = data[cohort]["confusion_matrices"]

    if experiment not in matrices:

        raise KeyError("Unknown experiment.")

    return {

        "experiment": experiment,

        "cohort": cohort,

        **matrices[experiment]
    }


def get_training_history(experiment):

    data = load_research_data()

    histories = data["internal"]["training_histories"]

    if experiment not in histories:

        raise KeyError("Unknown experiment.")

    return {

        "experiment": experiment,

        **histories[experiment]
    }


def get_roc_curves(experiment):

    data = load_research_data()

    curves = data["internal"]["roc_curves"]

    if experiment not in curves:

        raise KeyError("Unknown experiment.")

    return {

        "experiment": experiment,

        "cohort": "internal",

        "curves": curves[experiment]
    }


def get_statistical_results():

    return load_research_data()["statistics"]


def get_explainability_results():

    return load_research_data()["explainability"]


def get_application_benchmark():

    return load_research_data()["application_benchmark"]


def get_classwise_results():

    return load_research_data()["external"][
        "classwise_metrics"
    ]


if __name__ == "__main__":

    data = load_research_data()

    print("Internal models:", len(
        data["internal"]["metrics"]
    ))

    print("External models:", len(
        data["external"]["metrics"]
    ))

    print("Training histories:", len(
        data["internal"]["training_histories"]
    ))

    print("Statistical records:", len(
        data["statistics"]["confidence_intervals"]
    ))

    print("\nRESEARCH DATA SERVICE VERIFIED!")
