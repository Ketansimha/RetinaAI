import gc
import io
import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

from src.inference import (
    RetinalInferenceEngine,
    prepare_image,
    validate_image
)

from src.preprocessing import preprocess_image

from src.augmentation import get_eval_transforms


# --------------------------------------------------
# 1. Test configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REFERENCE_ROOT = (
    PROJECT_ROOT
    / "backups"
    / "phase10_restored"
    / "external_validation"
    / "internal_reference"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "application_validation"
)

TEST_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "test.csv"
)

RANDOM_SEED = 42

SAMPLES_PER_CLASS = 3

NUM_CLASSES = 9


# --------------------------------------------------
# 2. Image integrity utility
# --------------------------------------------------

def calculate_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


# --------------------------------------------------
# 3. Select reproducible retinal test samples
# --------------------------------------------------

def select_test_images():

    df = pd.read_csv(TEST_MANIFEST)

    assert len(df) == 655

    assert df["image_path"].is_unique

    assert set(df["label"].unique()) == set(range(9))

    selected = []

    for label in range(NUM_CLASSES):

        subset = df[
            df["label"] == label
        ].drop_duplicates(
            subset="group_id"
        )

        sample = subset.sample(
            n=SAMPLES_PER_CLASS,
            random_state=RANDOM_SEED + label
        )

        selected.append(sample)

    selected_df = pd.concat(
        selected,
        ignore_index=True
    )

    assert len(selected_df) == 27

    assert selected_df["group_id"].is_unique

    print("\nSELECTED RETINAL TEST IMAGES")

    print(
        selected_df.groupby("class_name")
        .size()
        .to_string()
    )

    print("\nVERIFYING ORIGINAL IMAGE INTEGRITY")

    for row in selected_df.itertuples(index=False):

        image_path = (
            PROJECT_ROOT / row.image_path
        )

        assert image_path.is_file()

        assert calculate_sha256(
            image_path
        ) == row.sha256, (
            f"Image hash mismatch: {image_path}"
        )

    print("Original image integrity: 27 / 27 PASSED")

    selected_df.to_csv(
        OUTPUT_DIR / "selected_test_images.csv",
        index=False
    )

    return selected_df


# --------------------------------------------------
# 4. Verify preprocessing equivalence
# --------------------------------------------------

def verify_preprocessing(image_path, metadata):

    engine_tensor, engine_image, image_info = (
        prepare_image(
            image_path,
            metadata
        )
    )

    reference_image = preprocess_image(
        image_path,
        target_size=metadata["image_size"]
    )

    reference_transforms = get_eval_transforms(
        mean=tuple(metadata["mean"]),
        std=tuple(metadata["std"])
    )

    reference_tensor = reference_transforms(
        reference_image
    ).unsqueeze(0)

    pixel_match = np.array_equal(
        engine_image,
        reference_image
    )

    tensor_match = torch.equal(
        engine_tensor,
        reference_tensor
    )

    assert pixel_match

    assert tensor_match

    return pixel_match, tensor_match


# --------------------------------------------------
# 5. Verify image validation
# --------------------------------------------------

def verify_image_validation():

    print("\n" + "=" * 60)
    print("IMAGE VALIDATION TESTS")
    print("=" * 60)

    invalid_cases = {
        "Empty file": b"",
        "Invalid image bytes": b"not an image",
        "Oversized file": bytes(
            20 * 1024 * 1024 + 1
        )
    }

    # Image smaller than allowed dimensions
    small_image = Image.new(
        "RGB",
        (100, 100),
        "white"
    )

    small_buffer = io.BytesIO()

    small_image.save(
        small_buffer,
        format="PNG"
    )

    invalid_cases["Small image"] = (
        small_buffer.getvalue()
    )

    # Constant intensity image
    constant_image = Image.new(
        "RGB",
        (224, 224),
        "black"
    )

    constant_buffer = io.BytesIO()

    constant_image.save(
        constant_buffer,
        format="PNG"
    )

    invalid_cases["Constant image"] = (
        constant_buffer.getvalue()
    )

    # Unsupported image format
    bmp_image = Image.new(
        "RGB",
        (224, 224),
        "white"
    )

    bmp_buffer = io.BytesIO()

    bmp_image.save(
        bmp_buffer,
        format="BMP"
    )

    invalid_cases["Unsupported format"] = (
        bmp_buffer.getvalue()
    )

    records = []

    for name, data in invalid_cases.items():

        try:

            validate_image(data)

        except ValueError as error:

            records.append({
                "test": name,
                "status": "PASSED",
                "message": str(error)
            })

            print(name, ": REJECTED CORRECTLY")

        else:

            raise AssertionError(
                f"Invalid input accepted: {name}"
            )

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / "image_validation_tests.csv",
        index=False
    )

    print("Image validation tests: PASSED")


# --------------------------------------------------
# 6. Test one trained model
# --------------------------------------------------

def verify_model(
    engine,
    experiment,
    selected_df
):

    metadata = engine.manager.get_metadata(
        experiment
    )

    model_name = metadata["display_name"]

    print("\n" + "=" * 60)
    print("TESTING:", model_name)
    print("=" * 60)

    # Load verified original research predictions
    reference_path = (
        REFERENCE_ROOT
        / experiment
        / "test_predictions.csv"
    )

    assert reference_path.is_file()

    reference_df = pd.read_csv(
        reference_path
    )

    assert len(reference_df) == 655

    assert reference_df["image_path"].is_unique

    reference_df = reference_df.set_index(
        "image_path"
    )

    records = []

    for index, row in enumerate(
        selected_df.itertuples(index=False),
        start=1
    ):

        image_path = (
            PROJECT_ROOT / row.image_path
        )

        reference = reference_df.loc[
            row.image_path
        ]

        assert int(reference["label"]) == row.label

        assert str(reference["group_id"]) == str(
            row.group_id
        )

        # Verify original preprocessing
        pixel_match, tensor_match = (
            verify_preprocessing(
                image_path,
                metadata
            )
        )

        # Execute actual inference
        result = engine.predict(
            image_path,
            experiment=experiment
        )

        local_probabilities = np.zeros(
            NUM_CLASSES,
            dtype=np.float64
        )

        for probability in result["probabilities"]:

            local_probabilities[
                probability["label"]
            ] = probability["probability"]

        reference_probabilities = np.array([
            float(
                reference[f"probability_{label}"]
            )
            for label in range(NUM_CLASSES)
        ])

        assert np.isfinite(
            local_probabilities
        ).all()

        assert np.isclose(
            local_probabilities.sum(),
            1.0,
            atol=1e-6
        )

        assert result["predicted_label"] == int(
            local_probabilities.argmax()
        )

        assert result["model_input_size"] == (
            metadata["image_size"]
        )

        difference = np.abs(
            local_probabilities
            - reference_probabilities
        )

        reference_label = int(
            reference["predicted_label"]
        )

        local_label = int(
            result["predicted_label"]
        )

        agreement = (
            reference_label == local_label
        )

        # Margin between the original top two outputs
        sorted_reference = np.sort(
            reference_probabilities
        )

        reference_margin = float(
            sorted_reference[-1]
            - sorted_reference[-2]
        )

        record = {
            "experiment": experiment,
            "model": model_name,
            "image_path": row.image_path,
            "group_id": row.group_id,
            "true_label": int(row.label),
            "true_class": row.class_name,
            "reference_label": reference_label,
            "reference_class":
                reference["predicted_class"],
            "local_label": local_label,
            "local_class": result["predicted_class"],
            "prediction_agreement": agreement,
            "reference_correct":
                reference_label == row.label,
            "local_correct":
                local_label == row.label,
            "reference_top_two_margin":
                reference_margin,
            "mean_probability_difference":
                float(difference.mean()),
            "max_probability_difference":
                float(difference.max()),
            "pixel_equivalence": pixel_match,
            "tensor_equivalence": tensor_match,
            "preprocessing_ms":
                result["preprocessing_ms"],
            "model_loading_ms":
                result["model_loading_ms"],
            "inference_ms":
                result["inference_ms"],
            "total_ms":
                result["total_ms"]
        }

        for label in range(NUM_CLASSES):

            record[f"reference_probability_{label}"] = (
                reference_probabilities[label]
            )

            record[f"local_probability_{label}"] = (
                local_probabilities[label]
            )

        records.append(record)

        print(
            f"[{index:02d}/27] "
            f"{row.class_name} | "
            f"GPU: {reference['predicted_class']} | "
            f"CPU: {result['predicted_class']} | "
            f"Agreement: {agreement} | "
            f"{result['inference_ms']:.2f} ms"
        )

    result_df = pd.DataFrame(records)

    model_output_dir = (
        OUTPUT_DIR / experiment
    )

    model_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df.to_csv(
        model_output_dir / "prediction_comparison.csv",
        index=False
    )

    mismatches = result_df[
        ~result_df["prediction_agreement"]
    ]

    mismatches.to_csv(
        model_output_dir / "prediction_mismatches.csv",
        index=False
    )

    summary = {
        "experiment": experiment,
        "model": model_name,
        "images": len(result_df),
        "matching_predictions": int(
            result_df["prediction_agreement"].sum()
        ),
        "prediction_agreement": float(
            result_df["prediction_agreement"].mean()
        ),
        "reference_sample_accuracy": float(
            result_df["reference_correct"].mean()
        ),
        "local_sample_accuracy": float(
            result_df["local_correct"].mean()
        ),
        "mean_probability_difference": float(
            result_df[
                "mean_probability_difference"
            ].mean()
        ),
        "maximum_probability_difference": float(
            result_df[
                "max_probability_difference"
            ].max()
        ),
        "pixel_equivalence": bool(
            result_df["pixel_equivalence"].all()
        ),
        "tensor_equivalence": bool(
            result_df["tensor_equivalence"].all()
        ),
        "mean_preprocessing_ms": float(
            result_df["preprocessing_ms"].mean()
        ),
        "mean_inference_ms": float(
            result_df["inference_ms"].mean()
        ),
        "median_inference_ms": float(
            result_df["inference_ms"].median()
        ),
        "p95_inference_ms": float(
            result_df["inference_ms"].quantile(0.95)
        ),
        "first_model_loading_ms": float(
            result_df.iloc[0]["model_loading_ms"]
        ),
        "status": (
            "EXACT_PREDICTION_AGREEMENT"
            if mismatches.empty
            else "REVIEW_REQUIRED"
        )
    }

    with open(
        model_output_dir / "verification_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nMODEL VERIFICATION SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    engine.manager.unload_model()

    gc.collect()

    return summary, result_df


# --------------------------------------------------
# 7. Run complete application inference tests
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("LOCAL RETINAL INFERENCE VERIFICATION")
    print("=" * 60)

    engine = RetinalInferenceEngine()

    available_models = (
        engine.manager.available_models()
    )

    assert len(available_models) == 7

    print("Device: CPU")
    print("Models:", len(available_models))
    print("Samples per class:", SAMPLES_PER_CLASS)
    print("Random seed:", RANDOM_SEED)

    selected_df = select_test_images()

    verify_image_validation()

    summaries = []

    all_predictions = []

    for experiment in available_models:

        summary, result_df = verify_model(
            engine,
            experiment,
            selected_df
        )

        summaries.append(summary)

        all_predictions.append(result_df)

        pd.DataFrame(summaries).to_csv(
            OUTPUT_DIR / "inference_verification_summary.csv",
            index=False
        )

    summary_df = pd.DataFrame(summaries)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    assert len(summary_df) == 7

    assert len(predictions_df) == 189

    assert summary_df["pixel_equivalence"].all()

    assert summary_df["tensor_equivalence"].all()

    predictions_df.to_csv(
        OUTPUT_DIR / "all_model_prediction_comparisons.csv",
        index=False
    )

    total_matches = int(
        predictions_df["prediction_agreement"].sum()
    )

    print("\n" + "=" * 60)
    print("FINAL LOCAL INFERENCE VERIFICATION")
    print("=" * 60)

    print(
        summary_df[[
            "model",
            "images",
            "matching_predictions",
            "prediction_agreement",
            "maximum_probability_difference",
            "mean_inference_ms",
            "status"
        ]].round(6).to_string(index=False)
    )

    print("\nModels evaluated: 7 / 7")
    print("Retinal images per model: 27")
    print("Total predictions:", len(predictions_df))

    print(
        "Matching GPU and CPU predictions:",
        total_matches,
        "/ 189"
    )

    print(
        "Overall prediction agreement:",
        round(total_matches / 189 * 100, 4),
        "%"
    )

    print(
        "Maximum observed probability difference:",
        predictions_df[
            "max_probability_difference"
        ].max()
    )

    print("Preprocessing pixel equivalence: PASSED")
    print("Preprocessing tensor equivalence: PASSED")
    print("Invalid image rejection: PASSED")

    print("\nRetraining performed: NO")

    if total_matches == 189:

        print(
            "\nALL SAMPLED CLASS PREDICTIONS MATCH!"
        )

    else:

        print(
            "\nPREDICTION DIFFERENCES REQUIRE REVIEW!"
        )

    print("\nLOCAL INFERENCE VERIFICATION COMPLETED!")


if __name__ == "__main__":

    main()