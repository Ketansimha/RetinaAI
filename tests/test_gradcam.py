import gc
import json

from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image

from src.model_registry import ModelManager

from src.inference import RetinalInferenceEngine

from src.explainability import (
    RetinalExplainabilityEngine,
    SUPPORTED_MODELS
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VALIDATION_ROOT = (
    PROJECT_ROOT
    / "results"
    / "application_validation"
)

OUTPUT_DIR = VALIDATION_ROOT / "gradcam"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SAMPLE_PATH = (
    VALIDATION_ROOT
    / "selected_test_images.csv"
)


# --------------------------------------------------
# 2. Save visualization
# --------------------------------------------------

def save_visualization(result, row, output_path):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4.8)
    )

    axes[0].imshow(
        result["processed_image"]
    )

    axes[0].set_title("Preprocessed image")

    axes[1].imshow(
        result["colored_heatmap"]
    )

    axes[1].set_title(
        "Grad-CAM heatmap"
    )

    axes[2].imshow(
        result["overlay"]
    )

    axes[2].set_title(
        "Grad-CAM overlay"
    )

    for axis in axes:

        axis.axis("off")

    fig.suptitle(
        f"{result['model']}\n"
        f"Reference: {row.class_name} | "
        f"Prediction: {result['predicted_class']}\n"
        f"Target: {result['target_class']} | "
        f"Model probability: "
        f"{result['target_probability'] * 100:.2f}%",
        fontsize=11
    )

    fig.text(
        0.5, 0.02,
        "Research use only - "
        "not validated lesion localization.",
        ha="center",
        fontsize=9
    )

    plt.tight_layout(
        rect=(0, 0.06, 1, 0.83)
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 3. Verify Grad-CAM result
# --------------------------------------------------

def verify_result(result):

    assert result["native_cam"].shape == (7, 7)

    assert result["heatmap"].shape == (224, 224)

    assert result["processed_image"].shape == (
        224, 224, 3
    )

    assert result["overlay"].shape == (
        224, 224, 3
    )

    assert result["colored_heatmap"].shape == (
        224, 224, 3
    )

    assert result["overlay"].dtype == np.uint8

    assert np.isfinite(
        result["heatmap"]
    ).all()

    assert np.isfinite(
        result["native_cam"]
    ).all()

    assert result["heatmap"].min() >= 0

    assert result["heatmap"].max() <= 1

    assert result["activation_shape"] == (
        result["gradient_shape"]
    )

    assert np.isclose(
        result["probabilities"].sum(),
        1.0,
        atol=1e-6
    )

    assert np.isclose(
        result["target_probability"],
        result["probabilities"][
            result["target_label"]
        ],
        atol=1e-6
    )


# --------------------------------------------------
# 4. Main testing workflow
# --------------------------------------------------

def main():

    print("=" * 60)
    print("LOCAL GRAD-CAM INTEGRATION TESTS")
    print("=" * 60)

    # Share one model manager between both engines.

    manager = ModelManager()

    inference_engine = RetinalInferenceEngine(
        manager=manager
    )

    explanation_engine = RetinalExplainabilityEngine(
        manager=manager
    )

    assert (
        inference_engine.manager
        is explanation_engine.manager
    )

    print("Shared model manager: PASSED")

    samples = pd.read_csv(SAMPLE_PATH)

    samples = (
        samples.sort_values("label")
        .drop_duplicates("label")
        .reset_index(drop=True)
    )

    assert len(samples) == 9

    assert set(samples["label"]) == set(range(9))

    samples.to_csv(
        OUTPUT_DIR / "gradcam_test_samples.csv",
        index=False
    )

    print("Selected images:", len(samples))

    print("Supported models:", len(SUPPORTED_MODELS))

    records = []

    alternate_target_records = []

    for experiment in SUPPORTED_MODELS:

        metadata = manager.get_metadata(
            experiment
        )

        model_name = metadata["display_name"]

        print("\n" + "=" * 60)
        print("TESTING:", model_name)
        print("=" * 60)

        model_output = OUTPUT_DIR / experiment

        model_output.mkdir(
            parents=True,
            exist_ok=True
        )

        # Record existing hook count.

        with manager.lock:

            model = manager.load_model(experiment)

            target_module = dict(
                model.named_modules()
            )["layers.3.blocks.1.norm1"]

            initial_hook_count = len(
                target_module._forward_hooks
            )

            del model

        for row in samples.itertuples(index=False):

            image_path = (
                PROJECT_ROOT / row.image_path
            )

            # Normal prediction

            prediction = inference_engine.predict(
                image_path,
                experiment=experiment
            )

            # Generate Grad-CAM for predicted class

            explanation = explanation_engine.explain(
                image_path,
                experiment=experiment
            )

            verify_result(explanation)

            assert (
                explanation["predicted_label"]
                == prediction["predicted_label"]
            )

            assert (
                explanation["target_label"]
                == prediction["predicted_label"]
            )

            assert np.array_equal(
                explanation["processed_image"],
                prediction["preprocessed_image"]
            )

            expected_probabilities = np.zeros(
                9,
                dtype=np.float32
            )

            for item in prediction["probabilities"]:

                expected_probabilities[
                    item["label"]
                ] = item["probability"]

            probability_difference = float(
                np.abs(
                    explanation["probabilities"]
                    - expected_probabilities
                ).max()
            )

            np.testing.assert_allclose(
                explanation["probabilities"],
                expected_probabilities,
                rtol=1e-5,
                atol=1e-6
            )

            # Verify hooks were removed.

            assert len(
                target_module._forward_hooks
            ) == initial_hook_count

            filename = (
                f"class_{row.label:02d}_"
                f"{image_path.stem}"
            )

            figure_path = (
                model_output / f"{filename}.png"
            )

            save_visualization(
                explanation,
                row,
                figure_path
            )

            Image.fromarray(
                explanation["overlay"]
            ).save(
                model_output
                / f"{filename}_overlay.png"
            )

            np.savez_compressed(
                model_output / f"{filename}_cam.npz",
                heatmap=explanation["heatmap"],
                native_cam=explanation["native_cam"],
                probabilities=explanation["probabilities"]
            )

            records.append({
                "experiment": experiment,
                "model": model_name,
                "image_path": row.image_path,
                "true_class": row.class_name,
                "predicted_class":
                    explanation["predicted_class"],
                "target_class":
                    explanation["target_class"],
                "target_probability":
                    explanation["target_probability"],
                "prediction_agreement": True,
                "preprocessing_equivalence": True,
                "max_probability_difference":
                    probability_difference,
                "native_height": 7,
                "native_width": 7,
                "heatmap_height": 224,
                "heatmap_width": 224,
                "degenerate_heatmap":
                    explanation["degenerate_heatmap"],
                "gradcam_ms":
                    explanation["gradcam_ms"],
                "total_ms":
                    explanation["total_ms"],
                "hook_cleanup": True,
                "figure_path": str(
                    figure_path.relative_to(
                        OUTPUT_DIR
                    )
                ),
                "status": "PASSED"
            })

            print(
                f"{row.class_name} | "
                f"Prediction: "
                f"{explanation['predicted_class']} | "
                f"Grad-CAM: "
                f"{explanation['gradcam_ms']:.2f} ms | "
                f"Degenerate: "
                f"{explanation['degenerate_heatmap']} | "
                "PASSED"
            )

        # --------------------------------------------------
        # Verify alternate target-class selection
        # --------------------------------------------------

        first_row = next(
            samples.itertuples(index=False)
        )

        image_path = (
            PROJECT_ROOT / first_row.image_path
        )

        prediction = inference_engine.predict(
            image_path,
            experiment=experiment
        )

        alternative_label = (
            prediction["predicted_label"] + 1
        ) % 9

        explanation = explanation_engine.explain(
            image_path,
            experiment=experiment,
            target_class=alternative_label,
            alpha=0.0
        )

        verify_result(explanation)

        assert (
            explanation["target_label"]
            == alternative_label
        )

        assert (
            explanation["predicted_label"]
            == prediction["predicted_label"]
        )

        # Alpha zero must return unchanged pixels.

        assert np.array_equal(
            explanation["processed_image"],
            explanation["overlay"]
        )

        assert len(
            target_module._forward_hooks
        ) == initial_hook_count

        # Verify normal inference still works after Grad-CAM.

        subsequent = inference_engine.predict(
            image_path,
            experiment=experiment
        )

        assert (
            subsequent["predicted_label"]
            == prediction["predicted_label"]
        )

        np.testing.assert_allclose(
            [
                p["probability"]
                for p in subsequent["probabilities"]
            ],
            [
                p["probability"]
                for p in prediction["probabilities"]
            ],
            rtol=1e-5,
            atol=1e-6
        )

        with manager.lock:

            model = manager.load_model(experiment)

            assert all(
                parameter.grad is None
                for parameter in model.parameters()
            )

            del model

        alternate_target_records.append({
            "experiment": experiment,
            "model": model_name,
            "predicted_class":
                prediction["predicted_class"],
            "alternate_target":
                explanation["target_class"],
            "alternate_target_probability":
                explanation["target_probability"],
            "target_selection": "PASSED",
            "zero_opacity": "PASSED",
            "post_gradcam_inference": "PASSED",
            "parameter_gradient_cleanup": "PASSED",
            "hook_cleanup": "PASSED"
        })

        print("\nAlternate target selection: PASSED")
        print("Zero-opacity overlay: PASSED")
        print("Post-Grad-CAM inference: PASSED")
        print("Parameter gradient cleanup: PASSED")
        print("Forward-hook cleanup: PASSED")

        del target_module

        manager.unload_model()

        gc.collect()

    # --------------------------------------------------
    # 5. Invalid configuration tests
    # --------------------------------------------------

    first_image = (
        PROJECT_ROOT / samples.iloc[0]["image_path"]
    )

    invalid_cases = [
        {
            "name": "Unsupported model",
            "experiment": "EXP02_mobilenetv2_baseline"
        },
        {
            "name": "Invalid class index",
            "target_class": 9
        },
        {
            "name": "Invalid class name",
            "target_class": "Unknown Disease"
        },
        {
            "name": "Invalid overlay opacity",
            "alpha": 1.5
        }
    ]

    for case in invalid_cases:

        arguments = {
            key: value
            for key, value in case.items()
            if key != "name"
        }

        try:

            explanation_engine.explain(
                first_image,
                **arguments
            )

        except ValueError:

            print(
                case["name"],
                ": REJECTED CORRECTLY"
            )

        else:

            raise AssertionError(
                f"Invalid configuration accepted: "
                f"{case['name']}"
            )

    # --------------------------------------------------
    # 6. Save final verification results
    # --------------------------------------------------

    result_df = pd.DataFrame(records)

    alternate_df = pd.DataFrame(
        alternate_target_records
    )

    assert len(result_df) == 18

    assert len(alternate_df) == 2

    assert result_df["status"].eq("PASSED").all()

    result_df.to_csv(
        OUTPUT_DIR / "gradcam_test_results.csv",
        index=False
    )

    alternate_df.to_csv(
        OUTPUT_DIR / "alternate_target_tests.csv",
        index=False
    )

    summary = result_df.groupby("model").agg(
        images=("image_path", "count"),
        prediction_agreement=(
            "prediction_agreement", "mean"
        ),
        mean_gradcam_ms=("gradcam_ms", "mean"),
        median_gradcam_ms=("gradcam_ms", "median"),
        maximum_probability_difference=(
            "max_probability_difference", "max"
        ),
        degenerate_heatmaps=(
            "degenerate_heatmap", "sum"
        )
    ).reset_index()

    summary.to_csv(
        OUTPUT_DIR / "gradcam_verification_summary.csv",
        index=False
    )

    final_summary = {
        "models_tested": 2,
        "retinal_images": 9,
        "default_target_tests": 18,
        "alternate_target_tests": 2,
        "invalid_configuration_tests": 4,
        "prediction_agreement": float(
            result_df["prediction_agreement"].mean()
        ),
        "maximum_probability_difference": float(
            result_df[
                "max_probability_difference"
            ].max()
        ),
        "degenerate_heatmaps": int(
            result_df["degenerate_heatmap"].sum()
        ),
        "hook_cleanup": True,
        "parameter_gradient_cleanup": True,
        "research_use_only": True,
        "clinical_localization_validated": False,
        "retraining": False
    }

    with open(
        OUTPUT_DIR / "gradcam_test_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_summary,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("FINAL GRAD-CAM VERIFICATION SUMMARY")
    print("=" * 60)

    print(
        summary.round(6).to_string(index=False)
    )

    print("\nSupported models verified: 2 / 2")
    print("Default-target heatmaps: 18 / 18")
    print("Alternate-target tests: 2 / 2")
    print("Invalid configuration tests: 4 / 4")

    print(
        "Degenerate heatmaps:",
        final_summary["degenerate_heatmaps"]
    )

    print("Prediction agreement: PASSED")
    print("Preprocessing equivalence: PASSED")
    print("Forward-hook cleanup: PASSED")
    print("Parameter gradient cleanup: PASSED")
    print("Post-Grad-CAM inference: PASSED")

    print("\nResults saved:", OUTPUT_DIR)

    print("\nGRAD-CAM INTEGRATION TESTS COMPLETED!")


if __name__ == "__main__":

    main()