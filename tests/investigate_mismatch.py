import json
import gc

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.inference import RetinalInferenceEngine
from src.evaluate import (
    load_experiment_metadata,
    load_evaluation_model
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT = "EXP02_mobilenetv2_baseline"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "application_validation"
    / "mismatch_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_ROOT = (
    PROJECT_ROOT
    / "backups"
    / "retinal_colab_trained_models"
)

COMPARISON_PATH = (
    PROJECT_ROOT
    / "results"
    / "application_validation"
    / EXPERIMENT
    / "prediction_mismatches.csv"
)

DEVICE = torch.device("cpu")

torch.set_num_threads(4)

print("=" * 60)
print("MOBILENETV2 PREDICTION MISMATCH INVESTIGATION")
print("=" * 60)


# --------------------------------------------------
# 2. Load the mismatched prediction
# --------------------------------------------------

mismatches = pd.read_csv(COMPARISON_PATH)

assert len(mismatches) == 1

row = mismatches.iloc[0]

image_path = PROJECT_ROOT / row["image_path"]

assert image_path.is_file()

print("\nIMAGE DETAILS")

print("Image:", image_path.name)
print("True class:", row["true_class"])
print("GPU prediction:", row["reference_class"])
print("CPU prediction:", row["local_class"])


# --------------------------------------------------
# 3. Load all nine output probabilities
# --------------------------------------------------

engine = RetinalInferenceEngine()

metadata = engine.manager.get_metadata(EXPERIMENT)

class_names = {
    label: name
    for name, label
    in metadata["class_mapping"].items()
}

gpu_probabilities = np.array([
    float(row[f"reference_probability_{i}"])
    for i in range(9)
])

cpu_probabilities = np.array([
    float(row[f"local_probability_{i}"])
    for i in range(9)
])

differences = np.abs(
    gpu_probabilities - cpu_probabilities
)

comparison = pd.DataFrame({
    "label": range(9),
    "class_name": [
        class_names[i] for i in range(9)
    ],
    "gpu_probability": gpu_probabilities,
    "cpu_probability": cpu_probabilities,
    "absolute_difference": differences
})

comparison["gpu_probability_percent"] = (
    comparison["gpu_probability"] * 100
)

comparison["cpu_probability_percent"] = (
    comparison["cpu_probability"] * 100
)

comparison = comparison.sort_values(
    "gpu_probability",
    ascending=False
)

print("\nALL NINE CLASS PROBABILITIES")

print(
    comparison[[
        "class_name",
        "gpu_probability_percent",
        "cpu_probability_percent",
        "absolute_difference"
    ]].round(6).to_string(index=False)
)

comparison.to_csv(
    OUTPUT_DIR / "probability_comparison.csv",
    index=False
)


# --------------------------------------------------
# 4. Examine top-two prediction margins
# --------------------------------------------------

gpu_order = np.argsort(
    gpu_probabilities
)[::-1]

cpu_order = np.argsort(
    cpu_probabilities
)[::-1]

gpu_margin = float(
    gpu_probabilities[gpu_order[0]]
    - gpu_probabilities[gpu_order[1]]
)

cpu_margin = float(
    cpu_probabilities[cpu_order[0]]
    - cpu_probabilities[cpu_order[1]]
)

max_difference = float(differences.max())

same_top_two = (
    set(gpu_order[:2]) == set(cpu_order[:2])
)

print("\nTOP-TWO PREDICTION ANALYSIS")

print(
    "GPU top two:",
    [class_names[i] for i in gpu_order[:2]]
)

print(
    "CPU top two:",
    [class_names[i] for i in cpu_order[:2]]
)

print(
    "GPU top-two margin:",
    round(gpu_margin * 100, 6),
    "percentage points"
)

print(
    "CPU top-two margin:",
    round(cpu_margin * 100, 6),
    "percentage points"
)

print(
    "Maximum probability difference:",
    round(max_difference * 100, 6),
    "percentage points"
)

print("Same top-two classes:", same_top_two)


# --------------------------------------------------
# 5. Check repeated CPU inference stability
# --------------------------------------------------

print("\nREPEATED CPU INFERENCE")

repeated_probabilities = []

for repetition in range(5):

    result = engine.predict(
        image_path,
        experiment=EXPERIMENT
    )

    probabilities = np.zeros(
        9,
        dtype=np.float64
    )

    for item in result["probabilities"]:

        probabilities[item["label"]] = (
            item["probability"]
        )

    repeated_probabilities.append(
        probabilities
    )

    print(
        f"Run {repetition + 1}:",
        result["predicted_class"],
        "| Top probability:",
        round(result["top_probability"], 6)
    )

repeated_probabilities = np.stack(
    repeated_probabilities
)

repeat_difference = float(
    np.abs(
        repeated_probabilities
        - repeated_probabilities[0]
    ).max()
)

assert repeat_difference <= 1e-6

np.testing.assert_allclose(
    repeated_probabilities[0],
    cpu_probabilities,
    rtol=1e-5,
    atol=1e-6
)

print("Repeated inference stability: PASSED")

print(
    "Maximum repeat difference:",
    repeat_difference
)


# --------------------------------------------------
# 6. Compare original checkpoint against export
# --------------------------------------------------

from src.inference import prepare_image

tensor, _, _ = prepare_image(
    image_path,
    metadata
)

exported_model = engine.manager.load_model(
    EXPERIMENT
)

with torch.inference_mode():

    exported_logits = exported_model(
        tensor
    ).clone()

    exported_probabilities = torch.softmax(
        exported_logits.float(),
        dim=1
    )

del exported_model

engine.manager.unload_model()

gc.collect()

original_metadata = load_experiment_metadata(
    SOURCE_ROOT
    / "results"
    / "experiments"
    / EXPERIMENT
)

original_model = load_evaluation_model(
    checkpoint_path=(
        SOURCE_ROOT
        / "models"
        / EXPERIMENT
        / "best_model.pth"
    ),
    metadata=original_metadata,
    expected_epoch=17,
    device=DEVICE
)

with torch.inference_mode():

    original_logits = original_model(
        tensor
    )

    original_probabilities = torch.softmax(
        original_logits.float(),
        dim=1
    )

logit_difference = float(
    (
        original_logits
        - exported_logits
    ).abs().max().item()
)

export_difference = float(
    (
        original_probabilities
        - exported_probabilities
    ).abs().max().item()
)

torch.testing.assert_close(
    original_logits,
    exported_logits,
    rtol=1e-5,
    atol=1e-6
)

torch.testing.assert_close(
    original_probabilities,
    exported_probabilities,
    rtol=1e-5,
    atol=1e-6
)

original_label = int(
    original_probabilities.argmax(dim=1).item()
)

exported_label = int(
    exported_probabilities.argmax(dim=1).item()
)

assert original_label == exported_label

assert exported_label == int(row["local_label"])

print("\nORIGINAL VS EXPORTED CPU MODEL")

print(
    "Original checkpoint prediction:",
    class_names[original_label]
)

print(
    "Safetensors prediction:",
    class_names[exported_label]
)

print("Maximum logit difference:", logit_difference)

print(
    "Maximum probability difference:",
    export_difference
)

print("CPU checkpoint equivalence: PASSED")

del original_model

gc.collect()


# --------------------------------------------------
# 7. Preserve investigation findings
# --------------------------------------------------

summary = {
    "experiment": EXPERIMENT,
    "image_path": row["image_path"],
    "true_class": row["true_class"],
    "gpu_prediction": row["reference_class"],
    "cpu_prediction": row["local_class"],
    "gpu_top_two_margin": gpu_margin,
    "cpu_top_two_margin": cpu_margin,
    "maximum_gpu_cpu_probability_difference":
        max_difference,
    "same_top_two_classes": bool(same_top_two),
    "cpu_repeat_count": 5,
    "cpu_repeat_maximum_difference":
        repeat_difference,
    "original_export_logit_difference":
        logit_difference,
    "original_export_probability_difference":
        export_difference,
    "original_export_cpu_agreement": True,
    "export_related_error_detected": False,
    "gpu_cpu_difference_observed": True,
    "exact_cause_established": False,
    "original_research_results_modified": False,
    "retraining": False
}

with open(
    OUTPUT_DIR / "mismatch_investigation_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)

print("\n" + "=" * 60)
print("FINAL MISMATCH INVESTIGATION SUMMARY")
print("=" * 60)

print("CPU repeatability: PASSED")
print("Original checkpoint CPU inference: PASSED")
print("Safetensors CPU inference: PASSED")
print("Export numerical equivalence: PASSED")
print("Export-related error detected: NO")
print("GPU-CPU prediction difference: OBSERVED")
print("Exact cause established: NO")
print("Original research results modified: NO")
print("Retraining performed: NO")

print("\nSaved results:", OUTPUT_DIR)

print("\nMISMATCH INVESTIGATION COMPLETED!")