
import gc
import time
from pathlib import Path

import torch
import pandas as pd

from src.model import (
    create_model,
    count_parameters,
    get_supported_models,
    get_input_size
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = (
    PROJECT_ROOT / "results" / "metrics"
)

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    print("=" * 60)
    print("RETINAL CLASSIFICATION MODEL TEST")
    print("=" * 60)

    device = torch.device("cpu")

    torch.set_num_threads(4)

    results = []

    model_names = get_supported_models()

    print("Device:", device)
    print("Number of models:", len(model_names))
    print("Number of classes: 9")

    for model_name in model_names:

        print("\n" + "-" * 60)

        print("Testing:", model_name)

        input_size = get_input_size(model_name)

        model = create_model(
            model_name=model_name,
            num_classes=9,
            pretrained=False
        ).to(device)

        model.eval()

        sample_image = torch.randn(
            1,
            3,
            input_size,
            input_size
        ).to(device)

        start_time = time.perf_counter()

        with torch.inference_mode():

            output = model(sample_image)

        elapsed_time = (
            time.perf_counter() - start_time
        )

        parameters = count_parameters(model)

        assert isinstance(
            output,
            torch.Tensor
        ), "Unexpected model output type."

        assert output.shape == (
            1, 9
        ), "Incorrect output dimensions."

        assert torch.isfinite(output).all(), (
            "Invalid model output detected."
        )

        print("Input size:", input_size)

        print("Input shape:", sample_image.shape)

        print("Output shape:", output.shape)

        print(
            "Total parameters:",
            f"{parameters['total_parameters']:,}"
        )

        print(
            "Trainable parameters:",
            f"{parameters['trainable_parameters']:,}"
        )

        print(
            "Single forward-pass time:",
            f"{elapsed_time:.4f} seconds"
        )

        print("Model test: PASSED")

        results.append({

            "model": model_name,

            "input_size": input_size,

            "num_classes": 9,

            "total_parameters":
                parameters["total_parameters"],

            "trainable_parameters":
                parameters["trainable_parameters"],

            "forward_pass_seconds":
                elapsed_time,

            "status": "PASSED"
        })

        # Release memory before testing next model
        del model
        del sample_image
        del output

        gc.collect()

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        METRICS_DIR / "model_architecture_test.csv",
        index=False
    )

    print("\n" + "=" * 60)

    print("MODEL TEST SUMMARY")

    print("=" * 60)

    print(
        results_df.to_string(index=False)
    )

    print(
        "\nModels successfully tested:",
        len(results_df)
    )

    print("\nALL MODEL ARCHITECTURE CHECKS PASSED!")

    print(
        "\nReport saved to:",
        METRICS_DIR / "model_architecture_test.csv"
    )


if __name__ == "__main__":

    main()
