import gc
import json
import time
import hashlib

from pathlib import Path

import torch
import numpy as np
import pandas as pd

from safetensors.torch import save_file, load_file

from src.model import create_model

from src.evaluate import (
    load_experiment_metadata,
    load_evaluation_model
)


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BACKUP_ROOT = PROJECT_ROOT / "backups"

EXPORT_ROOT = (
    PROJECT_ROOT / "models" / "inference"
)

COLAB_ROOT = (
    BACKUP_ROOT / "retinal_colab_trained_models"
)

KAGGLE_ROOT = (
    BACKUP_ROOT / "retinal_kaggle_trained_models"
)

DEVICE = torch.device("cpu")

RANDOM_SEED = 42

CPU_THREADS = 4

EXPERIMENTS = {
    "EXP01_custom_cnn_baseline": {
        "display_name": "Custom CNN",
        "root": COLAB_ROOT,
        "best_epoch": 24
    },
    "EXP02_mobilenetv2_baseline": {
        "display_name": "MobileNetV2",
        "root": COLAB_ROOT,
        "best_epoch": 17
    },
    "EXP03_inceptionv3_baseline": {
        "display_name": "InceptionV3",
        "root": COLAB_ROOT,
        "best_epoch": 13
    },
    "EXP04_resnet50_baseline": {
        "display_name": "ResNet50",
        "root": KAGGLE_ROOT,
        "best_epoch": 22
    },
    "EXP05_vit_baseline": {
        "display_name": "Vision Transformer",
        "root": KAGGLE_ROOT,
        "best_epoch": 24
    },
    "EXP06_swin_tiny_baseline": {
        "display_name": "Standard Swin",
        "root": KAGGLE_ROOT,
        "best_epoch": 14
    },
    "EXP07_swin_tiny_improved": {
        "display_name": "Improved Swin",
        "root": KAGGLE_ROOT,
        "best_epoch": 18
    }
}


# --------------------------------------------------
# 2. File integrity utility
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
# 3. Export one trained model
# --------------------------------------------------

def export_model(experiment, specification):

    start_time = time.perf_counter()

    model_name = specification["display_name"]

    source_root = specification["root"]

    best_epoch = specification["best_epoch"]

    checkpoint_path = (
        source_root
        / "models"
        / experiment
        / "best_model.pth"
    )

    result_dir = (
        source_root
        / "results"
        / "experiments"
        / experiment
    )

    assert checkpoint_path.is_file()

    print("\n" + "=" * 60)
    print("EXPORTING:", model_name)
    print("=" * 60)

    original_size = (
        checkpoint_path.stat().st_size
    )

    original_hash = calculate_sha256(
        checkpoint_path
    )

    print(
        "Original checkpoint:",
        round(original_size / 1024**2, 2),
        "MiB"
    )

    # --------------------------------------------------
    # Load verified experiment metadata
    # --------------------------------------------------

    metadata = load_experiment_metadata(
        result_dir
    )

    model_config = metadata["config"]["model"]

    image_size = int(metadata["image_size"])

    assert metadata["smoke_test"] is False
    assert model_config["num_classes"] == 9

    print("Architecture:", model_config["name"])
    print("Best epoch:", best_epoch)
    print("Image size:", image_size)
    print("Dropout:", model_config["dropout"])

    # --------------------------------------------------
    # Load original model using verified loader
    # --------------------------------------------------

    model = load_evaluation_model(
        checkpoint_path=checkpoint_path,
        metadata=metadata,
        expected_epoch=best_epoch,
        device=DEVICE
    )

    model.eval()

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert all(
        parameter.dtype == torch.float32
        for parameter in model.parameters()
    )

    print("Model parameters:", parameter_count)
    print("Original model loading: PASSED")

    # --------------------------------------------------
    # Generate deterministic test inputs
    # --------------------------------------------------

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(RANDOM_SEED)

    test_input = torch.randn(
        2,
        3,
        image_size,
        image_size,
        generator=generator
    )

    with torch.inference_mode():

        original_logits = model(
            test_input
        ).detach().cpu()

        original_probabilities = torch.softmax(
            original_logits,
            dim=1
        )

    assert original_logits.shape == (2, 9)

    assert torch.isfinite(
        original_logits
    ).all()

    # --------------------------------------------------
    # Export complete model state dictionary
    # --------------------------------------------------

    model_export_dir = (
        EXPORT_ROOT / experiment
    )

    model_export_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    weights_path = (
        model_export_dir / "model.safetensors"
    )

    state_dict = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }

    save_file(
        state_dict,
        str(weights_path),
        metadata={
            "format": "pt",
            "experiment": experiment,
            "best_epoch": str(best_epoch)
        }
    )

    tensor_count = len(state_dict)

    print("Exported state tensors:", tensor_count)
    print("Safetensors export: PASSED")

    # --------------------------------------------------
    # Verify exact tensor preservation
    # --------------------------------------------------

    exported_state = load_file(
        str(weights_path),
        device="cpu"
    )

    assert set(exported_state) == set(state_dict)

    for name, original_tensor in state_dict.items():

        exported_tensor = exported_state[name]

        assert original_tensor.dtype == exported_tensor.dtype
        assert original_tensor.shape == exported_tensor.shape

        assert torch.equal(
            original_tensor,
            exported_tensor
        ), f"Tensor mismatch: {name}"

    print("Exact tensor equivalence: PASSED")

    # Release original model before loading another
    del exported_tensor
    del original_tensor
    del state_dict
    del model

    gc.collect()

    # --------------------------------------------------
    # Reconstruct model without pretrained downloads
    # --------------------------------------------------

    exported_model = create_model(
        model_name=model_config["name"],
        num_classes=model_config["num_classes"],
        pretrained=False,
        dropout=model_config["dropout"]
    )

    exported_model.load_state_dict(
        exported_state,
        strict=True
    )

    del exported_state

    exported_model.to(DEVICE)
    exported_model.eval()

    gc.collect()

    # --------------------------------------------------
    # Verify exported model numerical equivalence
    # --------------------------------------------------

    with torch.inference_mode():

        exported_logits = exported_model(
            test_input
        ).detach().cpu()

        exported_probabilities = torch.softmax(
            exported_logits,
            dim=1
        )

    max_logit_difference = float(
        (
            original_logits
            - exported_logits
        ).abs().max().item()
    )

    max_probability_difference = float(
        (
            original_probabilities
            - exported_probabilities
        ).abs().max().item()
    )

    prediction_agreement = torch.equal(
        original_probabilities.argmax(dim=1),
        exported_probabilities.argmax(dim=1)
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

    assert prediction_agreement

    print(
        "Maximum logit difference:",
        max_logit_difference
    )

    print(
        "Maximum probability difference:",
        max_probability_difference
    )

    print(
        "Prediction agreement:",
        prediction_agreement
    )

    # --------------------------------------------------
    # Calculate storage reduction
    # --------------------------------------------------

    exported_size = (
        weights_path.stat().st_size
    )

    reduction_percentage = (
        1 - exported_size / original_size
    ) * 100

    exported_hash = calculate_sha256(
        weights_path
    )

    # Verify original checkpoint remains unchanged
    assert calculate_sha256(
        checkpoint_path
    ) == original_hash

    # --------------------------------------------------
    # Save portable model configuration
    # --------------------------------------------------

    configuration = {
        "experiment": experiment,
        "display_name": model_name,
        "architecture": model_config["name"],
        "num_classes": model_config["num_classes"],
        "dropout": model_config["dropout"],
        "image_size": image_size,
        "mean": metadata["mean"],
        "std": metadata["std"],
        "class_mapping": metadata["class_mapping"],
        "best_epoch": best_epoch,
        "parameter_count": parameter_count,
        "weight_format": "safetensors",
        "parameter_precision": "float32",
        "weights_filename": "model.safetensors",
        "weights_sha256": exported_hash,
        "original_checkpoint_sha256": original_hash,
        "original_checkpoint_bytes": original_size,
        "exported_checkpoint_bytes": exported_size,
        "storage_reduction_percentage":
            reduction_percentage,
        "torch_version": str(torch.__version__),
        "retraining": False,
        "quantization": False,
        "original_checkpoint_modified": False
    }

    with open(
        model_export_dir / "model_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    # --------------------------------------------------
    # Save reproducible verification inputs
    # --------------------------------------------------

    np.savez_compressed(
        model_export_dir / "verification_outputs.npz",
        test_input=test_input.numpy(),
        original_logits=original_logits.numpy(),
        exported_logits=exported_logits.numpy(),
        original_probabilities=original_probabilities.numpy(),
        exported_probabilities=exported_probabilities.numpy()
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    verification = {
        "experiment": experiment,
        "model": model_name,
        "best_epoch": best_epoch,
        "parameter_count": parameter_count,
        "original_size_mib":
            original_size / 1024**2,
        "exported_size_mib":
            exported_size / 1024**2,
        "storage_reduction_percentage":
            reduction_percentage,
        "exact_tensor_equivalence": True,
        "max_logit_difference":
            max_logit_difference,
        "max_probability_difference":
            max_probability_difference,
        "prediction_agreement":
            bool(prediction_agreement),
        "original_checkpoint_sha256":
            original_hash,
        "exported_checkpoint_sha256":
            exported_hash,
        "elapsed_seconds": elapsed,
        "status": "PASSED"
    }

    with open(
        model_export_dir / "export_verification.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            verification,
            file,
            indent=4
        )

    print(
        "Exported size:",
        round(exported_size / 1024**2, 2),
        "MiB"
    )

    print(
        "Storage reduction:",
        round(reduction_percentage, 2),
        "%"
    )

    print(
        "Elapsed seconds:",
        round(elapsed, 2)
    )

    print("EXPORT VERIFICATION: PASSED")

    # --------------------------------------------------
    # Release memory
    # --------------------------------------------------

    del exported_model
    del test_input
    del original_logits
    del exported_logits
    del original_probabilities
    del exported_probabilities

    gc.collect()

    return verification


# --------------------------------------------------
# 4. Export all seven models sequentially
# --------------------------------------------------

def main():

    torch.set_num_threads(CPU_THREADS)

    torch.manual_seed(RANDOM_SEED)

    EXPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("LIGHTWEIGHT INFERENCE MODEL EXPORT")
    print("=" * 60)

    print("Device:", DEVICE)
    print("CPU threads:", torch.get_num_threads())
    print("Models:", len(EXPERIMENTS))
    print("Export directory:", EXPORT_ROOT)

    records = []

    for experiment, specification in EXPERIMENTS.items():

        try:

            result = export_model(
                experiment,
                specification
            )

            records.append(result)

        except Exception as error:

            records.append({
                "experiment": experiment,
                "model": specification["display_name"],
                "status": "FAILED",
                "error": str(error)
            })

            pd.DataFrame(records).to_csv(
                EXPORT_ROOT / "export_manifest.csv",
                index=False
            )

            print("\nEXPORT FAILED:", experiment)

            raise

        # Preserve progress after each model
        pd.DataFrame(records).to_csv(
            EXPORT_ROOT / "export_manifest.csv",
            index=False
        )

    results = pd.DataFrame(records)

    assert len(results) == 7

    assert results["status"].eq("PASSED").all()

    original_total = results[
        "original_size_mib"
    ].sum()

    exported_total = results[
        "exported_size_mib"
    ].sum()

    overall_reduction = (
        1 - exported_total / original_total
    ) * 100

    print("\n" + "=" * 60)
    print("FINAL MODEL EXPORT SUMMARY")
    print("=" * 60)

    print(
        results[[
            "model",
            "original_size_mib",
            "exported_size_mib",
            "storage_reduction_percentage",
            "max_probability_difference",
            "status"
        ]].round(6).to_string(index=False)
    )

    print(
        "\nOriginal checkpoint total:",
        round(original_total, 2),
        "MiB"
    )

    print(
        "Exported checkpoint total:",
        round(exported_total, 2),
        "MiB"
    )

    print(
        "Overall storage reduction:",
        round(overall_reduction, 2),
        "%"
    )

    print("Verified models: 7 / 7")
    print("Original checkpoints modified: NO")
    print("Retraining performed: NO")
    print("Quantization performed: NO")

    print("\nALL SEVEN MODEL EXPORTS VERIFIED!")


if __name__ == "__main__":

    main()