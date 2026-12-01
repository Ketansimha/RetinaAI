
import os

from pathlib import Path
from functools import lru_cache

from src.model_registry import (
    ModelManager,
    MODEL_ROOT,
    DEFAULT_MODEL,
    CLASS_MAPPING
)

from src.inference import RetinalInferenceEngine

from src.explainability import RetinalExplainabilityEngine


# ==========================================
# 1. MODEL SERVICE INITIALIZATION
# ==========================================

@lru_cache(maxsize=1)
def initialize_model_service():

    allow_remote = (
        os.getenv(
            "RETINAAI_ALLOW_REMOTE",
            "0"
        ) == "1"
    )

    model_root = Path(
        os.getenv(
            "RETINAAI_MODEL_ROOT",
            str(MODEL_ROOT)
        )
    ).resolve()

    manager = ModelManager(
        model_root=model_root,
        allow_remote=allow_remote
    )

    available = manager.available_models()

    if not available:

        raise RuntimeError(
            "No verified RetinaAI models are available."
        )

    if DEFAULT_MODEL not in available:

        raise RuntimeError(
            "The default RetinaAI model is unavailable."
        )

    inference_engine = RetinalInferenceEngine(
        manager=manager
    )

    explainability_engine = RetinalExplainabilityEngine(
        manager=manager
    )

    local_count = sum(
        manager.get_metadata(experiment)["source"]
        == "local"
        for experiment in available
    )

    remote_count = sum(
        manager.get_metadata(experiment)["source"]
        == "huggingface"
        for experiment in available
    )

    print("=" * 65)
    print("RETINAAI MODEL SERVICE INITIALIZED")
    print("=" * 65)

    print("Available models:", len(available))
    print("Local models:", local_count)
    print("Remote models:", remote_count)
    print("Device: CPU")

    print(
        "Remote loading:",
        "Enabled" if allow_remote else "Disabled"
    )

    print(
        "Model loading mode:",
        "Hybrid" if allow_remote else "Local only"
    )

    if allow_remote:

        print(
            "Hugging Face revision:",
            manager.revision
        )

    print("Shared model manager: Enabled")

    return {
        "manager": manager,
        "inference": inference_engine,
        "explainability": explainability_engine
    }


# ==========================================
# 2. AVAILABLE MODEL INFORMATION
# ==========================================

def get_available_models():

    service = initialize_model_service()

    manager = service["manager"]

    explanation = service["explainability"]

    models = []

    for experiment, name in (
        manager.available_models().items()
    ):

        metadata = manager.get_metadata(
            experiment
        )

        models.append({
            "experiment": experiment,
            "display_name": name,
            "architecture": metadata["architecture"],
            "num_classes": metadata["num_classes"],
            "image_size": metadata["image_size"],
            "best_epoch": metadata["best_epoch"],
            "parameter_count": metadata["parameter_count"],
            "size_mib": metadata["size_mib"],
            "source": metadata["source"],
            "gradcam_supported": (
                explanation.supports_gradcam(
                    experiment
                )
            )
        })

    return {
        "models": models,
        "total_models": len(models),
        "default_model": DEFAULT_MODEL,
        "device": "cpu",
        "remote_loading": manager.allow_remote,
        "loading_mode": (
            "hybrid"
            if manager.allow_remote
            else "local"
        )
    }


# ==========================================
# 3. CLASS INFORMATION
# ==========================================

def get_class_names():

    return [
        {
            "label": label,
            "class_name": name
        }
        for name, label in sorted(
            CLASS_MAPPING.items(),
            key=lambda item: item[1]
        )
    ]


# ==========================================
# 4. COMMAND-LINE VERIFICATION
# ==========================================

if __name__ == "__main__":

    try:

        result = get_available_models()

        for model in result["models"]:

            print(
                model["display_name"],
                "|",
                model["image_size"],
                "px | Grad-CAM:",
                model["gradcam_supported"],
                "| Source:",
                model["source"]
            )

        assert result["total_models"] == 7

        assert len(get_class_names()) == 9

        assert sum(
            model["gradcam_supported"]
            for model in result["models"]
        ) == 2

        print(
            "\nLoading mode:",
            result["loading_mode"]
        )

        print("\nMODEL SERVICE VERIFIED!")

    finally:

        if initialize_model_service.cache_info().currsize:

            initialize_model_service()[
                "manager"
            ].unload_model()

            initialize_model_service.cache_clear()
