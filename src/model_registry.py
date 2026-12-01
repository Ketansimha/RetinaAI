
import gc
import os
import json
import hashlib
import threading

from pathlib import Path

import torch

from safetensors.torch import load_file

from huggingface_hub import HfApi, hf_hub_download

from src.model import create_model

from src.hf_model_store import (
    HuggingFaceModelStore,
    DEFAULT_REVISION,
    CACHE_DIR
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_ROOT = PROJECT_ROOT / "models" / "inference"

DEVICE = torch.device("cpu")

CPU_THREADS = 4

CLASS_MAPPING = {
    "CSCR": 0,
    "Diabetic Retinopathy": 1,
    "Disc Edema": 2,
    "Glaucoma": 3,
    "Healthy": 4,
    "Macular Scar": 5,
    "Myopia": 6,
    "Retinal Detachment": 7,
    "Retinitis Pigmentosa": 8
}

EXPERIMENT_IDS = [
    "EXP01_custom_cnn_baseline",
    "EXP02_mobilenetv2_baseline",
    "EXP03_inceptionv3_baseline",
    "EXP04_resnet50_baseline",
    "EXP05_vit_baseline",
    "EXP06_swin_tiny_baseline",
    "EXP07_swin_tiny_improved"
]

DEFAULT_MODEL = "EXP07_swin_tiny_improved"


# --------------------------------------------------
# 2. File integrity verification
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
# 3. Model metadata validation
# --------------------------------------------------

def validate_metadata(
    experiment,
    config,
    verification
):

    if config["experiment"] != experiment:
        raise ValueError("Experiment mismatch")

    if config["class_mapping"] != CLASS_MAPPING:
        raise ValueError("Class mapping mismatch")

    if config["num_classes"] != 9:
        raise ValueError("Invalid class count")

    if verification["status"] != "PASSED":
        raise ValueError("Unverified model")

    if verification["exact_tensor_equivalence"] is not True:
        raise ValueError("Tensor equivalence failed")


# --------------------------------------------------
# 4. Local and remote model discovery
# --------------------------------------------------

def discover_models(
    model_root=MODEL_ROOT,
    store=None,
    allow_remote=False
):

    model_root = Path(model_root)

    registry = {}

    store = (
        store
        if store is not None
        else HuggingFaceModelStore()
    )

    remote_files = set()

    if allow_remote:

        store.verify_remote_metadata()

        remote_files = set(
            HfApi().list_repo_files(
                repo_id=store.repo_id,
                revision=store.revision,
                repo_type="model"
            )
        )

    required_files = [
        "model.safetensors",
        "model_config.json",
        "export_verification.json"
    ]

    for experiment in EXPERIMENT_IDS:

        model_dir = model_root / experiment

        config_path = (
            model_dir / "model_config.json"
        )

        weights_path = (
            model_dir / "model.safetensors"
        )

        verification_path = (
            model_dir / "export_verification.json"
        )

        expected = store.models[experiment]["files"]

        local_available = all(
            path.is_file()
            for path in [
                config_path,
                weights_path,
                verification_path
            ]
        )

        if local_available:

            store.verify_file(
                config_path,
                expected["model_config.json"]
            )

            store.verify_file(
                verification_path,
                expected["export_verification.json"]
            )

            source = "local"

        elif allow_remote and all(
            f"{experiment}/{filename}" in remote_files
            for filename in required_files
        ):

            downloaded_metadata = {}

            for filename in [
                "model_config.json",
                "export_verification.json"
            ]:

                path = Path(
                    hf_hub_download(
                        repo_id=store.repo_id,
                        filename=f"{experiment}/{filename}",
                        revision=store.revision,
                        cache_dir=str(CACHE_DIR)
                    )
                )

                store.verify_file(
                    path,
                    expected[filename]
                )

                downloaded_metadata[filename] = path

            config_path = downloaded_metadata[
                "model_config.json"
            ]

            verification_path = downloaded_metadata[
                "export_verification.json"
            ]

            weights_path = None

            source = "huggingface"

        else:

            continue

        config = json.loads(
            config_path.read_text(
                encoding="utf-8-sig"
            )
        )

        verification = json.loads(
            verification_path.read_text(
                encoding="utf-8-sig"
            )
        )

        validate_metadata(
            experiment,
            config,
            verification
        )

        if config["weights_sha256"] != (
            expected["model.safetensors"]["sha256"]
        ):
            raise ValueError(
                f"Manifest fingerprint mismatch: {experiment}"
            )

        registry[experiment] = {
            **config,
            "weights_path": weights_path,
            "config_path": config_path,
            "verification_path": verification_path,
            "size_mib": (
                expected["model.safetensors"]["size_bytes"]
                / 1024**2
            ),
            "source": source
        }

    return registry


# --------------------------------------------------
# 5. Single-model memory manager
# --------------------------------------------------

class ModelManager:

    def __init__(
        self,
        model_root=MODEL_ROOT,
        allow_remote=None,
        revision=None
    ):

        torch.set_num_threads(CPU_THREADS)

        self.model_root = Path(model_root)

        if allow_remote is None:

            allow_remote = (
                os.getenv(
                    "RETINAAI_ALLOW_REMOTE",
                    "0"
                ) == "1"
            )

        self.allow_remote = bool(allow_remote)

        self.revision = (
            revision
            or os.getenv("RETINAAI_HF_REVISION")
            or DEFAULT_REVISION
        )

        self.store = HuggingFaceModelStore(
            revision=self.revision
        )

        self.registry = discover_models(
            model_root=self.model_root,
            store=self.store,
            allow_remote=self.allow_remote
        )

        self._model = None

        self._current_experiment = None

        self.lock = threading.RLock()

    def available_models(self):

        return {
            experiment: metadata["display_name"]
            for experiment, metadata
            in self.registry.items()
        }

    def get_metadata(self, experiment):

        if experiment not in self.registry:

            raise ValueError(
                f"Model unavailable: {experiment}"
            )

        return self.registry[experiment].copy()

    def unload_model(self):

        with self.lock:

            self._model = None

            self._current_experiment = None

            gc.collect()

    def load_model(self, experiment):

        with self.lock:

            if experiment not in self.registry:

                raise ValueError(
                    f"Unknown model: {experiment}"
                )

            if (
                self._model is not None
                and self._current_experiment == experiment
            ):

                return self._model

            self.unload_model()

            metadata = self.registry[experiment]

            expected = self.store.models[
                experiment
            ]["files"]

            if metadata["source"] == "local":

                weights_path = metadata["weights_path"]

            else:

                if not self.allow_remote:

                    raise RuntimeError(
                        "Remote downloading is disabled"
                    )

                weights_path = Path(
                    hf_hub_download(
                        repo_id=self.store.repo_id,
                        filename=(
                            f"{experiment}/model.safetensors"
                        ),
                        revision=self.revision,
                        cache_dir=str(CACHE_DIR)
                    )
                )

            # Verify against the trusted local manifest.
            self.store.verify_file(
                weights_path,
                expected["model.safetensors"]
            )

            model = create_model(
                model_name=metadata["architecture"],
                num_classes=metadata["num_classes"],
                pretrained=False,
                dropout=metadata["dropout"]
            )

            state_dict = load_file(
                str(weights_path),
                device="cpu"
            )

            model.load_state_dict(
                state_dict,
                strict=True
            )

            del state_dict

            model.to(DEVICE)

            model.eval()

            self._model = model

            self._current_experiment = experiment

            gc.collect()

            return self._model

    @property
    def current_experiment(self):

        return self._current_experiment


# --------------------------------------------------
# 6. Command-line registry verification
# --------------------------------------------------

if __name__ == "__main__":

    manager = ModelManager()

    print("=" * 65)
    print("RETINAAI HYBRID MODEL REGISTRY")
    print("=" * 65)

    print(
        "Remote loading enabled:",
        manager.allow_remote
    )

    for experiment, metadata in manager.registry.items():

        print(
            f"{experiment} | "
            f"{metadata['display_name']} | "
            f"{metadata['size_mib']:.2f} MiB | "
            f"Source: {metadata['source']}"
        )

    print(
        "\nAvailable models:",
        len(manager.registry),
        "/ 7"
    )

    assert len(manager.registry) == 7

    print("HYBRID MODEL REGISTRY VERIFIED!")
