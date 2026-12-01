
from pathlib import Path
from huggingface_hub import hf_hub_download
import hashlib
import json


ROOT = Path(__file__).resolve().parents[1]

REPO_ID = "Ketansimha/RetinaAI-Models"

# Verified repository revision containing all seven model weights.
DEFAULT_REVISION = "01c0f49a9e60e8a975f5795cf1f05f7a1b7691d2"
LOCAL_MODEL_ROOT = ROOT / "models/inference"

MANIFEST_PATH = ROOT / "configs/hf_model_manifest.json"

CACHE_DIR = ROOT / "backups/hf_download_cache"


def calculate_sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


class HuggingFaceModelStore:

    def __init__(self, revision=DEFAULT_REVISION):

        self.repo_id = REPO_ID
        self.revision = revision

        self.manifest = json.loads(
            MANIFEST_PATH.read_text(
                encoding="utf-8-sig"
            )
        )

        self.models = {
            model["experiment"]: model
            for model in self.manifest["models"]
        }

        if len(self.models) != 7:
            raise ValueError("Invalid model manifest")

        CACHE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

    def available_models(self):

        return list(self.models.keys())

    def verify_file(self, path, metadata):

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size != metadata["size_bytes"]:
            raise ValueError(
                f"File size mismatch: {path.name}"
            )

        if calculate_sha256(path) != metadata["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch: {path.name}"
            )

        return True

    def verify_remote_metadata(self):

        remote_manifest = hf_hub_download(
            repo_id=self.repo_id,
            filename="model_manifest.json",
            revision=self.revision,
            cache_dir=str(CACHE_DIR)
        )

        remote_mapping = hf_hub_download(
            repo_id=self.repo_id,
            filename="class_mapping.json",
            revision=self.revision,
            cache_dir=str(CACHE_DIR)
        )

        if calculate_sha256(remote_manifest) != (
            calculate_sha256(MANIFEST_PATH)
        ):
            raise ValueError(
                "Remote manifest does not match trusted manifest"
            )

        expected_mapping = json.loads(
            (ROOT / "configs/class_mapping.json").read_text(
                encoding="utf-8-sig"
            )
        )

        actual_mapping = json.loads(
            Path(remote_mapping).read_text(
                encoding="utf-8-sig"
            )
        )

        if actual_mapping != expected_mapping:
            raise ValueError("Remote class mapping mismatch")

        return {
            "repository": self.repo_id,
            "revision": self.revision,
            "models": len(self.models),
            "manifest_verified": True,
            "class_mapping_verified": True
        }

    def get_model_files(
        self,
        experiment,
        allow_remote=False
    ):

        if experiment not in self.models:
            raise ValueError(
                f"Unknown experiment: {experiment}"
            )

        model = self.models[experiment]

        required_files = [
            "model.safetensors",
            "model_config.json",
            "export_verification.json"
        ]

        local_files = {
            filename: LOCAL_MODEL_ROOT / experiment / filename
            for filename in required_files
        }

        if all(
            path.is_file()
            for path in local_files.values()
        ):

            for filename, path in local_files.items():

                self.verify_file(
                    path,
                    model["files"][filename]
                )

            return {
                "experiment": experiment,
                "source": "local",
                "files": local_files
            }

        if not allow_remote:

            raise FileNotFoundError(
                "Local model files unavailable. "
                "Remote downloading is disabled."
            )

        self.verify_remote_metadata()

        downloaded_files = {}

        for filename in required_files:

            path = Path(
                hf_hub_download(
                    repo_id=self.repo_id,
                    filename=f"{experiment}/{filename}",
                    revision=self.revision,
                    cache_dir=str(CACHE_DIR)
                )
            )

            self.verify_file(
                path,
                model["files"][filename]
            )

            downloaded_files[filename] = path

        return {
            "experiment": experiment,
            "source": "huggingface",
            "files": downloaded_files
        }
