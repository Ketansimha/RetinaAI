
import json

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from datetime import datetime, timezone

from src.hf_model_store import (
    HuggingFaceModelStore,
    DEFAULT_REVISION,
    calculate_sha256
)


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_REVISION = (
    "01c0f49a9e60e8a975f5795cf1f05f7a1b7691d2"
)

OUTPUT = (
    ROOT / "backups" /
    "huggingface_model_store_test.json"
)


def run_tests():

    print("=" * 65)
    print("RETINAAI REMOTE MODEL STORE TEST")
    print("=" * 65)

    assert DEFAULT_REVISION == EXPECTED_REVISION

    store = HuggingFaceModelStore(
        revision=EXPECTED_REVISION
    )

    metadata = store.verify_remote_metadata()

    assert metadata["manifest_verified"]
    assert metadata["class_mapping_verified"]
    assert metadata["models"] == 7

    print("Pinned revision: VERIFIED")
    print("Remote manifest: VERIFIED")
    print("Remote class mapping: VERIFIED")

    experiments = store.available_models()

    assert len(experiments) == 7

    results = []

    with TemporaryDirectory() as temp_dir:

        empty_root = Path(temp_dir)

        assert not any(empty_root.iterdir())

        with patch(
            "src.hf_model_store.LOCAL_MODEL_ROOT",
            empty_root
        ):

            # Verify remote-disabled behavior.

            try:

                store.get_model_files(
                    experiments[0],
                    allow_remote=False
                )

            except FileNotFoundError:

                print(
                    "Remote-disabled protection: PASSED"
                )

            else:

                raise AssertionError(
                    "Remote-disabled protection failed"
                )

            # Verify all seven remotely hosted models.

            for experiment in experiments:

                print("\nTesting:", experiment)

                result = store.get_model_files(
                    experiment,
                    allow_remote=True
                )

                assert result["experiment"] == experiment

                assert result["source"] == "huggingface"

                assert len(result["files"]) == 3

                verified_files = []

                for filename, path in (
                    result["files"].items()
                ):

                    path = Path(path)

                    expected = (
                        store.models[experiment]
                        ["files"][filename]
                    )

                    assert path.is_file()

                    assert store.verify_file(
                        path,
                        expected
                    )

                    verified_files.append({
                        "filename": filename,
                        "size_bytes": path.stat().st_size,
                        "sha256": calculate_sha256(path),
                        "status": "PASSED"
                    })

                    print(f"  {filename}: VERIFIED")

                results.append({
                    "experiment": experiment,
                    "source": result["source"],
                    "verified_files": verified_files,
                    "status": "PASSED"
                })

                print("  Remote fallback: PASSED")

            assert not any(empty_root.iterdir())

    # Confirm unknown experiments are rejected.

    try:

        store.get_model_files(
            "invalid_experiment",
            allow_remote=True
        )

    except ValueError:

        print("\nUnknown experiment rejection: PASSED")

    else:

        raise AssertionError(
            "Unknown experiment was not rejected"
        )

    # Save verification evidence.

    summary = {
        "repository": store.repo_id,
        "revision": store.revision,
        "models_verified": len(results),
        "artifacts_verified": sum(
            len(item["verified_files"])
            for item in results
        ),
        "remote_fallback": "PASSED",
        "manifest_verification": "PASSED",
        "class_mapping_verification": "PASSED",
        "remote_disabled_protection": "PASSED",
        "unknown_experiment_rejection": "PASSED",
        "original_models_modified": False,
        "retraining_performed": False,
        "remote_inference": "PENDING",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "results": results
    }

    OUTPUT.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("REMOTE MODEL STORE TEST SUMMARY")
    print("=" * 65)

    print("Models verified:", len(results), "/ 7")

    print(
        "Artifacts verified:",
        summary["artifacts_verified"],
        "/ 21"
    )

    print("Remote fallback: PASSED")
    print("Remote-disabled protection: PASSED")
    print("Original local models modified: NO")
    print("Retraining performed: NO")
    print("Remote model inference: PENDING")
    print("Summary saved:", OUTPUT)

    print("\nREMOTE MODEL STORE TEST PASSED!")


if __name__ == "__main__":

    run_tests()
