
import gc
import json
import time

import numpy as np
import torch

from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

from src.model_registry import (
    ModelManager,
    EXPERIMENT_IDS,
    DEFAULT_MODEL
)

from src.hf_model_store import (
    LOCAL_MODEL_ROOT,
    DEFAULT_REVISION
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_REVISION = (
    "01c0f49a9e60e8a975f5795cf1f05f7a1b7691d2"
)

OUTPUT = (
    ROOT / "backups" /
    "huggingface_remote_inference_test.json"
)

RTOL = 1e-4
ATOL = 1e-5


def run_tests():

    start_time = time.perf_counter()

    print("=" * 65)
    print("RETINAAI REMOTE MODEL INFERENCE TEST")
    print("=" * 65)

    assert DEFAULT_REVISION == EXPECTED_REVISION

    print("Pinned revision:", EXPECTED_REVISION)

    # ======================================
    # 2. VERIFY LOCAL MODEL PRIORITY
    # ======================================

    print("\n" + "=" * 65)
    print("TEST 1: LOCAL MODEL PRIORITY")
    print("=" * 65)

    local_manager = ModelManager(
        allow_remote=True,
        revision=EXPECTED_REVISION
    )

    assert local_manager.allow_remote is True

    assert len(
        local_manager.available_models()
    ) == 7

    for experiment in EXPERIMENT_IDS:

        metadata = local_manager.get_metadata(
            experiment
        )

        assert metadata["source"] == "local"

        print(
            experiment,
            ": LOCAL PRIORITY PASSED"
        )

    local_manager.unload_model()

    del local_manager

    gc.collect()

    # ======================================
    # 3. SIMULATE REMOTE-ONLY ENVIRONMENT
    # ======================================

    results = []

    with TemporaryDirectory() as temp_dir:

        empty_root = Path(temp_dir)

        assert not any(empty_root.iterdir())

        print("\n" + "=" * 65)
        print("TEST 2: REMOTE-ONLY DISCOVERY")
        print("=" * 65)

        remote_manager = ModelManager(
            model_root=empty_root,
            allow_remote=True,
            revision=EXPECTED_REVISION
        )

        assert remote_manager.allow_remote is True

        assert (
            remote_manager.revision
            == EXPECTED_REVISION
        )

        available = (
            remote_manager.available_models()
        )

        assert set(available) == set(
            EXPERIMENT_IDS
        )

        print(
            "Remote models discovered:",
            len(available),
            "/ 7"
        )

        for experiment in EXPERIMENT_IDS:

            metadata = remote_manager.get_metadata(
                experiment
            )

            assert (
                metadata["source"]
                == "huggingface"
            )

            assert metadata["weights_path"] is None

            print(
                experiment,
                ": REMOTE SOURCE VERIFIED"
            )

        # ==================================
        # 4. EXECUTE ALL SEVEN MODELS
        # ==================================

        print("\n" + "=" * 65)
        print("TEST 3: REMOTE INFERENCE EQUIVALENCE")
        print("=" * 65)

        try:

            for experiment in EXPERIMENT_IDS:

                print("\nTesting:", experiment)

                # Load remote model.

                load_start = time.perf_counter()

                model = remote_manager.load_model(
                    experiment
                )

                load_ms = (
                    time.perf_counter() - load_start
                ) * 1000

                assert (
                    remote_manager.current_experiment
                    == experiment
                )

                assert not model.training

                assert (
                    next(model.parameters())
                    .device.type == "cpu"
                )

                assert (
                    remote_manager.load_model(experiment)
                    is model
                )

                print("Remote model loading: PASSED")
                print("Model reuse: PASSED")

                # Read original reference tensors only.
                # No local weights are loaded.

                reference_path = (
                    LOCAL_MODEL_ROOT
                    / experiment
                    / "verification_outputs.npz"
                )

                with np.load(
                    reference_path,
                    allow_pickle=False
                ) as reference:

                    inputs = torch.from_numpy(
                        reference["test_input"]
                    ).float()

                    expected_logits = (
                        reference["exported_logits"]
                    )

                # Execute neural network inference.

                inference_start = (
                    time.perf_counter()
                )

                with torch.inference_mode():

                    logits = (
                        model(inputs).cpu().numpy()
                    )

                inference_ms = (
                    time.perf_counter()
                    - inference_start
                ) * 1000

                # Verify output structure.

                assert (
                    logits.shape
                    == expected_logits.shape
                )

                assert logits.shape[1] == 9

                assert np.isfinite(logits).all()

                # Compare against original outputs.

                np.testing.assert_allclose(
                    logits,
                    expected_logits,
                    rtol=RTOL,
                    atol=ATOL
                )

                np.testing.assert_array_equal(
                    logits.argmax(axis=1),
                    expected_logits.argmax(axis=1)
                )

                max_difference = float(
                    np.max(
                        np.abs(
                            logits - expected_logits
                        )
                    )
                )

                exact_match = bool(
                    np.array_equal(
                        logits,
                        expected_logits
                    )
                )

                print(
                    "Reference logit comparison: PASSED"
                )

                print(
                    "Prediction agreement: PASSED"
                )

                print(
                    "Maximum logit difference:",
                    max_difference
                )

                print(
                    "Exact numerical match:",
                    exact_match
                )

                print(
                    "Model loading:",
                    f"{load_ms:.2f} ms"
                )

                print(
                    "Reference forward pass:",
                    f"{inference_ms:.2f} ms"
                )

                results.append({
                    "experiment": experiment,
                    "source": "huggingface",
                    "logit_shape": list(logits.shape),
                    "max_logit_difference": (
                        max_difference
                    ),
                    "exact_logit_match": exact_match,
                    "prediction_agreement": True,
                    "model_loading_ms": load_ms,
                    "reference_forward_ms": (
                        inference_ms
                    ),
                    "status": "PASSED"
                })

                del model
                del inputs
                del logits
                del expected_logits

                remote_manager.unload_model()

                assert (
                    remote_manager.current_experiment
                    is None
                )

                gc.collect()

                print("Model unloading: PASSED")

            assert len(results) == 7

            assert not any(empty_root.iterdir())

            # Unknown model rejection.

            try:

                remote_manager.load_model(
                    "invalid_experiment"
                )

            except ValueError:

                print(
                    "\nUnknown model rejection: PASSED"
                )

            else:

                raise AssertionError(
                    "Unknown model was accepted"
                )

        finally:

            remote_manager.unload_model()

        del remote_manager

        gc.collect()

        # ==================================
        # 5. REMOTE-DISABLED PROTECTION
        # ==================================

        print("\n" + "=" * 65)
        print("TEST 4: REMOTE-DISABLED PROTECTION")
        print("=" * 65)

        disabled_manager = ModelManager(
            model_root=empty_root,
            allow_remote=False
        )

        assert len(
            disabled_manager.available_models()
        ) == 0

        try:

            disabled_manager.load_model(
                DEFAULT_MODEL
            )

        except ValueError:

            print(
                "Remote-disabled protection: PASSED"
            )

        else:

            raise AssertionError(
                "Remote-disabled protection failed"
            )

        disabled_manager.unload_model()

    # ======================================
    # 6. SAVE FINAL VERIFICATION EVIDENCE
    # ======================================

    elapsed = (
        time.perf_counter() - start_time
    )

    exact_matches = sum(
        item["exact_logit_match"]
        for item in results
    )

    maximum_difference = max(
        item["max_logit_difference"]
        for item in results
    )

    summary = {
        "repository": "Ketansimha/RetinaAI-Models",
        "revision": EXPECTED_REVISION,
        "device": "cpu",
        "models_tested": 7,
        "models_passed": len(results),
        "exact_logit_matches": exact_matches,
        "maximum_logit_difference": (
            maximum_difference
        ),
        "rtol": RTOL,
        "atol": ATOL,
        "local_priority": "PASSED",
        "remote_discovery": "PASSED",
        "remote_inference": "PASSED",
        "prediction_agreement": "PASSED",
        "remote_disabled_protection": "PASSED",
        "unknown_model_rejection": "PASSED",
        "local_model_weights_used_in_remote_test": (
            False
        ),
        "original_models_modified": False,
        "retraining_performed": False,
        "execution_time_seconds": elapsed,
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
    print("FINAL REMOTE INFERENCE SUMMARY")
    print("=" * 65)

    print(
        "Models passed:",
        len(results),
        "/ 7"
    )

    print(
        "Exact logit matches:",
        exact_matches,
        "/ 7"
    )

    print(
        "Maximum logit difference:",
        maximum_difference
    )

    print("Local model priority: PASSED")
    print("Remote model discovery: PASSED")
    print("Remote model inference: PASSED")
    print("Reference predictions: VERIFIED")
    print("Model reuse and unloading: VERIFIED")
    print("Remote-disabled protection: PASSED")

    print(
        "Local model weights used in remote test: NO"
    )

    print("Original models modified: NO")
    print("Retraining performed: NO")

    print(
        "Execution time:",
        f"{elapsed:.2f} seconds"
    )

    print("Summary saved:", OUTPUT)

    print("\nREMOTE-ENABLED REGISTRY TEST PASSED!")


if __name__ == "__main__":

    run_tests()
