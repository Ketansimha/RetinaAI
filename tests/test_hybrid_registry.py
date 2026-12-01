
import gc
import numpy as np
import torch

from src.model_registry import (
    ModelManager,
    EXPERIMENT_IDS
)

from src.hf_model_store import LOCAL_MODEL_ROOT


manager = ModelManager(
    allow_remote=False
)

assert len(manager.available_models()) == 7

print("=" * 65)
print("RETINAAI HYBRID REGISTRY INTEGRATION TEST")
print("=" * 65)

passed = 0

for experiment in EXPERIMENT_IDS:

    print("\nTesting:", experiment)

    metadata = manager.get_metadata(experiment)

    assert metadata["source"] == "local"

    model = manager.load_model(experiment)

    assert manager.current_experiment == experiment

    assert manager.load_model(experiment) is model

    reference = np.load(
        LOCAL_MODEL_ROOT
        / experiment
        / "verification_outputs.npz",
        allow_pickle=False
    )

    inputs = torch.from_numpy(
        reference["test_input"]
    ).float()

    expected_logits = reference[
        "exported_logits"
    ]

    with torch.inference_mode():

        logits = model(inputs).cpu().numpy()

    assert logits.shape == expected_logits.shape

    assert np.isfinite(logits).all()

    np.testing.assert_allclose(
        logits,
        expected_logits,
        rtol=1e-4,
        atol=1e-5
    )

    np.testing.assert_array_equal(
        logits.argmax(axis=1),
        expected_logits.argmax(axis=1)
    )

    print("Model loading: PASSED")

    print("Model reuse: PASSED")

    print("Reference logit comparison: PASSED")

    print("Prediction agreement: PASSED")

    print(
        "Maximum logit difference:",
        float(
            np.max(
                np.abs(logits - expected_logits)
            )
        )
    )

    del model, inputs, logits

    reference.close()

    manager.unload_model()

    assert manager.current_experiment is None

    print("Model unload: PASSED")

    gc.collect()

    passed += 1

print("\n" + "=" * 65)
print("FINAL INTEGRATION TEST SUMMARY")
print("=" * 65)

print(f"Models passed: {passed}/7")
print("Remote loading enabled: NO")
print("Reference predictions: VERIFIED")
print("Model unloading: VERIFIED")
print("Original checkpoints modified: NO")
print("Retraining performed: NO")

assert passed == 7

print("\nHYBRID REGISTRY INTEGRATION PASSED!")
