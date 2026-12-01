
import secrets

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from fastapi.testclient import TestClient

from webapp.main import app

from webapp.api.auth import ALLOWED_ORIGIN

from src.model_registry import (
    EXPERIMENT_IDS,
    DEFAULT_MODEL
)


def run_tests():

    print("=" * 65)
    print("RETINAAI RESEARCH API INTEGRATION TEST")
    print("=" * 65)

    with TemporaryDirectory() as temp_dir:

        test_db = Path(temp_dir) / "test_research.db"

        with patch(
            "webapp.core.database.DATABASE_PATH",
            test_db
        ):

            with TestClient(
                app,
                base_url=ALLOWED_ORIGIN,
                headers={"Origin": ALLOWED_ORIGIN}
            ) as client:

                endpoints = [

                    "/api/research/overview",

                    "/api/research/comparison",

                    f"/api/research/confusion/{DEFAULT_MODEL}",

                    f"/api/research/training/{DEFAULT_MODEL}",

                    f"/api/research/roc/{DEFAULT_MODEL}",

                    "/api/research/statistics",

                    "/api/research/explainability",

                    "/api/research/benchmark",

                    "/api/research/classwise"
                ]

                # 1. Authentication protection.

                for endpoint in endpoints:

                    response = client.get(endpoint)

                    assert response.status_code == 401

                print(
                    "All nine endpoints protected: PASSED"
                )

                password = secrets.token_urlsafe(24)

                user = {
                    "full_name": "Research Test User",
                    "email": "research-test@example.com",
                    "password": password
                }

                response = client.post(
                    "/api/auth/register",
                    json=user
                )

                assert response.status_code == 201

                response = client.post(
                    "/api/auth/login",
                    json={
                        "email": user["email"],
                        "password": password
                    }
                )

                assert response.status_code == 200

                print("Authenticated session: PASSED")

                # 2. Research overview.

                response = client.get(
                    "/api/research/overview"
                )

                assert response.status_code == 200

                overview = response.json()

                assert overview["research_use_only"] is True

                assert overview["clinical_validation"] is False

                assert overview["overview"][
                    "trained_models"
                ] == 7

                assert overview["overview"][
                    "internal_test_images"
                ] == 655

                assert overview["overview"][
                    "external_primary_images"
                ] == 4615

                assert len(overview["class_names"]) == 9

                print("Research overview: PASSED")

                # 3. Model comparison.

                response = client.get(
                    "/api/research/comparison"
                )

                assert response.status_code == 200

                comparison = response.json()

                assert len(comparison["internal"]) == 7

                assert len(comparison["external"]) == 7

                assert len(
                    comparison["matched_internal"]
                ) == 7

                improved = next(
                    row
                    for row in comparison["internal"]
                    if row["experiment"] == DEFAULT_MODEL
                )

                assert np.isclose(
                    improved["accuracy"],
                    0.861069,
                    atol=1e-6
                )

                assert np.isclose(
                    improved["macro_f1"],
                    0.858821,
                    atol=1e-6
                )

                external_improved = next(
                    row
                    for row in comparison["external"]
                    if row["experiment"] == DEFAULT_MODEL
                )

                assert np.isclose(
                    external_improved["accuracy"],
                    0.23185265438786565,
                    atol=1e-9
                )

                print("Model comparison: PASSED")

                print(
                    "Original research metric consistency: PASSED"
                )

                # 4. Test all seven experiments.

                for experiment in EXPERIMENT_IDS:

                    response = client.get(
                        f"/api/research/confusion/{experiment}",
                        params={"cohort": "internal"}
                    )

                    assert response.status_code == 200

                    matrix = np.array(
                        response.json()["matrix"]
                    )

                    assert matrix.shape == (9, 9)

                    assert matrix.sum() == 655

                    response = client.get(
                        f"/api/research/confusion/{experiment}",
                        params={"cohort": "external"}
                    )

                    assert response.status_code == 200

                    matrix = np.array(
                        response.json()["matrix"]
                    )

                    assert matrix.shape == (4, 9)

                    assert matrix.sum() == 4615

                    response = client.get(
                        f"/api/research/training/{experiment}"
                    )

                    assert response.status_code == 200

                    history = response.json()

                    assert history["epochs"] == len(
                        history["history"]
                    )

                    assert history["epochs"] > 0

                    response = client.get(
                        f"/api/research/roc/{experiment}"
                    )

                    assert response.status_code == 200

                    curves = response.json()["curves"]

                    assert len(curves) == 9

                    for curve in curves:

                        assert 0 <= curve["auc"] <= 1

                        assert len(curve["fpr"]) == len(
                            curve["tpr"]
                        )

                    print(
                        f"{experiment}: PASSED"
                    )

                # 5. Statistical analysis.

                response = client.get(
                    "/api/research/statistics"
                )

                assert response.status_code == 200

                statistics = response.json()

                assert len(
                    statistics["confidence_intervals"]
                ) == 28

                assert len(
                    statistics["paired_swin_comparison"]
                ) == 4

                print("Statistical analysis: PASSED")

                # 6. Grad-CAM evaluation.

                response = client.get(
                    "/api/research/explainability"
                )

                assert response.status_code == 200

                explanation = response.json()

                assert explanation["background_activation"]

                assert explanation["faithfulness"]

                print("Grad-CAM evaluation: PASSED")

                # 7. CPU application benchmarks.

                response = client.get(
                    "/api/research/benchmark"
                )

                assert response.status_code == 200

                benchmarks = response.json()["models"]

                assert len(benchmarks) == 7

                total_images = sum(
                    row["images"]
                    for row in benchmarks
                )

                matching_predictions = sum(
                    row["matching_predictions"]
                    for row in benchmarks
                )

                assert total_images == 189

                assert matching_predictions == 188

                print("Inference benchmarks: PASSED")

                # 8. Classwise evaluation.

                response = client.get(
                    "/api/research/classwise"
                )

                assert response.status_code == 200

                assert response.json()["records"]

                print("Classwise evaluation: PASSED")

                # 9. Invalid experiment rejection.

                for endpoint in [
                    "confusion",
                    "training",
                    "roc"
                ]:

                    response = client.get(
                        f"/api/research/{endpoint}/invalid_model"
                    )

                    assert response.status_code == 404

                print("Invalid experiment rejection: PASSED")

                response = client.get(
                    f"/api/research/confusion/{DEFAULT_MODEL}",
                    params={"cohort": "invalid"}
                )

                assert response.status_code == 422

                print("Invalid cohort rejection: PASSED")

                # 10. Verify private fields are not exposed.

                forbidden_keys = {

                    "image_path",
                    "file_path",
                    "patient_id",
                    "group_id",
                    "source_files",
                    "password_hash",
                    "token_hash",
                    "weights_path"
                }

                def inspect_keys(value):

                    if isinstance(value, dict):

                        assert not (
                            set(value) & forbidden_keys
                        )

                        for item in value.values():

                            inspect_keys(item)

                    elif isinstance(value, list):

                        for item in value:

                            inspect_keys(item)

                for endpoint in endpoints:

                    response = client.get(endpoint)

                    assert response.status_code == 200

                    inspect_keys(response.json())

                print("Private field exclusion: PASSED")

                # 11. Verify logout revokes access.

                response = client.post(
                    "/api/auth/logout"
                )

                assert response.status_code == 200

                response = client.get(
                    "/api/research/overview"
                )

                assert response.status_code == 401

                print("Post-logout access rejection: PASSED")

    print("\nProduction database modified: NO")
    print("Model retraining performed: NO")

    print("\nRESEARCH API INTEGRATION PASSED!")


if __name__ == "__main__":

    run_tests()
