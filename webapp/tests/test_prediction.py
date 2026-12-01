
import io
import base64
import secrets

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from PIL import Image
from fastapi.testclient import TestClient

from webapp.main import app
from webapp.api.auth import ALLOWED_ORIGIN
from src.model_registry import DEFAULT_MODEL


def create_test_image():

    rng = np.random.default_rng(42)

    array = rng.integers(
        30,
        240,
        size=(300, 300, 3),
        dtype=np.uint8
    )

    buffer = io.BytesIO()

    Image.fromarray(array).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


def run_tests():

    print("=" * 65)
    print("RETINAAI PREDICTION API INTEGRATION TEST")
    print("=" * 65)

    with TemporaryDirectory() as temp_dir:

        test_db = Path(temp_dir) / "test_prediction.db"

        with patch(
            "webapp.core.database.DATABASE_PATH",
            test_db
        ):

            with TestClient(
                app,
                base_url=ALLOWED_ORIGIN,
                headers={"Origin": ALLOWED_ORIGIN}
            ) as client:

                image_bytes = create_test_image()

                def upload():

                    return {
                        "file": (
                            "technical_test.png",
                            image_bytes,
                            "image/png"
                        )
                    }

                # 1. Authentication protection

                assert client.get(
                    "/api/models"
                ).status_code == 401

                assert client.post(
                    "/api/predict",
                    files=upload()
                ).status_code == 401

                print("Unauthenticated rejection: PASSED")

                # 2. Create temporary test account

                password = secrets.token_urlsafe(24)

                user = {
                    "full_name": "Prediction Test User",
                    "email": "prediction-test@example.com",
                    "password": password
                }

                response = client.post(
                    "/api/auth/register",
                    json=user
                )

                assert response.status_code == 201, response.text

                response = client.post(
                    "/api/auth/login",
                    json={
                        "email": user["email"],
                        "password": password
                    }
                )

                assert response.status_code == 200, response.text

                print("Authenticated session: PASSED")

                # 3. Model availability

                response = client.get("/api/models")

                assert response.status_code == 200

                model_data = response.json()

                assert model_data["total_models"] == 7

                print("Seven-model discovery: PASSED")

                # 4. Classification categories

                response = client.get("/api/models/classes")

                assert response.status_code == 200

                assert response.json()["total_classes"] == 9

                print("Nine-class mapping: PASSED")

                # 5. Invalid model rejection

                response = client.post(
                    "/api/predict",
                    files=upload(),
                    data={"experiment": "invalid_model"}
                )

                assert response.status_code == 400

                print("Invalid model rejection: PASSED")

                # 6. Invalid image rejection

                response = client.post(
                    "/api/predict",
                    files={
                        "file": (
                            "invalid.png",
                            b"not an image",
                            "image/png"
                        )
                    },
                    data={"experiment": DEFAULT_MODEL}
                )

                assert response.status_code == 400, response.text

                print("Invalid image rejection: PASSED")

                # 7. Cross-origin protection

                response = client.post(
                    "/api/predict",
                    files=upload(),
                    headers={
                        "Origin": "https://untrusted.example"
                    }
                )

                assert response.status_code == 403

                print("Cross-origin rejection: PASSED")

                # 8. Test all seven trained models

                passed = 0

                for model in model_data["models"]:

                    experiment = model["experiment"]

                    response = client.post(
                        "/api/predict",
                        files=upload(),
                        data={"experiment": experiment}
                    )

                    assert response.status_code == 200, response.text

                    result = response.json()

                    assert result["experiment"] == experiment

                    probabilities = result["probabilities"]

                    assert len(probabilities) == 9

                    assert sorted(
                        row["label"]
                        for row in probabilities
                    ) == list(range(9))

                    values = np.array([
                        row["probability"]
                        for row in probabilities
                    ])

                    assert np.isfinite(values).all()

                    assert np.isclose(
                        values.sum(),
                        1.0,
                        atol=1e-6
                    )

                    assert result["predicted_class"] == (
                        probabilities[0]["class_name"]
                    )

                    assert result["research_use_only"] is True

                    assert result["clinical_validation"] is False

                    encoded = result["preprocessed_image"]

                    assert encoded.startswith(
                        "data:image/png;base64,"
                    )

                    decoded = base64.b64decode(
                        encoded.split(",", 1)[1]
                    )

                    with Image.open(
                        io.BytesIO(decoded)
                    ) as image:

                        assert image.size == (
                            model["image_size"],
                            model["image_size"]
                        )

                    passed += 1

                    print(
                        f"{model['display_name']}: PASSED"
                    )

                assert passed == 7

                print("\nModels passed:", passed, "/ 7")

    print("Production database modified: NO")
    print("Retraining performed: NO")

    print("\nPREDICTION API INTEGRATION PASSED!")


if __name__ == "__main__":

    run_tests()
