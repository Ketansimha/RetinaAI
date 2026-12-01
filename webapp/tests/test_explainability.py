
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

from webapp.tests.test_prediction import create_test_image


SUPPORTED_MODELS = [
    "EXP06_swin_tiny_baseline",
    "EXP07_swin_tiny_improved"
]


def verify_image(encoded):

    assert encoded.startswith(
        "data:image/png;base64,"
    )

    decoded = base64.b64decode(
        encoded.split(",", 1)[1]
    )

    with Image.open(io.BytesIO(decoded)) as image:

        assert image.size == (224, 224)

        assert image.mode == "RGB"

        image.verify()


def run_tests():

    print("=" * 65)
    print("RETINAAI GRAD-CAM API INTEGRATION TEST")
    print("=" * 65)

    with TemporaryDirectory() as temp_dir:

        test_db = Path(temp_dir) / "test_gradcam.db"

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

                assert client.post(
                    "/api/gradcam",
                    files=upload()
                ).status_code == 401

                print(
                    "Unauthenticated rejection: PASSED"
                )

                password = secrets.token_urlsafe(24)

                user = {
                    "full_name": "GradCAM Test User",
                    "email": "gradcam-test@example.com",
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

                response = client.post(
                    "/api/gradcam",
                    files=upload(),
                    data={
                        "experiment":
                            "EXP01_custom_cnn_baseline"
                    }
                )

                assert response.status_code == 400

                print("Unsupported model rejection: PASSED")

                response = client.post(
                    "/api/gradcam",
                    files=upload(),
                    data={"target_class": 15}
                )

                assert response.status_code == 400

                print("Invalid target rejection: PASSED")

                response = client.post(
                    "/api/gradcam",
                    files=upload(),
                    data={"alpha": 1.5}
                )

                assert response.status_code == 422

                print("Invalid opacity rejection: PASSED")

                response = client.post(
                    "/api/gradcam",
                    files=upload(),
                    headers={
                        "Origin":
                            "https://untrusted.example"
                    }
                )

                assert response.status_code == 403

                print("Cross-origin rejection: PASSED")

                response = client.post(
                    "/api/gradcam",
                    files={
                        "file": (
                            "invalid.png",
                            b"not an image",
                            "image/png"
                        )
                    }
                )

                assert response.status_code == 400

                print("Invalid image rejection: PASSED")

                passed = 0

                for experiment in SUPPORTED_MODELS:

                    print("\nTesting:", experiment)

                    prediction = client.post(
                        "/api/predict",
                        files=upload(),
                        data={"experiment": experiment}
                    )

                    assert prediction.status_code == 200

                    prediction_data = prediction.json()

                    response = client.post(
                        "/api/gradcam",
                        files=upload(),
                        data={
                            "experiment": experiment,
                            "alpha": 0.40
                        }
                    )

                    assert response.status_code == 200, (
                        response.text
                    )

                    result = response.json()

                    assert result["experiment"] == experiment

                    assert result["native_shape"] == [7, 7]

                    assert result["heatmap_shape"] == [
                        224, 224
                    ]

                    assert result["target_label"] == (
                        result["predicted_label"]
                    )

                    assert result["predicted_label"] == (
                        prediction_data["predicted_label"]
                    )

                    verify_image(
                        result["processed_image"]
                    )

                    verify_image(
                        result["colored_heatmap"]
                    )

                    verify_image(
                        result["overlay"]
                    )

                    assert result["research_use_only"] is True

                    assert (
                        result[
                            "clinical_localization_validated"
                        ] is False
                    )

                    print("Default target Grad-CAM: PASSED")

                    alternate_target = (
                        result["predicted_label"] + 1
                    ) % 9

                    response = client.post(
                        "/api/gradcam",
                        files=upload(),
                        data={
                            "experiment": experiment,
                            "target_class": alternate_target,
                            "alpha": 0.65
                        }
                    )

                    assert response.status_code == 200, (
                        response.text
                    )

                    alternate = response.json()

                    assert alternate["target_label"] == (
                        alternate_target
                    )

                    assert np.isclose(
                        alternate["alpha"],
                        0.65
                    )

                    verify_image(alternate["overlay"])

                    print("Alternate target Grad-CAM: PASSED")

                    # Confirm prediction remains unchanged
                    # after gradient-based explanation.

                    after = client.post(
                        "/api/predict",
                        files=upload(),
                        data={"experiment": experiment}
                    )

                    assert after.status_code == 200

                    after_data = after.json()

                    np.testing.assert_allclose(
                        [
                            row["probability"]
                            for row in prediction_data[
                                "probabilities"
                            ]
                        ],
                        [
                            row["probability"]
                            for row in after_data[
                                "probabilities"
                            ]
                        ],
                        rtol=1e-5,
                        atol=1e-6
                    )

                    print("Post-Grad-CAM stability: PASSED")

                    passed += 1

                assert passed == 2

                print("\nSwin models passed:", passed, "/ 2")

    print("Production database modified: NO")
    print("Retraining performed: NO")

    print("\nGRAD-CAM API INTEGRATION PASSED!")


if __name__ == "__main__":

    run_tests()
