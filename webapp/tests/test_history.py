
import secrets

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from webapp.main import app

from webapp.core.config import ALLOWED_ORIGIN

from webapp.core.rate_limiter import auth_rate_limiter

from webapp.tests.test_prediction import create_test_image


def run_tests():

    print("=" * 65)
    print("RETINAAI ANALYSIS HISTORY TEST")
    print("=" * 65)

    auth_rate_limiter.reset()

    try:

        with TemporaryDirectory() as temp_dir:

            database_path = Path(temp_dir) / "history_test.db"

            with patch(
                "webapp.core.database.DATABASE_PATH",
                database_path
            ):

                with TestClient(
                    app,
                    base_url=ALLOWED_ORIGIN,
                    headers={"Origin": ALLOWED_ORIGIN}
                ) as client:

                    password = secrets.token_urlsafe(24)

                    image_bytes = create_test_image()

                    def register_and_login(email):

                        response = client.post(
                            "/api/auth/register",
                            json={
                                "full_name": "History Test User",
                                "email": email,
                                "password": password
                            }
                        )

                        assert response.status_code == 201

                        login(email)

                    def login(email):

                        response = client.post(
                            "/api/auth/login",
                            json={
                                "email": email,
                                "password": password
                            }
                        )

                        assert response.status_code == 200

                    def logout():

                        response = client.post(
                            "/api/auth/logout"
                        )

                        assert response.status_code == 200

                    def predict(save=None):

                        data = {
                            "experiment":
                                "EXP01_custom_cnn_baseline"
                        }

                        if save is not None:

                            data["save_history"] = str(save).lower()

                        response = client.post(
                            "/api/predict",
                            files={
                                "file": (
                                    "synthetic_test.png",
                                    image_bytes,
                                    "image/png"
                                )
                            },
                            data=data
                        )

                        assert response.status_code == 200

                        return response.json()

                    # 1. Unauthenticated access.

                    assert client.get(
                        "/api/history"
                    ).status_code == 401

                    assert client.get(
                        "/history",
                        follow_redirects=False
                    ).status_code == 303

                    print("Unauthenticated access rejection: PASSED")

                    # 2. Create first account.

                    register_and_login(
                        "history-a@example.com"
                    )

                    assert client.get(
                        "/api/history"
                    ).json()["analyses"] == []

                    print("New account empty history: PASSED")

                    # 3. Saving is disabled by default.

                    result = predict()

                    assert result["history_id"] is None

                    assert client.get(
                        "/api/history"
                    ).json()["analyses"] == []

                    print("Default privacy protection: PASSED")

                    # 4. Explicitly save analysis.

                    result = predict(True)

                    analysis_id = result["history_id"]

                    assert analysis_id

                    assert result["history_warning"] is None

                    print("Optional analysis saving: PASSED")

                    # 5. Verify persisted metadata.

                    response = client.get("/api/history")

                    assert response.status_code == 200

                    records = response.json()["analyses"]

                    assert len(records) == 1

                    assert records[0]["id"] == analysis_id

                    assert len(records[0]["probabilities"]) == 9

                    assert records[0]["predicted_class"] == (
                        result["predicted_class"]
                    )

                    print("Saved prediction consistency: PASSED")

                    # 6. Verify original image retrieval.

                    image_url = (
                        f"/api/history/{analysis_id}/image"
                    )

                    response = client.get(image_url)

                    assert response.status_code == 200

                    assert response.content == image_bytes

                    assert response.headers[
                        "cache-control"
                    ] == "no-store"

                    print("Saved image retrieval: PASSED")

                    # 7. Create second account.

                    logout()

                    register_and_login(
                        "history-b@example.com"
                    )

                    assert client.get(
                        "/api/history"
                    ).json()["analyses"] == []

                    print("Cross-account history isolation: PASSED")

                    # 8. Other users cannot retrieve images.

                    assert client.get(
                        image_url
                    ).status_code == 404

                    print("Cross-account image rejection: PASSED")

                    # 9. Other users cannot delete analyses.

                    assert client.delete(
                        f"/api/history/{analysis_id}"
                    ).status_code == 404

                    print("Cross-account deletion rejection: PASSED")

                    # 10. Original account retains history.

                    logout()

                    login("history-a@example.com")

                    records = client.get(
                        "/api/history"
                    ).json()["analyses"]

                    assert len(records) == 1

                    assert records[0]["id"] == analysis_id

                    print("History persistence after login: PASSED")

                    # 11. Cross-origin deletion blocked.

                    response = client.delete(
                        f"/api/history/{analysis_id}",
                        headers={
                            "Origin": "https://untrusted.example"
                        }
                    )

                    assert response.status_code == 403

                    print("Cross-origin deletion protection: PASSED")

                    # 12. Owner can delete analysis.

                    response = client.delete(
                        f"/api/history/{analysis_id}"
                    )

                    assert response.status_code == 200

                    assert client.get(
                        "/api/history"
                    ).json()["analyses"] == []

                    assert client.get(
                        image_url
                    ).status_code == 404

                    print("Owner deletion and image removal: PASSED")

                    # 13. Verify logout protection.

                    logout()

                    assert client.get(
                        image_url
                    ).status_code == 401

                    assert client.get(
                        "/api/history"
                    ).status_code == 401

                    print("Post-logout history protection: PASSED")

    finally:

        auth_rate_limiter.reset()

    print("\nHistory checks: 13 / 13")
    print("Production database modified: NO")
    print("Model retraining performed: NO")
    print("\nANALYSIS HISTORY TEST PASSED!")


if __name__ == "__main__":

    run_tests()
