
import secrets

from pathlib import Path

from tempfile import TemporaryDirectory

from unittest.mock import patch

from fastapi.testclient import TestClient

from webapp.main import app

from webapp.api.auth import ALLOWED_ORIGIN

from webapp.tests.test_prediction import (
    create_test_image
)

from src.model_registry import (
    EXPERIMENT_IDS,
    DEFAULT_MODEL
)


SUPPORTED_MODELS = [

    "EXP06_swin_tiny_baseline",

    "EXP07_swin_tiny_improved"
]


def verify_pdf(response):

    assert response.status_code == 200, (
        response.text
    )

    assert response.headers[
        "content-type"
    ].startswith("application/pdf")

    assert response.content.startswith(
        b"%PDF-"
    )

    assert b"%%EOF" in response.content[-1024:]

    assert len(response.content) > 1000

    assert response.headers.get(
        "cache-control"
    ) == "no-store"

    report_id = response.headers[
        "x-report-id"
    ]

    assert report_id.startswith("RAI-")

    assert report_id in response.headers[
        "content-disposition"
    ]

    return report_id


def run_tests():

    print("=" * 65)
    print("RETINAAI PDF REPORT INTEGRATION TEST")
    print("=" * 65)

    output_directory = Path(
        "backups/webapp_report_tests"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    with TemporaryDirectory() as temp_dir:

        test_db = (
            Path(temp_dir) / "test_reports.db"
        )

        with patch(

            "webapp.core.database.DATABASE_PATH",

            test_db

        ):

            with TestClient(

                app,

                base_url=ALLOWED_ORIGIN,

                headers={
                    "Origin": ALLOWED_ORIGIN
                }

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

                # 1. Unauthenticated access.

                response = client.post(

                    "/api/reports/generate",

                    files=upload()
                )

                assert response.status_code == 401

                print(
                    "Unauthenticated rejection: PASSED"
                )

                # 2. Create temporary user.

                password = secrets.token_urlsafe(24)

                user = {

                    "full_name": "Report Test User",

                    "email": "report-test@example.com",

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

                # 3. Invalid model.

                response = client.post(

                    "/api/reports/generate",

                    files=upload(),

                    data={
                        "experiment": "invalid_model"
                    }
                )

                assert response.status_code == 400

                print("Invalid model rejection: PASSED")

                # 4. Invalid image.

                response = client.post(

                    "/api/reports/generate",

                    files={
                        "file": (
                            "invalid.png",
                            b"invalid image",
                            "image/png"
                        )
                    }
                )

                assert response.status_code == 400

                print("Invalid image rejection: PASSED")

                # 5. Unsupported explanation model.

                response = client.post(

                    "/api/reports/generate",

                    files=upload(),

                    data={

                        "experiment":
                            "EXP01_custom_cnn_baseline",

                        "include_gradcam": "true"
                    }
                )

                assert response.status_code == 400

                print(
                    "Unsupported Grad-CAM rejection: PASSED"
                )

                # 6. Invalid target class.

                response = client.post(

                    "/api/reports/generate",

                    files=upload(),

                    data={

                        "include_gradcam": "true",

                        "target_class": 15
                    }
                )

                assert response.status_code == 422

                print("Invalid target rejection: PASSED")

                # 7. Invalid opacity.

                response = client.post(

                    "/api/reports/generate",

                    files=upload(),

                    data={

                        "include_gradcam": "true",

                        "alpha": 1.5
                    }
                )

                assert response.status_code == 422

                print("Invalid opacity rejection: PASSED")

                # 8. Cross-origin request.

                response = client.post(

                    "/api/reports/generate",

                    files=upload(),

                    headers={
                        "Origin":
                            "https://untrusted.example"
                    }
                )

                assert response.status_code == 403

                print("Cross-origin rejection: PASSED")

                # 9. Reports for all seven models.

                report_ids = set()

                basic_passed = 0

                for experiment in EXPERIMENT_IDS:

                    response = client.post(

                        "/api/reports/generate",

                        files=upload(),

                        data={

                            "experiment": experiment,

                            "include_gradcam": "false"
                        }
                    )

                    report_id = verify_pdf(response)

                    assert report_id not in report_ids

                    report_ids.add(report_id)

                    output_path = (

                        output_directory /

                        f"{experiment}_classification.pdf"
                    )

                    output_path.write_bytes(
                        response.content
                    )

                    basic_passed += 1

                    print(

                        f"{experiment}: "

                        f"PDF PASSED | "

                        f"{len(response.content) / 1024:.2f} KiB"
                    )

                # 10. Grad-CAM reports.

                gradcam_passed = 0

                for experiment in SUPPORTED_MODELS:

                    response = client.post(

                        "/api/reports/generate",

                        files=upload(),

                        data={

                            "experiment": experiment,

                            "include_gradcam": "true",

                            "target_class": 4,

                            "alpha": 0.65
                        }
                    )

                    report_id = verify_pdf(response)

                    assert report_id not in report_ids

                    report_ids.add(report_id)

                    output_path = (

                        output_directory /

                        f"{experiment}_gradcam.pdf"
                    )

                    output_path.write_bytes(
                        response.content
                    )

                    gradcam_passed += 1

                    print(

                        f"{experiment}: "

                        "GRAD-CAM PDF PASSED | "

                        f"{len(response.content) / 1024:.2f} KiB"
                    )

                assert basic_passed == 7

                assert gradcam_passed == 2

                assert len(report_ids) == 9

                print("Unique report IDs: PASSED")

                # 11. Logout protection.

                response = client.post(
                    "/api/auth/logout"
                )

                assert response.status_code == 200

                response = client.post(

                    "/api/reports/generate",

                    files=upload()
                )

                assert response.status_code == 401

                print(
                    "Post-logout report rejection: PASSED"
                )

                print("\n" + "=" * 65)
                print("PDF REPORT TEST SUMMARY")
                print("=" * 65)

                print(

                    "Classification reports:",

                    basic_passed,

                    "/ 7"
                )

                print(

                    "Grad-CAM reports:",

                    gradcam_passed,

                    "/ 2"
                )

                print(
                    "Unique reports:",
                    len(report_ids)
                )

    print(
        "Test reports:",
        output_directory.resolve()
    )

    print("Production database modified: NO")

    print("Retraining performed: NO")

    print("\nPDF REPORT API INTEGRATION PASSED!")


if __name__ == "__main__":

    run_tests()
