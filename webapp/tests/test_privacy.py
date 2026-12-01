
import secrets

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from webapp.main import app

from webapp.core.config import (
    ALLOWED_ORIGIN,
    SESSION_COOKIE,
    SESSION_COOKIE_SECURE,
    SESSION_EXPIRY_HOURS
)

from webapp.core.database import get_connection

from webapp.core.rate_limiter import auth_rate_limiter

from webapp.core.security import hash_session_token


# ==========================================
# PRIVACY AND SESSION SECURITY TESTS
# ==========================================

def run_tests():

    print("=" * 65)
    print("RETINAAI PRIVACY AND SESSION SECURITY TEST")
    print("=" * 65)

    auth_rate_limiter.reset()

    try:

        with TemporaryDirectory() as temp_dir:

            database_path = (
                Path(temp_dir) / "privacy_test.db"
            )

            with patch(
                "webapp.core.database.DATABASE_PATH",
                database_path
            ):

                with TestClient(
                    app,
                    base_url=ALLOWED_ORIGIN,
                    headers={"Origin": ALLOWED_ORIGIN}
                ) as client:

                    # 1. Protected frontend pages.

                    for page in [
                        "/dashboard",
                        "/analysis",
                        "/research"
                    ]:

                        response = client.get(
                            page,
                            follow_redirects=False
                        )

                        assert response.status_code == 303

                        assert response.headers[
                            "location"
                        ] == "/login"

                        assert response.headers[
                            "cache-control"
                        ] == "no-store"

                    print(
                        "Protected frontend pages: PASSED"
                    )

                    # 2. Private files must not be
                    # accessible through static routes.

                    private_paths = [
                        "/webapp/runtime/retinaai.db",
                        "/runtime/retinaai.db",
                        "/static/retinaai.db",
                        "/static/.env",
                        "/.env",
                        "/webapp/.env",
                        "/webapp/data/research_results.json",
                        "/data/research_results.json",
                        "/models/inference/model.safetensors",
                        "/backups/test.pdf"
                    ]

                    for path in private_paths:

                        response = client.get(path)

                        assert response.status_code == 404, path

                    print(
                        "Private file access rejection: PASSED"
                    )

                    # 3. Temporary test registration.

                    password = secrets.token_urlsafe(24)

                    email = "privacy-test@example.com"

                    response = client.post(
                        "/api/auth/register",
                        json={
                            "full_name": "Privacy Test",
                            "email": email,
                            "password": password
                        }
                    )

                    assert response.status_code == 201

                    assert set(response.json()) == {
                        "id",
                        "full_name",
                        "email"
                    }

                    user_id = response.json()["id"]

                    print(
                        "Registration response privacy: PASSED"
                    )

                    # 4. Login and cookie validation.

                    response = client.post(
                        "/api/auth/login",
                        json={
                            "email": email,
                            "password": password
                        }
                    )

                    assert response.status_code == 200

                    cookie_header = response.headers[
                        "set-cookie"
                    ].lower()

                    assert "httponly" in cookie_header

                    assert "samesite=strict" in cookie_header

                    assert "path=/" in cookie_header

                    assert (
                        f"max-age={SESSION_EXPIRY_HOURS * 3600}"
                        in cookie_header
                    )

                    if SESSION_COOKIE_SECURE:

                        assert "secure" in cookie_header

                    assert response.headers[
                        "cache-control"
                    ] == "no-store"

                    print(
                        "Session cookie attributes: PASSED"
                    )

                    original_token = client.cookies.get(
                        SESSION_COOKIE
                    )

                    assert original_token

                    # 5. Verify hashed database credentials.

                    with get_connection() as connection:

                        user = connection.execute(
                            """
                            SELECT password_hash
                            FROM users
                            WHERE id = ?
                            """,
                            (user_id,)
                        ).fetchone()

                        session = connection.execute(
                            """
                            SELECT token_hash, expires_at,
                                   created_at
                            FROM sessions
                            WHERE user_id = ?
                            """,
                            (user_id,)
                        ).fetchone()

                    assert user["password_hash"] != password

                    assert user["password_hash"].startswith(
                        "$argon2id$"
                    )

                    assert session["token_hash"] != (
                        original_token
                    )

                    assert session["token_hash"] == (
                        hash_session_token(original_token)
                    )

                    assert (
                        session["expires_at"]
                        - session["created_at"]
                    ) == SESSION_EXPIRY_HOURS * 3600

                    print(
                        "Database credential privacy: PASSED"
                    )

                    # 6. Authenticated response privacy.

                    response = client.get("/api/auth/me")

                    assert response.status_code == 200

                    assert set(response.json()) == {
                        "id",
                        "full_name",
                        "email"
                    }

                    assert response.headers[
                        "cache-control"
                    ] == "no-store"

                    print(
                        "Authenticated response privacy: PASSED"
                    )

                    # 7. Private pages must not be cached.

                    for page in [
                        "/dashboard",
                        "/analysis",
                        "/research"
                    ]:

                        response = client.get(page)

                        assert response.status_code == 200

                        assert response.headers[
                            "cache-control"
                        ] == "no-store"

                    print(
                        "Authenticated page cache protection: PASSED"
                    )

                    # 8. Re-login must rotate the session.

                    response = client.post(
                        "/api/auth/login",
                        json={
                            "email": email,
                            "password": password
                        }
                    )

                    assert response.status_code == 200

                    new_token = client.cookies.get(
                        SESSION_COOKIE
                    )

                    assert new_token

                    assert new_token != original_token

                    print("Session rotation: PASSED")

                    # 9. Previous token must be revoked.

                    response = client.get(
                        "/api/auth/me",
                        headers={
                            "Cookie":
                                f"{SESSION_COOKIE}={original_token}"
                        }
                    )

                    assert response.status_code == 401

                    print(
                        "Old session token rejection: PASSED"
                    )

                    # 10. Research response must not
                    # expose individual records.

                    response = client.get(
                        "/api/research/overview"
                    )

                    assert response.status_code == 200

                    forbidden_keys = {
                        "password_hash",
                        "token_hash",
                        "image_path",
                        "patient_id",
                        "group_id",
                        "source_files",
                        "weights_path"
                    }

                    def verify_private_keys(value):

                        if isinstance(value, dict):

                            assert not (
                                set(value) & forbidden_keys
                            )

                            for item in value.values():

                                verify_private_keys(item)

                        elif isinstance(value, list):

                            for item in value:

                                verify_private_keys(item)

                    verify_private_keys(response.json())

                    print(
                        "Research data privacy: PASSED"
                    )

                    # 11. Logout and token revocation.

                    response = client.post(
                        "/api/auth/logout"
                    )

                    assert response.status_code == 200

                    response = client.get(
                        "/api/auth/me",
                        headers={
                            "Cookie":
                                f"{SESSION_COOKIE}={new_token}"
                        }
                    )

                    assert response.status_code == 401

                    print(
                        "Logged-out token rejection: PASSED"
                    )

                    # 12. Protected pages after logout.

                    for page in [
                        "/dashboard",
                        "/analysis",
                        "/research"
                    ]:

                        response = client.get(
                            page,
                            follow_redirects=False
                        )

                        assert response.status_code == 303

                        assert response.headers[
                            "location"
                        ] == "/login"

                    print(
                        "Post-logout page protection: PASSED"
                    )

    finally:

        auth_rate_limiter.reset()

    print("\nProduction database modified: NO")
    print("Model retraining performed: NO")

    print("\nPRIVACY AND SESSION SECURITY TEST PASSED!")


if __name__ == "__main__":

    run_tests()
