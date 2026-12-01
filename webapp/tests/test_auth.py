
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import secrets
import time

from fastapi.testclient import TestClient

from webapp.main import app

from webapp.core.config import SESSION_COOKIE

from webapp.core.database import get_connection

from webapp.core.security import hash_session_token

from webapp.api.auth import ALLOWED_ORIGIN


def run_tests():

    print("=" * 65)
    print("RETINAAI AUTHENTICATION INTEGRATION TEST")
    print("=" * 65)

    with TemporaryDirectory() as temp_dir:

        test_db = Path(temp_dir) / "test_auth.db"

        with patch(
            "webapp.core.database.DATABASE_PATH",
            test_db
        ):

            with TestClient(
                app,
                base_url=ALLOWED_ORIGIN,
                headers={"Origin": ALLOWED_ORIGIN}
            ) as client:

                password = secrets.token_urlsafe(24)

                user = {
                    "full_name": "RetinaAI Test User",
                    "email": "retinaai-test@example.com",
                    "password": password
                }

                response = client.get("/api/auth/me")

                assert response.status_code == 401

                print("Unauthenticated access rejection: PASSED")

                response = client.post(
                    "/api/auth/register",
                    json=user
                )

                assert response.status_code == 201, response.text

                assert "password" not in response.json()

                assert "password_hash" not in response.json()

                print("User registration: PASSED")

                response = client.post(
                    "/api/auth/register",
                    json=user
                )

                assert response.status_code == 409

                print("Duplicate registration rejection: PASSED")

                response = client.post(
                    "/api/auth/register",
                    json={
                        **user,
                        "password": "short"
                    }
                )

                assert response.status_code == 422

                print("Short password rejection: PASSED")

                response = client.post(
                    "/api/auth/login",
                    json={
                        "email": user["email"],
                        "password": "incorrect-password"
                    }
                )

                assert response.status_code == 401

                print("Invalid login rejection: PASSED")

                response = client.post(
                    "/api/auth/login",
                    json={
                        "email": user["email"],
                        "password": password
                    },
                    headers={
                        "Origin": "https://untrusted.example"
                    }
                )

                assert response.status_code == 403

                print("Cross-origin request rejection: PASSED")

                response = client.post(
                    "/api/auth/login",
                    json={
                        "email": user["email"],
                        "password": password
                    }
                )

                assert response.status_code == 200

                cookie = response.headers["set-cookie"].lower()

                assert "httponly" in cookie

                assert "samesite=strict" in cookie

                token = client.cookies.get(
                    SESSION_COOKIE
                )

                assert token

                print("Valid login: PASSED")
                print("HttpOnly session cookie: PASSED")

                response = client.get("/api/auth/me")

                assert response.status_code == 200

                assert response.json()["email"] == user["email"]

                print("Session authentication: PASSED")

                with get_connection() as connection:

                    stored_user = connection.execute(
                        "SELECT password_hash FROM users"
                    ).fetchone()

                    stored_session = connection.execute(
                        "SELECT token_hash FROM sessions"
                    ).fetchone()

                    assert stored_user["password_hash"] != password

                    assert stored_user["password_hash"].startswith(
                        "$argon2id$"
                    )

                    assert stored_session["token_hash"] == (
                        hash_session_token(token)
                    )

                    assert stored_session["token_hash"] != token

                print("Database credential protection: PASSED")

                response = client.post("/api/auth/logout")

                assert response.status_code == 200

                assert client.get(
                    "/api/auth/me"
                ).status_code == 401

                # Verify that a previously issued token
                # cannot be reused after logout.

                client.cookies.set(
                    SESSION_COOKIE,
                    token
                )

                assert client.get(
                    "/api/auth/me"
                ).status_code == 401

                client.cookies.clear()

                print("Logout and session revocation: PASSED")

                response = client.post(
                    "/api/auth/login",
                    json={
                        "email": user["email"],
                        "password": password
                    }
                )

                assert response.status_code == 200

                with get_connection() as connection:

                    connection.execute(
                        "UPDATE sessions SET expires_at = ?",
                        (int(time.time()) - 1,)
                    )

                assert client.get(
                    "/api/auth/me"
                ).status_code == 401

                print("Expired session rejection: PASSED")

    print("\nProduction database modified: NO")

    print("AUTHENTICATION INTEGRATION PASSED!")


if __name__ == "__main__":

    run_tests()
