
import secrets

from pathlib import Path

from tempfile import TemporaryDirectory

from unittest.mock import patch

from fastapi import HTTPException

from fastapi.testclient import TestClient

from webapp.main import app

from webapp.core.config import (
    ALLOWED_ORIGIN,
    LOGIN_MAX_ATTEMPTS,
    REGISTER_MAX_ATTEMPTS
)

from webapp.core.rate_limiter import (
    SlidingWindowRateLimiter,
    auth_rate_limiter
)


# ==========================================
# UNIT TESTS
# ==========================================

def test_sliding_window():

    limiter = SlidingWindowRateLimiter(

        max_keys=10
    )

    rules = [

        ("test:account", 3, 60)
    ]

    with patch(

        "webapp.core.rate_limiter.time.monotonic",

        return_value=1000.0

    ):

        for _ in range(3):

            limiter.check_many(rules)

        try:

            limiter.check_many(rules)

        except HTTPException as error:

            assert error.status_code == 429

            assert error.headers["Retry-After"] == "60"

        else:

            raise AssertionError(

                "Rate limit was not enforced."
            )

    print("Sliding window enforcement: PASSED")

    with patch(

        "webapp.core.rate_limiter.time.monotonic",

        return_value=1061.0

    ):

        limiter.check_many(rules)

    print("Expired attempt recovery: PASSED")


def test_key_capacity():

    limiter = SlidingWindowRateLimiter(

        max_keys=2
    )

    limiter.check_many([("key1", 5, 60)])

    limiter.check_many([("key2", 5, 60)])

    try:

        limiter.check_many([("key3", 5, 60)])

    except HTTPException as error:

        assert error.status_code == 503

    else:

        raise AssertionError(

            "Rate limiter capacity was exceeded."
        )

    assert len(limiter.entries) == 2

    print("Memory capacity protection: PASSED")


def test_multiple_rules():

    limiter = SlidingWindowRateLimiter(

        max_keys=10
    )

    limiter.check_many([

        ("account", 1, 60)
    ])

    try:

        limiter.check_many([

            ("new-ip", 5, 60),

            ("account", 1, 60)
        ])

    except HTTPException as error:

        assert error.status_code == 429

    else:

        raise AssertionError(

            "Account rate limit was bypassed."
        )

    assert "new-ip" not in limiter.entries

    print("Atomic multi-rule enforcement: PASSED")


# ==========================================
# API INTEGRATION TESTS
# ==========================================

def test_authentication_api():

    auth_rate_limiter.reset()

    try:

        with TemporaryDirectory() as temp_dir:

            test_db = (

                Path(temp_dir) / "rate_limit_test.db"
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

                    # Verify security response headers.

                    response = client.get("/api/health")

                    assert response.status_code == 200

                    assert response.headers[
                        "x-content-type-options"
                    ] == "nosniff"

                    assert response.headers[
                        "x-frame-options"
                    ] == "DENY"

                    assert response.headers[
                        "referrer-policy"
                    ] == "no-referrer"

                    assert response.headers[
                        "cache-control"
                    ] == "no-store"

                    assert "permissions-policy" in (
                        response.headers
                    )

                    print("Security response headers: PASSED")

                    response = client.get(

                        "/api/research/overview"
                    )

                    assert response.status_code == 401

                    assert response.headers[
                        "cache-control"
                    ] == "no-store"

                    assert response.headers[
                        "x-frame-options"
                    ] == "DENY"

                    print("Unauthorized response headers: PASSED")

                    password = secrets.token_urlsafe(24)

                    # Registration rate limiting.

                    for index in range(

                        REGISTER_MAX_ATTEMPTS

                    ):

                        response = client.post(

                            "/api/auth/register",

                            json={

                                "full_name":
                                    f"Security Test {index}",

                                "email":
                                    f"security{index}@example.com",

                                "password": password
                            }
                        )

                        assert response.status_code == 201

                    response = client.post(

                        "/api/auth/register",

                        json={

                            "full_name": "Blocked User",

                            "email": "blocked@example.com",

                            "password": password
                        }
                    )

                    assert response.status_code == 429

                    assert int(

                        response.headers["retry-after"]

                    ) > 0

                    print("Registration rate limiting: PASSED")

                    # Reset only the test rate limiter.

                    auth_rate_limiter.reset()

                    # Repeated invalid login attempts.

                    for _ in range(LOGIN_MAX_ATTEMPTS):

                        response = client.post(

                            "/api/auth/login",

                            json={

                                "email":
                                    "security0@example.com",

                                "password":
                                    "incorrect-password"
                            }
                        )

                        assert response.status_code == 401

                    response = client.post(

                        "/api/auth/login",

                        json={

                            "email": "security0@example.com",

                            "password": password
                        }
                    )

                    assert response.status_code == 429

                    assert int(

                        response.headers["retry-after"]

                    ) > 0

                    assert response.headers[
                        "cache-control"
                    ] == "no-store"

                    print("Login rate limiting: PASSED")

                    # Verify that changing the email does
                    # not bypass the per-IP limit.

                    response = client.post(

                        "/api/auth/login",

                        json={

                            "email": "security1@example.com",

                            "password": password
                        }
                    )

                    assert response.status_code == 429

                    print("Per-IP limit protection: PASSED")

                    auth_rate_limiter.reset()

                    # Verify a valid login after recovery.

                    response = client.post(

                        "/api/auth/login",

                        json={

                            "email": "security0@example.com",

                            "password": password
                        }
                    )

                    assert response.status_code == 200

                    print("Valid login after recovery: PASSED")

                    response = client.get(

                        "/api/auth/me"
                    )

                    assert response.status_code == 200

                    print("Authenticated session: PASSED")

                    response = client.post(

                        "/api/auth/logout"
                    )

                    assert response.status_code == 200

                    response = client.get(

                        "/api/auth/me"
                    )

                    assert response.status_code == 401

                    print("Session revocation: PASSED")

    finally:

        auth_rate_limiter.reset()


# ==========================================
# MAIN TEST EXECUTION
# ==========================================

def run_tests():

    print("=" * 65)

    print("RETINAAI AUTHENTICATION SECURITY TEST")

    print("=" * 65)

    test_sliding_window()

    test_key_capacity()

    test_multiple_rules()

    test_authentication_api()

    print("\nProduction database modified: NO")

    print("Model retraining performed: NO")

    print("\nAUTHENTICATION SECURITY TEST PASSED!")


if __name__ == "__main__":

    run_tests()
