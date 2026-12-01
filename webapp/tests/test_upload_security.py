
import asyncio

from fastapi.testclient import TestClient

from webapp.main import app

from webapp.core.middleware import (
    RequestSizeLimitMiddleware,
    SecurityHeadersMiddleware
)

from webapp.core.config import (
    ALLOWED_ORIGIN,
    MAX_AUTH_REQUEST_BYTES,
    MAX_MULTIPART_REQUEST_BYTES
)


# ==========================================
# 1. DIRECT ASGI MIDDLEWARE TESTS
# ==========================================

async def simulate_request(
    chunks,
    headers=None,
    path="/api/auth/login"
):

    messages = []

    downstream_called = False

    downstream_body = bytearray()

    queue = []

    for index, chunk in enumerate(chunks):

        queue.append({

            "type": "http.request",

            "body": chunk,

            "more_body": (
                index < len(chunks) - 1
            )
        })

    scope = {

        "type": "http",

        "asgi": {"version": "3.0"},

        "method": "POST",

        "path": path,

        "scheme": "http",

        "headers": headers or [],

        "http_version": "1.1"
    }

    async def receive():

        if queue:

            return queue.pop(0)

        return {"type": "http.disconnect"}

    async def send(message):

        messages.append(message)

    async def downstream(
        scope,
        receive,
        send
    ):

        nonlocal downstream_called

        downstream_called = True

        while True:

            message = await receive()

            downstream_body.extend(

                message.get("body", b"")
            )

            if not message.get(
                "more_body",
                False
            ):

                break

        await send({

            "type": "http.response.start",

            "status": 200,

            "headers": []
        })

        await send({

            "type": "http.response.body",

            "body": b"OK"
        })

    middleware = SecurityHeadersMiddleware(

        RequestSizeLimitMiddleware(downstream)
    )

    await middleware(scope, receive, send)

    response = next(

        message

        for message in messages

        if message["type"]
        == "http.response.start"
    )

    return {

        "status": response["status"],

        "headers": dict(response["headers"]),

        "downstream_called": downstream_called,

        "body": bytes(downstream_body)
    }


async def test_request_validation():

    # 1. Normal request.

    body = b'{"email":"test@example.com"}'

    result = await simulate_request(

        chunks=[body],

        headers=[

            (
                b"content-length",

                str(len(body)).encode()
            )
        ]
    )

    assert result["status"] == 200

    assert result["downstream_called"]

    assert result["body"] == body

    print("Normal request replay: PASSED")

    # 2. Oversized declared request.

    result = await simulate_request(

        chunks=[b""],

        headers=[

            (
                b"content-length",

                str(
                    MAX_AUTH_REQUEST_BYTES + 1
                ).encode()
            )
        ]
    )

    assert result["status"] == 413

    assert not result["downstream_called"]

    print("Oversized Content-Length rejection: PASSED")

    # 3. Oversized streamed request without
    # a Content-Length header.

    result = await simulate_request(

        chunks=[

            b"x" * MAX_AUTH_REQUEST_BYTES,

            b"x"
        ]
    )

    assert result["status"] == 413

    assert not result["downstream_called"]

    print("Oversized streamed request: PASSED")

    # 4. Exact limit.

    result = await simulate_request(

        chunks=[

            b"x" * MAX_AUTH_REQUEST_BYTES
        ]
    )

    assert result["status"] == 200

    assert result["downstream_called"]

    assert len(result["body"]) == (
        MAX_AUTH_REQUEST_BYTES
    )

    print("Exact size boundary: PASSED")

    # 5. Invalid Content-Length.

    result = await simulate_request(

        chunks=[b""],

        headers=[

            (b"content-length", b"-1")
        ]
    )

    assert result["status"] == 400

    assert not result["downstream_called"]

    print("Invalid Content-Length rejection: PASSED")

    # 6. Duplicate Content-Length.

    result = await simulate_request(

        chunks=[b"x"],

        headers=[

            (b"content-length", b"1"),

            (b"content-length", b"2")
        ]
    )

    assert result["status"] == 400

    assert not result["downstream_called"]

    print("Duplicate Content-Length rejection: PASSED")

    # 7. Body length mismatch.

    result = await simulate_request(

        chunks=[b"abc"],

        headers=[

            (b"content-length", b"10")
        ]
    )

    assert result["status"] == 400

    assert not result["downstream_called"]

    print("Request length mismatch rejection: PASSED")

    # 8. Security headers on rejected requests.

    assert result["headers"][
        b"x-content-type-options"
    ] == b"nosniff"

    assert result["headers"][
        b"x-frame-options"
    ] == b"DENY"

    assert result["headers"][
        b"cache-control"
    ] == b"no-store"

    print("Rejected request security headers: PASSED")


# ==========================================
# 2. FASTAPI INTEGRATION TESTS
# ==========================================

def test_application_integration():

    from pathlib import Path

    from tempfile import TemporaryDirectory

    from unittest.mock import patch

    with TemporaryDirectory() as temp_dir:

        database_path = (

            Path(temp_dir) / "upload_security.db"
        )

        with patch(

            "webapp.core.database.DATABASE_PATH",

            database_path
        ):

            with TestClient(

                app,

                base_url=ALLOWED_ORIGIN,

                headers={
                    "Origin": ALLOWED_ORIGIN
                }

            ) as client:

                # 9. Oversized authentication request.

                response = client.post(

                    "/api/auth/login",

                    content=(
                        b"x" *
                        (MAX_AUTH_REQUEST_BYTES + 1)
                    ),

                    headers={

                        "Content-Type":
                            "application/json"
                    }
                )

                assert response.status_code == 413

                print(
                    "Oversized login request: PASSED"
                )

                # 10. Verify every protected upload
                # endpoint rejects an oversized request.

                for endpoint in [

                    "/api/predict",

                    "/api/gradcam",

                    "/api/reports/generate"
                ]:

                    response = client.post(

                        endpoint,

                        content=b"x",

                        headers={

                            "Content-Length": str(

                                MAX_MULTIPART_REQUEST_BYTES + 1
                            )
                        }
                    )

                    assert response.status_code == 413

                    assert response.headers[
                        "cache-control"
                    ] == "no-store"

                    assert response.headers[
                        "x-frame-options"
                    ] == "DENY"

                    print(

                        f"{endpoint}: "

                        "OVERSIZED REQUEST REJECTED"
                    )

                # 11. Normal protected endpoint.

                response = client.get(

                    "/api/research/overview"
                )

                assert response.status_code == 401

                print(
                    "Existing authentication protection: PASSED"
                )

                # 12. Health check remains available.

                response = client.get("/api/health")

                assert response.status_code == 200

                print("Application health: PASSED")


# ==========================================
# MAIN EXECUTION
# ==========================================

def run_tests():

    print("=" * 65)

    print("RETINAAI UPLOAD SECURITY TEST")

    print("=" * 65)

    asyncio.run(
        test_request_validation()
    )

    test_application_integration()

    print("\nProduction database modified: NO")

    print("Model retraining performed: NO")

    print("\nUPLOAD SECURITY TEST PASSED!")


if __name__ == "__main__":

    run_tests()
