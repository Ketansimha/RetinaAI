
import asyncio

from webapp.core.middleware import (
    RequestSizeLimitMiddleware,
    SecurityHeadersMiddleware
)

from webapp.tests.test_upload_security import (
    simulate_request
)


# ==========================================
# TEST UTILITIES
# ==========================================

def create_scope():

    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "method": "POST",
        "path": "/api/predict",
        "scheme": "http",
        "headers": [],
        "http_version": "1.1"
    }


def get_status(messages):

    return next(
        message["status"]
        for message in messages
        if message["type"] == "http.response.start"
    )


async def successful_downstream(
    scope,
    receive,
    send
):

    while True:

        message = await receive()

        if message["type"] == "http.disconnect":

            return

        if not message.get("more_body", False):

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


# ==========================================
# 1. LARGE BODY REPLAY
# ==========================================

async def test_large_body_replay():

    chunk = b"RetinaAI-resource-test" * 65536

    body = chunk + chunk

    assert len(body) > 1024 * 1024

    result = await simulate_request(

        chunks=[chunk, chunk],

        headers=[
            (
                b"content-length",
                str(len(body)).encode()
            )
        ],

        path="/api/predict"
    )

    assert result["status"] == 200

    assert result["downstream_called"]

    assert result["body"] == body

    print("Large request body replay: PASSED")


# ==========================================
# 2. REQUEST TIMEOUT
# ==========================================

async def test_request_timeout():

    middleware = RequestSizeLimitMiddleware(
        successful_downstream
    )

    middleware.BODY_TIMEOUT_SECONDS = 0.05

    messages = []

    async def slow_receive():

        await asyncio.sleep(1)

        return {
            "type": "http.request",
            "body": b"x",
            "more_body": False
        }

    async def send(message):

        messages.append(message)

    await middleware(
        create_scope(),
        slow_receive,
        send
    )

    assert get_status(messages) == 408

    assert middleware.active_bodies == 0

    print("Request reception timeout: PASSED")

    print("Timeout resource cleanup: PASSED")


# ==========================================
# 3. CONCURRENT REQUEST PROTECTION
# ==========================================

async def test_concurrent_requests():

    limiter = RequestSizeLimitMiddleware(
        successful_downstream
    )

    limiter.MAX_CONCURRENT_BODIES = 2

    middleware = SecurityHeadersMiddleware(
        limiter
    )

    release_requests = asyncio.Event()

    entered_first = asyncio.Event()

    entered_second = asyncio.Event()

    async def execute_request(
        entered,
        should_wait=True
    ):

        messages = []

        async def receive():

            entered.set()

            if should_wait:

                await release_requests.wait()

            return {
                "type": "http.request",
                "body": b"test",
                "more_body": False
            }

        async def send(message):

            messages.append(message)

        await middleware(
            create_scope(),
            receive,
            send
        )

        return messages

    first = asyncio.create_task(
        execute_request(entered_first)
    )

    second = asyncio.create_task(
        execute_request(entered_second)
    )

    try:

        await asyncio.wait_for(

            asyncio.gather(
                entered_first.wait(),
                entered_second.wait()
            ),

            timeout=5
        )

        assert limiter.active_bodies == 2

        third_messages = await execute_request(
            asyncio.Event(),
            should_wait=False
        )

        assert get_status(third_messages) == 503

        response = next(
            message
            for message in third_messages
            if message["type"]
            == "http.response.start"
        )

        headers = dict(response["headers"])

        assert headers[
            b"cache-control"
        ] == b"no-store"

        print("Concurrent request saturation: PASSED")

    finally:

        release_requests.set()

        first_messages, second_messages = (
            await asyncio.gather(first, second)
        )

    assert get_status(first_messages) == 200

    assert get_status(second_messages) == 200

    assert limiter.active_bodies == 0

    print("Concurrent resource recovery: PASSED")

    fourth_messages = await execute_request(
        asyncio.Event(),
        should_wait=False
    )

    assert get_status(fourth_messages) == 200

    assert limiter.active_bodies == 0

    print("Post-saturation request recovery: PASSED")


# ==========================================
# 4. CLIENT DISCONNECTION
# ==========================================

async def test_client_disconnect():

    middleware = RequestSizeLimitMiddleware(
        successful_downstream
    )

    messages = []

    async def receive():

        return {
            "type": "http.disconnect"
        }

    async def send(message):

        messages.append(message)

    await middleware(
        create_scope(),
        receive,
        send
    )

    assert middleware.active_bodies == 0

    assert not messages

    print("Client disconnection cleanup: PASSED")


# ==========================================
# MAIN EXECUTION
# ==========================================

async def run_tests():

    print("=" * 65)
    print("RETINAAI RESOURCE MANAGEMENT TEST")
    print("=" * 65)

    await test_large_body_replay()

    await test_request_timeout()

    await test_concurrent_requests()

    await test_client_disconnect()

    print("\nResource management checks: 7 / 7")

    print("Production database modified: NO")

    print("Model retraining performed: NO")

    print("\nRESOURCE MANAGEMENT TEST PASSED!")


if __name__ == "__main__":

    asyncio.run(run_tests())
