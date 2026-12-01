
import asyncio

from tempfile import SpooledTemporaryFile

from starlette.datastructures import MutableHeaders

from starlette.responses import JSONResponse

from webapp.core.config import (
    IS_PRODUCTION,
    MAX_AUTH_REQUEST_BYTES,
    MAX_MULTIPART_REQUEST_BYTES
)


# ==========================================
# 1. SECURITY RESPONSE HEADERS
# ==========================================

class SecurityHeadersMiddleware:

    def __init__(self, app):

        self.app = app

    async def __call__(
        self,
        scope,
        receive,
        send
    ):

        if scope["type"] != "http":

            await self.app(scope, receive, send)

            return

        path = scope.get("path", "")

        async def send_secure_response(message):

            if message["type"] == "http.response.start":

                headers = MutableHeaders(
                    scope=message
                )

                headers["X-Content-Type-Options"] = (
                    "nosniff"
                )

                headers["X-Frame-Options"] = "DENY"

                headers["Referrer-Policy"] = (
                    "no-referrer"
                )

                headers["Permissions-Policy"] = (
                    "camera=(), "
                    "microphone=(), "
                    "geolocation=(), "
                    "payment=(), "
                    "usb=()"
                )

                if (
                    path.startswith("/api/")
                    or path in {
                        "/dashboard",
                        "/analysis",
                        "/research",
                        "/login",
                        "/register"
                    }
                ):

                    headers["Cache-Control"] = "no-store"

                if (
                    IS_PRODUCTION
                    and scope.get("scheme") == "https"
                ):

                    headers[
                        "Strict-Transport-Security"
                    ] = "max-age=31536000"

            await send(message)

        await self.app(
            scope,
            receive,
            send_secure_response
        )


# ==========================================
# 2. REQUEST BODY SIZE PROTECTION
# ==========================================

class RequestSizeLimitMiddleware:

    AUTH_PATHS = {

        "/api/auth/register",

        "/api/auth/login",

        "/api/auth/logout"
    }

    UPLOAD_PATHS = {

        "/api/predict",

        "/api/gradcam",

        "/api/reports/generate"
    }

    CHUNK_SIZE = 64 * 1024

    SPOOL_LIMIT = 1024 * 1024

    BODY_TIMEOUT_SECONDS = 60

    MAX_CONCURRENT_BODIES = 2


    def __init__(self, app):

        self.app = app

        self.active_bodies = 0


    def get_request_limit(self, path):

        path = path.rstrip("/")

        if path in self.AUTH_PATHS:

            return MAX_AUTH_REQUEST_BYTES

        if path in self.UPLOAD_PATHS:

            return MAX_MULTIPART_REQUEST_BYTES

        return None


    async def reject(
        self,
        scope,
        receive,
        send,
        status_code,
        detail
    ):

        response = JSONResponse(

            status_code=status_code,

            content={"detail": detail},

            headers={
                "Cache-Control": "no-store"
            }
        )

        await response(scope, receive, send)


    async def __call__(
        self,
        scope,
        receive,
        send
    ):

        if scope["type"] != "http":

            await self.app(scope, receive, send)

            return

        method = scope.get("method", "").upper()

        if method != "POST":

            await self.app(scope, receive, send)

            return

        path = scope.get("path", "")

        limit = self.get_request_limit(path)

        if limit is None:

            await self.app(scope, receive, send)

            return

        # --------------------------------------
        # Reject invalid or oversized
        # Content-Length headers.
        # --------------------------------------

        lengths = [

            value

            for key, value in scope.get("headers", [])

            if key.lower() == b"content-length"
        ]

        declared_size = None

        if lengths:

            try:

                if len(lengths) != 1:

                    raise ValueError(
                        "Multiple Content-Length headers."
                    )

                raw_length = lengths[0]

                if not raw_length.isdigit():

                    raise ValueError(
                        "Invalid Content-Length."
                    )

                declared_size = int(raw_length)

            except ValueError:

                await self.reject(

                    scope,
                    receive,
                    send,

                    400,

                    "Invalid request Content-Length."
                )

                return

            if declared_size > limit:

                await self.reject(

                    scope,
                    receive,
                    send,

                    413,

                    "Request body exceeds the permitted size."
                )

                return

        # --------------------------------------
        # Bound concurrent buffered requests.
        # No waiting queue for large uploads.
        # --------------------------------------

        if (
            self.active_bodies
            >= self.MAX_CONCURRENT_BODIES
        ):

            await self.reject(

                scope,
                receive,
                send,

                503,

                "Request processing is busy. Try again."
            )

            return

        self.active_bodies += 1

        try:

            # Small bodies remain in memory.
            # Larger bodies use temporary storage.

            with SpooledTemporaryFile(

                max_size=self.SPOOL_LIMIT,

                mode="w+b"

            ) as buffer:

                received_size = 0

                # ----------------------------------
                # Validate the actual received bytes.
                # ----------------------------------

                try:

                    async with asyncio.timeout(

                        self.BODY_TIMEOUT_SECONDS

                    ):

                        while True:

                            message = await receive()

                            if (
                                message["type"]
                                == "http.disconnect"
                            ):

                                return

                            if (
                                message["type"]
                                != "http.request"
                            ):

                                continue

                            chunk = message.get(
                                "body",
                                b""
                            )

                            received_size += len(chunk)

                            if received_size > limit:

                                await self.reject(

                                    scope,
                                    receive,
                                    send,

                                    413,

                                    "Request body exceeds "
                                    "the permitted size."
                                )

                                return

                            if chunk:

                                buffer.write(chunk)

                            if not message.get(
                                "more_body",
                                False
                            ):

                                break

                except TimeoutError:

                    await self.reject(

                        scope,
                        receive,
                        send,

                        408,

                        "Request body reception timed out."
                    )

                    return

                if (
                    declared_size is not None
                    and declared_size != received_size
                ):

                    await self.reject(

                        scope,
                        receive,
                        send,

                        400,

                        "Request body length mismatch."
                    )

                    return

                buffer.seek(0)

                remaining = received_size

                replay_completed = False

                # ----------------------------------
                # Replay the validated request body
                # to the downstream FastAPI parser.
                # ----------------------------------

                async def replay_receive():

                    nonlocal remaining

                    nonlocal replay_completed

                    if replay_completed:

                        return await receive()

                    chunk = buffer.read(

                        self.CHUNK_SIZE
                    )

                    remaining -= len(chunk)

                    more_body = remaining > 0

                    if not more_body:

                        replay_completed = True

                    return {

                        "type": "http.request",

                        "body": chunk,

                        "more_body": more_body
                    }

                await self.app(

                    scope,

                    replay_receive,

                    send
                )

        finally:

            self.active_bodies -= 1
