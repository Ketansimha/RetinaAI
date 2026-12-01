

import time
import math
import hashlib
import threading

from collections import deque

from fastapi import HTTPException, Request

from webapp.core.config import (
    LOGIN_MAX_ATTEMPTS,
    LOGIN_WINDOW_SECONDS,
    REGISTER_MAX_ATTEMPTS,
    REGISTER_WINDOW_SECONDS,
    RATE_LIMIT_MAX_KEYS
)


# ==========================================
# THREAD-SAFE SLIDING WINDOW RATE LIMITER
# ==========================================

class SlidingWindowRateLimiter:

    def __init__(self, max_keys=10000):

        if max_keys < 1:

            raise ValueError("Invalid rate limiter capacity.")

        self.max_keys = max_keys

        self.entries = {}

        self.lock = threading.Lock()


    def _remove_expired_entries(self, now):

        expired_keys = []

        for key, entry in self.entries.items():

            timestamps, window_seconds = entry

            cutoff = now - window_seconds

            while timestamps and timestamps[0] <= cutoff:

                timestamps.popleft()

            if not timestamps:

                expired_keys.append(key)

        for key in expired_keys:

            self.entries.pop(key, None)


    def check_many(self, rules):

        rules = list(rules)

        if not rules:

            return

        with self.lock:

            now = time.monotonic()

            self._remove_expired_entries(now)

            retry_after = 0

            # Check all limits before recording an attempt.

            for key, max_attempts, window_seconds in rules:

                if max_attempts < 1 or window_seconds <= 0:

                    raise ValueError(
                        "Invalid rate limiting policy."
                    )

                entry = self.entries.get(key)

                if entry is None:

                    continue

                timestamps, stored_window = entry

                if stored_window != window_seconds:

                    raise RuntimeError(
                        "Conflicting rate limit policy."
                    )

                if len(timestamps) >= max_attempts:

                    remaining = math.ceil(

                        timestamps[0]
                        + window_seconds
                        - now
                    )

                    retry_after = max(

                        retry_after,

                        remaining,

                        1
                    )

            if retry_after > 0:

                raise HTTPException(

                    status_code=429,

                    detail=(
                        "Too many authentication attempts. "
                        "Please try again later."
                    ),

                    headers={
                        "Retry-After": str(retry_after)
                    }
                )

            # Prevent unbounded memory growth.

            new_keys = {

                key

                for key, _, _ in rules

                if key not in self.entries
            }

            if (
                len(self.entries) + len(new_keys)
                > self.max_keys
            ):

                raise HTTPException(

                    status_code=503,

                    detail=(
                        "Authentication service is temporarily busy."
                    ),

                    headers={"Retry-After": "60"}
                )

            # Record the allowed attempt atomically.

            for key, _, window_seconds in rules:

                if key not in self.entries:

                    self.entries[key] = (

                        deque(),

                        window_seconds
                    )

                timestamps, _ = self.entries[key]

                timestamps.append(now)


    def reset(self):

        with self.lock:

            self.entries.clear()


# ==========================================
# SHARED AUTHENTICATION RATE LIMITER
# ==========================================

auth_rate_limiter = SlidingWindowRateLimiter(

    max_keys=RATE_LIMIT_MAX_KEYS
)


# ==========================================
# REQUEST IDENTIFICATION
# ==========================================

def get_client_ip(request: Request):

    if request.client is None:

        return "unknown"

    return request.client.host


def hash_identifier(value):

    return hashlib.sha256(

        value.encode("utf-8")

    ).hexdigest()


# ==========================================
# LOGIN RATE LIMIT
# ==========================================

def enforce_login_limit(request: Request, email: str):

    client_ip = get_client_ip(request)

    normalized_email = email.strip().lower()

    account_identifier = hash_identifier(

        normalized_email
    )

    ip_identifier = hash_identifier(client_ip)

    auth_rate_limiter.check_many([

        (

            f"login:ip:{ip_identifier}",

            LOGIN_MAX_ATTEMPTS,

            LOGIN_WINDOW_SECONDS
        ),

        (

            f"login:account:{account_identifier}",

            LOGIN_MAX_ATTEMPTS,

            LOGIN_WINDOW_SECONDS
        )
    ])


# ==========================================
# REGISTRATION RATE LIMIT
# ==========================================

def enforce_registration_limit(request: Request):

    client_ip = get_client_ip(request)

    ip_identifier = hash_identifier(client_ip)

    auth_rate_limiter.check_many([

        (

            f"register:ip:{ip_identifier}",

            REGISTER_MAX_ATTEMPTS,

            REGISTER_WINDOW_SECONDS
        )
    ])
