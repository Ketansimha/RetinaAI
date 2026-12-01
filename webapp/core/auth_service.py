
import sqlite3
import time
import secrets

from webapp.core.database import get_connection

from webapp.core.security import (
    hash_password,
    verify_password,
    generate_session_token,
    hash_session_token
)

from webapp.core.config import SESSION_EXPIRY_HOURS


DUMMY_HASH = hash_password(
    secrets.token_urlsafe(32)
)


def register_user(full_name, email, password):

    email = email.strip().lower()

    password_hash = hash_password(password)

    try:

        with get_connection() as connection:

            cursor = connection.execute(
                """
                INSERT INTO users
                (
                    full_name,
                    email,
                    password_hash,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    full_name.strip(),
                    email,
                    password_hash,
                    int(time.time())
                )
            )

            user_id = cursor.lastrowid

    except sqlite3.IntegrityError:

        raise ValueError(
            "Unable to register with this email."
        ) from None

    return {
        "id": user_id,
        "full_name": full_name.strip(),
        "email": email
    }


def authenticate_user(email, password):

    email = email.strip().lower()

    with get_connection() as connection:

        user = connection.execute(
            """
            SELECT *
            FROM users
            WHERE email = ?
            """,
            (email,)
        ).fetchone()

    stored_hash = (
        user["password_hash"]
        if user is not None
        else DUMMY_HASH
    )

    valid_password = verify_password(
        password,
        stored_hash
    )

    if (
        user is None
        or not valid_password
        or not user["is_active"]
    ):

        return None

    return {
        "id": user["id"],
        "full_name": user["full_name"],
        "email": user["email"]
    }


def create_session(user_id):

    token = generate_session_token()

    token_hash = hash_session_token(token)

    now = int(time.time())

    expires_at = (
        now + SESSION_EXPIRY_HOURS * 3600
    )

    with get_connection() as connection:

        connection.execute(
            """
            DELETE FROM sessions
            WHERE expires_at <= ?
            """,
            (now,)
        )

        connection.execute(
            """
            INSERT INTO sessions
            (
                user_id,
                token_hash,
                created_at,
                expires_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                user_id,
                token_hash,
                now,
                expires_at
            )
        )

    return token


def get_session_user(token):

    if not token or len(token) > 128:

        return None

    token_hash = hash_session_token(token)

    with get_connection() as connection:

        user = connection.execute(
            """
            SELECT
                users.id,
                users.full_name,
                users.email

            FROM sessions

            JOIN users
                ON users.id = sessions.user_id

            WHERE sessions.token_hash = ?

                AND sessions.expires_at > ?

                AND users.is_active = 1
            """,
            (
                token_hash,
                int(time.time())
            )
        ).fetchone()

    return dict(user) if user else None


def delete_session(token):

    if not token or len(token) > 128:

        return

    with get_connection() as connection:

        connection.execute(
            """
            DELETE FROM sessions
            WHERE token_hash = ?
            """,
            (hash_session_token(token),)
        )
