
import hashlib
import secrets

from pwdlib import PasswordHash

from webapp.core.config import (
    MIN_PASSWORD_LENGTH,
    MAX_PASSWORD_LENGTH
)


password_hasher = PasswordHash.recommended()


def validate_password(password: str):

    if len(password) < MIN_PASSWORD_LENGTH:

        raise ValueError(
            f"Password must contain at least "
            f"{MIN_PASSWORD_LENGTH} characters."
        )

    if len(password) > MAX_PASSWORD_LENGTH:

        raise ValueError(
            "Password exceeds maximum length."
        )


def hash_password(password: str) -> str:

    validate_password(password)

    return password_hasher.hash(password)


def verify_password(
    password: str,
    stored_hash: str
) -> bool:

    try:

        return password_hasher.verify(
            password,
            stored_hash
        )

    except Exception:

        return False


def generate_session_token() -> str:

    return secrets.token_urlsafe(32)


def hash_session_token(token: str) -> str:

    return hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()


if __name__ == "__main__":

    print("=" * 65)
    print("RETINAAI SECURITY VERIFICATION")
    print("=" * 65)

    sample_password = secrets.token_urlsafe(24)

    stored_hash = hash_password(sample_password)

    assert stored_hash != sample_password

    assert verify_password(
        sample_password,
        stored_hash
    )

    print("Password hashing: PASSED")

    assert not verify_password(
        "incorrect-password",
        stored_hash
    )

    print("Incorrect password rejection: PASSED")

    assert hash_password(sample_password) != stored_hash

    print("Unique password salts: PASSED")

    assert stored_hash.startswith("$argon2id$")

    print("Argon2id verification: PASSED")

    try:

        hash_password("short")

    except ValueError:

        print("Weak password length rejection: PASSED")

    else:

        raise AssertionError(
            "Short password was accepted"
        )

    token1 = generate_session_token()

    token2 = generate_session_token()

    assert token1 != token2

    print("Secure session generation: PASSED")

    assert hash_session_token(token1) != token1

    print("Session token hashing: PASSED")

    print("\nSECURITY MODULE VERIFIED!")
