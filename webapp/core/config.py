
import os

from pathlib import Path
from urllib.parse import urlsplit


# ==========================================
# PROJECT DIRECTORIES
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

WEBAPP_ROOT = PROJECT_ROOT / "webapp"

FRONTEND_DIR = WEBAPP_ROOT / "frontend"

STATIC_DIR = WEBAPP_ROOT / "static"

DATABASE_DIR = WEBAPP_ROOT / "runtime"

DATABASE_PATH = DATABASE_DIR / "retinaai.db"


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

APP_NAME = "RetinaAI"

APP_VERSION = "2.0.0"

APP_ENV = os.getenv(
    "RETINAAI_ENV",
    "development"
).strip().lower()

if APP_ENV not in {"development", "production"}:

    raise RuntimeError(
        "Invalid RetinaAI application environment."
    )

IS_PRODUCTION = APP_ENV == "production"


# ==========================================
# ORIGIN CONFIGURATION
# ==========================================

ALLOWED_ORIGIN = os.getenv(
    "RETINAAI_ORIGIN",
    "http://127.0.0.1:8000"
).rstrip("/")

origin_parts = urlsplit(ALLOWED_ORIGIN)

if (
    origin_parts.scheme not in {"http", "https"}
    or not origin_parts.hostname
    or origin_parts.username is not None
    or origin_parts.password is not None
    or origin_parts.path
    or origin_parts.query
    or origin_parts.fragment
):

    raise RuntimeError(
        "Invalid RETINAAI_ORIGIN configuration."
    )


# ==========================================
# SESSION SECURITY
# ==========================================

SESSION_COOKIE = "retinaai_session"

SESSION_EXPIRY_HOURS = 8

SESSION_COOKIE_SECURE = (
    os.getenv(
        "RETINAAI_SECURE_COOKIE",
        "1" if IS_PRODUCTION else "0"
    ) == "1"
)

if IS_PRODUCTION:

    if origin_parts.scheme != "https":

        raise RuntimeError(
            "Production mode requires an HTTPS origin."
        )

    if not SESSION_COOKIE_SECURE:

        raise RuntimeError(
            "Production mode requires secure cookies."
        )


# ==========================================
# PASSWORD SECURITY
# ==========================================

MIN_PASSWORD_LENGTH = 12

MAX_PASSWORD_LENGTH = 128


# ==========================================
# REQUEST SIZE LIMITS
# ==========================================

MAX_IMAGE_BYTES = 20 * 1024 * 1024

MAX_MULTIPART_REQUEST_BYTES = 21 * 1024 * 1024

MAX_AUTH_REQUEST_BYTES = 16 * 1024


# ==========================================
# AUTHENTICATION RATE LIMITS
# ==========================================

LOGIN_MAX_ATTEMPTS = 5

LOGIN_WINDOW_SECONDS = 300

REGISTER_MAX_ATTEMPTS = 5

REGISTER_WINDOW_SECONDS = 3600

RATE_LIMIT_MAX_KEYS = 10000


# ==========================================
# INITIALIZE RUNTIME DIRECTORY
# ==========================================

DATABASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)
