
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response
)

from webapp.core.schemas import (
    RegisterRequest,
    LoginRequest,
    UserResponse,
    MessageResponse
)

from webapp.core.auth_service import (
    register_user,
    authenticate_user,
    create_session,
    get_session_user,
    delete_session
)

from webapp.core.config import (
    SESSION_COOKIE,
    SESSION_COOKIE_SECURE,
    SESSION_EXPIRY_HOURS,
    ALLOWED_ORIGIN
)

from webapp.core.rate_limiter import (
    enforce_login_limit,
    enforce_registration_limit
)


# ==========================================
# AUTHENTICATION ROUTER
# ==========================================

router = APIRouter(

    prefix="/api/auth",

    tags=["Authentication"]
)


# ==========================================
# ORIGIN VALIDATION
# ==========================================

def require_same_origin(request: Request):

    origin = request.headers.get("origin")

    if origin != ALLOWED_ORIGIN:

        raise HTTPException(

            status_code=403,

            detail="Request origin not allowed."
        )


# ==========================================
# SESSION AUTHENTICATION
# ==========================================

def require_user(request: Request):

    token = request.cookies.get(

        SESSION_COOKIE
    )

    user = get_session_user(token)

    if user is None:

        raise HTTPException(

            status_code=401,

            detail="Authentication required."
        )

    return user


# ==========================================
# USER REGISTRATION
# ==========================================

@router.post(

    "/register",

    response_model=UserResponse,

    status_code=201,

    dependencies=[Depends(require_same_origin)]
)
def register(

    data: RegisterRequest,

    request: Request

):

    # Enforce registration rate limit before hashing.

    enforce_registration_limit(request)

    try:

        return register_user(

            data.full_name,

            str(data.email),

            data.password
        )

    except ValueError as error:

        raise HTTPException(

            status_code=409,

            detail=str(error)

        ) from None


# ==========================================
# USER LOGIN
# ==========================================

@router.post(

    "/login",

    response_model=UserResponse,

    dependencies=[Depends(require_same_origin)]
)
def login(

    data: LoginRequest,

    request: Request,

    response: Response

):

    # Enforce login rate limits before Argon2 verification.

    enforce_login_limit(

        request,

        str(data.email)
    )

    user = authenticate_user(

        str(data.email),

        data.password
    )

    if user is None:

        raise HTTPException(

            status_code=401,

            detail="Invalid email or password."
        )

    # Revoke any previous session.

    old_token = request.cookies.get(

        SESSION_COOKIE
    )

    delete_session(old_token)

    # Generate a fresh authenticated session.

    token = create_session(user["id"])

    response.set_cookie(

        key=SESSION_COOKIE,

        value=token,

        max_age=SESSION_EXPIRY_HOURS * 3600,

        httponly=True,

        secure=SESSION_COOKIE_SECURE,

        samesite="strict",

        path="/"
    )

    response.headers["Cache-Control"] = "no-store"

    return user


# ==========================================
# CURRENT AUTHENTICATED USER
# ==========================================

@router.get(

    "/me",

    response_model=UserResponse
)
def current_user(

    response: Response,

    user=Depends(require_user)

):

    response.headers["Cache-Control"] = "no-store"

    return user


# ==========================================
# USER LOGOUT
# ==========================================

@router.post(

    "/logout",

    response_model=MessageResponse,

    dependencies=[Depends(require_same_origin)]
)
def logout(

    request: Request,

    response: Response

):

    token = request.cookies.get(

        SESSION_COOKIE
    )

    delete_session(token)

    response.delete_cookie(

        key=SESSION_COOKIE,

        path="/",

        httponly=True,

        secure=SESSION_COOKIE_SECURE,

        samesite="strict"
    )

    response.headers["Cache-Control"] = "no-store"

    return {

        "message": "Logged out successfully."
    }
