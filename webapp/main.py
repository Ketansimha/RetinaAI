
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles

from fastapi.responses import (
    FileResponse,
    RedirectResponse
)

from webapp.core.config import (
    FRONTEND_DIR,
    STATIC_DIR,
    SESSION_COOKIE,
    APP_ENV
)

from webapp.core.middleware import (
    SecurityHeadersMiddleware,
    RequestSizeLimitMiddleware
)

from webapp.core.database import initialize_database

from webapp.core.auth_service import get_session_user

from webapp.core.history_service import initialize_history

from webapp.api.auth import router as auth_router

from webapp.api.prediction import router as prediction_router

from webapp.api.explainability import (
    router as explainability_router
)

from webapp.api.research import router as research_router

from webapp.api.reports import router as reports_router

from webapp.api.history import router as history_router

from webapp.core.model_service import initialize_model_service

from webapp.core.research_service import load_research_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ==========================================
# APPLICATION LIFESPAN
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    initialize_database()

    initialize_history()

    app.state.model_service = initialize_model_service()

    try:

        research_data = load_research_data()

        print("=" * 65)
        print("RETINAAI FULL-STACK APPLICATION")
        print("=" * 65)

        print("Project root:", PROJECT_ROOT)
        print("Backend: FastAPI")
        print("Frontend: HTML, CSS, JavaScript")
        print("Database: SQLite")
        print("Password hashing: Argon2id")
        print("Authentication: Server-side sessions")

        print(
            "Available models:",
            len(
                app.state.model_service[
                    "manager"
                ].available_models()
            )
        )

        print(
            "Grad-CAM supported models:",
            len(
                app.state.model_service[
                    "explainability"
                ].available_models()
            )
        )

        print(
            "Research experiments:",
            len(research_data["internal"]["metrics"])
        )

        print(
            "Research schema:",
            research_data["schema_version"]
        )

        print("Inference device: CPU")
        print("Shared model manager: Enabled")
        print("Prediction API: Enabled")
        print("Explainability API: Enabled")
        print("Research Analytics API: Enabled")
        print("PDF Report API: Enabled")
        print("Analysis History API: Enabled")
        print("Optional image storage: Enabled")
        print("History ownership protection: Enabled")
        print("Portable research data: Loaded")

        print("Mode:", APP_ENV.capitalize())

        print("Security response headers: Enabled")
        print("Request body size protection: Enabled")
        print("Upload request limit: 21 MiB")
        print("Authentication request limit: 16 KiB")
        print("Research use only")

        yield

    finally:

        app.state.model_service[
            "manager"
        ].unload_model()

        print("Loaded model released.")
        print("RetinaAI server stopped.")


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="RetinaAI",
    description=(
        "Explainable Multi-Class Retinal Disease "
        "Classification — Research Application"
    ),
    version="2.0.0",
    lifespan=lifespan
)


# ==========================================
# SECURITY MIDDLEWARE
# ==========================================

app.add_middleware(RequestSizeLimitMiddleware)

app.add_middleware(SecurityHeadersMiddleware)


# ==========================================
# API ROUTERS
# ==========================================

app.include_router(auth_router)

app.include_router(prediction_router)

app.include_router(explainability_router)

app.include_router(research_router)

app.include_router(reports_router)

app.include_router(history_router)


# ==========================================
# STATIC FILES
# ==========================================

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)


# ==========================================
# FRONTEND PAGES
# ==========================================

@app.get("/", response_class=FileResponse)
def home():

    return FileResponse(
        FRONTEND_DIR / "index.html"
    )


@app.get("/login", include_in_schema=False)
def login_page(request: Request):

    token = request.cookies.get(SESSION_COOKIE)

    if get_session_user(token):

        return RedirectResponse(
            url="/dashboard",
            status_code=303,
            headers={"Cache-Control": "no-store"}
        )

    return FileResponse(
        FRONTEND_DIR / "login.html",
        headers={"Cache-Control": "no-store"}
    )


@app.get("/register", include_in_schema=False)
def register_page(request: Request):

    token = request.cookies.get(SESSION_COOKIE)

    if get_session_user(token):

        return RedirectResponse(
            url="/dashboard",
            status_code=303,
            headers={"Cache-Control": "no-store"}
        )

    return FileResponse(
        FRONTEND_DIR / "register.html",
        headers={"Cache-Control": "no-store"}
    )


@app.get("/dashboard", include_in_schema=False)
def dashboard_page(request: Request):

    token = request.cookies.get(SESSION_COOKIE)

    user = get_session_user(token)

    if user is None:

        return RedirectResponse(
            url="/login",
            status_code=303,
            headers={"Cache-Control": "no-store"}
        )

    return FileResponse(
        FRONTEND_DIR / "dashboard.html",
        headers={"Cache-Control": "no-store"}
    )


@app.get("/analysis", include_in_schema=False)
def analysis_page(request: Request):

    token = request.cookies.get(SESSION_COOKIE)

    user = get_session_user(token)

    if user is None:

        return RedirectResponse(
            url="/login",
            status_code=303,
            headers={"Cache-Control": "no-store"}
        )

    return FileResponse(
        FRONTEND_DIR / "analysis.html",
        headers={"Cache-Control": "no-store"}
    )


@app.get("/research", include_in_schema=False)
def research_page(request: Request):

    token = request.cookies.get(SESSION_COOKIE)

    user = get_session_user(token)

    if user is None:

        return RedirectResponse(
            url="/login",
            status_code=303,
            headers={"Cache-Control": "no-store"}
        )

    return FileResponse(
        FRONTEND_DIR / "research.html",
        headers={"Cache-Control": "no-store"}
    )


# ==========================================
# ANALYSIS HISTORY PAGE
# ==========================================

@app.get("/history", include_in_schema=False)
def history_page(request: Request):

    token = request.cookies.get(SESSION_COOKIE)

    user = get_session_user(token)

    if user is None:

        return RedirectResponse(
            url="/login",
            status_code=303,
            headers={"Cache-Control": "no-store"}
        )

    return FileResponse(
        FRONTEND_DIR / "history.html",
        headers={"Cache-Control": "no-store"}
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon():

    return FileResponse(
        STATIC_DIR / "images" / "logo.svg",
        media_type="image/svg+xml"
    )


# ==========================================
# APPLICATION INFORMATION
# ==========================================

@app.get("/api/info")
def application_info(request: Request):

    service = request.app.state.model_service

    manager = service["manager"]

    explainability = service["explainability"]

    research = load_research_data()

    return {

        "application": "RetinaAI",

        "version": "2.0.0",

        "status": "running",

        "environment": APP_ENV,

        "authentication": "enabled",

        "security_headers": "enabled",

        "available_models": len(
            manager.available_models()
        ),

        "gradcam_supported_models": len(
            explainability.available_models()
        ),

        "research_experiments": len(
            research["internal"]["metrics"]
        ),

        "research_schema": research["schema_version"],

        "research_analytics": "enabled",

        "pdf_reports": "enabled",

        "report_format": "PDF",

        "analysis_history": "enabled",

        "image_storage": "optional",

        "history_access": "account-specific",

        "classification_categories": 9,

        "device": "cpu",

        "weight_format": "safetensors",

        "explainability": "Grad-CAM",

        "research_use_only": True,

        "clinical_validation": False
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/api/health")
def health_check():

    return {
        "status": "healthy",
        "backend": "FastAPI"
    }
