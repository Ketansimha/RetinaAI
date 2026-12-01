
import logging

from typing import Annotated, Optional

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    UploadFile,
    File,
    Form
)

from webapp.api.auth import (
    require_user,
    require_same_origin
)

from webapp.api.prediction import (
    prediction_gate,
    MAX_IMAGE_BYTES
)

from webapp.core.report_service import (
    create_verified_report
)

from src.model_registry import DEFAULT_MODEL


logger = logging.getLogger(__name__)


router = APIRouter(

    prefix="/api/reports",

    tags=["PDF Research Reports"],

    dependencies=[Depends(require_user)]
)


# ==========================================
# GENERATE AND DOWNLOAD PDF REPORT
# ==========================================

@router.post(

    "/generate",

    dependencies=[
        Depends(require_same_origin)
    ],

    response_class=Response,

    responses={
        200: {
            "content": {
                "application/pdf": {}
            },
            "description":
                "Generated RetinaAI research report"
        }
    }
)
def generate_report(

    request: Request,

    file: Annotated[UploadFile, File()],

    experiment: Annotated[
        str, Form()
    ] = DEFAULT_MODEL,

    include_gradcam: Annotated[
        bool, Form()
    ] = False,

    target_class: Annotated[
        Optional[int], Form(ge=0, le=8)
    ] = None,

    alpha: Annotated[
        float, Form(ge=0, le=1)
    ] = 0.40

):

    service = request.app.state.model_service

    manager = service["manager"]

    explainability = service["explainability"]

    if experiment not in manager.available_models():

        raise HTTPException(

            status_code=400,

            detail="Selected model is unavailable."
        )

    if include_gradcam:

        if not explainability.supports_gradcam(
            experiment
        ):

            raise HTTPException(

                status_code=400,

                detail=(
                    "Grad-CAM reports are supported "
                    "only for Standard and Improved Swin."
                )
            )

    if not prediction_gate.acquire(blocking=False):

        raise HTTPException(

            status_code=503,

            detail=(
                "Model is busy. Please try again."
            )
        )

    try:

        image_bytes = file.file.read(
            MAX_IMAGE_BYTES + 1
        )

        if not image_bytes:

            raise HTTPException(

                status_code=400,

                detail="Uploaded image is empty."
            )

        if len(image_bytes) > MAX_IMAGE_BYTES:

            raise HTTPException(

                status_code=413,

                detail="Maximum image size is 20 MiB."
            )

        pdf_bytes, report_id = create_verified_report(

            service=service,

            image_bytes=image_bytes,

            image_name=file.filename,

            experiment=experiment,

            include_gradcam=include_gradcam,

            target_class=target_class,

            alpha=alpha
        )

        filename = f"RetinaAI_{report_id}.pdf"

        return Response(

            content=pdf_bytes,

            media_type="application/pdf",

            headers={

                "Content-Disposition":
                    f'attachment; filename="{filename}"',

                "Cache-Control": "no-store",

                "X-Content-Type-Options": "nosniff",

                "X-Report-ID": report_id
            }
        )

    except HTTPException:

        raise

    except ValueError:

        raise HTTPException(

            status_code=400,

            detail=(
                "Invalid image or report configuration."
            )

        ) from None

    except Exception:

        logger.exception(
            "RetinaAI PDF report generation failed"
        )

        raise HTTPException(

            status_code=500,

            detail="Report generation failed."

        ) from None

    finally:

        try:

            file.file.close()

        finally:

            prediction_gate.release()
