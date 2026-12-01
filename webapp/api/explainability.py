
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

from webapp.core.image_utils import image_to_base64

from src.model_registry import DEFAULT_MODEL


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api",
    tags=["Explainable AI"],
    dependencies=[Depends(require_user)]
)


@router.post(
    "/gradcam",
    dependencies=[Depends(require_same_origin)]
)
def generate_gradcam(

    request: Request,

    response: Response,

    file: Annotated[UploadFile, File()],

    experiment: Annotated[str, Form()] = DEFAULT_MODEL,

    target_class: Annotated[Optional[int], Form()] = None,

    alpha: Annotated[float, Form(ge=0, le=1)] = 0.40

):

    response.headers["Cache-Control"] = "no-store"

    service = request.app.state.model_service

    engine = service["explainability"]

    if not engine.supports_gradcam(experiment):

        raise HTTPException(
            status_code=400,
            detail=(
                "Grad-CAM is supported only for "
                "Standard and Improved Swin."
            )
        )

    if target_class is not None:

        if target_class not in range(9):

            raise HTTPException(
                status_code=400,
                detail="Invalid target class."
            )

    if not prediction_gate.acquire(blocking=False):

        raise HTTPException(
            status_code=503,
            detail="Model is busy. Please try again."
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

        result = engine.explain(
            image_source=image_bytes,
            experiment=experiment,
            target_class=target_class,
            alpha=alpha
        )

        return {

            "experiment": result["experiment"],

            "model": result["model"],

            "architecture": result["architecture"],

            "target_layer": result["target_layer"],

            "predicted_label": result["predicted_label"],

            "predicted_class": result["predicted_class"],

            "target_label": result["target_label"],

            "target_class": result["target_class"],

            "predicted_probability": result[
                "predicted_probability"
            ],

            "target_probability": result[
                "target_probability"
            ],

            "processed_image": image_to_base64(
                result["processed_image"]
            ),

            "colored_heatmap": image_to_base64(
                result["colored_heatmap"]
            ),

            "overlay": image_to_base64(
                result["overlay"]
            ),

            "alpha": result["alpha"],

            "native_shape": list(
                result["native_shape"]
            ),

            "heatmap_shape": list(
                result["heatmap_shape"]
            ),

            "degenerate_heatmap": result[
                "degenerate_heatmap"
            ],

            "preprocessing_ms": result[
                "preprocessing_ms"
            ],

            "model_loading_ms": result[
                "model_loading_ms"
            ],

            "gradcam_ms": result["gradcam_ms"],

            "total_ms": result["total_ms"],

            "device": result["device"],

            "research_use_only": True,

            "clinical_localization_validated": False
        }

    except HTTPException:

        raise

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid image or Grad-CAM configuration."
        ) from None

    except Exception:

        logger.exception(
            "RetinaAI Grad-CAM generation failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Grad-CAM generation failed."
        ) from None

    finally:

        try:

            file.file.close()

        finally:

            prediction_gate.release()