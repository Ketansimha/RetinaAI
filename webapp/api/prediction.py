
import logging
import threading

from typing import Annotated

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

from webapp.core.config import MAX_IMAGE_BYTES

from webapp.core.history_service import save_analysis

from webapp.api.auth import (
    require_user,
    require_same_origin
)

from webapp.core.model_service import (
    get_available_models,
    get_class_names
)

from webapp.core.image_utils import image_to_base64

from src.model_registry import DEFAULT_MODEL


logger = logging.getLogger(__name__)


prediction_gate = threading.BoundedSemaphore(1)


router = APIRouter(
    prefix="/api",
    tags=["Retinal Image Analysis"],
    dependencies=[Depends(require_user)]
)


# ==========================================
# AVAILABLE TRAINED MODELS
# ==========================================

@router.get("/models")
def available_models():

    return get_available_models()


# ==========================================
# CLASSIFICATION CATEGORIES
# ==========================================

@router.get("/models/classes")
def classification_categories():

    return {
        "classes": get_class_names(),
        "total_classes": 9
    }


# ==========================================
# RETINAL IMAGE PREDICTION
# ==========================================

@router.post(
    "/predict",
    dependencies=[Depends(require_same_origin)]
)
def predict_image(

    request: Request,

    response: Response,

    file: Annotated[UploadFile, File()],

    experiment: Annotated[str, Form()] = DEFAULT_MODEL,

    save_history: Annotated[bool, Form()] = False,

    user=Depends(require_user)

):

    response.headers["Cache-Control"] = "no-store"

    service = request.app.state.model_service

    manager = service["manager"]

    engine = service["inference"]

    if experiment not in manager.available_models():

        raise HTTPException(
            status_code=400,
            detail="Selected model is unavailable."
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

        # ======================================
        # MODEL INFERENCE
        # ======================================

        result = engine.predict(
            image_source=image_bytes,
            experiment=experiment
        )

        # Prepare the processed image before saving.

        processed_image = image_to_base64(
            result["preprocessed_image"]
        )

        # ======================================
        # OPTIONAL ANALYSIS HISTORY
        # ======================================

        history_id = None

        history_warning = None

        if save_history:

            try:

                history_id = save_analysis(
                    user["id"],
                    result,
                    image_bytes
                )

            except ValueError as error:

                history_warning = str(error)

            except Exception:

                logger.error(
                    "Analysis history storage failed."
                )

                history_warning = (
                    "Analysis completed, but history "
                    "storage is temporarily unavailable."
                )

        # ======================================
        # PREDICTION RESPONSE
        # ======================================

        return {

            "experiment": result["experiment"],

            "model": result["model"],

            "architecture": result["architecture"],

            "best_epoch": result["best_epoch"],

            "predicted_label": result["predicted_label"],

            "predicted_class": result["predicted_class"],

            "top_probability": result["top_probability"],

            "probabilities": result["probabilities"],

            "preprocessed_image": processed_image,

            "model_input_size": result["model_input_size"],

            "preprocessing_ms": result["preprocessing_ms"],

            "model_loading_ms": result["model_loading_ms"],

            "inference_ms": result["inference_ms"],

            "total_ms": result["total_ms"],

            "device": result["device"],

            "history_id": history_id,

            "history_warning": history_warning,

            "research_use_only": True,

            "clinical_validation": False
        }

    except HTTPException:

        raise

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported retinal image."
        ) from None

    except Exception:

        logger.exception("RetinaAI prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Image analysis failed."
        ) from None

    finally:

        try:

            file.file.close()

        finally:

            prediction_gate.release()
