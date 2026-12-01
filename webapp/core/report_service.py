
from pathlib import Path

from app.reports import generate_research_report

from webapp.core.research_service import (
    get_model_comparison
)


# ==========================================
# HISTORICAL RESEARCH METRICS
# ==========================================

def get_report_metrics(experiment):

    comparison = get_model_comparison()

    internal = next(

        (
            row
            for row in comparison["internal"]
            if row["experiment"] == experiment
        ),

        None
    )

    external = next(

        (
            row
            for row in comparison["external"]
            if row["experiment"] == experiment
        ),

        None
    )

    if internal is None or external is None:

        raise ValueError(
            "Historical research metrics unavailable."
        )

    return {

        "internal_accuracy":
            internal["accuracy"],

        "internal_macro_f1":
            internal["macro_f1"],

        "external_accuracy":
            external["accuracy"],

        "external_macro_f1":
            external["macro_f1"]
    }


# ==========================================
# SAFE IMAGE FILENAME
# ==========================================

def sanitize_image_name(filename):

    filename = str(
        filename or "retinal_image"
    )

    filename = filename.replace("\\", "/")

    filename = Path(filename).name

    filename = "".join(

        character
        for character in filename
        if character.isprintable()

    )

    return filename[:120] or "retinal_image"


# ==========================================
# GENERATE VERIFIED RESEARCH REPORT
# ==========================================

def create_verified_report(

    service,

    image_bytes,

    image_name,

    experiment,

    include_gradcam=False,

    target_class=None,

    alpha=0.40

):

    manager = service["manager"]

    inference = service["inference"]

    explainability = service["explainability"]

    if experiment not in manager.available_models():

        raise ValueError(
            "Selected model is unavailable."
        )

    if include_gradcam:

        if not explainability.supports_gradcam(
            experiment
        ):

            raise ValueError(
                "Grad-CAM is supported only for "
                "Standard and Improved Swin."
            )

    prediction = inference.predict(

        image_source=image_bytes,

        experiment=experiment
    )

    explanation = None

    if include_gradcam:

        explanation = explainability.explain(

            image_source=image_bytes,

            experiment=experiment,

            target_class=target_class,

            alpha=alpha
        )

    research_metrics = get_report_metrics(
        experiment
    )

    pdf_bytes, report_id = generate_research_report(

        prediction=prediction,

        image_bytes=image_bytes,

        image_name=sanitize_image_name(
            image_name
        ),

        explanation=explanation,

        overlay_alpha=alpha,

        research_metrics=research_metrics
    )

    if not pdf_bytes.startswith(b"%PDF-"):

        raise RuntimeError(
            "Invalid PDF report generated."
        )

    return pdf_bytes, report_id
