
from typing import Literal

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from webapp.api.auth import require_user

from webapp.core.research_service import (
    get_research_overview,
    get_model_comparison,
    get_confusion_matrix,
    get_training_history,
    get_roc_curves,
    get_statistical_results,
    get_explainability_results,
    get_application_benchmark,
    get_classwise_results
)


router = APIRouter(

    prefix="/api/research",

    tags=["Research Analytics"],

    dependencies=[Depends(require_user)]
)


# ==========================================
# RESEARCH OVERVIEW
# ==========================================

@router.get("/overview")
def research_overview():

    return get_research_overview()


# ==========================================
# MODEL PERFORMANCE COMPARISON
# ==========================================

@router.get("/comparison")
def model_comparison():

    return get_model_comparison()


# ==========================================
# CONFUSION MATRICES
# ==========================================

@router.get("/confusion/{experiment}")
def confusion(

    experiment: str,

    cohort: Literal[
        "internal",
        "external"
    ] = "internal"

):

    try:

        return get_confusion_matrix(
            experiment,
            cohort
        )

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail="Unknown experiment."
        ) from None


# ==========================================
# TRAINING HISTORY
# ==========================================

@router.get("/training/{experiment}")
def training_history(experiment: str):

    try:

        return get_training_history(experiment)

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail="Unknown experiment."
        ) from None


# ==========================================
# ROC CURVES
# ==========================================

@router.get("/roc/{experiment}")
def roc_curves(experiment: str):

    try:

        return get_roc_curves(experiment)

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail="Unknown experiment."
        ) from None


# ==========================================
# STATISTICAL ANALYSIS
# ==========================================

@router.get("/statistics")
def statistical_analysis():

    return get_statistical_results()


# ==========================================
# EXPLAINABILITY EVALUATION
# ==========================================

@router.get("/explainability")
def explainability_evaluation():

    return get_explainability_results()


# ==========================================
# APPLICATION BENCHMARK
# ==========================================

@router.get("/benchmark")
def application_benchmark():

    return {
        "models": get_application_benchmark()
    }


# ==========================================
# CLASSWISE EVALUATION
# ==========================================

@router.get("/classwise")
def classwise_evaluation():

    return {
        "records": get_classwise_results()
    }
