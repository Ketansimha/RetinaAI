
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Response
)

from webapp.api.auth import (
    require_user,
    require_same_origin
)

from webapp.core.history_service import (
    list_analyses,
    get_analysis_image,
    delete_analysis
)


router = APIRouter(
    prefix="/api/history",
    tags=["Analysis History"]
)


@router.get("")
def history(user=Depends(require_user)):

    return {
        "analyses": list_analyses(user["id"])
    }


@router.get("/{analysis_id}/image")
def history_image(
    analysis_id: str,
    user=Depends(require_user)
):

    row = get_analysis_image(
        user["id"],
        analysis_id
    )

    if row is None:

        raise HTTPException(
            status_code=404,
            detail="Analysis not found."
        )

    return Response(
        content=row["image"],
        media_type=row["media_type"],
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff"
        }
    )


@router.delete(
    "/{analysis_id}",
    dependencies=[Depends(require_same_origin)]
)
def remove_analysis(
    analysis_id: str,
    user=Depends(require_user)
):

    deleted = delete_analysis(
        user["id"],
        analysis_id
    )

    if not deleted:

        raise HTTPException(
            status_code=404,
            detail="Analysis not found."
        )

    return {"message": "Analysis deleted."}
