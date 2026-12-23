from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.user import Prediction, User
from app.schemas.prediction import PredictionList, PredictionOut, PredictionResponse
from app.services.auth_service import get_current_user
from app.services.prediction_service import (
    create_prediction,
    delete_prediction,
    get_prediction,
    get_user_predictions,
    resolve_image_path,
)

router = APIRouter(prefix="/api/predictions", tags=["predictions"])


def serialize_prediction(prediction: Prediction) -> PredictionOut:
    return PredictionOut(
        id=prediction.id,
        image_path=prediction.image_path,
        prediction_results=prediction.prediction_results,
        detected_classes=prediction.detected_classes,
        model_version=prediction.model_version,
        created_at=prediction.created_at,
        image_url=f"/api/predictions/{prediction.id}/image",
    )


@router.post("/analyze", response_model=PredictionResponse)
def analyze(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    return create_prediction(db, current_user, file)


@router.get("/history", response_model=PredictionList)
def history(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    total, items = get_user_predictions(db, current_user, skip=skip, limit=limit)
    return {"total": total, "items": [serialize_prediction(item) for item in items]}


@router.get("/{prediction_id}/image")
def prediction_image(
    prediction_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FileResponse:
    prediction = get_prediction(db, current_user, prediction_id)
    image_path = resolve_image_path(prediction.image_path)
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="Image file not found")
    return FileResponse(path=image_path, media_type="image/jpeg")


@router.get("/{prediction_id}", response_model=PredictionOut)
def get_one(
    prediction_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PredictionOut:
    return serialize_prediction(get_prediction(db, current_user, prediction_id))


@router.delete("/{prediction_id}", status_code=204)
def delete_one(
    prediction_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    delete_prediction(db, current_user, prediction_id)
