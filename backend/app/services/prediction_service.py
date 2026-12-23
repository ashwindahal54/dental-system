import uuid
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.ml.inference import prediction_model
from app.models.user import Prediction, User
from app.utils.image_validation import validate_and_read_image


def save_uploaded_image(content: bytes, user_id: int) -> str:
    user_dir = settings.upload_dir / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.jpg"
    target = user_dir / filename
    target.write_bytes(content)
    return str(target.relative_to(settings.upload_dir)).replace("\\", "/")


def resolve_image_path(relative_path: str) -> Path:
    candidate = (settings.upload_dir / relative_path).resolve()
    upload_root = settings.upload_dir.resolve()
    if upload_root not in candidate.parents and candidate != upload_root:
        raise HTTPException(status_code=400, detail="Invalid image path")
    return candidate


def create_prediction(db: Session, user: User, file) -> dict:
    content, _ = validate_and_read_image(file)
    result = prediction_model.predict(content)
    image_path = save_uploaded_image(content, user.id)

    prediction = Prediction(
        user_id=user.id,
        image_path=image_path,
        prediction_results=result["prediction"],
        detected_classes=result["detected_classes"],
        model_version=result["model_version"],
    )
    db.add(prediction)
    db.commit()
    db.refresh(prediction)

    return {
        "success": True,
        "prediction": prediction.prediction_results,
        "detected_classes": prediction.detected_classes,
        "model_version": prediction.model_version,
        "disclaimer": result["disclaimer"],
        "prediction_id": prediction.id,
        "image_url": f"/api/predictions/{prediction.id}/image",
        "created_at": prediction.created_at,
    }


def get_user_predictions(db: Session, user: User, skip: int = 0, limit: int = 50) -> tuple[int, list[Prediction]]:
    query = db.query(Prediction).filter(Prediction.user_id == user.id)
    total = query.count()
    items = query.order_by(Prediction.created_at.desc(), Prediction.id.desc()).offset(skip).limit(limit).all()
    return total, items


def get_prediction(db: Session, user: User, prediction_id: int) -> Prediction:
    prediction = db.query(Prediction).filter(
        Prediction.id == prediction_id, Prediction.user_id == user.id
    ).first()
    if prediction is None:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return prediction


def delete_prediction(db: Session, user: User, prediction_id: int) -> None:
    prediction = get_prediction(db, user, prediction_id)
    image_path = resolve_image_path(prediction.image_path)
    db.delete(prediction)
    db.commit()
    if image_path.is_file():
        image_path.unlink(missing_ok=True)
