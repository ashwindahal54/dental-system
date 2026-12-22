"""FastAPI inference service combining detection and multi-label classification."""

from __future__ import annotations

import base64
import io
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from src.classification.predict import load_classifier, predict_classification
from src.detection.predict import load_detector, predict_image
from src.utils.common import load_config, repo_root

app = FastAPI(title="Dental OPG Assistant", version="1.0.0")

DISCLAIMER = "Research prototype; not a medical device. Do not use for clinical diagnosis."


class Detection(BaseModel):
    label: str
    confidence: float
    bbox: list[float] = Field(description="x1, y1, x2, y2 in source pixels")


class PredictionResponse(BaseModel):
    filename: str
    image_size: list[int]
    detections: list[Detection]
    classification: dict[str, float]
    predicted_classes: list[str]
    annotated_image: str | None = None
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER


@lru_cache(maxsize=1)
def get_detector() -> object:
    cfg = load_config(repo_root() / "configs" / "inference.yaml")
    path = repo_root() / cfg["detection_weights"]
    if not path.exists():
        raise FileNotFoundError(f"missing detector weights: {path}")
    return load_detector(str(path))


@lru_cache(maxsize=1)
def get_classifier() -> tuple[object, float]:
    cfg = load_config(repo_root() / "configs" / "inference.yaml")
    path = repo_root() / cfg["classification_weights"]
    if not path.exists():
        raise FileNotFoundError(f"missing classifier weights: {path}")
    return load_classifier(str(path))


@app.get("/health")
def health() -> dict[str, object]:
    cfg = load_config(repo_root() / "configs" / "inference.yaml")
    return {
        "status": "ok",
        "detection_weights": cfg["detection_weights"],
        "classification_weights": cfg["classification_weights"],
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),  # noqa: B008
    conf: float = Query(default=0.25, ge=0.0, le=1.0),
    iou: float = Query(default=0.5, ge=0.0, le=1.0),
    annotated: bool = Query(default=False),
) -> PredictionResponse:
    cfg = load_config(repo_root() / "configs" / "inference.yaml")
    suffix = "." + (file.filename or "").rsplit(".", 1)[-1].lower()
    if suffix not in cfg["allowed_suffixes"]:
        raise HTTPException(status_code=400, detail=f"unsupported image type: {suffix}")
    payload = await file.read()
    if len(payload) > int(cfg["max_upload_mb"]) * 1024 * 1024:
        raise HTTPException(status_code=413, detail="image too large")
    try:
        image = Image.open(io.BytesIO(payload))
        image.load()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="invalid image") from exc

    try:
        boxes, overlay = predict_image(get_detector(), image, conf=conf, iou=iou)
        model, threshold = get_classifier()
        probabilities = predict_classification(model, image, threshold)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    predicted = sorted(name for name, value in probabilities.items() if value >= threshold)
    warnings: list[str] = []
    if not predicted:
        warnings.append("no class reached the confidence threshold")
    if not boxes:
        warnings.append("no lesions detected at the current confidence threshold")
    encoded = None
    if annotated:
        buffer = io.BytesIO()
        overlay.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    return PredictionResponse(
        filename=file.filename or "upload",
        image_size=[image.width, image.height],
        detections=[Detection(label=b.label, confidence=b.confidence, bbox=b.xyxy) for b in boxes],
        classification=probabilities,
        predicted_classes=predicted,
        annotated_image=encoded,
        warnings=warnings,
    )
