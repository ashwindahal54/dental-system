from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    image_path: str
    prediction_results: dict[str, Any]
    detected_classes: list[str]
    model_version: str
    created_at: datetime

    image_url: str | None = None


class PredictionList(BaseModel):
    total: int
    items: list[PredictionOut]


class PredictionResponse(BaseModel):
    success: bool = True
    prediction: dict[str, float]
    detected_classes: list[str]
    model_version: str
    disclaimer: str
    prediction_id: int
    image_url: str
    created_at: datetime
