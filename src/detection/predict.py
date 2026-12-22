"""Single-image detection inference shared by the API and web app."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

from src.data.split import CLASS_ORDER

PALETTE = ["#ffd92f", "#e41a1c", "#4daf4a", "#984ea3", "#377eb8"]


@dataclass
class DetectionBox:
    class_id: int
    label: str
    confidence: float
    xyxy: list[float]


def load_detector(weights: str) -> YOLO:
    return YOLO(weights)


def predict_image(
    model: YOLO,
    image: Image.Image,
    conf: float = 0.25,
    iou: float = 0.5,
    device: str = "cpu",
) -> tuple[list[DetectionBox], Image.Image]:
    """Return detections plus an annotated copy of the input image."""
    rgb = image.convert("RGB")
    results = model.predict(
        source=np.asarray(rgb),
        conf=conf,
        iou=iou,
        imgsz=640,
        device=device,
        verbose=False,
    )
    boxes: list[DetectionBox] = []
    annotated = rgb.copy()
    draw = ImageDraw.Draw(annotated)
    for result in results:
        for box in result.boxes:
            cid = int(box.cls.item())
            label = CLASS_ORDER[cid] if 0 <= cid < len(CLASS_ORDER) else str(cid)
            confidence = float(box.conf.item())
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            boxes.append(DetectionBox(cid, label, confidence, xyxy))
            color = PALETTE[cid % len(PALETTE)]
            draw.rectangle(xyxy, outline=color, width=3)
            draw.text((xyxy[0], max(0, xyxy[1] - 14)), f"{label} {confidence:.2f}", fill=color)
    return boxes, annotated
