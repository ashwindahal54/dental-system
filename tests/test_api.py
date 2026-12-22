import io
from typing import ClassVar

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from api.main import DISCLAIMER, app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["disclaimer"] == DISCLAIMER


def test_rejects_non_image() -> None:
    response = client.post("/predict", files={"file": ("note.txt", b"hello", "text/plain")})
    assert response.status_code == 400
    assert "unsupported image type" in response.json()["detail"]


def test_rejects_corrupt_image() -> None:
    response = client.post("/predict", files={"file": ("bad.jpg", b"not-a-jpeg", "image/jpeg")})
    assert response.status_code == 400
    assert response.json()["detail"] == "invalid image"


def test_rejects_oversized_upload() -> None:
    response = client.post("/predict", files={"file": ("big.png", b"x" * (11 * 1024 * 1024), "image/png")})
    assert response.status_code == 413


def test_predict_response_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeBox:
        cls = torch.tensor([0])
        conf = torch.tensor([0.9])
        xyxy = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    class FakeResult:
        boxes: ClassVar[list[FakeBox]] = [FakeBox()]

    class FakeDetector:
        def predict(self, **_: object) -> list[FakeResult]:
            return [FakeResult()]

    def fake_classifier() -> tuple[object, float]:
        return object(), 0.5

    def fake_probabilities(_model: object, _image: object, _threshold: float) -> dict[str, float]:
        return {
            "Healthy Teeth": 0.9,
            "Caries": 0.1,
            "Impacted Teeth": 0.0,
            "Infection": 0.0,
            "Fractured Teeth": 0.0,
        }

    monkeypatch.setattr("api.main.get_detector", FakeDetector)
    monkeypatch.setattr("api.main.get_classifier", fake_classifier)
    monkeypatch.setattr("api.main.predict_classification", fake_probabilities)
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
    response = client.post(
        "/predict",
        files={"file": ("tiny.png", buffer.getvalue(), "image/png")},
        params={"annotated": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_classes"] == ["Healthy Teeth"]
    assert body["detections"][0]["label"] == "Healthy Teeth"
    assert body["image_size"] == [8, 8]
    assert body["annotated_image"]
    assert body["disclaimer"] == DISCLAIMER
