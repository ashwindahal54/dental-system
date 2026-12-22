"""Single-image multi-label inference shared by the API and web app."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from src.classification.dataset import _transforms
from src.classification.evaluate import _load
from src.data.split import CLASS_ORDER


def load_classifier(weights: str) -> tuple[torch.nn.Module, float]:
    return _load(weights, "cpu")


def predict_classification(model: torch.nn.Module, image: Image.Image, threshold: float = 0.5) -> dict[str, float]:
    cfg_transforms = _transforms(224, train=False)
    tensor = cfg_transforms(image=np.asarray(image.convert("RGB")))["image"].unsqueeze(0)
    with torch.no_grad():
        probs = torch.sigmoid(model(tensor))[0].cpu().numpy()
    return {name: float(np.clip(probs[i], 0, 1)) for i, name in enumerate(CLASS_ORDER)}
