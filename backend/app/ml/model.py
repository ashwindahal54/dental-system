import torch
import torch.nn as nn
import torchvision.models as models

from app.core.config import settings
from app.ml.preprocessing import load_preprocessing_config

DEFAULT_CLASSES = [
    "Caries",
    "Fractured_Teeth",
    "Healthy_Teeth",
    "Impacted_Teeth",
    "Infection",
]


def build_model(num_classes: int, dropout: float = 0.3) -> nn.Module:
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=dropout, inplace=True), nn.Linear(in_features, num_classes))
    return model


def load_trained_model() -> tuple[nn.Module, dict]:
    checkpoint_path = settings.ml_checkpoint_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Trained model checkpoint not found at {checkpoint_path}")

    device = torch.device(settings.device)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = payload.get("class_names", DEFAULT_CLASSES)
    dropout = payload.get("dropout", 0.3)
    model = build_model(len(class_names), dropout=dropout)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()

    metadata = {
        "class_names": class_names,
        "thresholds": payload.get("thresholds", [0.5] * len(class_names)),
        "model_version": payload.get("model_version", settings.model_version),
        "architecture": payload.get("architecture", "efficientnet_b0"),
        "transform": load_preprocessing_config(payload),
        "device": device,
    }
    return model, metadata
