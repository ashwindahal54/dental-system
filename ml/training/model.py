import torch
import torch.nn as nn
import torchvision.models as models
from config import NUM_CLASSES


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=dropout, inplace=True), nn.Linear(in_features, num_classes))
    return model


def save_checkpoint(path, model: nn.Module, metadata: dict) -> None:
    payload = {"model_state_dict": model.state_dict(), **metadata}
    torch.save(payload, path)


def load_checkpoint(path, model: nn.Module, device: torch.device) -> dict:
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    return payload
