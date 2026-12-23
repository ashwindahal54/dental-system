import io

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def load_preprocessing_config(metadata: dict) -> transforms.Compose:
    image_size = int(metadata.get("image_size", 224))
    mean = metadata.get("normalize_mean", DEFAULT_MEAN)
    std = metadata.get("normalize_std", DEFAULT_STD)
    return transforms.Compose(
        [
            transforms.Lambda(lambda im: im.convert("RGB")),
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def preprocess_image(content: bytes, transform: transforms.Compose) -> torch.Tensor:
    try:
        with Image.open(io.BytesIO(content)) as image:
            tensor = transform(image)
    except Exception as exc:
        raise ValueError(f"Failed to preprocess image: {exc}") from exc
    return tensor.unsqueeze(0)


def preprocess_array(array: np.ndarray, transform: transforms.Compose) -> torch.Tensor:
    with Image.fromarray(array) as image:
        return transform(image).unsqueeze(0)
