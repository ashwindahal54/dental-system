"""Multi-label OPG dataset built from the leakage-free group manifests."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

from src.data.split import CLASS_ORDER
from src.utils.common import load_config, repo_root


def _transforms(imgsz: int, train: bool) -> A.Compose:
    ops: list[A.BasicTransform] = [A.Resize(imgsz, imgsz)]
    if train:
        ops += [
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=5, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        ]
    ops += [A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()]
    return A.Compose(ops)


class DentalClassificationDataset(Dataset):
    def __init__(self, split: str, imgsz: int = 224, train: bool = False) -> None:
        clf_cfg = load_config(repo_root() / "configs" / "classification.yaml")
        root = repo_root()
        rows = pd.read_csv(root / clf_cfg["data_csv"])
        groups = pd.read_csv(root / clf_cfg["groups_csv"]).set_index("group_id")
        label_cols = [f"label_{name.replace(' ', '_')}" for name in CLASS_ORDER]
        self.samples: list[tuple[Path, np.ndarray]] = []
        for row in rows[rows["split"] == split].itertuples(index=False):
            labels = groups.loc[row.group_id, label_cols].to_numpy(dtype=np.float32)
            self.samples.append((root / clf_cfg["image_root"] / row.image_path, labels))
        self.transform = _transforms(imgsz, train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[object, np.ndarray]:
        path, labels = self.samples[index]
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        tensor = self.transform(image=rgb)["image"]
        return tensor, labels
