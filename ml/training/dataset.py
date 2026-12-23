import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from config import CLASS_NAMES
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def build_image_records(original_dir: Path) -> list[dict]:
    """Group class-folder copies by unique image filename to recover image-level multilabel ground truth."""
    grouped: dict[str, dict] = {}
    for class_name in CLASS_NAMES:
        class_dir = original_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for image_path in sorted(class_dir.glob("*.jpg")):
            key = image_path.name
            if key not in grouped:
                grouped[key] = {"filename": key, "path": str(image_path), "labels": set()}
            grouped[key]["labels"].add(class_name)

    records = []
    for key in sorted(grouped):
        item = grouped[key]
        labels = sorted(item["labels"])
        vector = [0.0] * len(CLASS_NAMES)
        for label in labels:
            vector[CLASS_TO_INDEX[label]] = 1.0
        records.append(
            {
                "filename": key,
                "path": item["path"],
                "labels": labels,
                "label_vector": vector,
            }
        )
    return records


def iterative_multilabel_split(records: list[dict], ratios: dict[str, float], seed: int) -> dict[str, list[dict]]:
    """Stratified multilabel split by unique image so copies of one image never cross splits."""
    rng = random.Random(seed)
    order = list(range(len(records)))
    rng.shuffle(order)
    order.sort(key=lambda i: (len(records[i]["labels"]), sum(CLASS_TO_INDEX[c] for c in records[i]["labels"])))

    split_names = ["train", "val", "test"]
    n = len(records)
    targets = {name: int(round(ratios[name] * n)) for name in split_names}
    targets["train"] = n - targets["val"] - targets["test"]

    class_totals = Counter(c for r in records for c in r["labels"])
    class_targets = {
        name: {c: class_totals[c] * ratios[name] for c in CLASS_NAMES} for name in split_names
    }

    splits: dict[str, list[dict]] = {name: [] for name in split_names}
    class_counts = {name: Counter() for name in split_names}

    for idx in order:
        record = records[idx]
        best_name = None
        best_score = -1e9
        for name in split_names:
            if len(splits[name]) >= targets[name]:
                continue
            score = 0.0
            for c in record["labels"]:
                target = class_targets[name][c]
                current = class_counts[name][c]
                deficit = (target - current) / max(target, 1.0)
                score += deficit * 10.0
                if current == 0 and target >= 1:
                    score += 1.0
            score += (targets[name] - len(splits[name])) / max(n, 1)
            score += rng.random() * 0.01
            if score > best_score:
                best_score = score
                best_name = name
        if best_name is None:
            best_name = max(split_names, key=lambda name: targets[name] - len(splits[name]))
        splits[best_name].append(record)
        for c in record["labels"]:
            class_counts[best_name][c] += 1

    for name in split_names:
        rng.shuffle(splits[name])

    all_names = [r["filename"] for part in splits.values() for r in part]
    if len(all_names) != len(set(all_names)):
        raise ValueError("Data leakage detected: duplicate image filename across splits")
    for c in CLASS_NAMES:
        if any(class_counts[name][c] == 0 for name in ("val", "test")):
            raise ValueError(f"Class {c} missing from validation or test split")

    return splits


def summarize_split(splits: dict[str, list[dict]]) -> dict:
    summary = {}
    for name, part in splits.items():
        class_counts = Counter(c for r in part for c in r["labels"])
        summary[name] = {
            "images": len(part),
            "class_counts": {c: class_counts[c] for c in CLASS_NAMES},
        }
    return summary


class DentalDataset(Dataset):
    def __init__(self, records: list[dict], transform):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record["path"]) as image:
            tensor = self.transform(image)
        label = np.asarray(record["label_vector"], dtype=np.float32)
        return tensor, label, record["filename"]


def compute_pos_weights(records: list[dict], power: float = 0.5, max_weight: float = 8.0) -> np.ndarray:
    counts = np.array([sum(r["label_vector"][i] for r in records) for i in range(len(CLASS_NAMES))], dtype=np.float64)
    negatives = np.array([len(records) - c for c in counts], dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    weights = np.power(negatives / counts, power)
    return np.clip(weights, 1.0, max_weight).astype(np.float32)


def compute_sample_weights(records: list[dict], power: float = 0.5) -> np.ndarray:
    labels = np.asarray([r["label_vector"] for r in records], dtype=np.float64)
    positives = np.maximum(labels.sum(axis=0), 1.0)
    inverse_freq = np.power(len(records) / positives, power)
    return (labels * inverse_freq).sum(axis=1) + 0.1


def make_weighted_sampler(records: list[dict], power: float = 0.5) -> WeightedRandomSampler:
    weights = compute_sample_weights(records, power=power)
    return WeightedRandomSampler(weights=weights.tolist(), num_samples=len(records), replacement=True)


def load_split_manifest(path: Path) -> dict[str, list[dict]]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
