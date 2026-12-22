"""Evaluate a multi-label classifier and save per-class metrics/plots."""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader

from src.classification.dataset import DentalClassificationDataset
from src.classification.metrics import compute_metrics
from src.data.split import CLASS_ORDER
from src.utils.common import load_config, repo_root


def _load(weights: str, device: str) -> tuple[torch.nn.Module, float]:
    ckpt = torch.load(weights, map_location=device, weights_only=False)
    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), float(ckpt["threshold"])


def _probabilities(model: torch.nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    probs, truths = [], []
    with torch.no_grad():
        for images, targets in loader:
            probs.append(torch.sigmoid(model(images.to(device))).cpu().numpy())
            truths.append(targets.numpy())
    return np.concatenate(truths), np.concatenate(probs)


def evaluate_classifier(weights: str, name: str, split: str) -> dict[str, object]:
    cfg = load_config()
    clf_cfg = load_config(repo_root() / "configs" / "classification.yaml")
    root = repo_root()
    device = str(clf_cfg["device"])
    model, threshold = _load(weights, device)
    loader = DataLoader(
        DentalClassificationDataset(split, imgsz=int(clf_cfg["imgsz"])),
        batch_size=int(clf_cfg["batch"]),
        shuffle=False,
        num_workers=0,
    )
    y_true, y_prob = _probabilities(model, loader, device)
    metrics = compute_metrics(y_true, y_prob, threshold)
    metrics["model"] = name
    metrics["split"] = split
    metrics["weights"] = weights
    report_dir = root / cfg["reports_dir"] / "classification"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{name}_{split}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(metrics["per_class"]).to_csv(report_dir / f"{name}_{split}_per_class.csv", index=False)

    fig, axes = plt.subplots(1, len(CLASS_ORDER), figsize=(17, 4))
    for ax, row in zip(axes, metrics["per_class"]):
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
        ax.set_xticks([0, 1], labels=["0", "1"])
        ax.set_yticks([0, 1], labels=["0", "1"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=9)
        ax.set_title(f"{row['class']}\nF1={row['f1']:.2f} AUC={row['auc']:.2f}", fontsize=9)
        ax.set_xlabel("pred")
        ax.set_ylabel("true")
    fig.suptitle(f"{name} — {split} (threshold={threshold})")
    fig.tight_layout()
    fig.savefig(report_dir / f"{name}_{split}_confusion_matrices.png", dpi=120)
    plt.close(fig)
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))
    print(pd.DataFrame(metrics["per_class"]).to_string(index=False))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    args = parser.parse_args()
    evaluate_classifier(args.weights, args.name, args.split)


if __name__ == "__main__":
    main()
