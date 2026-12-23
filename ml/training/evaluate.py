import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    hamming_loss,
    multilabel_confusion_matrix,
    precision_score,
    recall_score,
)


@torch.no_grad()
def predict_probs(model: torch.nn.Module, loader, device: torch.device, return_logits: bool = False):
    model.eval()
    all_probs = []
    all_logits = []
    all_labels = []
    all_names = []
    for images, labels, names in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        if return_logits:
            all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.numpy())
        all_names.extend(names)
    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    if return_logits:
        return probs, labels, all_names, np.concatenate(all_logits, axis=0)
    return probs, labels, all_names


def tune_thresholds(probs: np.ndarray, labels: np.ndarray, min_f1: float = 0.0) -> list[float]:
    grid = np.linspace(0.05, 0.95, 91)
    thresholds = []
    for idx in range(probs.shape[1]):
        best_f1 = -1.0
        best_threshold = 0.5
        for threshold in grid:
            pred = (probs[:, idx] >= threshold).astype(int)
            score = f1_score(labels[:, idx], pred, zero_division=0)
            if score > best_f1 + 1e-9:
                best_f1 = score
                best_threshold = float(threshold)
        thresholds.append(round(best_threshold, 2) if best_f1 >= min_f1 else 0.5)
    return thresholds


def compute_metrics(probs: np.ndarray, labels: np.ndarray, thresholds: list[float], class_names: list[str]) -> dict:
    preds = (probs >= np.asarray(thresholds, dtype=np.float64)).astype(int)
    labels = labels.astype(int)

    per_class = {}
    for idx, name in enumerate(class_names):
        tn, fp, fn, tp = confusion_matrix(labels[:, idx], preds[:, idx], labels=[0, 1]).ravel()
        per_class[name] = {
            "precision": round(float(precision_score(labels[:, idx], preds[:, idx], zero_division=0)), 4),
            "recall": round(float(recall_score(labels[:, idx], preds[:, idx], zero_division=0)), 4),
            "f1": round(float(f1_score(labels[:, idx], preds[:, idx], zero_division=0)), 4),
            "average_precision": round(float(average_precision_score(labels[:, idx], probs[:, idx])), 4),
            "support": int(labels[:, idx].sum()),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "threshold": float(thresholds[idx]),
        }

    report = {
        "samples": int(labels.shape[0]),
        "exact_match_ratio": round(float(accuracy_score(labels, preds)), 4),
        "hamming_loss": round(float(hamming_loss(labels, preds)), 4),
        "micro_f1": round(float(f1_score(labels, preds, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(labels, preds, average="weighted", zero_division=0)), 4),
        "micro_precision": round(float(precision_score(labels, preds, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(labels, preds, average="micro", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(labels, preds, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(labels, preds, average="macro", zero_division=0)), 4),
        "classification_report_text": classification_report(
            labels, preds, target_names=class_names, zero_division=0
        ),
        "per_class": per_class,
        "multilabel_confusion_matrix": multilabel_confusion_matrix(labels, preds).tolist(),
    }
    return report


def save_confusion_matrix(report: dict, class_names: list[str], output_path: Path) -> None:
    per_class = report["per_class"]
    cells = np.array(
        [[per_class[name]["tn"], per_class[name]["fp"], per_class[name]["fn"], per_class[name]["tp"]]
         for name in class_names],
        dtype=int,
    )
    labels = ["TN", "FP", "FN", "TP"]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    image = ax.imshow(cells, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels([name.replace("_", " ") for name in class_names])
    ax.set_xlabel("Prediction outcome")
    ax.set_title("Per-Class Multilabel Confusion Matrix")
    for row in range(cells.shape[0]):
        for col in range(cells.shape[1]):
            ax.text(col, row, str(cells[row, col]), ha="center", va="center", color="black", fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
