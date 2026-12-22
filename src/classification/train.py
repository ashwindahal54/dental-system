"""Multi-label CNN/ViT training with positive-class reweighting (Phase 4)."""

from __future__ import annotations

import argparse
import json

import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.classification.dataset import DentalClassificationDataset
from src.classification.metrics import compute_metrics
from src.data.split import CLASS_ORDER
from src.utils.common import ensure_dir, load_config, repo_root, set_seed


def _loaders(imgsz: int, batch: int) -> tuple[DataLoader, DataLoader, np.ndarray]:
    train_ds = DentalClassificationDataset("train", imgsz=imgsz, train=True)
    val_ds = DentalClassificationDataset("val", imgsz=imgsz, train=False)
    labels = np.stack([sample[1] for sample in train_ds.samples])
    return (
        DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=0),
        labels,
    )


def _predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, truths = [], []
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
            truths.append(targets.numpy())
    return np.concatenate(truths), np.concatenate(probs)


def train_classifier(model_name: str, name: str, epochs: int, batch: int, lr: float) -> dict[str, object]:
    cfg = load_config()
    clf_cfg = load_config(repo_root() / "configs" / "classification.yaml")
    set_seed(int(cfg["seed"]))
    root = repo_root()
    device = str(clf_cfg["device"])
    imgsz = int(clf_cfg["imgsz"])
    threshold = float(clf_cfg["threshold"])
    patience = int(clf_cfg["patience"])

    train_loader, val_loader, train_labels = _loaders(imgsz, batch)
    positives = train_labels.sum(axis=0)
    negatives = len(train_labels) - positives
    pos_weight = torch.tensor(
        np.clip(negatives / np.maximum(positives, 1), 1, float(clf_cfg["max_pos_weight"])),
        dtype=torch.float32,
        device=device,
    )

    model = timm.create_model(model_name, pretrained=True, num_classes=len(CLASS_ORDER)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(clf_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    out_dir = ensure_dir(root / clf_cfg["project"] / name)
    report_dir = ensure_dir(root / cfg["reports_dir"] / "classification")
    history: list[dict[str, object]] = []
    best_f1, best_epoch, stale = -1.0, -1, 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(images)
        scheduler.step()
        y_true, y_prob = _predict(model, val_loader, device)
        val_metrics = compute_metrics(y_true, y_prob, threshold)
        record = {"epoch": epoch, "train_loss": running / len(train_loader.dataset), "val": val_metrics}
        history.append(record)
        print(f"epoch {epoch:02d} loss={record['train_loss']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f} val_auc={val_metrics['mean_auc']:.4f}")
        score = float(val_metrics["macro_f1"])
        if score > best_f1:
            best_f1, best_epoch, stale = score, epoch, 0
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": model.state_dict(),
                    "threshold": threshold,
                    "classes": CLASS_ORDER,
                    "pos_weight": pos_weight.cpu().numpy(),
                },
                out_dir / "best.pt",
            )
        else:
            stale += 1
            if stale >= patience:
                print(f"early stop at epoch {epoch} (best {best_epoch})")
                break

    summary = {
        "model_name": model_name,
        "name": name,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "epochs_run": len(history),
        "pos_weight": pos_weight.cpu().tolist(),
        "history": history,
    }
    (report_dir / f"{name}_train.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"best_epoch": best_epoch, "best_val_macro_f1": best_f1}, indent=2))
    return summary


def main() -> None:
    clf_cfg = load_config(repo_root() / "configs" / "classification.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--name", default="resnet50")
    parser.add_argument("--epochs", type=int, default=int(clf_cfg["epochs"]))
    parser.add_argument("--batch", type=int, default=int(clf_cfg["batch"]))
    parser.add_argument("--lr", type=float, default=float(clf_cfg["lr"]))
    args = parser.parse_args()
    train_classifier(args.model, args.name, args.epochs, args.batch, args.lr)


if __name__ == "__main__":
    main()
