import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, hamming_loss
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from augmentation import get_eval_transforms, get_train_transforms
from evaluate import (
    compute_metrics,
    predict_probs,
    save_confusion_matrix,
    save_json,
    tune_thresholds,
)
from model import build_model, load_checkpoint, save_checkpoint

from dataset import (
    DentalDataset,
    build_image_records,
    compute_pos_weights,
    iterative_multilabel_split,
    make_weighted_sampler,
    summarize_split,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loss(pos_weights: np.ndarray) -> torch.nn.Module:
    weight = torch.as_tensor(pos_weights, dtype=torch.float32)
    try:
        return torch.nn.BCEWithLogitsLoss(pos_weight=weight, label_smoothing=config.LABEL_SMOOTHING)
    except TypeError:
        return torch.nn.BCEWithLogitsLoss(pos_weight=weight)


def freeze_batch_norm(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
            for param in module.parameters():
                param.requires_grad_(False)


def set_backbone_trainable(model: torch.nn.Module, trainable: bool) -> None:
    for name, param in model.named_parameters():
        if name.startswith("classifier"):
            param.requires_grad_(True)
        else:
            param.requires_grad_(trainable and not name.endswith("bn.weight") and not name.endswith("bn.bias"))


def train_one_epoch(model, loader, criterion, optimizer, device, mixup_alpha: float = 0.0) -> float:
    model.train()
    total_loss = 0.0
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if mixup_alpha > 0 and random.random() < 0.5:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            permutation = torch.randperm(images.size(0), device=device)
            images = lam * images + (1.0 - lam) * images[permutation]
            labels = lam * labels + (1.0 - lam) * labels[permutation]
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        freeze_batch_norm(model)
        total_loss += loss.item() * images.size(0)
    return total_loss / max(len(loader.dataset), 1)


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device) -> tuple[float, float, float, list[float]]:
    probs, labels, _, logits = predict_probs(model, loader, device, return_logits=True)
    loss = criterion(torch.from_numpy(logits), torch.from_numpy(labels)).item()
    thresholds = tune_thresholds(probs, labels)
    preds = (probs >= np.asarray(thresholds)).astype(int)
    macro_f1 = float(f1_score(labels.astype(int), preds, average="macro", zero_division=0))
    hamming = float(hamming_loss(labels.astype(int), preds))
    return loss, macro_f1, hamming, thresholds


def parse_args():
    parser = argparse.ArgumentParser(description="Train the EfficientNet-B0 multilabel dental CNN")
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--epochs", type=int, default=config.MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE)
    parser.add_argument("--freeze-epochs", type=int, default=config.FREEZE_BACKBONE_EPOCHS)
    parser.add_argument("--head-lr", type=float, default=config.HEAD_LR)
    parser.add_argument("--backbone-lr", type=float, default=config.BACKBONE_LR)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=config.DROPOUT)
    parser.add_argument("--pos-power", type=float, default=config.POS_WEIGHT_POWER)
    parser.add_argument("--sampler-power", type=float, default=config.SAMPLER_POWER)
    parser.add_argument("--label-smoothing", type=float, default=config.LABEL_SMOOTHING)
    parser.add_argument("--crop-scale", type=float, nargs=2, default=list(config.CROP_SCALE))
    parser.add_argument("--rotation", type=float, default=config.ROTATION_DEGREES)
    parser.add_argument("--jitter", type=float, default=config.COLOR_JITTER)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--mixup-alpha", type=float, default=config.MIXUP_ALPHA)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--no-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config.IMAGE_SIZE = args.image_size
    config.MAX_EPOCHS = args.epochs
    config.EARLY_STOPPING_PATIENCE = args.patience
    config.FREEZE_BACKBONE_EPOCHS = args.freeze_epochs
    config.HEAD_LR = args.head_lr
    config.BACKBONE_LR = args.backbone_lr
    config.WEIGHT_DECAY = args.weight_decay
    config.DROPOUT = args.dropout
    config.POS_WEIGHT_POWER = args.pos_power
    config.SAMPLER_POWER = args.sampler_power
    config.LABEL_SMOOTHING = args.label_smoothing
    config.CROP_SCALE = tuple(args.crop_scale)
    config.ROTATION_DEGREES = args.rotation
    config.COLOR_JITTER = args.jitter
    config.SEED = args.seed
    config.MIXUP_ALPHA = args.mixup_alpha

    suffix = f"_{args.tag}" if args.tag else ""
    config.CHECKPOINT_PATH = config.WEIGHTS_DIR / f"dental_cnn_best{suffix}.pth"
    config.ensure_dirs()
    set_seed(config.SEED)
    torch.set_num_threads(min(os.cpu_count() or 4, 14))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Config:", json.dumps(vars(args)), flush=True)
    print(f"Using device: {device}", flush=True)

    records = build_image_records(config.DATASET_ROOT)
    splits = iterative_multilabel_split(records, config.SPLIT_RATIOS, config.SEED)
    split_summary = summarize_split(splits)
    save_json(split_summary, config.RESULTS_DIR / f"split_summary{suffix}.json")
    print("Split summary:", json.dumps(split_summary, indent=2), flush=True)

    train_records = splits["train"]
    val_records = splits["val"]
    test_records = splits["test"]

    train_transform = get_train_transforms(config.IMAGE_SIZE, config.NORMALIZE_MEAN, config.NORMALIZE_STD)
    eval_transform = get_eval_transforms(config.IMAGE_SIZE, config.NORMALIZE_MEAN, config.NORMALIZE_STD)

    train_dataset = DentalDataset(train_records, train_transform)
    val_dataset = DentalDataset(val_records, eval_transform)
    test_dataset = DentalDataset(test_records, eval_transform)

    sampler = make_weighted_sampler(train_records, power=config.SAMPLER_POWER)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        sampler=sampler,
        num_workers=config.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    model = build_model(config.NUM_CLASSES, pretrained=True, dropout=config.DROPOUT).to(device)
    pos_weights = compute_pos_weights(train_records, config.POS_WEIGHT_POWER, config.MAX_POS_WEIGHT)
    criterion = make_loss(pos_weights)
    print("POS weights:", dict(zip(config.CLASS_NAMES, np.round(pos_weights, 3).tolist())), flush=True)

    backbone_params = [p for name, p in model.named_parameters() if not name.startswith("classifier")]
    head_params = [p for name, p in model.named_parameters() if name.startswith("classifier")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": config.BACKBONE_LR},
            {"params": head_params, "lr": config.HEAD_LR},
        ],
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-6
    )

    history = []
    best_score = -1.0
    best_hamming = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, config.MAX_EPOCHS + 1):
        start = time.time()
        trainable = epoch > config.FREEZE_BACKBONE_EPOCHS
        set_backbone_trainable(model, trainable)
        freeze_batch_norm(model)
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, mixup_alpha=config.MIXUP_ALPHA)
        val_loss, val_macro_f1, val_hamming, thresholds = validate_one_epoch(model, val_loader, criterion, device)
        if trainable:
            scheduler.step(val_macro_f1)
        elapsed = time.time() - start

        history.append(
            {
                "epoch": epoch,
                "backbone_frozen": not trainable,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_f1": round(val_macro_f1, 5),
                "val_hamming_loss": round(val_hamming, 5),
                "thresholds": thresholds,
                "lr_backbone": optimizer.param_groups[0]["lr"],
                "lr_head": optimizer.param_groups[1]["lr"],
            }
        )
        print(
            f"Epoch {epoch:02d}/{config.MAX_EPOCHS} | train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_macro_f1={val_macro_f1:.4f} "
            f"val_hamming={val_hamming:.4f} | {elapsed:.1f}s",
            flush=True,
        )

        improved = val_macro_f1 > best_score + 1e-4 or (
            abs(val_macro_f1 - best_score) <= 1e-4 and val_hamming < best_hamming
        )
        if improved:
            best_score = val_macro_f1
            best_hamming = val_hamming
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                config.CHECKPOINT_PATH,
                model,
                {
                    "epoch": epoch,
                    "val_macro_f1": val_macro_f1,
                    "val_loss": val_loss,
                    "class_names": config.CLASS_NAMES,
                    "model_version": config.MODEL_VERSION,
                    "architecture": "efficientnet_b0",
                    "image_size": config.IMAGE_SIZE,
                    "normalize_mean": config.NORMALIZE_MEAN,
                    "normalize_std": config.NORMALIZE_STD,
                    "task": "multilabel",
                    "dropout": config.DROPOUT,
                    "thresholds": thresholds,
                },
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch})", flush=True)
                break

    payload = load_checkpoint(config.CHECKPOINT_PATH, model, device)
    thresholds = payload["thresholds"]
    val_probs, val_labels, _ = predict_probs(model, val_loader, device)
    val_metrics = compute_metrics(val_probs, val_labels, thresholds, config.CLASS_NAMES)

    save_json(
        {
            "config": vars(args),
            "split_summary": split_summary,
            "pos_weights": dict(zip(config.CLASS_NAMES, pos_weights.tolist())),
            "best_epoch": best_epoch,
            "thresholds": dict(zip(config.CLASS_NAMES, thresholds)),
            "epochs": history,
        },
        config.RESULTS_DIR / f"training_history{suffix}.json",
    )
    report = {
        "model_version": config.MODEL_VERSION,
        "architecture": "efficientnet_b0",
        "task": "multilabel",
        "thresholds": dict(zip(config.CLASS_NAMES, thresholds)),
        "validation": val_metrics,
    }
    save_json(report, config.RESULTS_DIR / f"classification_report{suffix}.json")

    print(f"\nBest epoch: {best_epoch} | thresholds={dict(zip(config.CLASS_NAMES, thresholds))}", flush=True)
    print("\n=== Validation ===", flush=True)
    print(json.dumps({k: v for k, v in val_metrics.items() if k != "multilabel_confusion_matrix"}, indent=2), flush=True)

    if not args.no_test:
        test_probs, test_labels, _ = predict_probs(model, test_loader, device)
        test_metrics = compute_metrics(test_probs, test_labels, thresholds, config.CLASS_NAMES)
        report["test"] = test_metrics
        save_json(report, config.RESULTS_DIR / f"classification_report{suffix}.json")
        save_confusion_matrix(test_metrics, config.CLASS_NAMES, config.RESULTS_DIR / f"confusion_matrix{suffix}.png")
        print("\n=== Test ===", flush=True)
        print(json.dumps({k: v for k, v in test_metrics.items() if k != "multilabel_confusion_matrix"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
