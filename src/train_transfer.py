"""Transfer-learning classifier for the five dental classes.

This replaces the from-scratch CNN in ``train_cnn.py`` for the retraining
path. It expects the leakage-free split produced by
``src/prepare_clean_split.py`` (``dataset/clean_split`` by default).

Highlights
----------
* ImageNet-pretrained backbone (MobileNetV3Large / EfficientNetV2B0 /
  ResNet50 / ConvNeXtTiny) instead of random initialisation.
* Two-phase fine-tuning: train the head, then unfreeze the top of the
  backbone with a lower learning rate and cosine decay.
* Macro-F1 driven checkpointing and early stopping (better than accuracy
  for imbalanced medical classes).
* Test-time augmentation (original + horizontal flip).
* Saves the model, curves, confusion matrix, classification report and a
  JSON summary.

Usage
-----
    python src/train_transfer.py --epochs 40
    python src/train_transfer.py --backbone efficientnetv2b0 --batch-size 16
    python src/train_transfer.py --data-dir dataset/clean_split --tta-passes 2

CPU note: native Windows TensorFlow has no GPU. Training is slow, so the
default backbone is MobileNetV3Large. Use WSL2 or a GPU machine for larger
backbones and datasets.
"""

import argparse
import csv
import json
import math
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score

try:
    from config import (
        CLASSES,
        CLEAN_SPLIT_DIR,
        IMAGE_SIZE,
        LABELS_PATH,
        MODELS_DIR,
        RESULTS_DIR,
        SEED,
        TRANSFER_MODEL_PATH,
    )
except ModuleNotFoundError:
    from src.config import (
        CLASSES,
        CLEAN_SPLIT_DIR,
        IMAGE_SIZE,
        LABELS_PATH,
        MODELS_DIR,
        RESULTS_DIR,
        SEED,
        TRANSFER_MODEL_PATH,
    )


AUTOTUNE = tf.data.AUTOTUNE


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ---------------------------------------------------------------------------
# Custom pieces (serialisable so the saved model reloads cleanly)
# ---------------------------------------------------------------------------
@tf.keras.utils.register_keras_serializable(package="dental")
class BackbonePreprocess(tf.keras.layers.Layer):
    """Apply the preprocessing each ImageNet backbone expects.

    The layer is part of the model, so callers feed raw 0-255 RGB images.
    """

    def __init__(self, backbone, **kwargs):
        super().__init__(**kwargs)
        self.backbone = backbone

    def call(self, inputs):
        name = self.backbone.lower()

        if name.startswith("efficientnetv2"):
            return inputs

        if name.startswith("mobilenetv3"):
            return inputs / 127.5 - 1.0

        if name.startswith("resnet50"):
            bgr = tf.stack(
                [inputs[..., 2], inputs[..., 1], inputs[..., 0]],
                axis=-1,
            )
            mean = tf.constant([103.939, 116.779, 123.68], dtype=tf.float32)
            return bgr - mean

        return inputs / 255.0

    def get_config(self):
        config = super().get_config()
        config.update({"backbone": self.backbone})
        return config


@tf.keras.utils.register_keras_serializable(package="dental")
class SparseMacroF1(tf.keras.metrics.Metric):
    """Macro-F1 computed from sparse integer labels."""

    def __init__(self, num_classes, name="macro_f1", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.confusion = self.add_weight(
            name="confusion",
            shape=(num_classes, num_classes),
            initializer="zeros",
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.reshape(tf.cast(y_true, tf.int32), [-1])
        y_pred = tf.reshape(
            tf.cast(tf.argmax(y_pred, axis=-1), tf.int32),
            [-1],
        )
        matrix = tf.math.confusion_matrix(
            y_true,
            y_pred,
            num_classes=self.num_classes,
            dtype=tf.float32,
        )
        self.confusion.assign_add(matrix)

    def result(self):
        matrix = tf.cast(self.confusion, tf.float32)
        true_positive = tf.linalg.diag_part(matrix)
        false_positive = tf.reduce_sum(matrix, axis=0) - true_positive
        false_negative = tf.reduce_sum(matrix, axis=1) - true_positive

        precision = true_positive / (true_positive + false_positive + 1e-9)
        recall = true_positive / (true_positive + false_negative + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)

        return tf.reduce_mean(f1)

    def reset_state(self):
        self.confusion.assign(tf.zeros_like(self.confusion))

    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def count_images_per_class(folder):
    counts = {}

    for index, class_name in enumerate(CLASSES):
        class_folder = os.path.join(folder, class_name)

        if not os.path.isdir(class_folder):
            counts[index] = 0
            continue

        counts[index] = sum(
            1
            for name in os.listdir(class_folder)
            if os.path.isfile(os.path.join(class_folder, name))
        )

    return counts


def class_weights_from_counts(counts, max_weight=None):
    total = sum(counts.values())

    if total == 0:
        raise RuntimeError("Training split is empty")

    weights = {}

    for index, count in counts.items():
        if count == 0:
            weights[index] = 1.0
        elif max_weight is not None:
            weights[index] = min(
                total / (len(counts) * count),
                max_weight,
            )
        else:
            weights[index] = total / (len(counts) * count)

    return weights


def load_datasets(data_dir, batch_size, seed, cache):
    common = {
        "labels": "inferred",
        "label_mode": "int",
        "class_names": CLASSES,
        "image_size": IMAGE_SIZE,
        "batch_size": batch_size,
        "interpolation": "bilinear",
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "train"),
        shuffle=True,
        seed=seed,
        **common,
    )
    validation_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "validation"),
        shuffle=False,
        **common,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_dir, "test"),
        shuffle=False,
        **common,
    )

    if cache:
        train_ds = train_ds.cache()
        validation_ds = validation_ds.cache()
        test_ds = test_ds.cache()

    return (
        train_ds.prefetch(AUTOTUNE),
        validation_ds.prefetch(AUTOTUNE),
        test_ds.prefetch(AUTOTUNE),
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def create_backbone(name, image_size, use_pretrained):
    weights = "imagenet" if use_pretrained else None
    shape = (image_size[0], image_size[1], 3)
    key = name.lower()

    if key == "mobilenetv3large":
        return tf.keras.applications.MobileNetV3Large(
            include_top=False, weights=weights, input_shape=shape
        )

    if key == "efficientnetv2b0":
        return tf.keras.applications.EfficientNetV2B0(
            include_top=False, weights=weights, input_shape=shape
        )

    if key == "resnet50":
        return tf.keras.applications.ResNet50(
            include_top=False, weights=weights, input_shape=shape
        )

    if key == "convnexttiny":
        return tf.keras.applications.ConvNeXtTiny(
            include_top=False, weights=weights, input_shape=shape
        )

    raise ValueError(f"Unsupported backbone: {name}")


def build_model(backbone_name, image_size, learning_rate, dropout):
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomTranslation(0.05, 0.05),
            tf.keras.layers.RandomContrast(0.10),
            tf.keras.layers.RandomBrightness(0.10),
        ],
        name="augmentation",
    )

    backbone = create_backbone(
        backbone_name,
        image_size,
        use_pretrained=True,
    )
    backbone.trainable = False

    inputs = tf.keras.Input(
        shape=(image_size[0], image_size[1], 3),
        name="image",
    )

    x = augmentation(inputs)
    x = BackbonePreprocess(backbone_name, name="backbone_preprocess")(x)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="pool")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(
        len(CLASSES),
        activation="softmax",
        name="class_probabilities",
    )(x)

    model = tf.keras.Model(inputs, outputs, name="dental_transfer")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            label_smoothing=0.1
        ),
        metrics=["accuracy", SparseMacroF1(len(CLASSES))],
    )

    return model, backbone


def unfreeze_top(backbone, fraction):
    """Unfreeze the top fraction of the backbone, keeping BatchNorm frozen."""
    backbone.trainable = True

    layers = backbone.layers
    cutoff = int(len(layers) * (1.0 - fraction))

    for index, layer in enumerate(layers):
        layer.trainable = index >= cutoff

    def freeze_batch_norm(layer):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

        for child in getattr(layer, "layers", []):
            freeze_batch_norm(child)

    freeze_batch_norm(backbone)

    return cutoff


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
def make_callbacks(model_path, log_path, patience):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            model_path,
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=patience,
            min_delta=1e-4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=max(2, patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(log_path),
        tf.keras.callbacks.TerminateOnNaN(),
    ]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def gather_dataset(dataset):
    images = []
    labels = []

    for batch_images, batch_labels in dataset:
        images.append(batch_images.numpy())
        labels.append(batch_labels.numpy())

    return np.concatenate(images), np.concatenate(labels)


def predict_with_tta(model, images, passes):
    probabilities = model.predict(images, verbose=0)

    if passes >= 2:
        probabilities = probabilities + model.predict(
            images[:, ::-1], verbose=0
        )
        probabilities = probabilities / passes

    return probabilities


def plot_history(histories, output_path):
    accuracy = []
    val_accuracy = []
    loss = []
    val_loss = []

    for history in histories:
        accuracy.extend(history.history.get("accuracy", []))
        val_accuracy.extend(history.history.get("val_accuracy", []))
        loss.extend(history.history.get("loss", []))
        val_loss.extend(history.history.get("val_loss", []))

    epochs = range(1, len(accuracy) + 1)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, accuracy, label="Train")
    axes[0].plot(epochs, val_accuracy, label="Validation")
    axes[0].set_title("Model accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs, loss, label="Train")
    axes[1].plot(epochs, val_loss, label="Validation")
    axes[1].set_title("Model loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_confusion_matrix(matrix, output_path):
    figure, axis = plt.subplots(figsize=(7, 6))

    image = axis.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
    figure.colorbar(image, ax=axis)

    axis.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix - Test Set",
    )

    plt.setp(
        axis.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    threshold = matrix.max() / 2.0 if matrix.size else 0

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune an ImageNet backbone on the dental classes."
        )
    )
    parser.add_argument(
        "--data-dir",
        default=CLEAN_SPLIT_DIR,
        help=f"Split folder with train/validation/test. Default {CLEAN_SPLIT_DIR}",
    )
    parser.add_argument(
        "--backbone",
        default="mobilenetv3large",
        choices=[
            "mobilenetv3large",
            "efficientnetv2b0",
            "resnet50",
            "convnexttiny",
        ],
        help="ImageNet backbone, default mobilenetv3large",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Total fine-tuning epochs across both phases, default 40",
    )
    parser.add_argument(
        "--head-epochs",
        type=int,
        default=5,
        help="Frozen-backbone warm-up epochs, default 5",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size, default 32",
    )
    parser.add_argument(
        "--lr-head",
        type=float,
        default=1e-3,
        help="Learning rate for the frozen warm-up, default 0.001",
    )
    parser.add_argument(
        "--lr-finetune",
        type=float,
        default=1e-4,
        help="Learning rate for fine-tuning, default 0.0001",
    )
    parser.add_argument(
        "--unfreeze-fraction",
        type=float,
        default=0.4,
        help="Top fraction of backbone layers to unfreeze, default 0.4",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay during fine-tuning, default 0.0001",
    )
    parser.add_argument(
        "--max-class-weight",
        type=float,
        default=3.0,
        help="Cap on per-class loss weights to stabilise training, default 3.0",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.25,
        help="Dropout before the classifier, default 0.25",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=7,
        help="Early-stopping patience on val macro-F1, default 7",
    )
    parser.add_argument(
        "--tta-passes",
        type=int,
        default=2,
        help="Test-time augmentation passes (1 or 2), default 2",
    )
    parser.add_argument(
        "--model-path",
        default=TRANSFER_MODEL_PATH,
        help=f"Output model path, default {TRANSFER_MODEL_PATH}",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Cache datasets in RAM (faster, uses more memory)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed, default {SEED}",
    )

    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("epochs must be at least 1")

    if args.batch_size < 1:
        raise ValueError("batch-size must be at least 1")

    if not 0 < args.unfreeze_fraction <= 1:
        raise ValueError("unfreeze-fraction must be in (0, 1]")

    if args.max_class_weight <= 0:
        raise ValueError("max-class-weight must be greater than zero")

    set_seeds(args.seed)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 64)
    print("DENTAL TRANSFER-LEARNING TRAINING")
    print("=" * 64)

    train_counts = count_images_per_class(
        os.path.join(args.data_dir, "train")
    )

    empty_classes = [
        CLASSES[index] for index, count in train_counts.items() if count == 0
    ]

    if empty_classes:
        raise RuntimeError(
            "Training split has no images for: "
            + ", ".join(empty_classes)
            + ". Build the split with src/prepare_clean_split.py and make "
            "sure every class has usable images."
        )

    for index, class_name in enumerate(CLASSES):
        print(f"{class_name}: train={train_counts[index]}")

    class_weights = class_weights_from_counts(
        train_counts,
        max_weight=args.max_class_weight,
    )
    print("\nClass weights:")
    for index, weight in class_weights.items():
        print(f"  {CLASSES[index]}: {weight:.4f}")

    train_ds, validation_ds, test_ds = load_datasets(
        args.data_dir,
        args.batch_size,
        args.seed,
        args.cache,
    )

    model, backbone = build_model(
        args.backbone,
        IMAGE_SIZE,
        args.lr_head,
        args.dropout,
    )
    model.summary()

    head_epochs = min(max(0, args.head_epochs), args.epochs - 1)
    finetune_epochs = args.epochs - head_epochs

    histories = []

    if head_epochs > 0:
        print("\n" + "-" * 64)
        print(f"PHASE 1: frozen backbone, {head_epochs} epoch(s)")
        print("-" * 64)

        started = time.time()

        history = model.fit(
            train_ds,
            validation_data=validation_ds,
            epochs=head_epochs,
            class_weight=class_weights,
            callbacks=make_callbacks(
                args.model_path,
                os.path.join(RESULTS_DIR, "training_log_transfer_phase1.csv"),
                args.patience,
            ),
            verbose=1,
        )

        histories.append(history)
        print(f"Phase 1 finished in {time.time() - started:.1f}s")

    print("\n" + "-" * 64)
    print(f"PHASE 2: unfreezing top {args.unfreeze_fraction:.0%} of backbone")
    print("-" * 64)

    cutoff = unfreeze_top(backbone, args.unfreeze_fraction)
    print(f"First trainable backbone layer index: {cutoff}")

    steps_per_epoch = math.ceil(
        sum(train_counts.values()) / args.batch_size
    )
    decay_steps = max(1, steps_per_epoch * finetune_epochs)

    schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.lr_finetune,
        decay_steps=decay_steps,
        alpha=0.05,
    )

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=schedule,
            weight_decay=args.weight_decay,
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            label_smoothing=0.1
        ),
        metrics=["accuracy", SparseMacroF1(len(CLASSES))],
    )

    started = time.time()

    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=finetune_epochs,
        class_weight=class_weights,
        callbacks=make_callbacks(
            args.model_path,
            os.path.join(RESULTS_DIR, "training_log_transfer_phase2.csv"),
            args.patience,
        ),
        verbose=1,
    )

    histories.append(history)
    print(f"Phase 2 finished in {time.time() - started:.1f}s")

    plot_history(
        histories,
        os.path.join(RESULTS_DIR, "training_history_transfer.png"),
    )

    best_model = tf.keras.models.load_model(
        args.model_path,
        compile=False,
    )

    test_images, test_labels = gather_dataset(test_ds)
    probabilities = predict_with_tta(
        best_model,
        test_images,
        max(1, args.tta_passes),
    )
    predicted_labels = np.argmax(probabilities, axis=1)

    accuracy = float(
        np.mean(predicted_labels == test_labels)
    )
    macro_f1 = float(
        f1_score(
            test_labels,
            predicted_labels,
            average="macro",
            zero_division=0,
        )
    )

    report = classification_report(
        test_labels,
        predicted_labels,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0,
    )

    report_file = os.path.join(
        RESULTS_DIR,
        "test_report_transfer.txt",
    )

    with open(report_file, "w", encoding="utf-8") as handle:
        handle.write("FINAL TEST REPORT (TRANSFER LEARNING)\n")
        handle.write("=" * 60 + "\n\n")
        handle.write(f"Backbone: {args.backbone}\n")
        handle.write(f"Test accuracy: {accuracy:.4f}\n")
        handle.write(f"Test macro-F1: {macro_f1:.4f}\n\n")
        handle.write(report)

    matrix = confusion_matrix(
        test_labels,
        predicted_labels,
        labels=list(range(len(CLASSES))),
    )

    matrix_file = os.path.join(
        RESULTS_DIR,
        "confusion_matrix_transfer.csv",
    )

    with open(matrix_file, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_label"] + CLASSES)

        for class_name, row in zip(CLASSES, matrix):
            writer.writerow([class_name] + row.tolist())

    plot_confusion_matrix(
        matrix,
        os.path.join(RESULTS_DIR, "confusion_matrix_transfer.png"),
    )

    with open(LABELS_PATH, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "classes": CLASSES,
                "image_size": list(IMAGE_SIZE),
                "model_path": args.model_path,
                "backbone": args.backbone,
                "input_scale": "0-255",
                "note": (
                    "The model contains its own backbone preprocessing; "
                    "feed raw 0-255 RGB images."
                ),
            },
            handle,
            indent=2,
        )

    summary = {
        "backbone": args.backbone,
        "epochs_requested": args.epochs,
        "head_epochs": head_epochs,
        "finetune_epochs": finetune_epochs,
        "batch_size": args.batch_size,
        "lr_head": args.lr_head,
        "lr_finetune": args.lr_finetune,
        "unfreeze_fraction": args.unfreeze_fraction,
        "weight_decay": args.weight_decay,
        "max_class_weight": args.max_class_weight,
        "label_smoothing": 0.1,
        "tta_passes": max(1, args.tta_passes),
        "seed": args.seed,
        "train_counts": {
            CLASSES[index]: count for index, count in train_counts.items()
        },
        "class_weights": {
            CLASSES[index]: round(weight, 6)
            for index, weight in class_weights.items()
        },
        "test_accuracy": accuracy,
        "test_macro_f1": macro_f1,
        "model_path": args.model_path,
    }

    summary_file = os.path.join(
        RESULTS_DIR,
        "training_summary_transfer.json",
    )

    with open(summary_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\n" + "=" * 64)
    print("FINAL TEST RESULTS")
    print("-" * 64)
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test macro-F1: {macro_f1:.4f}")
    print("-" * 64)
    print(report)
    print("Saved model:   ", args.model_path)
    print("Saved report:  ", report_file)
    print("=" * 64)


if __name__ == "__main__":
    main()
