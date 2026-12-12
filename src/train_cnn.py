"""Train and evaluate a CNN classifier for the five dental classes."""

import argparse
import csv
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

try:
    from config import (
        CLASSES,
        IMAGE_SIZE,
        LABELS_PATH,
        MODEL_PATH,
        MODELS_DIR,
        RESULTS_DIR,
        SEED,
        SPLIT_DIR,
    )
except ModuleNotFoundError:
    from src.config import (
        CLASSES,
        IMAGE_SIZE,
        LABELS_PATH,
        MODEL_PATH,
        MODELS_DIR,
        RESULTS_DIR,
        SEED,
        SPLIT_DIR,
    )


def set_seeds(seed):
    """Make training as repeatable as practical."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def count_images(split_name):
    """Return image counts per class for one split."""
    counts = {}

    for index, class_name in enumerate(CLASSES):
        folder = os.path.join(SPLIT_DIR, split_name, class_name)

        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Missing split folder: {folder}")

        count = 0

        for entry in os.listdir(folder):
            path = os.path.join(folder, entry)

            if os.path.isfile(path) and entry.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            ):
                count += 1

        if count == 0:
            raise RuntimeError(f"No images found in {folder}")

        counts[index] = count

    return counts


def class_weights_from_counts(counts):
    """Compute inverse-frequency weights for imbalanced classes."""
    total = sum(counts.values())
    number_of_classes = len(counts)

    return {
        index: round(total / (number_of_classes * count), 4)
        for index, count in counts.items()
    }


def load_datasets(batch_size, seed):
    """Load train/validation/test datasets from the split directory."""
    common_arguments = {
        "labels": "inferred",
        "label_mode": "int",
        "class_names": CLASSES,
        "image_size": IMAGE_SIZE,
        "batch_size": batch_size,
        "interpolation": "bilinear",
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(SPLIT_DIR, "train"),
        shuffle=True,
        seed=seed,
        **common_arguments,
    )

    validation_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(SPLIT_DIR, "validation"),
        shuffle=False,
        **common_arguments,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(SPLIT_DIR, "test"),
        shuffle=False,
        **common_arguments,
    )

    return (
        train_ds.cache().prefetch(2),
        validation_ds.cache().prefetch(2),
        test_ds.cache().prefetch(2),
    )


def build_model(learning_rate):
    """Build a compact convolutional neural network."""
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )

    inputs = tf.keras.Input(
        shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        name="image",
    )

    x = augmentation(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 255)(x)

    x = tf.keras.layers.Conv2D(
        32, 3, padding="same", activation="relu"
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(
        64, 3, padding="same", activation="relu"
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(
        128, 3, padding="same", activation="relu"
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(
        256, 3, padding="same", activation="relu"
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.40)(x)
    x = tf.keras.layers.Dense(
        128, activation="relu"
    )(x)
    x = tf.keras.layers.Dropout(0.20)(x)

    outputs = tf.keras.layers.Dense(
        len(CLASSES),
        activation="softmax",
        name="class_probabilities",
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs,
        name="dental_cnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            label_smoothing=0.05
        ),
        metrics=["accuracy"],
    )

    return model


def plot_history(history, output_path):
    """Save accuracy and loss curves."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Model accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Model loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_confusion_matrix(matrix, output_path):
    """Save a labeled confusion matrix."""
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


def collect_predictions(model, test_ds):
    """Collect true and predicted labels from the test set."""
    true_labels = []
    predicted_labels = []

    for images, labels in test_ds:
        probabilities = model.predict(images, verbose=0)
        true_labels.extend(labels.numpy().tolist())
        predicted_labels.extend(
            np.argmax(probabilities, axis=1).tolist()
        )

    return np.array(true_labels), np.array(predicted_labels)


def main():
    parser = argparse.ArgumentParser(
        description="Train a CNN model on the prepared dental image dataset."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Maximum number of training epochs, default 15",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size, default 32",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Adam learning rate, default 0.001",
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

    set_seeds(args.seed)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("DENTAL CNN TRAINING")
    print("=" * 60)

    train_counts = count_images("train")
    validation_counts = count_images("validation")
    test_counts = count_images("test")

    for class_index, class_name in enumerate(CLASSES):
        print(
            f"{class_name}: "
            f"train={train_counts[class_index]}, "
            f"validation={validation_counts[class_index]}, "
            f"test={test_counts[class_index]}"
        )

    class_weights = class_weights_from_counts(train_counts)

    print("\nClass weights:")
    for class_index, weight in class_weights.items():
        print(f"  {CLASSES[class_index]}: {weight}")

    train_ds, validation_ds, test_ds = load_datasets(
        batch_size=args.batch_size,
        seed=args.seed,
    )

    model = build_model(args.learning_rate)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            os.path.join(RESULTS_DIR, "training_log.csv")
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=False,
        verbose=1,
    )

    plot_history(
        history,
        os.path.join(RESULTS_DIR, "training_history.png"),
    )

    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)

    true_labels, predicted_labels = collect_predictions(model, test_ds)

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0,
    )

    report_file = os.path.join(
        RESULTS_DIR, "test_classification_report.txt"
    )

    with open(report_file, "w", encoding="utf-8") as f:
        f.write("FINAL TEST REPORT\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Test loss: {test_loss:.4f}\n")
        f.write(f"Test accuracy: {test_accuracy:.4f}\n\n")
        f.write(report)

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(len(CLASSES))),
    )

    matrix_file = os.path.join(RESULTS_DIR, "confusion_matrix.csv")

    with open(matrix_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_label"] + CLASSES)

        for class_name, row in zip(CLASSES, matrix):
            writer.writerow([class_name] + row.tolist())

    plot_confusion_matrix(
        matrix,
        os.path.join(RESULTS_DIR, "confusion_matrix.png"),
    )

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": CLASSES,
                "image_size": list(IMAGE_SIZE),
                "model_path": MODEL_PATH,
            },
            f,
            indent=2,
        )

    summary = {
        "epochs_requested": args.epochs,
        "epochs_completed": len(history.history["accuracy"]),
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "train_counts": {
            CLASSES[index]: count
            for index, count in train_counts.items()
        },
        "validation_counts": {
            CLASSES[index]: count
            for index, count in validation_counts.items()
        },
        "test_counts": {
            CLASSES[index]: count
            for index, count in test_counts.items()
        },
        "class_weights": {
            CLASSES[index]: weight
            for index, weight in class_weights.items()
        },
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
    }

    with open(
        os.path.join(RESULTS_DIR, "training_summary.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    print("\nFINAL TEST RESULTS")
    print("-" * 60)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print("-" * 60)
    print(report)

    print("Saved model:")
    print(MODEL_PATH)

    print("\nSaved reports in:")
    print(RESULTS_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
