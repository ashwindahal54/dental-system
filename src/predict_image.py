"""Identify the dental class of a new image using the trained CNN model."""

import argparse
import csv
import json
import os

import numpy as np
import tensorflow as tf
from PIL import Image, ImageFile, ImageOps

try:
    from config import (
        IMAGE_SIZE,
        LABELS_PATH,
        MODEL_PATH,
        RESULTS_DIR,
        VALID_EXTENSIONS,
    )
except ModuleNotFoundError:
    from src.config import (
        IMAGE_SIZE,
        LABELS_PATH,
        MODEL_PATH,
        RESULTS_DIR,
        VALID_EXTENSIONS,
    )

try:
    from train_transfer import BackbonePreprocess, SparseMacroF1
except ModuleNotFoundError:
    from src.train_transfer import BackbonePreprocess, SparseMacroF1


ImageFile.LOAD_TRUNCATED_IMAGES = False


def load_metadata():
    """Load class order, image size and model path saved during training."""
    if not os.path.isfile(LABELS_PATH):
        raise FileNotFoundError(
            f"Label file not found: {LABELS_PATH}. Train the model first."
        )

    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    classes = metadata.get("classes")
    image_size = tuple(metadata.get("image_size", IMAGE_SIZE))

    if not classes:
        raise ValueError(f"No class labels found in {LABELS_PATH}")

    return classes, image_size, metadata


def preprocess_image(image_path, image_size):
    """Pad the image to a square at model resolution, keeping raw 0-255.

    Both training models embed their own scaling/preprocessing, so this
    function must NOT divide by 255.
    """
    with Image.open(image_path) as img:
        img.load()
        img = img.convert("RGB")

        img = ImageOps.pad(
            img,
            image_size,
            method=Image.Resampling.LANCZOS,
            color=(0, 0, 0),
            centering=(0.5, 0.5),
        )

        array = np.asarray(img, dtype=np.float32)

    return np.expand_dims(array, axis=0)


def predict_one(model, image_path, classes, image_size, top_n=3):
    """Return ranked predictions for one image."""
    batch = preprocess_image(image_path, image_size)
    probabilities = model.predict(batch, verbose=0)[0]

    ranked_indices = np.argsort(probabilities)[::-1][:top_n]

    return [
        {
            "class": classes[index],
            "confidence": float(probabilities[index]),
        }
        for index in ranked_indices
    ]


def collect_image_paths(input_path):
    """Accept either one image or a folder of images."""
    if os.path.isfile(input_path):
        return [input_path]

    if os.path.isdir(input_path):
        paths = [
            os.path.join(input_path, name)
            for name in sorted(os.listdir(input_path))
            if name.lower().endswith(VALID_EXTENSIONS)
            and os.path.isfile(os.path.join(input_path, name))
        ]

        if not paths:
            raise RuntimeError(f"No supported images found in {input_path}")

        return paths

    raise FileNotFoundError(f"Image or folder not found: {input_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Test a new case image with the trained dental CNN."
    )
    parser.add_argument(
        "--image",
        help="Path to one image or a folder of images. "
             "If omitted, the script asks for a path.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Trained model path. Defaults to the model_path recorded in "
            f"{LABELS_PATH}, then {MODEL_PATH}."
        ),
    )
    parser.add_argument(
        "--top",
        type=int,
        default=3,
        help="Number of top predictions to display, default 3",
    )

    args = parser.parse_args()

    classes, image_size, metadata = load_metadata()
    model_path = args.model or metadata.get("model_path", MODEL_PATH)

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Train the model first."
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        custom_objects={
            "BackbonePreprocess": BackbonePreprocess,
            "SparseMacroF1": SparseMacroF1,
        },
    )

    image_path = args.image

    if not image_path:
        image_path = input("Enter an image path: ").strip().strip('"')

    if not image_path:
        raise ValueError("No image path was provided")

    image_paths = collect_image_paths(image_path)
    output_rows = []

    print("=" * 60)
    print("DENTAL IMAGE IDENTIFICATION")
    print("=" * 60)

    for path in image_paths:
        predictions = predict_one(
            model,
            path,
            classes,
            image_size,
            top_n=args.top,
        )

        best = predictions[0]

        print(f"\nImage: {path}")
        print(
            f"Prediction: {best['class']} "
            f"({best['confidence'] * 100:.2f}%)"
        )

        print("Top predictions:")
        for rank, item in enumerate(predictions, start=1):
            print(
                f"  {rank}. {item['class']}: "
                f"{item['confidence'] * 100:.2f}%"
            )

        output_rows.append(
            {
                "image": path,
                "predicted_class": best["class"],
                "confidence": round(best["confidence"], 6),
                "top_predictions": json.dumps(predictions),
            }
        )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_file = os.path.join(RESULTS_DIR, "prediction_results.csv")

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "predicted_class",
                "confidence",
                "top_predictions",
            ],
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print("\nPrediction report saved in:")
    print(output_file)
    print("=" * 60)


if __name__ == "__main__":
    main()
