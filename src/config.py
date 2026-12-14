"""Shared project configuration for the dental checkup CNN."""

import os

# Project directory
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Dataset directories
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ORIGINAL_DIR = os.path.join(DATASET_DIR, "organized_original")
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed")
SPLIT_DIR = os.path.join(DATASET_DIR, "dataset_split")

# Leakage-free split produced by src/prepare_clean_split.py
CLEAN_SPLIT_DIR = os.path.join(DATASET_DIR, "clean_split")

# Output directories
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Model files
MODEL_PATH = os.path.join(MODELS_DIR, "dental_cnn_model.keras")
TRANSFER_MODEL_PATH = os.path.join(MODELS_DIR, "dental_transfer_model.keras")
LABELS_PATH = os.path.join(MODELS_DIR, "class_labels.json")


# Classification categories
CLASSES = [
    "Caries",
    "Healthy_Teeth",
    "Fractured_Teeth",
    "Impacted_Teeth",
    "Infection",
]

IMAGE_SIZE = (224, 224)

VALID_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)

# Split and training defaults
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
