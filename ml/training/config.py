from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset" / "original"
ML_ROOT = PROJECT_ROOT / "ml"
WEIGHTS_DIR = ML_ROOT / "weights"
RESULTS_DIR = ML_ROOT / "results"
CHECKPOINT_PATH = WEIGHTS_DIR / "dental_cnn_best.pth"

CLASS_NAMES = [
    "Caries",
    "Fractured_Teeth",
    "Healthy_Teeth",
    "Impacted_Teeth",
    "Infection",
]
NUM_CLASSES = len(CLASS_NAMES)
MODEL_VERSION = "1.0"

IMAGE_SIZE = 384
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]
CROP_SCALE = (0.8, 1.0)
ROTATION_DEGREES = 10
COLOR_JITTER = 0.15

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

BATCH_SIZE = 16
NUM_WORKERS = 0
MAX_EPOCHS = 35
EARLY_STOPPING_PATIENCE = 12
FREEZE_BACKBONE_EPOCHS = 3
HEAD_LR = 6e-4
BACKBONE_LR = 1.5e-5
WEIGHT_DECAY = 8e-3
DROPOUT = 0.45
POS_WEIGHT_POWER = 0.35
MAX_POS_WEIGHT = 2.5
SAMPLER_POWER = 0.1
LABEL_SMOOTHING = 0.03
MIXUP_ALPHA = 0.3


def ensure_dirs() -> None:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
