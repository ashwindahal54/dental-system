# Dental Checkup System Using CNN — Project Summary

## 1. Project Goal

This project trains a Convolutional Neural Network (CNN) to identify a dental image as one of five classes:

| Class | Meaning |
|---|---|
| `Caries` | Tooth decay / cavities |
| `Healthy_Teeth` | Healthy teeth |
| `Fractured_Teeth` | Cracked or fractured teeth |
| `Impacted_Teeth` | Impacted teeth |
| `Infection` | Dental infection |

The system follows three main stages:

1. **Prepare and preprocess** the given image dataset.
2. **Train and validate** a CNN classifier.
3. **Test a new case image** and return the predicted class with confidence.

The CNN is used for learning image features during training and for classifying new images during prediction.

---

## 2. How the System Works

```text
dataset/organized_original
        |
        |  preprocess_image.py
        v
dataset/processed
        |
        |  split_dataset.py
        v
dataset/dataset_split
        |-- train
        |-- validation
        |-- test
        |
        |  train_cnn.py
        v
models/dental_cnn_model.keras
        |
        |  predict_image.py
        v
Predicted dental class + confidence
```

---

## 3. Project Structure

```text
Dental_Checkup_System/
│
├── dataset/
│   ├── organized_original/       # Original images grouped by class
│   ├── processed/                # Clean, resized 224x224 JPEG images
│   ├── dataset_split/            # Train / validation / test copies
│   │   ├── train/
│   │   ├── validation/
│   │   └── test/
│   └── README.txt
│
├── models/                       # Trained model and class-label metadata
│   ├── dental_cnn_model.keras
│   └── class_labels.json
│
├── results/                      # CSV, JSON, and image reports
│
├── src/
│   ├── config.py                 # Shared paths, classes, image size, split ratios
│   ├── preprocess_image.py       # Cleans and standardizes images
│   ├── split_dataset.py          # Creates stratified dataset splits
│   ├── train_cnn.py              # Builds, trains, validates, and tests the CNN
│   ├── predict_image.py          # Identifies a new image
│   └── main.py                   # Runs the full workflow
│
├── requirements.txt
├── README.md
└── PROJECT_SUMMARY.md
```

---

## 4. Stage 1: Image Preprocessing

Script: `src/preprocess_image.py`

Input:

```text
dataset/organized_original/<class_name>/
```

Output:

```text
dataset/processed/<class_name>/
```

For every class folder, the script:

1. Reads only supported image formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
2. Computes a SHA-256 hash of each file.
3. Skips exact duplicate images inside the same class.
4. Opens the image with Pillow and fully decodes it.
5. Converts the image to RGB.
6. Pads the image proportionally to `224 x 224` using black padding.
7. Saves the result as a JPEG with quality `95`.
8. Records corrupt and duplicate images in CSV reports.

Generated reports:

- `results/preprocessing_summary.csv`
- `results/preprocessing_errors.csv`
- `results/preprocessing_duplicates.csv`

This stage does not use CNN. It deterministically prepares images so that the CNN receives consistent input.

---

## 5. Stage 2: Dataset Splitting

Script: `src/split_dataset.py`

Input:

```text
dataset/processed/
```

Output:

```text
dataset/dataset_split/train/
dataset/dataset_split/validation/
dataset/dataset_split/test/
```

The split is **stratified**, meaning each class keeps approximately the same proportion in every split.

Default split:

| Split | Ratio |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Test | 15% |

The split is deterministic because it uses a fixed random seed: `42`.

Current split generated from the processed dataset:

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Caries | 333 | 71 | 72 | 476 |
| Healthy_Teeth | 624 | 133 | 135 | 892 |
| Fractured_Teeth | 36 | 7 | 9 | 52 |
| Impacted_Teeth | 243 | 52 | 53 | 348 |
| Infection | 64 | 13 | 15 | 92 |
| **Total** | **1300** | **276** | **284** | **1860** |

Generated report:

- `results/dataset_split_summary.csv`

If the split folders already contain files, the script requires `--force` before overwriting them.

---

## 6. Stage 3: CNN Training and Validation

Script: `src/train_cnn.py`

### 6.1 Dataset Loading

The training script loads the three splits using Keras image dataset loading:

- `train/` — used to update CNN weights.
- `validation/` — used to monitor performance and select the best model.
- `test/` — used only after training for final evaluation.

The class order is fixed by `src/config.py`:

```text
0 -> Caries
1 -> Healthy_Teeth
2 -> Fractured_Teeth
3 -> Impacted_Teeth
4 -> Infection
```

This same order is saved in `models/class_labels.json` so prediction remains consistent.

### 6.2 Handling Class Imbalance

The dataset is not balanced. For example, `Healthy_Teeth` has many more images than `Fractured_Teeth`.

To avoid the model ignoring smaller classes, the script computes inverse-frequency class weights from the training split:

```text
weight = total_training_images / (number_of_classes * images_in_class)
```

Current approximate training weights:

| Class | Weight |
|---|---:|
| Caries | 0.7808 |
| Healthy_Teeth | 0.4167 |
| Fractured_Teeth | 7.2222 |
| Impacted_Teeth | 1.0700 |
| Infection | 4.0625 |

The smaller classes receive larger weights.

### 6.3 Image Augmentation

During training, random augmentation is applied:

- Horizontal flipping
- Small rotation
- Small zoom
- Contrast adjustment

This helps the CNN generalize better to new images.

### 6.4 CNN Architecture

The model is a compact CNN trained from scratch:

```text
Input image: 224 x 224 x 3
        |
Random augmentation
        |
Rescaling: pixel values / 255
        |
Conv2D(32)  + BatchNorm + MaxPool
        |
Conv2D(64)  + BatchNorm + MaxPool
        |
Conv2D(128) + BatchNorm + MaxPool
        |
Conv2D(256) + BatchNorm
        |
GlobalAveragePooling2D
        |
Dropout
        |
Dense(128, ReLU)
        |
Dropout
        |
Dense(5, Softmax)
```

The final softmax layer outputs a probability for each of the five classes.

### 6.5 Compilation

```text
Optimizer: Adam
Learning rate: 0.001 by default
Loss: Sparse Categorical Crossentropy with label smoothing
Metric: Accuracy
```

### 6.6 Callbacks

Training uses:

| Callback | Purpose |
|---|---|
| `ModelCheckpoint` | Saves only the model with the best validation accuracy |
| `EarlyStopping` | Stops training if validation accuracy does not improve |
| `ReduceLROnPlateau` | Lowers learning rate when validation loss stops improving |
| `CSVLogger` | Saves epoch-by-epoch training history |

The best model is saved to:

```text
models/dental_cnn_model.keras
```

---

## 7. Stage 4: Test Evaluation

After training, the script evaluates the model on the untouched `test/` split.

It produces:

| Output | Description |
|---|---|
| Test loss | Final cross-entropy loss |
| Test accuracy | Percentage of correctly classified test images |
| Classification report | Precision, recall, and F1-score per class |
| Confusion matrix | Shows which classes are confused with each other |
| Training history plot | Accuracy and loss curves |

Generated files:

```text
results/test_classification_report.txt
results/confusion_matrix.csv
results/confusion_matrix.png
results/training_history.png
results/training_log.csv
results/training_summary.json
```

Validation is used during training. Testing is performed only at the end, so it gives a more honest measure of performance on unseen images.

---

## 8. Stage 5: Testing a New Case Image

Script: `src/predict_image.py`

The prediction script:

1. Loads `models/dental_cnn_model.keras`.
2. Loads `models/class_labels.json`.
3. Reads a new image or a folder of images.
4. Converts the image to RGB.
5. Pads it proportionally to `224 x 224`.
6. Normalizes pixel values to `0–1`.
7. Feeds it into the trained CNN.
8. Reads the softmax probabilities.
9. Returns the predicted class and confidence.
10. Saves the result to CSV.

Output:

```text
results/prediction_results.csv
```

Example command:

```powershell
.\venv\Scripts\python.exe src\predict_image.py --image "path\to\new\image.jpg"
```

To test a folder of images:

```powershell
.\venv\Scripts\python.exe src\predict_image.py --image "path\to\new_cases_folder"
```

---

## 9. Main Workflow Runner

Script: `src/main.py`

This script runs the complete workflow in order:

```text
optional preprocessing
        |
dataset splitting
        |
CNN training + validation + test evaluation
        |
optional new-image prediction
```

Full command:

```powershell
.\venv\Scripts\python.exe src\main.py --preprocess --force-split --epochs 15 --image "path\to\new\image.jpg"
```

Prediction-only mode:

```powershell
.\venv\Scripts\python.exe src\main.py --predict-only --image "path\to\new\image.jpg"
```

---

## 10. Important Notes

- The model is trained from scratch. No internet connection or pretrained weights are required.
- TensorFlow runs on CPU in this native Windows environment, so training is slower than GPU training.
- The current image size is fixed at `224 x 224`.
- The model’s class order must remain the same between training and prediction. This is why `class_labels.json` is saved.
- For a serious final model, train for more epochs and compare validation accuracy/loss before choosing the best checkpoint.
- The five classes are medically sensitive; predictions should be treated as decision support, not a diagnosis.

---

## 11. Quick Command Reference

```powershell
# 1. Preprocess images
.\venv\Scripts\python.exe src\preprocess_image.py

# 2. Split dataset
.\venv\Scripts\python.exe src\split_dataset.py --force

# 3. Train CNN
.\venv\Scripts\python.exe src\train_cnn.py --epochs 5

# 4. Test one new image
.\venv\Scripts\python.exe src\predict_image.py --image "path\to\new\image.jpg"

# Full pipeline
.\venv\Scripts\python.exe src\main.py --preprocess --force-split --epochs 15 --image "path\to\new\image.jpg"
```

---

## 12. Current 5-Epoch Baseline Result

A 5-epoch baseline was trained with batch size `64` and learning rate `0.001`.

| Metric | Value |
|---|---:|
| Best validation accuracy | 0.1268 |
| Final test accuracy | 0.1479 |
| Final test loss | 1.6526 |
| Test images | 284 |

The confusion matrix shows that this baseline predicted only `Fractured_Teeth` and `Impacted_Teeth`; the other three classes received no correct predictions.

This means the **baseline is not accurate enough for real identification** and should be treated as a pipeline verification run only. The next improvement step is to retrain with a more stable setup, such as reduced class weighting, a smaller learning rate, and more epochs.

A later data audit found the main blocker: the processed dataset contains **1,860 files but only 230 unique images**. There are **166 groups of byte-identical images whose files appear under different class labels**, affecting about **86.2%** of all files. In other words, the same image is often labeled as `Caries`, `Healthy_Teeth`, and `Impacted_Teeth` at the same time. No model can learn reliable five-class rules from conflicting labels, so the dataset must be corrected before aiming for high accuracy.

---

## 13. Corrected Retraining Pipeline (added)

To address the data problem and target high accuracy, two new scripts were added.

### 13.1 Dataset audit and leakage-free split

Script: `src/prepare_clean_split.py`

It hashes every file (SHA-256), drops exact-duplicate groups that carry
conflicting labels, keeps one copy of each remaining duplicate, clusters
near-duplicates (perceptual dHash) so they stay in the same split, and writes
a stratified split to `dataset/clean_split`.

Running it on the shipped data shows:

| Metric | Value |
|---|---:|
| Files scanned | 465 |
| Unique images | 230 |
| Conflict groups dropped | 166 |
| Files dropped for conflicting labels | 401 |
| Usable unique images | 64 |
| Usable `Infection` images | 0 |

Reports: `results/dataset_audit.csv`, `results/dataset_audit_summary.md`,
`results/clean_split_summary.csv`. See `RETRAIN_GUIDE.md` for the full
workflow.

### 13.2 Transfer-learning training

Script: `src/train_transfer.py`

It replaces the from-scratch CNN with an ImageNet-pretrained backbone
(MobileNetV3Large by default; EfficientNetV2B0, ResNet50, and ConvNeXtTiny
are supported). It uses two-phase fine-tuning, macro-F1 checkpointing and
early stopping, class weights, and test-time augmentation. The model embeds
its own backbone preprocessing, so callers feed raw 0-255 RGB images.

Model metadata is written to `models/class_labels.json`, and
`predict_image.py` now resolves the model path from that file. The previous
double pixel-scaling bug in `predict_image.py` is fixed.

A synthetic smoke test confirmed that training, fine-tuning, TTA, model
serialization, reloading, and prediction all run end-to-end. A real accuracy
target can only be evaluated after a correct, single-label dataset is
supplied.

