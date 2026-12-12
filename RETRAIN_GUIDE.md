# Retraining Guide: Reaching High Accuracy

This project originally trained a from-scratch CNN that reached **20.77%**
test accuracy. That number is not a tuning problem. The shipped dataset is
the root cause:

| Audit result | Value |
|---|---:|
| Files scanned (`dataset/organized_original`) | 465 |
| Unique images by content hash | 230 |
| Unique images stored under **more than one label** | 166 |
| Files dropped for conflicting labels | 401 |
| Usable unique images after audit | 64 |
| Usable `Infection` images | 0 |

The same JPEG is saved as `Caries`, `Healthy_Teeth`, `Impacted_Teeth`,
`Infection` and `Fractured_Teeth` at the same time. No model can learn a
five-class rule from contradictory labels, so the target of **95%+ accuracy
cannot be met with this data**. Fix the data first, then retrain.

The audit report is written to `results/dataset_audit_summary.md`.

---

## Step 0: Provide a real, single-label dataset

Create one sub-folder per class, named exactly:

```text
my_real_dataset/
├── Caries/
├── Healthy_Teeth/
├── Fractured_Teeth/
├── Impacted_Teeth/
└── Infection/
```

Guidelines:

- **300-500+ unique images per class** (more is better; 1,000+ is ideal).
- **One label per image.** If an image can be two classes, pick the primary
  finding or drop it.
- **Split by patient/source**, not by file, so the same patient does not
  appear in both train and test. The audit script also groups near-duplicate
  images to reduce this leakage.
- Public options that fit these classes include **DENTEX** (panoramic
  X-rays: caries, deep caries, impacted teeth, periapical lesion, healthy)
  and dental caries datasets on Kaggle/Roboflow. Check each dataset licence
  before use.

Place the folders at `dataset/organized_original` to use the default
commands, or pass `--source` to another path.

---

## Step 1: Audit, de-duplicate, and split (leakage-free)

```powershell
.\venv\Scripts\python.exe src\prepare_clean_split.py --source dataset\organized_original --force
```

What it does:

1. SHA-256 hashes every file and drops duplicate groups whose files carry
   different labels.
2. Keeps exactly one copy of every remaining duplicate.
3. Groups near-duplicate images (perceptual dHash) so they land in the same
   split.
4. Writes a stratified train/validation/test split to `dataset/clean_split`
   and verifies that no exact duplicate crosses a split boundary.

Outputs:

```text
results/dataset_audit.csv            # per-file status
results/dataset_audit_summary.md     # totals, per-class counts, verdict
results/clean_split_summary.csv      # train/val/test counts
dataset/clean_split/                  # ready-to-train split
```

Run it with `--dry-run` first if you only want the audit.

---

## Step 2: Train with transfer learning

```powershell
.\venv\Scripts\python.exe src\train_transfer.py --epochs 40 --batch-size 32
```

Defaults use **MobileNetV3Large** because this machine runs TensorFlow on
CPU (native Windows has no GPU support for TF >= 2.11). If you train on a
GPU/WSL2 machine, pick a stronger backbone:

```powershell
.\venv\Scripts\python.exe src\train_transfer.py --backbone efficientnetv2b0 --batch-size 16 --epochs 50
```

Options:

| Flag | Default | Meaning |
|---|---|---|
| `--backbone` | `mobilenetv3large` | Also `efficientnetv2b0`, `resnet50`, `convnexttiny` |
| `--epochs` | `40` | Total across both phases |
| `--head-epochs` | `5` | Frozen-backbone warm-up |
| `--unfreeze-fraction` | `0.4` | Top share of backbone layers to fine-tune |
| `--lr-head` / `--lr-finetune` | `1e-3` / `1e-4` | Phase learning rates |
| `--tta-passes` | `2` | Test-time augmentation (original + flip) |
| `--cache` | off | Cache datasets in RAM |

The script:

- Starts from ImageNet weights (downloads once, then cached).
- Phase 1 trains a new head with the backbone frozen.
- Phase 2 unfreezes the top 40% (BatchNorm stays frozen) with AdamW and a
  cosine-decayed learning rate.
- Checkpoints and early-stops on **validation macro-F1**, not raw accuracy.
- Applies class weights for the imbalanced classes.
- Saves the model, curves, confusion matrix, classification report, and a
  JSON summary.

Outputs:

```text
models/dental_transfer_model.keras
models/class_labels.json
results/test_report_transfer.txt
results/training_summary_transfer.json
results/training_history_transfer.png
results/confusion_matrix_transfer.csv
results/confusion_matrix_transfer.png
results/training_log_transfer_phase1.csv
results/training_log_transfer_phase2.csv
```

---

## Step 3: Predict a new image

```powershell
.\venv\Scripts\python.exe src\predict_image.py --image "path\to\new\image.jpg"
```

`predict_image.py` now reads the model path from
`models/class_labels.json`, so it automatically uses the newly trained
transfer model. Pass `--model` to override.

The model contains its own backbone preprocessing, so the prediction script
feeds **raw 0-255 RGB** images. (The old script divided by 255 a second
time; that bug is fixed.)

---

## What to expect

- With clean, deduplicated data and an ImageNet backbone, 5-class accuracy
  of **85-95%** is realistic; 95%+ usually needs 500+ images per class,
  higher resolution (up to 384 px), and possibly an ensemble.
- `Infection` vs `Caries` (periapical lesion vs decay) is the hardest pair.
  Watch per-class recall in the classification report, not only overall
  accuracy.
- If accuracy stalls, in order: get more unique data, raise resolution,
  lengthen fine-tuning, unfreeze more of the backbone, ensemble the best
  2-3 backbones.

## Why not just tune the old CNN?

Even with perfect hyperparameters, the current data has only 64 usable and
mostly single-label images, with zero `Infection` examples. The old
`20.77%` test score was also inflated: 172 of 172 unique test images also
appeared in the training split. Fixing the split and the labels is
mandatory before any model can approach 95%.
