# Dataset Audit Report

## Totals

- Files scanned: 465
- Exact-duplicate groups with conflicting labels: 166
- Files dropped for label conflict: 401
- Files dropped as exact duplicates: 0
- Files dropped as unreadable: 0
- Near-duplicate groups merged: 1
- Usable unique images: 64

## Usable images per class

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Caries | 1 | 1 | 1 | 3 |
| Healthy_Teeth | 40 | 8 | 9 | 57 |
| Fractured_Teeth | 1 | 1 | 1 | 3 |
| Impacted_Teeth | 1 | 0 | 0 | 1 |
| Infection | 0 | 0 | 0 | 0 |

## Verdict

**Not enough clean data to target high accuracy.** Aim for at least 300-500 unique images per class before retraining.
