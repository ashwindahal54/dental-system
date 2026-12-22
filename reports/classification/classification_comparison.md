# Phase 4 — multi-label classification

Every image inherits the multi-hot label vector of its source group from
`data/splits/groups.csv`, so duplicate copies never cross the split boundary and
images filed under one class still train the other conditions visible in them.
Models output 5 logits with sigmoid + `BCEWithLogitsLoss(pos_weight=...)`, where
the weight is `negatives/positives` from train, clipped to 10. This replaces a
naive accuracy objective; `subset_accuracy` is reported only for completeness.

Setup: seed 42, 224×224, AdamW (`lr=1e-4`, weight decay `1e-4`), cosine schedule,
early stopping patience 5, threshold 0.5, CPU. Train augmentations are horizontal
flip (p=0.5), rotation ±5° (p=0.5) and mild brightness/contrast (p=0.5).

## Model comparison

| model | best epoch | epochs run | val macro F1 | val mean AUC | val Hamming | test macro F1 | test mean AUC | test Hamming |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| ResNet-50 (timm) | 5 | 10 | 0.5214 | 0.6757 | 0.3200 | 0.4593 | 0.5571 | 0.3619 |
| ViT-Small/16 (timm) | 6 | 11 | **0.5309** | **0.7130** | **0.3143** | **0.5003** | **0.6307** | **0.3556** |

Models were selected on val macro F1 only; test was evaluated once afterwards.

## Selected model — ViT-Small/16

Test per-class results (threshold 0.5):

| class | support | precision | recall | F1 | AUC |
|:--|--:|--:|--:|--:|--:|
| Healthy Teeth | 60 | 0.952 | 1.000 | 0.976 | 0.528 |
| Caries | 32 | 0.508 | 1.000 | 0.674 | 0.490 |
| Impacted Teeth | 24 | 0.414 | 1.000 | 0.585 | 0.641 |
| Infection | 4 | 0.125 | 0.500 | 0.200 | 0.559 |
| Fractured Teeth | 1 | 0.034 | 1.000 | 0.067 | 0.935 |

The Fractured Teeth AUC is computed from one positive test image and is not
reliable. Infection has only 4 test positives; both rare classes remain the main
weakness despite positive-class weighting.

Artifacts:
- Weights: `models/classification/vit_small/best.pt`, ResNet-50: `models/classification/resnet50/best.pt`
- Per-class tables, metrics JSON and 2×2 confusion matrices: `reports/classification/`
- ViT attention overlays: `reports/classification/vit_small_gradcam.png`

## How to reproduce

```bash
python -m src.classification.train --model resnet50 --name resnet50 --epochs 15 --batch 32
python -m src.classification.train --model vit_small_patch16_224 --name vit_small --epochs 12 --batch 16 --lr 0.0002
python -m src.classification.evaluate --weights models/classification/vit_small/best.pt --name vit_small --split val
python -m src.classification.evaluate --weights models/classification/vit_small/best.pt --name vit_small --split test
python -m src.classification.gradcam --weights models/classification/vit_small/best.pt --name vit_small
```

The overlays are an interpretability aid, not a clinical explanation; the ViT
visualisation averages attention from the final block's CLS token.

## Limitations

- 332 training images with multi-label group targets; only 17 Infection and 10
  Fractured Teeth training positives.
- Group-level labels come from folder co-occurrence, not pixel-level annotation.
- The threshold is fixed at 0.5 and was not tuned on test.
