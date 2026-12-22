# Phase 3 — object detection

All runs use the group-based split from Phase 2 (`data/processed/yolo/data.yaml`),
seed 42, CPU, `imgsz=640`, AdamW (`lr0=0.001`, weight decay `0.0005`, cosine LR),
and the conservative augmentations in `configs/detection.yaml`. Evaluation uses a
fixed confidence threshold of `0.25` and IoU `0.5` (`configs/detection.yaml`).

## Models compared

| model | epochs run | val mAP50 | val mAP50-95 | val mean P | val mean R | notes |
|:--|--:|--:|--:|--:|--:|:--|
| YOLO11n | 15 | 0.17649 | 0.09864 | 0.2175 | 0.2171 | pretrained `yolo11n.pt`, batch 16 |
| YOLO11s | 12 | 0.16000 | **0.10254** | 0.2177 | 0.1940 | pretrained `yolo11s.pt`, batch 8 |
| RT-DETR-L | 5 | 0.00000 | 0.00000 | 0.0000 | 0.0000 | pretrained `rtdetr-l.pt`, batch 4; no detections survive `conf=0.25` |

The `*_train.json` files contain the metrics logged by Ultralytics at the end of
training with its internal validation threshold (lower than `0.25`), which is why
those numbers differ from the fixed-threshold table above.

## Selected model — YOLO11s

Selected by val mAP50-95. The margin over YOLO11n is small (0.10254 vs 0.09864),
but it is the pre-registered selection rule and the test set was not used for
selection.

Test metrics (evaluated once, after selection):

| split | mAP50 | mAP50-95 | mAP75 | mean P | mean R |
|:--|--:|--:|--:|--:|--:|
| test | 0.17452 | 0.09901 | 0.10025 | 0.41875 | 0.20083 |

Per-class test AP50-95:

| class | precision | recall | AP50-95 |
|:--|--:|--:|--:|
| Healthy Teeth | 0.2537 | 0.2125 | 0.0665 |
| Caries | 1.0000 | 0.0417 | 0.0198 |
| Impacted Teeth | 0.8400 | 0.7500 | 0.4088 |
| Infection | 0.0000 | 0.0000 | 0.0000 |
| Fractured Teeth | 0.0000 | 0.0000 | 0.0000 |

Artifacts:
- Best weights: `runs/detect/yolo11s/weights/best.pt`
- ONNX: `runs/detect/yolo11s/weights/best.onnx` (opset 17, 36.2 MB)
- Metrics/per-class tables/confusion matrices: `reports/detection/`
- Raw training curves: `runs/detect/<model>/results.csv`

## How to reproduce

```bash
python -m src.detection.train --weights yolo11n.pt --name yolo11n --epochs 15 --imgsz 640 --batch 16 --patience 8
python -m src.detection.train --weights yolo11s.pt --name yolo11s --epochs 12 --imgsz 640 --batch 8 --patience 6
python -m src.detection.train --weights rtdetr-l.pt --name rtdetr_l --epochs 5 --imgsz 640 --batch 4 --patience 4
python -m src.detection.evaluate --weights runs/detect/yolo11s/weights/best.pt --name yolo11s --split val
python -m src.detection.evaluate --weights runs/detect/yolo11s/weights/best.pt --name yolo11s --split test
python -m src.detection.export --weights runs/detect/yolo11s/weights/best.pt
```

## Limitations

- Only 163 training OPGs and 811 boxes; Infection (25 boxes) and Fractured Teeth
  (10 boxes) are far too rare for reliable detection — both score 0 on test.
- Full OPGs resized to 640 make tooth-level boxes very small; `mAP50-95` stays low.
- Detections are rebuilt from the least-transformed augmented label per source
  stem because the original detection JSON is missing (see Phase 2 report).
- RT-DETR-L was trained for only 5 epochs on CPU and outputs low-confidence
  detections; at `conf=0.25` it produces none. This is an honest negative result,
  not a tuning failure hidden by changing thresholds.
