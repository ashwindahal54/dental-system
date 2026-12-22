# Final report — dental OPG detection and classification

## Scope

End-to-end prototype built from `dental_project_prompt.md`: data audit, diagnosis
before training, leakage-free group splits, YOLO/COCO conversion, object
detection, multi-label classification, inference API, Streamlit demo, tests and
documentation. Research prototype only — not a medical device.

## Data and diagnosis (Phase 1)

- Raw material: 465 classification JPGs in 5 folders, 604 augmented YOLO image/label pairs, no detection JSON files.
- 230 unique decoded OPGs; 166 exact-duplicate groups span class folders → image-level multi-label problem.
- Full OPGs (median `1175×593`), not crops; boxes are per tooth and often tiny.
- Detection classes inferred from co-occurrence and verified against labels: `0=Caries`, `1=Infection`, `2=Impacted Teeth`, `3=Fractured Teeth`, `4=BDC-BDR`, `5=Healthy Teeth`.
- BDC-BDR contributes 540 boxes and is removed; 5,319 boxes remain.
- Near-duplicate rule tightened to pHash distance ≤ 8 plus thumbnail correlation ≥ 0.97 (4 accepted pairs).
- Full diagnosis: `reports/data_audit.md`; visual contact sheet: `reports/figures/conflicting_groups.png`.

## Preprocessing (Phase 2)

- 231 groups = 229 unique/merged OPG groups + detection-only stems `24`, `34`.
- Multi-label iterative stratified 70/15/15 split, seed 42: 160/35/34 groups; 332/70/63 classification files; 163/35/34 detection images with 811/165/137 boxes.
- All five classes appear in every split. Exact/near duplicates and all augmented copies of a source stem stay in one split.
- 5-fold CV manifest uses only train+val (`data/splits/cv_folds.csv`).
- Original detection JSON missing: each source stem's canonical OPG receives normalised boxes from the augmented label whose image is closest in pHash; mean distance ≤ 0.33.
- Outputs: `data/processed/yolo/`, `data/processed/coco/`, `data/splits/*.csv`, `reports/phase2_preprocessing.md`, `reports/figures/yolo_boxes_verified.png`.

## Detection (Phase 3)

- YOLO11n (15 epochs), YOLO11s (12 epochs), RT-DETR-L (5 epochs) trained on CPU, `imgsz=640`, fixed conf=0.25/IoU=0.5 for evaluation.
- Val mAP50-95: 0.09864 / **0.10254** / 0.0 respectively. YOLO11s selected on val only.
- Test: mAP50 0.17452, mAP50-95 0.09901; Impacted Teeth AP50-95 0.409, Infection and Fractured Teeth 0.
- Weights `runs/detect/yolo11s/weights/best.pt`; ONNX `.../best.onnx` (opset 17, 36.2 MB).
- Full comparison: `reports/detection/detection_comparison.md`.

## Classification (Phase 4)

- Multi-hot group labels; sigmoid + `BCEWithLogitsLoss(pos_weight=...)` clipped at 10; ResNet-50 and ViT-Small/16 from timm.
- Val macro F1: 0.5214 (ResNet-50) vs **0.5309** (ViT); val mean AUC 0.6757 vs **0.7130**.
- ViT test: macro F1 0.5003, mean AUC 0.6307, Hamming loss 0.3556. Healthy Teeth F1 0.976; Infection 0.200; Fractured Teeth 0.067 (1 positive test image).
- Weights `models/classification/vit_small/best.pt`; attention overlays `reports/classification/vit_small_gradcam.png`.
- Full comparison: `reports/classification/classification_comparison.md`.

## Inference (Phases 5–6)

- API: `python -m uvicorn api.main:app --reload`; `GET /health`, `POST /predict` with optional `annotated=true` base64 PNG overlay.
- Web app: `python -m streamlit run app/app.py`; uses the API, shows overlay, probability chart, detection table, warnings and all reports.
- Input validation rejects unsupported/corrupt/oversized (>10 MB) uploads; every response carries a research-only disclaimer.

## Verification

```bash
venv/Scripts/ruff.exe check src api app tests
venv/Scripts/python.exe -m pytest -q
```

Both pass: lint clean and **19 tests passed** (group/stem/sha leakage, manifest consistency, YOLO/COCO parity, API schema/validation, config/seed/metrics helpers).

## Limitations

- Only 163 training OPGs; Infection (25 boxes / 17 train images) and Fractured Teeth (10 boxes / 10 train images) are far below the other classes.
- Detection labels are reconstructed from the nearest augmented copy because original JSON labels are absent; this adds noise.
- Multi-label ground truth comes from folder co-occurrence, not pixel-level annotation.
- CPU-only training with short epoch budgets; results are honest but not clinically useful.
- Model selection used val only; test was evaluated once per selected model.
