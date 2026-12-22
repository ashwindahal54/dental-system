# Project Prompt: Dental Disease Detection and Classification from OPG X-rays

## 1. Your role
You are a senior machine learning engineer. Build this project end to end: data audit, training, evaluation, inference API, web app, tests and documentation. Write complete, runnable code with no placeholders or TODOs.

## 2. Dataset
- Kaggle: https://www.kaggle.com/datasets/imtkaggleteam/dental-opg-xray-dataset
- Original source (assumed to be the same data): Mendeley Data, "Dental OPG XRAY Dataset", DOI 10.17632/c4hhrkxytw.2, CC BY 4.0
- 232 panoramic (OPG) radiographs from three clinics, photographed with an Android phone camera
- Two tasks: object detection (JSON labels) and image classification (one folder per class)
- The detection data includes the 232 originals plus a Roboflow-augmented set with an 80:10:10 split
- Use **five classes only**: `Healthy Teeth`, `Caries`, `Impacted Teeth`, `Infection`, `Fractured Teeth`
- Remove the `BDC-BDR` class (broken-down crown/root) before splitting: skip its classification folder, delete its detection boxes, exclude images left with no boxes, and remap class IDs to 0–4. Report how many images and boxes were removed.
- Published class counts: Healthy 223, Caries 119, Impacted 87, Infection 23, Fractured 13

Published descriptions disagree on some counts, and the Kaggle copy may differ. **Inspect the files and trust what is on disk.** Do not assume folder names or the JSON schema.

## 3. Rules that must be followed
1. **No data leakage.** Do not use the shipped augmented split for evaluation. Split the original images first, then augment only the training set, on the fly.
2. Detect near-duplicates and augmented copies (perceptual hash plus filename stems). All versions and crops of one source image go in the same split.
3. Fix random seeds and save the split manifests to CSV.
4. Never tune on the test set.
5. Report per-class metrics. Overall accuracy alone is not acceptable.
6. Report honest results. Never invent or hard-code metrics.
7. This is a research and education tool, not a diagnostic device. Say so in the UI, API response and README.
  Do not drop the conflicting groups yet. Diagnose first:

  1. Count exact duplicates (SHA-256 of decoded pixels) separately from
    near-duplicates.
  2. Show the group size distribution, and save a contact sheet of 20
    conflicting groups with filenames and class folders.
  3. State whether the classification images are full OPGs or tooth crops,
    and whether they can be matched to the detection images and JSON boxes.

  Then apply these rules:
  - Exact duplicates in different class folders: merge into one image with
    multiple labels. Do not discard it.
  - Near-duplicates: never merge labels. Only keep them in the same split.
    Tighten the hash threshold until the sampled matches are visually correct.
  - If the images are full OPGs: make classification multi-label (sigmoid
    outputs, BCEWithLogitsLoss, per-class thresholds chosen on validation)
    and use multi-label stratified group splitting, 70/15/15.
  - If they are tooth crops and identical crops have different labels: use
    the detection JSON boxes as the label source. If that cannot resolve a
    crop, list it for manual review.

  Show me the diagnosis before training anything.

## 4. Known challenges
- **Removed class:** images kept after filtering may still show broken-down teeth without a label. The model cannot recognize this condition; say so in the README and UI.
- **Severe imbalance:** use weighted loss or focal loss and class-balanced sampling.
- **Very small rare classes:** use stratified group 5-fold cross-validation, and state that results for Fractured Teeth and Infection are unreliable.
- **Small dataset:** use transfer learning, early stopping and strong regularization.
- **Phone-captured images:** handle glare, borders, tilt and uneven contrast (optional crop and CLAHE; keep CLAHE only if it helps on validation).
- **Anatomy:** horizontal flips are acceptable for these five classes; avoid vertical flips and large rotations.

## 5. Tech stack
Python 3.11, PyTorch, timm, Ultralytics, Albumentations, OpenCV, scikit-learn, pandas, FastAPI, Streamlit, pytest. Run everything in a local virtual environment; do not use Docker. Pin all versions. Note in the README that Ultralytics is AGPL-3.0.

## 6. Repository structure
```
dental-opg/
├── configs/            # YAML for data, detection, classification
├── data/               # raw/, processed/, splits/ (git-ignored except splits)
├── notebooks/          # 01_eda.ipynb
├── src/
│   ├── data/           # download, audit, split, convert, transforms
│   ├── detection/      # train, evaluate, predict
│   ├── classification/ # model, train, evaluate, gradcam
│   └── utils/
├── api/                # FastAPI
├── app/                # Streamlit
├── tests/
├── reports/            # figures, metrics, final report
├── Makefile
├── requirements.txt
└── README.md
```

## 7. Phases
Finish one phase at a time. After each, show how to run it and what output to expect, then wait for me to confirm.

**Phase 1: Setup and data audit**
- Use dataset from dataset/original
- Print the folder tree and a sample of the JSON.
- Count images and boxes per class; find corrupt files, duplicates, invalid boxes and label mismatches.
- EDA notebook: class distribution, image sizes, box sizes, annotated samples.
- Output: `reports/data_audit.md`.

**Phase 2: Preprocessing and splits**
- Convert annotations to YOLO and COCO formats; visually verify converted boxes.
- Split the data **70% train, 15% validation, 15% test**, for both detection and classification. Use stratified group splitting on original images (before augmentation), so every class appears in all three sets where possible.
- Save the split manifests and print image and per-class counts for each set.
- Keep the 15% test set untouched until final evaluation. For 5-fold cross-validation, use only the train and validation data (85%).

**Phase 3: Object detection**
- Baseline: YOLO11n. Compare with YOLO11s and one non-YOLO model (RT-DETR or Faster R-CNN).
- Metrics: mAP@0.5, mAP@0.5:0.95, per-class precision, recall and AP, confusion matrix.
- Save best weights and export the chosen model to ONNX.

**Phase 4: Classification**
- Compare ResNet50, EfficientNet-B0 and ConvNeXt-Tiny with ImageNet weights.
- Train the head first, then fine-tune the whole network. Use AdamW and a cosine schedule.
- Metrics: macro F1, balanced accuracy, per-class precision and recall, ROC-AUC, confusion matrix, mean ± std across folds.
- Add Grad-CAM and check whether the model looks at teeth rather than borders or text.

**Phase 5: Inference pipeline and API**
- Pipeline: upload → preprocess → detect → optionally classify each crop → annotated result. Verify that classifier inputs match its training data before chaining the two.
- Endpoints: `GET /health`, `POST /predict` (image in; boxes, labels, confidences, annotated image out).
- Validate file type and size. Do not store uploaded images.

**Phase 6: Web app**
- Upload an image, show boxes, a results table, a confidence slider, a Grad-CAM view, downloadable JSON and the disclaimer.

**Phase 7: Tests, documentation and report**
- pytest for annotation conversion, split leakage, transforms and API.
- `make serve` starts the API and app locally. Also document the plain commands for systems without `make`.
- README: setup, commands, results tables, limitations, dataset citation.
- `reports/final_report.md`: abstract, data, methods, experiments, results, error analysis, limitations, future work.

## 8. Done when
- A fresh clone runs with `make setup data train evaluate serve`.
- A test proves no source image appears in more than one split.
- All metrics in the report come from actual runs.
- The app returns predictions for a new OPG image.

Start with Phase 1. Once completed , proceed to next phase step-by-step