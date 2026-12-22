# Dental OPG — disease detection and classification

Research and education tool only. **Not a diagnostic device.** Do not use any
output from this repository for clinical decisions.

## Phase 1 — Setup and data audit

### Setup

Pinned dependencies live in `requirements.txt`. The code targets Python 3.11;
the environment used for the audit is Python 3.12.8. Everything runs in a local
virtual environment (no Docker).

```bash
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt   # Windows
# source venv/bin/python -m pip install -r requirements.txt  # macOS/Linux
```

With `make` available: `make setup`.

### Run

```bash
python -m src.data.audit          # Windows: venv\Scripts\python.exe -m src.data.audit
python -m jupyter notebook notebooks/01_eda.ipynb
```

With `make`: `make audit` and `make eda`.

Expected output: the audit prints the classification file count, the number of
distinct decoded images, conflicting duplicate groups, near-duplicate groups,
detection boxes and the inferred class-id mapping. It writes
`reports/data_audit.md`, CSV tables under `reports/audit/` and a labelled
contact sheet at `reports/figures/conflicting_groups.png`.

### Diagnosis (from `reports/data_audit.md`)

- This checkout contains **465 classification JPGs in 5 folders** and **604
  augmented detection images with YOLO `.txt` labels**. There are **no JSON
  labels** and no original detection images on disk.
- Classification images are **full OPGs** (median 1175×593, aspect ≈ 1.98), not
  tooth crops. They are copies of **230 distinct images** with several labels
  each, so classification must be multi-label.
- **166 exact-duplicate groups** contain copies in different class folders;
  they are merged into multi-label images, never discarded. Group sizes:
  64×1 file, 102×2, 59×3, 5×4.
- Near-duplicates use pHash Hamming ≤ 8 plus thumbnail correlation ≥ 0.97;
  4 pairs (1 conflicting group) were accepted at this tightened threshold.
- Detection source ids are `0=Caries, 1=Infection, 2=Impacted Teeth,
  3=Fractured Teeth, 4=BDC-BDR, 5=Healthy Teeth` (inferred from folder
  co-occurrence, not assumed). Removing BDC-BDR drops 540 boxes and leaves 1
  label file with no boxes.

## Phase 2 — Conversion and splits

```bash
python -m src.data.split     # groups + 70/15/15 multi-label stratified split
python -m src.data.convert   # YOLO + COCO datasets, box verification image
python -m pytest -q          # 9 tests: leakage, manifests, conversion, COCO match
```

With `make`: `make split convert`.

Output: `data/splits/*.csv`, `data/processed/yolo/{train,val,test}/`,
`data/processed/coco/instances_*.json`, `reports/phase2_preprocessing.md` and
`reports/figures/yolo_boxes_verified.png`.

Groups are distinct decoded OPGs; near-duplicates are unioned into the same
group, and every augmented copy of a source stem inherits that group's split.
Classification: 332/70/63 files (160/35/34 groups); detection: 163/35/34
canonical images with 811/165/137 boxes after removing BDC-BDR. All five
classes appear in every split. The 5-fold CV manifest uses train+val only.

The shipped augmented split is never used for evaluation. Because the original
detection JSON is missing, one least-transformed augmented copy per stem (mean
pHash distance ≤ 0.33) supplies the boxes for the canonical original; this
approximation is recorded in `reports/phase2_preprocessing.md`.

## Phase 3 — Object detection

```bash
python -m src.detection.train --weights yolo11n.pt --name yolo11n --epochs 15 --patience 8
python -m src.detection.train --weights yolo11s.pt --name yolo11s --epochs 12 --batch 8 --patience 6
python -m src.detection.train --weights rtdetr-l.pt --name rtdetr_l --epochs 5 --batch 4 --patience 4
python -m src.detection.evaluate --weights runs/detect/yolo11s/weights/best.pt --name yolo11s --split val
python -m src.detection.evaluate --weights runs/detect/yolo11s/weights/best.pt --name yolo11s --split test
python -m src.detection.export --weights runs/detect/yolo11s/weights/best.pt
```

With `make`: `make detect`.

YOLO11n, YOLO11s and RT-DETR-L are trained on the leakage-free train split and
compared on val at `conf=0.25, IoU=0.5`. YOLO11s wins on val mAP50-95 (0.10254),
then is evaluated once on test (mAP50 0.17452, mAP50-95 0.09901). Weights:
`runs/detect/yolo11s/weights/best.pt`; ONNX: `.../best.onnx`. Per-class tables,
confusion matrices and the full comparison are in
`reports/detection/detection_comparison.md`.

Detection is weak on Infection and Fractured Teeth (too few boxes); see the
report for honest limitations.

## Phase 4 — Multi-label classification

```bash
python -m src.classification.train --model resnet50 --name resnet50 --epochs 15 --batch 32
python -m src.classification.train --model vit_small_patch16_224 --name vit_small --epochs 12 --batch 16 --lr 0.0002
python -m src.classification.evaluate --weights models/classification/vit_small/best.pt --name vit_small --split test
python -m src.classification.gradcam --weights models/classification/vit_small/best.pt --name vit_small
```

With `make`: `make classify`.

Group-level multi-hot targets + `BCEWithLogitsLoss(pos_weight=...)` handle
duplicates, co-occurring conditions and rare classes. ViT-Small/16 beats
ResNet-50 on val macro F1 (0.5309 vs 0.5214) and test macro F1 (0.5003 vs
0.4593). Test Hamming loss: 0.3556; Infection and Fractured Teeth remain weak.
Weights: `models/classification/vit_small/best.pt`; attention overlays:
`reports/classification/vit_small_gradcam.png`; full report:
`reports/classification/classification_comparison.md`.

## Phase 5 — Inference API

```bash
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
curl -F "file=@sample.jpg" "http://127.0.0.1:8000/predict?annotated=true"
```

With `make`: `make api`. Interactive docs: `http://127.0.0.1:8000/docs`.

`GET /health` reports configuration; `POST /predict` accepts an image (max 10 MB)
and returns `detections` (label, confidence, bbox), multi-label `classification`
probabilities, `predicted_classes` at threshold 0.5, optional base64 PNG overlay
and a research-only disclaimer. Models load lazily once per process. Weights and
thresholds are configured in `configs/inference.yaml`.

## Phase 6 — Web app

```bash
python -m streamlit run app/app.py
```

With `make`: `make web` (run `make api` in a second terminal).

The app posts uploads or held-out test samples to `/predict?annotated=true`,
shows the overlay, per-class probability chart, detection table and warnings.
Tabs for data/splits and all phase reports are included. API URL is configured
in `configs/inference.yaml`.

## Phase 7 — Tests and final report

```bash
python -m pytest -q
ruff check src api app tests
```

19 tests pass. Final consolidated results and limitations:
`reports/final_report.md`.

## Quick reference

| Phase | Entry point | Output |
|:--|:--|:--|
| 1 | `python -m src.data.audit` | `reports/data_audit.md` |
| 2 | `python -m src.data.split && python -m src.data.convert` | `data/splits/`, `data/processed/` |
| 3 | `make detect` | `runs/detect/yolo11s/weights/best.{pt,onnx}` |
| 4 | `make classify` | `models/classification/vit_small/best.pt` |
| 5 | `make api` | `http://127.0.0.1:8000/docs` |
| 6 | `make web` | Streamlit app |
| 7 | `pytest -q` | 19 passing tests |

All models are research prototypes, not medical devices.
