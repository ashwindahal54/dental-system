# Dental Image Classification System

A complete AI-assisted dental image classification application built with **React**, **FastAPI**, **PyTorch (EfficientNet-B0 CNN)**, **PostgreSQL**, and **JWT authentication**.

The system accepts JPG dental radiographs from authenticated users, runs a trained multilabel CNN, returns per-class confidence scores and detected conditions, and stores the analysis history.

> **Medical disclaimer:** Predictions are AI-assisted screening results only, not a medical diagnosis. All results require assessment by a qualified dental professional.

---

## Dataset Semantics (Important)

Inspecting `dataset/original/` reveals **230 unique JPG images** copied into multiple class folders:

| Class | Images containing class |
|---|---:|
| Caries | 119 |
| Fractured_Teeth | 13 |
| Healthy_Teeth | 223 |
| Impacted_Teeth | 87 |
| Infection | 23 |

Each filename maps to exactly one image, and 166 of the 230 images appear in more than one class folder (1–4 labels per image). This matches object-level YOLO bounding-box annotations converted to image folders: multiple dental conditions can co-exist in a single radiograph.

Therefore the task is implemented as **multilabel classification**:

- Output layer: 5 independent logits with **Sigmoid** activation.
- Loss: **BCEWithLogitsLoss** with class `pos_weight` (damped to handle severe imbalance) and label smoothing.
- Per-class independently configurable probability thresholds tuned on the validation split.
- Metrics: macro/micro F1, precision, recall, exact match ratio, Hamming loss, average precision, and per-class confusion counts.

---

## Project Structure

```text
dental-system/
├── dataset/
│   └── original/                 # 5 class folders (source images)
├── ml/
│   ├── training/
│   │   ├── config.py             # Paths, classes, hyperparameters
│   │   ├── dataset.py            # Multilabel grouping, stratified split, Dataset
│   │   ├── augmentation.py       # Train/eval transforms
│   │   ├── model.py              # EfficientNet-B0 with 5-output head
│   │   ├── evaluate.py           # Threshold tuning and metrics
│   │   └── train.py              # Training loop, early stopping, checkpointing
│   ├── weights/
│   │   └── dental_cnn_best.pth   # Trained model + thresholds + preprocessing config
│   ├── results/
│   │   ├── training_history.json
│   │   ├── classification_report.json
│   │   └── confusion_matrix.png
│   └── requirements.txt
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── api/                  # auth, users, predictions routers
│   │   ├── core/                 # config, security, database
│   │   ├── models/               # SQLAlchemy User, Prediction
│   │   ├── schemas/              # Pydantic request/response models
│   │   ├── services/             # auth_service, prediction_service
│   │   ├── ml/                   # model, preprocessing, inference
│   │   └── utils/                # JPEG validation
│   ├── uploads/
│   ├── requirements.txt
│   ├── .env.example
│   └── README.md
├── frontend/
│   ├── src/
│   │   ├── components/           # layout, dashboard, analysis, common
│   │   ├── pages/                # Login, Register, Dashboard, ImageAnalysis, History, Profile
│   │   ├── services/             # API clients
│   │   ├── context/              # AuthContext
│   │   ├── utils/
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   ├── .env.example
│   └── README.md
└── PROJECT_BUILD.md
```

---

## Prerequisites

- Python 3.10+ (a `venv/` is already present in this workspace)
- Node.js 18+ and npm
- PostgreSQL 14+ (for production/dev database)
- ~2 GB free disk space for PyTorch and ImageNet pretrained weights

---

## Step 1 — Install Dependencies

```bash
# Python (from project root)
venv/Scripts/python.exe -m pip install -r ml/requirements.txt -r backend/requirements.txt
# On Linux/macOS: python -m pip install -r ml/requirements.txt -r backend/requirements.txt

# React frontend
cd frontend
npm install
cd ..
```

---

## Step 2 — Configure PostgreSQL

Create a database and user:

```sql
CREATE USER dental_user WITH PASSWORD 'dental_password';
CREATE DATABASE dental_system OWNER dental_user;
```

Copy `backend/.env.example` to `backend/.env` and set at minimum:

```env
SECRET_KEY=<generate with: python -c "import secrets; print(secrets.token_urlsafe(48))">
DATABASE_URL=postgresql+psycopg2://dental_user:dental_password@localhost:5432/dental_system
ML_CHECKPOINT_PATH=../ml/weights/dental_cnn_best.pth
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

> For quick local testing without PostgreSQL, `DATABASE_URL=sqlite:///./dental.db` is also supported. PostgreSQL is the default and intended database.

---

## Step 3 — Train the CNN Model

```bash
python ml/training/train.py
```

The script:

1. Groups the 230 unique source images into multilabel targets (preventing folder-copy leakage).
2. Creates a stratified **70% train / 15% validation / 15% test** split by unique image filename, so the same source image can never appear in two splits.
3. Loads ImageNet-pretrained **EfficientNet-B0** at 384×384, replaces the head with 5 outputs, applies mild dental-safe augmentation (random resized crop, horizontal flip, ±10° rotation, slight brightness/contrast jitter, MixUp α=0.3), frozen BatchNorm, dropout 0.45, and differential AdamW learning rates.
4. Handles imbalance with damped `pos_weight`, gentle weighted sampling, label smoothing 0.03, and early backbone freezing.
5. Uses `ReduceLROnPlateau`, early stopping, and best-validation-checkpoint saving to `ml/weights/dental_cnn_best.pth`.
6. Tunes per-class thresholds on validation and evaluates once on the independent test set, writing reports to `ml/results/`.

Useful options (see `python ml/training/train.py --help`): `--image-size`, `--epochs`, `--head-lr`, `--backbone-lr`, `--mixup-alpha`, `--seed`, `--no-test`.

### Current Model Results

| Split | Macro F1 | Micro F1 | Exact Match Ratio | Hamming Loss |
|---|---:|---:|---:|---:|
| Validation | 0.7689 | 0.8252 | 0.3824 | 0.1471 |
| Test (independent) | 0.5868 | 0.7733 | 0.3235 | 0.2000 |

With only 230 unique images and as few as 13 `Fractured_Teeth` and 23 `Infection` positives, the 90% target is not supported by this dataset for all five classes; the reported metrics are honest, leakage-free results. Full per-class precision, recall, F1, and average precision are in `ml/results/classification_report.json`.

The saved checkpoint embeds `class_names`, `thresholds`, `image_size`, and normalization constants so backend inference uses the exact training configuration.

---

## Step 4 — Start FastAPI

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The model is loaded **once at application startup** (lifespan) and reused for all predictions. Interactive docs: `http://localhost:8000/docs`.

### API Endpoints

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| POST | `/api/auth/register` | No | Register user |
| POST | `/api/auth/login` | No | Authenticate and receive JWT |
| GET | `/api/auth/me` | Yes | Current authenticated user |
| POST | `/api/auth/logout` | Yes | Client-side session logout |
| GET | `/api/users/me` | Yes | User profile |
| POST | `/api/predictions/analyze` | Yes | Upload JPG and analyze |
| GET | `/api/predictions/history` | Yes | User's prediction history |
| GET | `/api/predictions/{id}` | Yes | Individual prediction details |
| GET | `/api/predictions/{id}/image` | Yes | Uploaded image preview |
| DELETE | `/api/predictions/{id}` | Yes | Delete prediction and image |
| GET | `/health` | No | Service and model status |

Example `POST /api/predictions/analyze` response:

```json
{
  "success": true,
  "prediction": {
    "Caries": 0.4868,
    "Fractured_Teeth": 0.1154,
    "Healthy_Teeth": 0.9896,
    "Impacted_Teeth": 0.3392,
    "Infection": 0.3384
  },
  "detected_classes": ["Caries", "Healthy_Teeth"],
  "model_version": "1.0",
  "disclaimer": "AI-assisted screening result only...",
  "prediction_id": 1,
  "image_url": "/api/predictions/1/image",
  "created_at": "2026-12-22T18:37:59.747731"
}
```

Uploaded images are stored on the filesystem under `backend/uploads/<user_id>/` with UUID filenames; only the relative path and JSON results are saved in PostgreSQL.

---

## Step 5 — Start React Frontend

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173`. The Vite dev server proxies `/api` to `http://localhost:8000` (override with `VITE_BACKEND_URL` in `frontend/.env`).

Pages: Login, Register, Dashboard (KPI cards + Recharts distribution + recent analyses), Image Analysis (drag-and-drop + preview + results), Prediction History (details modal + delete), and Profile (account info + logout).

---

## Security

- Passwords hashed with **bcrypt** (72-byte limit enforced); JWT HS256 access tokens with expiration.
- All analysis/history endpoints require a valid bearer token; users can only access their own predictions.
- JPG/JPEG extension, MIME, Pillow verification, OpenCV decode, dimension, and 10 MB size checks.
- UUID filenames, SQLAlchemy ORM (parameterized queries), environment-based secrets, CORS allowlist.
- No secret keys or database credentials appear in frontend code.
