# FastAPI Backend

Modular FastAPI service for JWT authentication, dental image upload, CNN inference, and prediction history storage in PostgreSQL.

## Setup

```bash
cp .env.example .env
# Edit SECRET_KEY, DATABASE_URL, and ML_CHECKPOINT_PATH
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

On startup (`app/main.py` lifespan):
- SQLAlchemy tables are created from `app/models/user.py`.
- `backend/uploads/` is ensured.
- `ml/weights/dental_cnn_best.pth` is loaded **once** into `app/ml/inference.py:prediction_model`.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `SECRET_KEY` | dev placeholder | HS256 JWT signing key — must be changed in production |
| `ALGORITHM` | `HS256` | JWT algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `60` | Access token lifetime |
| `DATABASE_URL` | PostgreSQL localhost | SQLAlchemy connection URL |
| `UPLOAD_DIR` | `uploads` | Filesystem root for uploaded JPGs |
| `MAX_UPLOAD_SIZE_MB` | `10` | Maximum upload size |
| `ML_CHECKPOINT_PATH` | `../ml/weights/dental_cnn_best.pth` | Trained model checkpoint |
| `DEVICE` | `cpu` | Torch inference device (`cpu` or `cuda`) |
| `CORS_ORIGINS` | localhost:5173 | Comma-separated allowed frontend origins |

Relative `UPLOAD_DIR` and `ML_CHECKPOINT_PATH` values resolve against the working directory if present, otherwise against `backend/`.

## Authentication

Send `Authorization: Bearer <access_token>` on protected requests. Tokens are obtained from `POST /api/auth/login`. The frontend removes the token locally on logout and calls `POST /api/auth/logout`.

## Endpoints

See the root `README.md` for the endpoint table. Interactive OpenAPI docs are available at `/docs` when the server is running.
