import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import auth, predictions, users
from app.core.config import settings
from app.core.database import Base, engine
from app.ml.inference import prediction_model

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    prediction_model.load()
    logger.info("Dental CNN model loaded once at startup (version %s)", prediction_model.model_version)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.model_version,
    lifespan=lifespan,
)

origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(users.router)
app.include_router(predictions.router)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": prediction_model.is_loaded,
        "model_version": prediction_model.model_version,
        "classes": prediction_model.class_names,
    }
