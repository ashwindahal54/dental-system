from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Dental Image Classification API"
    environment: str = "development"
    secret_key: str = "change-this-secret-key-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    database_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/dental_system"

    upload_dir: Path = BACKEND_DIR / "uploads"
    max_upload_size_mb: int = 10
    max_image_dimension: int = 8000

    ml_checkpoint_path: Path = PROJECT_ROOT / "ml" / "weights" / "dental_cnn_best.pth"
    model_version: str = "1.0"
    device: str = "cpu"

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @field_validator("upload_dir", "ml_checkpoint_path", mode="after")
    @classmethod
    def resolve_relative_path(cls, value: Path) -> Path:
        if value.is_absolute():
            return value
        cwd_candidate = (Path.cwd() / value).resolve()
        if cwd_candidate.exists():
            return cwd_candidate
        return (BACKEND_DIR / value).resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
