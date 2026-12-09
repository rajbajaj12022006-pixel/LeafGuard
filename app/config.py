"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for LeafGuard."""

    DATABASE_URL: str = "sqlite:///./leafguard.db"
    MODEL_REPO: str = "Marconcini/leafscan-convnext-tiny"
    MODEL_FILENAME: str = "model_int8.onnx"
    CONFIDENCE_THRESHOLD: float = 0.60
    MOCK_ML: bool = False
    UPLOAD_DIR: str = "uploads"
    MODEL_CACHE_DIR: str = "model_cache"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


settings: Settings = get_settings()
