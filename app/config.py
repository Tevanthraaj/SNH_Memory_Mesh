"""Application configuration and logging setup."""

import logging
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = ""
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    api_base_url: str = "http://127.0.0.1:8000"
    log_level: str = "INFO"

    # Deterministic memory resolution thresholds
    low_confidence_threshold: float = 0.60
    duplicate_similarity_threshold: float = 0.90
    borderline_similarity_threshold: float = 0.78
    candidate_similarity_threshold: float = 0.55
    candidate_limit: int = 10


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def configure_logging(level: str | None = None) -> None:
    """Configure structured root logging."""
    log_level = (level or get_settings().log_level).upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

