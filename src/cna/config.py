"""Project settings and paths.

All settings come from environment variables or a `.env` file in the project root.
Every other module imports `get_settings()` instead of hard-coding paths or keys.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/cna/config.py -> project root is two levels above the package folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `GEMINI_MODEL=` in .env keeps the default instead of ""
        extra="ignore",
    )

    # General
    project_root: Path = PROJECT_ROOT
    seed: int = 42

    # LLM provider (Phase 3+). SecretStr keeps the key out of logs and reprs.
    llm_provider: str = "gemini"
    gemini_api_key: SecretStr | None = None
    # Pinned so eval numbers are reproducible. gemini-2.5-flash is closed to new users and
    # 3.7/3.8-flash returned 503 (overloaded) on 2026-12-10; override via GEMINI_MODEL.
    gemini_model: str = "gemini-3.6-flash"
    # Local alternative (LLM_PROVIDER=ollama): no quota, data stays on this machine.
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:8b"

    # Retrieval (Phase 4): small local embedding model, so note text never leaves the machine.
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Folder layout (derived from project_root so tests can point it elsewhere)
    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def labels_dir(self) -> Path:
        return self.data_dir / "labels"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"

    # MLflow: run metadata in a local SQLite file, artifacts (plots, models) under mlruns/
    @property
    def mlflow_tracking_uri(self) -> str:
        return f"sqlite:///{self.project_root / 'mlflow.db'}"

    @property
    def mlflow_artifacts_uri(self) -> str:
        return (self.project_root / "mlruns").as_uri()


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them."""
    return Settings()
