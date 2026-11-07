"""Backend settings, read from environment variables (no hard-coded URLs or paths)."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration of the backend service."""

    model_config = SettingsConfigDict(env_prefix="", case_sensitive=False,
                                      protected_namespaces=())

    mlflow_tracking_uri: str = "http://mlflow:5000"
    model_server_url: str = "http://model-server:5001"
    model_name: str = "footballiq-role-classifier"
    model_alias: str = "champion"
    previous_alias: str = "previous"
    pipeline_experiment: str = "footballiq-pipeline"
    training_experiment: str = "footballiq-training"
    runner_url: str = ""                       # pipeline-runner trigger endpoint (optional)
    bundle_dir: str = ""                       # local serving bundle (tests / offline mode)
    bundle_cache_dir: str = "/tmp/footballiq-bundle"
    dvc_yaml_path: str = "/app/dvc.yaml"
    refresh_seconds: float = 60.0
    request_timeout_seconds: float = 10.0
    cors_origins: str = "http://localhost:8501"
    drift_window: int = 200
    drift_min_samples: int = 30
    drift_threshold: float = 0.2
    drift_eval_seconds: float = 15.0           # PSI recomputation interval for Prometheus
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings instance."""
    return Settings()
