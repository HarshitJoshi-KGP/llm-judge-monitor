from functools import lru_cache
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "LLM Judge Monitor"
    app_version: str = "1.0.0"
    debug: bool = True

    # Database
    database_url: str = "sqlite:///./data/judge_monitor.db"

    # Judge defaults
    default_judge_model: str = "mock-judge-v1"
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = "https://api.openai.com/v1"
    judge_temperature: float = 0.0
    judge_max_tokens: int = 256
    # Comma-separated model names for a real multi-model hierarchy (needs >=2, same provider)
    hierarchy_models: str = ""
    judge_timeout_seconds: float = 30.0
    judge_max_retries: int = 3  # retries on 429 / 5xx / timeouts
    # USD per 1M tokens; 0 disables cost accounting (set these for your model/provider)
    judge_input_cost_per_1m: float = 0.0
    judge_output_cost_per_1m: float = 0.0

    # Caching
    enable_cache: bool = True
    cache_ttl_seconds: int = 3600

    # Drift
    psi_threshold: float = 0.2  # >0.2 often considered significant drift
    kl_threshold: float = 0.1

    # API
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    # Logging
    log_level: str = "INFO"

    @property
    def hierarchy_model_list(self) -> List[str]:
        return [m.strip() for m in self.hierarchy_models.split(",") if m.strip()]

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache()
def get_settings() -> Settings:
    return Settings()
