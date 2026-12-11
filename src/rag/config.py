"""Application settings, read once from environment variables (and .env in development).

Every tunable value lives here so that a change in behaviour is a config change, not a code
change. Settings are added phase by phase: only what the code already uses is defined.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Runtime ---
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    # --- Database ---
    # Required: there is no safe default for a connection string with a password in it.
    database_url: str = Field(..., description="SQLAlchemy URL, postgresql+psycopg://...")
    # Fail a query rather than hold a pooled connection forever (spec section 9: pool exhaustion).
    db_statement_timeout_ms: int = 5000
    db_pool_size: int = 5


@lru_cache
def get_settings() -> Settings:
    """One Settings object per process. Tests call get_settings.cache_clear() to reload."""
    return Settings()
