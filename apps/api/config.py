from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class APISettings(BaseSettings):
    """API Configuration Settings for EIKAP."""

    api_title: str = "EIKAP API"
    api_version: str = "1.0.0"
    jwt_secret_key: str = "super-secret-default-key-change-in-prod"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    cors_origins: List[str] = ["*"]
    rate_limit_per_minute: int = 60
    demo_mode: bool = False

    model_config = SettingsConfigDict(env_prefix="EIKAP_", case_sensitive=False)


@lru_cache()
def get_api_settings() -> APISettings:
    """Get cached API settings.

    Returns:
        APISettings: The cached API settings instance.
    """
    return APISettings()
