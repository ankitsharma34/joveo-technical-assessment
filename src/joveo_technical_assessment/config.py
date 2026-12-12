from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "openai", "anthropic"] = "gemini"
    llm_model: str = "gemini-2.5-flash-lite"
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None

    adzuna_app_id: str = Field(..., min_length=1)
    adzuna_app_key: str = Field(..., min_length=1)

    min_postings_threshold: int = 10
    max_search_retries: int = 2
    batch_size: int = 50


settings = Settings()