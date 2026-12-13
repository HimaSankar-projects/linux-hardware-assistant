"""Application configuration loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Local Linux Hardware Q&A Assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "ollama"] = Field(default="gemini")
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash")

    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="qwen2.5:7b-instruct")

    hw_execution_mode: Literal["auto", "linux", "demo"] = Field(default="auto")
    hw_command_timeout: int = Field(default=5, ge=1, le=5)

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: str | None) -> str:
        cleaned = str(value or "").strip().lower()
        return cleaned or "gemini"

    @field_validator("hw_execution_mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: str | None) -> str:
        cleaned = str(value or "").strip().lower()
        return cleaned or "auto"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
