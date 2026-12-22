"""Configuration models and defaults for notes-core."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


def default_data_dir() -> Path:
    env_dir = os.environ.get("NOTES_BOT_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".local" / "share" / "notes-bot"


def default_db_path() -> Path:
    env_path = os.environ.get("NOTES_BOT_DB_PATH")
    if env_path:
        return Path(env_path).expanduser()
    return default_data_dir() / "notes.db"


class SuggestionToggles(BaseModel):
    """Individually toggleable proactive agent suggestion categories."""

    suggest_save_note: bool = True
    suggest_new_book: bool = True
    suggest_new_shelf: bool = False


class LLMConfig(BaseModel):
    """Configuration for the pluggable LLM provider."""

    provider: Literal["openai_compatible", "mock"] = "openai_compatible"
    base_url: str = Field(
        default="http://127.0.0.1:8080/v1",
        description="Base URL for llama-server or any OpenAI-compatible API.",
    )
    api_key: str = Field(
        default="local-no-key",
        description="API key (unused by default llama-server; required for cloud APIs).",
    )
    model: str = Field(default="local-model", description="Model identifier sent to the API.")
    timeout_seconds: float = 60.0
    max_tokens: int = 1024
    temperature: float = 0.2


class EmbeddingConfig(BaseModel):
    """Configuration for dense embeddings (supports fastembed, HTTP API, or disabled)."""

    provider: Literal["fastembed", "openai_compatible", "none"] = "fastembed"
    # fastembed (Option B - in-process local ONNX)
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    fastembed_cache_dir: str | None = None
    # openai_compatible (Option A - /v1/embeddings HTTP endpoint)
    base_url: str = "http://127.0.0.1:8081/v1"
    api_key: str = "local-no-key"
    model: str = "text-embedding-3-small"
    timeout_seconds: float = 30.0
    # Shared vector dimension (updated automatically once provider reports dims)
    dimension: int = 384


class RuntimeSettings(BaseModel):
    """User-editable settings persisted in SQLite `settings` table."""

    suggestions: SuggestionToggles = Field(default_factory=SuggestionToggles)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    scheduler_interval_seconds: float = 15.0
    default_timezone: str = "UTC"


class AppConfig(BaseModel):
    """Process-level configuration (paths, binding)."""

    host: str = Field(default_factory=lambda: os.environ.get("NOTES_BOT_HOST", "127.0.0.1"))
    port: int = Field(default_factory=lambda: int(os.environ.get("NOTES_BOT_PORT", "7420")))
    db_path: Path = Field(default_factory=default_db_path)
    scheduler_enabled: bool = True
    max_ephemeral_turns: int = 6
