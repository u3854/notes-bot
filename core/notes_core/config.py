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

    provider: Literal["openai_compatible", "sarvam", "mock"] = "openai_compatible"
    base_url: str = Field(
        default="http://127.0.0.1:9931/v1",
        description="Base URL for llama-server, Sarvam (/v2), or any OpenAI-compatible API.",
    )
    api_key: str = Field(
        default="local-no-key",
        description="API key (unused by llama-server; Sarvam falls back to SARVAM_API_KEY env).",
    )
    model: str = Field(default="local-model", description="Model identifier sent to the API.")
    timeout_seconds: float = 180.0
    max_tokens: int = 1024
    # Gemma 4 recommended sampling defaults
    temperature: float = 1.0
    top_p: float | None = 0.95
    top_k: int | None = Field(
        default=64,
        description="Top-k sampling (Gemma 4 / llama-server default: 64; set null for cloud APIs).",
    )
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = Field(
        default="none",
        description="Reasoning effort for Gemma 4 / llama-server ('none' disables thinking for "
        "fast 4K-context turns; set 'low'|'medium'|'high' to enable thinking).",
    )
    reasoning_budget: int | None = Field(
        default=512,
        ge=0,
        description="Optional max thinking tokens cap sent to llama-server when thinking is on.",
    )
    use_chat_template_kwargs: bool = Field(
        default=True,
        description="Also pass reasoning_effort / enable_thinking inside chat_template_kwargs "
        "for llama-server Jinja templates (disable for strict cloud APIs).",
    )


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


class UpsertConfig(BaseModel):
    """Policy governing the UpsertAgent sub-agent for Pages and Books."""

    auto_update_existing: bool = Field(
        default=False,
        description=(
            "Conservative by default (False): when closely related items exist, ask the user "
            "before updating. Set True to allow UpsertAgent to auto-update high-confidence matches."
        ),
    )
    related_limit: int = Field(default=5, ge=1, le=20)
    similarity_block_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description=(
            "Deterministic dense cosine similarity threshold at or above which creating a new "
            "Page/Book is blocked and downgraded to ask_user (unless allow_duplicate=True)."
        ),
    )
    keyword_overlap_threshold: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description=(
            "Deterministic token Jaccard overlap threshold at or above which creating a new "
            "Page/Book is blocked and downgraded to ask_user (unless allow_duplicate=True)."
        ),
    )


class RuntimeSettings(BaseModel):
    """User-editable settings persisted in SQLite `settings` table."""

    suggestions: SuggestionToggles = Field(default_factory=SuggestionToggles)
    upsert: UpsertConfig = Field(default_factory=UpsertConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    scheduler_interval_seconds: float = 15.0
    default_timezone: str = "local"


class AppConfig(BaseModel):
    """Process-level configuration (paths, binding)."""

    host: str = Field(default_factory=lambda: os.environ.get("NOTES_BOT_HOST", "127.0.0.1"))
    port: int = Field(default_factory=lambda: int(os.environ.get("NOTES_BOT_PORT", "7420")))
    db_path: Path = Field(default_factory=default_db_path)
    scheduler_enabled: bool = True
    max_ephemeral_turns: int = 4
