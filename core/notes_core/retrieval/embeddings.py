"""Pluggable embedding providers: fastembed (local ONNX) and OpenAI-compatible HTTP."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import httpx

from notes_core.config import EmbeddingConfig

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    """Abstract dense text embedding provider."""

    name: str
    model_name: str

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into float vectors."""

    @property
    def enabled(self) -> bool:
        return True


class NullEmbeddingProvider(EmbeddingProvider):
    """No-op provider enabling pure FTS5 retrieval when embeddings are disabled."""

    name = "none"
    model_name = "none"

    @property
    def enabled(self) -> bool:
        return False

    def embed(self, texts: list[str]) -> list[list[float]]:
        return []


class FastEmbedProvider(EmbeddingProvider):
    """Option B: In-process local ONNX embeddings via `fastembed`."""

    name = "fastembed"

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]

            kwargs = {"model_name": self.model_name}
            if self.cache_dir:
                kwargs["cache_dir"] = self.cache_dir
            self._model = TextEmbedding(**kwargs)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_loaded()
        return [vec.tolist() for vec in model.embed(texts)]


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """Option A: OpenAI-compatible `/v1/embeddings` HTTP client (llama-server or cloud API)."""

    name = "openai_compatible"

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "local-no-key",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.base_url}/embeddings"
        payload = {"model": self.model_name, "input": texts}
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        items = sorted(data["data"], key=lambda item: item.get("index", 0))
        return [list(item["embedding"]) for item in items]


def build_embedding_provider(config: EmbeddingConfig) -> EmbeddingProvider:
    """Instantiate configured embedding provider with graceful fallback."""
    if config.provider == "none":
        return NullEmbeddingProvider()
    if config.provider == "fastembed":
        try:
            import fastembed  # noqa: F401
        except ImportError:
            logger.warning(
                "fastembed is not installed; falling back to FTS5-only retrieval. "
                "Install with `uv sync --extra fastembed` or switch embeddings.provider "
                "to 'openai_compatible'."
            )
            return NullEmbeddingProvider()
        return FastEmbedProvider(
            model_name=config.fastembed_model,
            cache_dir=config.fastembed_cache_dir,
        )
    if config.provider == "openai_compatible":
        return OpenAICompatibleEmbeddingProvider(
            base_url=config.base_url,
            model_name=config.model,
            api_key=config.api_key,
            timeout_seconds=config.timeout_seconds,
        )
    raise ValueError(f"Unsupported embedding provider: {config.provider}")
