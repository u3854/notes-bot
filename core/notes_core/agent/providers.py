"""Pluggable LLM providers: OpenAI-compatible HTTP (llama-server / APIs) and Mock."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from notes_core.config import LLMConfig


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMCompletion:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    """Abstract chat-completion provider supporting tools and JSON schema output."""

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMCompletion:
        """Run one chat-completion turn."""

    async def health_check(self) -> dict[str, Any]:
        return {"ok": True}


class OpenAICompatibleProvider(LLMProvider):
    """Works with local `llama-server` and any OpenAI-compatible cloud API."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMCompletion:
        base_url = self.config.base_url.rstrip("/")
        url = f"{base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "notes_bot_response",
                    "strict": False,
                    "schema": json_schema,
                },
            }

        async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]["message"]
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(choice.get("tool_calls") or []):
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            parsed_calls.append(
                ToolCall(
                    id=tc.get("id") or f"call_{idx}",
                    name=fn["name"],
                    arguments=args,
                )
            )
        return LLMCompletion(
            content=choice.get("content"),
            tool_calls=parsed_calls,
            raw=data,
        )

    async def health_check(self) -> dict[str, Any]:
        base_url = self.config.base_url.rstrip("/")
        url = f"{base_url}/models"
        headers = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(url, headers=headers)
                return {
                    "ok": resp.status_code < 400,
                    "status_code": resp.status_code,
                    "base_url": base_url,
                }
        except Exception as exc:
            return {"ok": False, "base_url": base_url, "error": str(exc)}


class MockLLMProvider(LLMProvider):
    """Deterministic scripted provider for automated tests."""

    def __init__(self, responses: list[LLMCompletion] | None = None) -> None:
        self.responses: list[LLMCompletion] = list(responses or [])
        self.recorded_calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMCompletion:
        self.recorded_calls.append(
            {
                "messages": messages,
                "tools": tools,
                "json_schema": json_schema,
            }
        )
        if not self.responses:
            return LLMCompletion(
                content=json.dumps(
                    {
                        "response": "Done.",
                        "prompt": None,
                        "output": [],
                    }
                )
            )
        return self.responses.pop(0)


def build_llm_provider(config: LLMConfig) -> LLMProvider:
    if config.provider == "mock":
        return MockLLMProvider()
    return OpenAICompatibleProvider(config)
