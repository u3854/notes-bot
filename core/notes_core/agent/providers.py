"""Pluggable LLM providers: OpenAI-compatible HTTP (llama-server / APIs) and Mock."""

from __future__ import annotations

import json
import os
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
    input_tokens: int | None = None
    output_tokens: int | None = None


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

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if tools and json_schema is not None:
            raise ValueError(
                "Cannot send both `tools` and `json_schema` in one request "
                "(unsupported by llama-server)."
            )
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.top_p is not None:
            payload["top_p"] = self.config.top_p
        if self.config.top_k is not None:
            payload["top_k"] = self.config.top_k
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort
            if self.config.use_chat_template_kwargs:
                if self.config.reasoning_effort == "none":
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                else:
                    payload["chat_template_kwargs"] = {
                        "enable_thinking": True,
                        "reasoning_effort": self.config.reasoning_effort,
                    }
        if self.config.reasoning_budget is not None and self.config.use_chat_template_kwargs:
            payload["reasoning_budget"] = (
                0 if self.config.reasoning_effort == "none" else self.config.reasoning_budget
            )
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
        return payload

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _chat_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/chat/completions"

    def _models_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/models"

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMCompletion:
        url = self._chat_url()
        headers = self._build_headers()
        payload = self.build_payload(messages, tools=tools, json_schema=json_schema)

        async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                detail = resp.text[:400]
                raise httpx.HTTPStatusError(
                    f"LLM API error {resp.status_code} for {url}: {detail}",
                    request=resp.request,
                    response=resp,
                )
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
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        in_tok = usage.get("prompt_tokens")
        out_tok = usage.get("completion_tokens")
        return LLMCompletion(
            content=choice.get("content"),
            tool_calls=parsed_calls,
            raw=data,
            input_tokens=int(in_tok) if isinstance(in_tok, (int, float)) else None,
            output_tokens=int(out_tok) if isinstance(out_tok, (int, float)) else None,
        )

    async def health_check(self) -> dict[str, Any]:
        url = self._models_url()
        base_url = self.config.base_url.rstrip("/")
        headers = {k: v for k, v in self._build_headers().items() if k != "Content-Type"}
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


class SarvamProvider(OpenAICompatibleProvider):
    """Sarvam AI Chat Completion V2 provider (`https://api.sarvam.ai/v2`)."""

    DEFAULT_BASE_URL = "https://api.sarvam.ai/v2"
    DEFAULT_MODEL = "sarvam-105b"

    def _resolved_api_key(self) -> str:
        raw = (self.config.api_key or "").strip()
        if raw and raw != "local-no-key":
            return raw
        return os.environ.get("SARVAM_API_KEY", "").strip()

    def _resolved_base_url(self) -> str:
        raw = (self.config.base_url or "").strip().rstrip("/")
        if not raw or "127.0.0.1" in raw or "localhost" in raw:
            return self.DEFAULT_BASE_URL
        return raw

    def _chat_url(self) -> str:
        return f"{self._resolved_base_url()}/chat/completions"

    def _models_url(self) -> str:
        return f"{self._resolved_base_url()}/models"

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = self._resolved_api_key()
        if key:
            headers["api-subscription-key"] = key
        return headers

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if tools and json_schema is not None:
            raise ValueError("Cannot send both `tools` and `json_schema` in one request.")
        model = (self.config.model or "").strip()
        if not model or model == "local-model":
            model = self.DEFAULT_MODEL
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        # Sarvam docs recommend tuning either `temperature` or `top_p`, not both,
        # and reject llama-server-only fields (`top_k`, `chat_template_kwargs`, `reasoning_budget`).
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort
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
        return payload

    async def health_check(self) -> dict[str, Any]:
        base_url = self._resolved_base_url()
        if not self._resolved_api_key():
            return {
                "ok": False,
                "base_url": base_url,
                "provider": "sarvam",
                "error": "Missing Sarvam API key (set in Settings or SARVAM_API_KEY env var).",
            }
        result = await super().health_check()
        result["base_url"] = base_url
        result["provider"] = "sarvam"
        return result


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
    if config.provider == "sarvam":
        return SarvamProvider(config)
    return OpenAICompatibleProvider(config)
