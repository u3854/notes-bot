"""Short-turn agent orchestrator with ephemeral context and strict JSON schema output."""

from __future__ import annotations

import json
from collections import deque
from typing import Any

from pydantic import ValidationError

from notes_core.agent.providers import LLMProvider, build_llm_provider
from notes_core.agent.schemas import (
    AgentResponse,
    build_response_schema,
    enforce_suggestion_toggles,
    get_allowed_prompt_kinds,
)
from notes_core.agent.tools import TOOL_DEFINITIONS, ToolDispatcher
from notes_core.config import SuggestionToggles
from notes_core.service import NotesService

MAX_TOOL_ITERATIONS = 5


def build_system_prompt(shelves: list[str], toggles: SuggestionToggles) -> str:
    allowed_kinds = ", ".join(get_allowed_prompt_kinds(toggles))
    disabled: list[str] = []
    if not toggles.suggest_save_note:
        disabled.append("suggest_save_note")
    if not toggles.suggest_new_book:
        disabled.append("suggest_new_book")
    if not toggles.suggest_new_shelf:
        disabled.append("suggest_new_shelf")
    disabled_note = (
        f"Disabled suggestion kinds (NEVER emit): {', '.join(disabled)}."
        if disabled
        else "All proactive suggestion kinds are enabled."
    )
    shelf_list = ", ".join(shelves) if shelves else "(none yet)"

    return (
        "You are notes-bot, a concise user-driven personal notekeeper — NOT a chatbot.\n"
        "You manage four primitives addressed by readable pointers:\n"
        "- Library: shelf:<slug> (IMMUTABLE to you), book:<shelf>/<slug>, page:<shelf>/<slug>\n"
        "- Calendar: event:<YYYY-MM-DD>/<slug> (NO built-in reminders)\n"
        "- To-dos: todo:<scope>/<slug>\n"
        "- Reminders: rem:<YYYY-MM-DD>/<slug> (independent, can target 0..N pointers)\n\n"
        f"Current shelves: {shelf_list}\n"
        "Rules:\n"
        "1. Only save a Page when the user explicitly instructs you (e.g. 'remember this').\n"
        "2. Never invent or silently create Shelves — shelves are immutable to you.\n"
        "3. Never persist mundane conversation.\n"
        "4. Always include readable pointers inside `output` cards for stored items.\n"
        "5. Keep `response` short and direct in plain English.\n"
        f"6. Allowed prompt.kind values: {allowed_kinds}.\n"
        f"7. {disabled_note}\n"
        "Return ONLY valid JSON matching the required response schema."
    )


class AgentOrchestrator:
    """Runs bounded tool-calling turns; keeps only an ephemeral sliding window in memory."""

    def __init__(
        self,
        service: NotesService,
        *,
        provider: LLMProvider | None = None,
        max_ephemeral_turns: int = 6,
    ) -> None:
        self.service = service
        self._explicit_provider = provider
        self.dispatcher = ToolDispatcher(service)
        self._history: deque[dict[str, str]] = deque(maxlen=max_ephemeral_turns * 2)

    def clear_ephemeral_history(self) -> None:
        self._history.clear()

    def _get_provider(self) -> LLMProvider:
        if self._explicit_provider is not None:
            return self._explicit_provider
        return build_llm_provider(self.service.get_settings().llm)

    async def run_turn(self, user_message: str) -> AgentResponse:
        settings = self.service.get_settings()
        toggles = settings.suggestions
        shelves = [s.pointer for s in self.service.library.list_shelves()]
        schema = build_response_schema(toggles)
        provider = self._get_provider()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(shelves, toggles)},
            *list(self._history),
            {"role": "user", "content": user_message},
        ]

        final_content: str | None = None
        for _ in range(MAX_TOOL_ITERATIONS):
            completion = await provider.complete(
                messages,
                tools=TOOL_DEFINITIONS,
                json_schema=schema,
            )
            if not completion.tool_calls:
                final_content = completion.content or ""
                break

            assistant_tool_msg: dict[str, Any] = {
                "role": "assistant",
                "content": completion.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in completion.tool_calls
                ],
            }
            messages.append(assistant_tool_msg)

            for tc in completion.tool_calls:
                tool_result = self.dispatcher.dispatch(tc.name, tc.arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(tool_result),
                    }
                )
        else:
            # Final wrap-up without tools if tool loop hit iteration cap
            completion = await provider.complete(messages, tools=None, json_schema=schema)
            final_content = completion.content or ""

        parsed = _parse_agent_response(final_content or "")
        enforced = enforce_suggestion_toggles(parsed, toggles)

        # Keep ephemeral short window only in RAM (never written to Library)
        self._history.append({"role": "user", "content": user_message})
        self._history.append({"role": "assistant", "content": enforced.model_dump_json()})
        return enforced


def _parse_agent_response(raw_text: str) -> AgentResponse:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        data = json.loads(cleaned)
        return AgentResponse.model_validate(data)
    except (json.JSONDecodeError, ValidationError):
        return AgentResponse(
            response=cleaned or "I couldn't produce a structured response.",
            prompt=None,
            output=[],
        )
