"""Short-turn agent orchestrator with ephemeral context and strict JSON schema output."""

from __future__ import annotations

import json
import logging
from collections import deque
from datetime import UTC, datetime, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import ValidationError

from notes_core.agent.providers import LLMProvider, build_llm_provider
from notes_core.agent.schemas import (
    AgentPrompt,
    AgentResponse,
    OutputItem,
    PromptOption,
    build_response_schema,
    enforce_suggestion_toggles,
    get_allowed_prompt_kinds,
)
from notes_core.agent.tools import TOOL_DEFINITIONS, ToolDispatcher
from notes_core.agent.upsert_agent import UpsertAgent
from notes_core.config import SuggestionToggles
from notes_core.scheduler import EventHub
from notes_core.service import NotesService

logger = logging.getLogger(__name__)
MAX_TOOL_ITERATIONS = 5


def _resolve_timezone(tz_name: str | None) -> tuple[tzinfo, str]:
    """Resolve 'local', an IANA zone (e.g. 'Asia/Kolkata'), or fall back to UTC."""
    raw = (tz_name or "").strip()
    if not raw or raw.lower() == "local":
        local_dt = datetime.now().astimezone()
        tz = local_dt.tzinfo or UTC
        label = local_dt.tzname() or "local"
        return tz, label
    try:
        tz = ZoneInfo(raw)
        return tz, raw
    except ZoneInfoNotFoundError:
        logger.warning("Unknown timezone %r; falling back to UTC.", raw)
        return UTC, "UTC"


def _format_time_context(tz_name: str | None, now_utc: datetime | None = None) -> str:
    current_utc = (now_utc or datetime.now(UTC)).astimezone(UTC)
    tz, tz_label = _resolve_timezone(tz_name)
    local_dt = current_utc.astimezone(tz)
    offset = local_dt.strftime("%z")
    offset_fmt = f"{offset[:3]}:{offset[3:]}" if len(offset) == 5 else "+00:00"
    local_str = local_dt.strftime("%A, %Y-%m-%d %H:%M:%S")
    utc_str = current_utc.isoformat().replace("+00:00", "Z")
    return f"Now: {local_str} {offset_fmt} ({tz_label}) | UTC: {utc_str}"


def build_system_prompt(
    shelves: list[str],
    toggles: SuggestionToggles,
    *,
    timezone_name: str | None = "local",
    now_utc: datetime | None = None,
) -> str:
    allowed_kinds = ", ".join(get_allowed_prompt_kinds(toggles))
    shelf_list = ", ".join(shelves) if shelves else "(none)"
    time_ctx = _format_time_context(timezone_name, now_utc=now_utc)

    return (
        f"You are notes-bot, a concise user-driven notekeeper.\n"
        f"{time_ctx}\n"
        f"Shelves (immutable): {shelf_list}\n"
        "Entities: shelf:<slug>, book:<shelf>/<slug>, page:<shelf>/<slug>, "
        "event:<YYYY-MM-DD>/<slug> (no reminders), todo:<scope>/<slug>, "
        "rem:<YYYY-MM-DD>/<slug>.\n"
        "Strict rules:\n"
        "- Interpret relative dates/times ('tomorrow 9 AM', 'next Monday') in the user's "
        "local timezone above and convert to ISO-8601 UTC when calling tools.\n"
        "- Do ONLY what was asked; stop after it succeeds.\n"
        "- ONLY call upsert_page/upsert_book/request_delete_page/create_todo/"
        "create_reminder/create_event when explicitly asked.\n"
        "- Use upsert_page for both saving new pages and updating existing ones "
        "(pass target_pointer when updating a known page).\n"
        "- Same-topic pages are allowed on different shelves. Within one shelf, keep ONE "
        "canonical page per topic and reuse its pointer across multiple books (do not "
        "duplicate pages for different books).\n"
        "- request_delete_page NEVER deletes immediately; it emits a confirmation prompt.\n"
        "- Never invent extra reference notes, create shelves, use a todo as a workaround, "
        "or persist casual chat.\n"
        "- Put ALL retrieved/created content in `output` cards with exact pointers.\n"
        "- Keep `response` to a tiny status phrase (≤8 words, e.g. 'Saved.', 'Found 1 note.'). "
        "Never repeat note bodies/commands in `response`.\n"
        "- Set `prompt` to null unless a user choice is needed.\n"
        f"- Allowed prompt.kind: {allowed_kinds}.\n"
        "Respond strictly with JSON matching the schema."
    )


class AgentOrchestrator:
    """Runs bounded tool-calling turns; keeps only an ephemeral sliding window in memory."""

    def __init__(
        self,
        service: NotesService,
        *,
        provider: LLMProvider | None = None,
        hub: EventHub | None = None,
        max_ephemeral_turns: int = 4,
    ) -> None:
        self.service = service
        self._explicit_provider = provider
        self.hub = hub
        self.upsert_agent = UpsertAgent(service, provider_getter=self._get_provider)
        self.dispatcher = ToolDispatcher(service, upsert_agent=self.upsert_agent)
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
            {
                "role": "system",
                "content": build_system_prompt(
                    shelves,
                    toggles,
                    timezone_name=settings.default_timezone,
                ),
            },
            *list(self._history),
            {"role": "user", "content": user_message},
        ]

        final_content: str | None = None
        turn_tool_results: list[dict[str, Any]] = []
        for _ in range(MAX_TOOL_ITERATIONS):
            # Never combine `tools` and `json_schema` in the same request —
            # llama-server rejects requests that supply both together.
            completion = await provider.complete(
                messages,
                tools=TOOL_DEFINITIONS,
                json_schema=None,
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
                logger.info("Agent tool call: %s(%s)", tc.name, tc.arguments)
                tool_result = await self.dispatcher.adispatch(tc.name, tc.arguments)
                logger.info(
                    "Agent tool result: %s -> ok=%s action=%s",
                    tc.name,
                    tool_result.get("ok"),
                    tool_result.get("action"),
                )
                turn_tool_results.append({"tool": tc.name, "output": tool_result})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(tool_result),
                    }
                )

        # If the model already emitted valid schema JSON on exit, skip an extra round-trip.
        parsed = _try_parse_agent_response(final_content) if final_content else None
        if parsed is None:
            # Lean formatting prompt (no redundant history or tool schemas) to fit 4K contexts.
            format_context = {
                "user_request": user_message,
                "tool_results": turn_tool_results,
                "draft_reply": final_content or "",
                "allowed_prompt_kinds": get_allowed_prompt_kinds(toggles),
            }
            format_messages = [
                {
                    "role": "system",
                    "content": (
                        "Format the final answer strictly as JSON matching the schema. "
                        "Keep `response` ultra-minimal (≤8 words, e.g. 'Saved.', 'Found 1 note.'); "
                        "put actual content ONLY in `output` cards from tool_results. "
                        "Set `prompt` to null unless a user decision is genuinely needed."
                    ),
                },
                {"role": "user", "content": json.dumps(format_context)},
            ]
            completion = await provider.complete(
                format_messages,
                tools=None,
                json_schema=schema,
            )
            parsed = _parse_agent_response(completion.content or "")

        enforced = enforce_suggestion_toggles(parsed, toggles)
        enforced = _backfill_from_tool_results(
            enforced, turn_tool_results, service=self.service, hub=self.hub
        )

        # Keep compact ephemeral window in RAM only (never written to Library)
        ptrs = [item.pointer for item in enforced.output if item.pointer]
        compact_reply = enforced.response
        if ptrs:
            compact_reply = f"{compact_reply} [pointers: {', '.join(ptrs)}]"
        self._history.append({"role": "user", "content": user_message})
        self._history.append({"role": "assistant", "content": compact_reply})
        return enforced


def _strip_code_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _try_parse_agent_response(raw_text: str) -> AgentResponse | None:
    cleaned = _strip_code_fences(raw_text)
    if not cleaned:
        return None
    try:
        data = json.loads(cleaned)
        if not isinstance(data, dict) or "response" not in data:
            return None
        return AgentResponse.model_validate(data)
    except (json.JSONDecodeError, ValidationError):
        return None


def _parse_agent_response(raw_text: str) -> AgentResponse:
    parsed = _try_parse_agent_response(raw_text)
    if parsed is not None:
        return parsed
    cleaned = _strip_code_fences(raw_text)
    fallback = cleaned or "Done."
    if len(fallback) > 120:
        fallback = fallback[:117].rstrip() + "..."
    return AgentResponse(
        response=fallback,
        prompt=None,
        output=[],
    )


def _backfill_from_tool_results(
    resp: AgentResponse,
    turn_tool_results: list[dict[str, Any]],
    *,
    service: NotesService | None = None,
    hub: EventHub | None = None,
) -> AgentResponse:
    """Deterministically attach structured cards and persisted confirm_action prompts."""
    existing_pointers = {item.pointer for item in resp.output if item.pointer}
    has_calc = any(item.kind == "calculation_result" for item in resp.output)
    additions: list[OutputItem] = []
    prompt = resp.prompt

    for entry in turn_tool_results:
        tool_name = entry.get("tool", "")
        payload = entry.get("output") or {}

        if tool_name == "request_delete_page" and payload.get("ok"):
            prec = payload.get("prompt_record") or {}
            ppayload = prec.get("payload") or {}
            options = [
                PromptOption(id=opt["id"], label=opt["label"])
                for opt in ppayload.get("options") or []
            ] or [
                PromptOption(id="confirm_delete", label="Confirm Delete"),
                PromptOption(id="cancel", label="Cancel"),
            ]
            prompt_payload = {**ppayload, "prompt_id": prec.get("id")}
            if hub is not None and prec:
                hub.publish("prompt_created", prec)
            prompt = AgentPrompt(
                kind="confirm_action",
                message=ppayload.get("message") or "Confirm deleting this page?",
                options=options,
                payload=prompt_payload,
            )
            continue

        if payload.get("conflict"):
            entity_kind = payload.get("entity_kind", "page")
            existing_ptr = payload.get("existing_pointer")
            existing_title = payload.get(
                "existing_title", existing_ptr or f"existing {entity_kind}"
            )
            update_label = "Link to existing" if entity_kind == "book" else "Update existing"
            new_label = "Create new book" if entity_kind == "book" else "Save new copy"
            message = payload.get("error") or (
                f"'{existing_title}' already exists at {existing_ptr}. "
                f"{update_label} or {new_label.lower()}?"
            )
            options = [
                PromptOption(id="update", label=update_label),
                PromptOption(id="save_copy", label=new_label),
                PromptOption(id="cancel", label="Cancel"),
            ]
            prompt_payload: dict[str, Any] = {
                "action": f"upsert_{entity_kind}",
                "entity_kind": entity_kind,
                "existing_pointer": existing_ptr,
                "related_pointers": payload.get("related_pointers") or [existing_ptr],
                "candidate": payload.get("candidate") or {},
                "blocked_by": payload.get("blocked_by"),
                "message": message,
                "options": [opt.model_dump() for opt in options],
            }
            if service is not None:
                prec = service.prompts.create("confirm_action", prompt_payload)
                prompt_payload["prompt_id"] = prec.id
                if hub is not None:
                    hub.publish("prompt_created", prec.model_dump())
            prompt = AgentPrompt(
                kind="confirm_action",
                message=message,
                options=options,
                payload=prompt_payload,
            )
            continue

        if not payload.get("ok"):
            continue
        result = payload.get("result")
        if not isinstance(result, dict):
            continue

        if tool_name == "calculate" and not has_calc:
            additions.append(
                OutputItem(
                    kind="calculation_result",
                    title=str(result.get("expression", "Calculation")),
                    body=str(result.get("value", "")),
                )
            )
            has_calc = True
            continue

        ptr = result.get("pointer")
        if not isinstance(ptr, str) or ptr in existing_pointers:
            continue

        card = _entity_dict_to_card(result, already_existed=bool(payload.get("already_existed")))
        if card is not None:
            additions.append(card)
            existing_pointers.add(ptr)

    if not additions and prompt is resp.prompt:
        return resp
    return resp.model_copy(
        update={
            "output": [*resp.output, *additions],
            "prompt": prompt,
        }
    )


def _entity_dict_to_card(
    data: dict[str, Any], *, already_existed: bool = False
) -> OutputItem | None:
    ptr = data.get("pointer")
    if not isinstance(ptr, str):
        return None
    meta: dict[str, Any] = {"already_existed": True} if already_existed else {}
    if ptr.startswith("page:"):
        return OutputItem(
            kind="page_card",
            pointer=ptr,
            title=str(data.get("title", ptr)),
            body=str(data.get("body", "")),
            meta=meta,
        )
    if ptr.startswith("book:"):
        return OutputItem(
            kind="book_card",
            pointer=ptr,
            title=str(data.get("title", ptr)),
            body=str(data.get("description", "")),
            meta=meta,
        )
    if ptr.startswith("event:"):
        meta["start_at"] = data.get("start_at")
        return OutputItem(
            kind="event_card",
            pointer=ptr,
            title=str(data.get("title", ptr)),
            body=str(data.get("description", "")),
            meta=meta,
        )
    if ptr.startswith("todo:"):
        meta["status"] = data.get("status")
        if data.get("due_at"):
            meta["due_at"] = data["due_at"]
        return OutputItem(
            kind="todo_card",
            pointer=ptr,
            title=str(data.get("title", ptr)),
            body=str(data.get("notes", "")),
            meta=meta,
        )
    if ptr.startswith("rem:"):
        meta["trigger_at"] = data.get("trigger_at")
        meta["targets"] = [
            t.get("pointer") for t in data.get("targets") or [] if isinstance(t, dict)
        ]
        return OutputItem(
            kind="reminder_card",
            pointer=ptr,
            title=str(data.get("message", ptr)),
            body=str(data.get("trigger_at", "")),
            meta=meta,
        )
    return None
