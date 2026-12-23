"""Short-turn agent orchestrator with ephemeral context and strict JSON schema output."""

from __future__ import annotations

import json
import logging
import time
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
    ToolTraceEntry,
    build_response_schema,
    enforce_suggestion_toggles,
    get_allowed_prompt_kinds,
)
from notes_core.agent.tool_router import ToolRouter
from notes_core.agent.tools import TOOL_DEFINITIONS, ToolDispatcher
from notes_core.agent.upsert_agent import UpsertAgent
from notes_core.config import SuggestionToggles
from notes_core.scheduler import EventHub
from notes_core.service import NotesService

logger = logging.getLogger(__name__)
MAX_TOOL_ITERATIONS = 5

# Single-step mutating/compute tools: stop the tool loop after the iteration succeeds
# so small local models don't wander into unrelated follow-up calls.
TERMINAL_TOOLS: frozenset[str] = frozenset(
    {
        "upsert_page",
        "upsert_book",
        "request_delete_page",
        "add_page_to_book",
        "create_event",
        "update_event",
        "resolve_event_occurrence",
        "create_todo",
        "update_todo",
        "complete_todo",
        "create_reminder",
        "update_reminder",
        "dismiss_reminder",
        "calculate",
    }
)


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
        "- For relative reminders ('in 10 minutes', 'in 2 hours'), pass delay_minutes "
        "to create_reminder instead of trigger_at.\n"
        "- For wall-clock dates/times ('tomorrow 9 AM', 'next Monday'), pass local ISO time "
        "in the user's timezone WITHOUT 'Z' (or with offset) — NEVER put 'Z' on a local time.\n"
        "- Do ONLY what was asked; once it succeeds, respond immediately with NO more tool calls.\n"
        "- NEVER search, list books/shelves, or link pages unless the user explicitly asked to "
        "find or link an existing item.\n"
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
        "When the tool result(s) answer the request, STOP calling tools and reply with one "
        "short plain sentence (e.g. 'Done.')."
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
        max_tool_iterations: int = MAX_TOOL_ITERATIONS,
    ) -> None:
        self.service = service
        self._explicit_provider = provider
        self.hub = hub
        self.max_tool_iterations = max(1, max_tool_iterations)
        self.upsert_agent = UpsertAgent(service, provider_getter=self._get_provider)
        self.dispatcher = ToolDispatcher(service, upsert_agent=self.upsert_agent)
        self.tool_router = ToolRouter(lambda: self.service.search_index.embedding_provider)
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

        selected_tools = self.tool_router.select_tools(user_message)
        final_content: str | None = None
        turn_tool_results: list[dict[str, Any]] = []
        turn_trace: list[ToolTraceEntry] = []
        for _ in range(self.max_tool_iterations):
            # Never combine `tools` and `json_schema` in the same request —
            # llama-server rejects requests that supply both together.
            completion = await provider.complete(
                messages,
                tools=selected_tools,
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

            all_terminal_ok = True
            for tc in completion.tool_calls:
                logger.info("Agent tool call: [main] %s(%s)", tc.name, tc.arguments)
                sub_trace: list[dict[str, Any]] = []
                t0 = time.perf_counter()
                tool_result = await self.dispatcher.adispatch(
                    tc.name, tc.arguments, trace_entries=sub_trace
                )
                duration_ms = int((time.perf_counter() - t0) * 1000)
                logger.info(
                    "Agent tool result: [main] %s -> ok=%s action=%s (%dms)",
                    tc.name,
                    tool_result.get("ok"),
                    tool_result.get("action"),
                    duration_ms,
                )
                turn_tool_results.append({"tool": tc.name, "output": tool_result})
                turn_trace.append(
                    _build_trace_entry(
                        tc.name, tc.arguments, tool_result, duration_ms, agent_id="main"
                    )
                )
                for st in sub_trace:
                    turn_trace.append(ToolTraceEntry.model_validate(st))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(_compact_tool_result_for_llm(tool_result)),
                    }
                )
                if tc.name not in TERMINAL_TOOLS or not (
                    tool_result.get("ok") or tool_result.get("conflict")
                ):
                    all_terminal_ok = False

            if all_terminal_ok:
                break

        # If the model already emitted valid schema JSON on exit, skip an extra round-trip.
        parsed = _try_parse_agent_response(final_content) if final_content else None
        has_proactive_toggles = (
            toggles.suggest_save_note
            or toggles.suggest_new_book
            or toggles.suggest_new_shelf
        )
        if parsed is None and not has_proactive_toggles:
            # All cards & confirm_action prompts are backfilled deterministically from
            # turn_tool_results, so when proactive suggestion toggles are off we skip
            # the extra Phase B schema round-trip (~1K tokens + 1 latency hop).
            parsed = _parse_agent_response(final_content or "", turn_tool_results)
        elif parsed is None:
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
            parsed = _parse_agent_response(completion.content or "", turn_tool_results)
        elif _looks_like_json_leak(parsed.response):
            parsed = parsed.model_copy(
                update={"response": _summarize_tool_results(turn_tool_results)}
            )

        enforced = enforce_suggestion_toggles(parsed, toggles)
        enforced = _strip_hallucinated_tool_cards(enforced)
        enforced = _backfill_from_tool_results(
            enforced, turn_tool_results, service=self.service, hub=self.hub
        )
        enforced = enforced.model_copy(update={"trace": turn_trace})

        # Keep compact ephemeral window in RAM only (never written to Library)
        ptrs = [item.pointer for item in enforced.output if item.pointer]
        compact_reply = enforced.response
        if ptrs:
            compact_reply = f"{compact_reply} [pointers: {', '.join(ptrs)}]"
        self._history.append({"role": "user", "content": user_message})
        self._history.append({"role": "assistant", "content": compact_reply})
        return enforced


_TOOL_NAMES: frozenset[str] = frozenset(t["function"]["name"] for t in TOOL_DEFINITIONS)


def _strip_hallucinated_tool_cards(resp: AgentResponse) -> AgentResponse:
    """Drop fake `command_snippet` cards where the LLM echoed a tool name (e.g. `search_items`)."""
    if not resp.output:
        return resp
    cleaned = [
        item
        for item in resp.output
        if not (
            item.pointer is None
            and item.kind == "command_snippet"
            and (item.title.strip() in _TOOL_NAMES or item.body.strip() in _TOOL_NAMES)
        )
    ]
    if len(cleaned) == len(resp.output):
        return resp
    return resp.model_copy(update={"output": cleaned})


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


def _looks_like_json_leak(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    return (
        s.startswith("{")
        or s.startswith("[")
        or '"prompt"' in s
        or '"output"' in s
        or '"kind"' in s
        or '"response"' in s
    )


def _extract_json_object(raw_text: str) -> str | None:
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start != -1 and end > start:
        return raw_text[start : end + 1]
    return None


def _summarize_tool_results(turn_tool_results: list[dict[str, Any]]) -> str:
    if not turn_tool_results:
        return "Done."
    last = turn_tool_results[-1]
    tool = last.get("tool", "")
    out = last.get("output") or {}
    if out.get("conflict"):
        return "Confirm action."
    if tool == "create_reminder" and out.get("ok"):
        return "Reminder set."
    if tool == "create_event" and out.get("ok"):
        return "Event added."
    if tool == "create_todo" and out.get("ok"):
        return "To-do added."
    if tool == "complete_todo" and out.get("ok"):
        return "Marked done."
    if tool == "upsert_page" and out.get("ok"):
        if out.get("action") == "noop":
            return "Already saved."
        if out.get("action") == "update_existing":
            return "Updated."
        return "Saved."
    if tool == "upsert_book" and out.get("ok"):
        return "Book updated." if out.get("action") == "update_existing" else "Book saved."
    if tool == "request_delete_page" and out.get("ok"):
        return "Confirm deletion."
    if tool == "calculate" and out.get("ok"):
        val = (out.get("result") or {}).get("value")
        return f"{val}." if val is not None else "Calculated."
    if tool == "search_items" and out.get("ok"):
        count = len(out.get("result") or [])
        return f"Found {count} item(s)."
    return "Done."


def _compact_tool_result_for_llm(tool_result: dict[str, Any]) -> dict[str, Any]:
    """Strip empty optional fields (e.g. `targets: []`) so models aren't baited to fill them."""
    compact = dict(tool_result)
    res = compact.get("result")
    if isinstance(res, dict):
        cleaned = {
            k: v
            for k, v in res.items()
            if not (v is None or v == [] or v == "")
        }
        compact["result"] = cleaned
    return compact


def _build_trace_entry(
    tool_name: str,
    arguments: dict[str, Any],
    result: dict[str, Any],
    duration_ms: int,
    *,
    agent_id: str = "main",
) -> ToolTraceEntry:
    summary = ""
    res_obj = result.get("result")
    if isinstance(res_obj, dict) and isinstance(res_obj.get("pointer"), str):
        summary = res_obj["pointer"]
    elif isinstance(res_obj, list):
        summary = f"{len(res_obj)} result(s)"
    elif result.get("existing_pointer"):
        summary = f"conflict: {result['existing_pointer']}"
    elif result.get("error"):
        summary = str(result["error"])[:80]
    elif tool_name == "request_delete_page":
        summary = str((result.get("impact") or {}).get("pointer", ""))
    elif tool_name == "calculate" and isinstance(res_obj, dict):
        summary = f"{res_obj.get('expression')} = {res_obj.get('value')}"
    return ToolTraceEntry(
        agent_id=agent_id,
        tool=tool_name,
        arguments=arguments,
        ok=bool(result.get("ok")),
        action=result.get("action"),
        summary=summary,
        duration_ms=duration_ms,
    )


def _try_parse_agent_response(raw_text: str) -> AgentResponse | None:
    cleaned = _strip_code_fences(raw_text)
    if not cleaned:
        return None
    candidates = [cleaned]
    extracted = _extract_json_object(cleaned)
    if extracted and extracted != cleaned:
        candidates.append(extracted)
    for cand in candidates:
        try:
            data = json.loads(cand)
            if not isinstance(data, dict) or "response" not in data:
                continue
            return AgentResponse.model_validate(data)
        except (json.JSONDecodeError, ValidationError):
            continue
    return None


def _parse_agent_response(
    raw_text: str,
    turn_tool_results: list[dict[str, Any]] | None = None,
) -> AgentResponse:
    parsed = _try_parse_agent_response(raw_text)
    if parsed is not None:
        if _looks_like_json_leak(parsed.response):
            return parsed.model_copy(
                update={"response": _summarize_tool_results(turn_tool_results or [])}
            )
        return parsed
    cleaned = _strip_code_fences(raw_text)
    if not cleaned or _looks_like_json_leak(cleaned):
        fallback = _summarize_tool_results(turn_tool_results or [])
    else:
        fallback = cleaned
        if len(fallback) > 120:
            fallback = fallback[:117].rstrip() + "..."
    return AgentResponse(
        response=fallback,
        prompt=None,
        output=[],
    )


_LOOKUP_TOOLS: frozenset[str] = frozenset(
    {"search_items", "get_item", "list_shelves", "list_books"}
)
_NO_CARD_TOOLS: frozenset[str] = frozenset(
    {"dismiss_reminder", "complete_todo", "resolve_event_occurrence", "request_delete_page"}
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
    has_non_lookup = any(
        e.get("tool") not in _LOOKUP_TOOLS and (e.get("output") or {}).get("ok")
        for e in turn_tool_results
    )
    only_no_card_actions = has_non_lookup and all(
        e.get("tool") in (_LOOKUP_TOOLS | _NO_CARD_TOOLS) for e in turn_tool_results
    )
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
        # Don't show cards for dismissed/completed/resolved/delete-request actions,
        # and don't show intermediate lookup hits when a mutation tool ran in the same turn.
        if tool_name in _NO_CARD_TOOLS or (has_non_lookup and tool_name in _LOOKUP_TOOLS):
            continue
        result = payload.get("result")
        if isinstance(result, list):
            for entry_item in result[:10]:
                if not isinstance(entry_item, dict):
                    continue
                ptr = entry_item.get("pointer")
                if not isinstance(ptr, str) or ptr in existing_pointers:
                    continue
                entity_data = entry_item
                if service is not None and tool_name == "search_items":
                    try:
                        entity_data = service.get_entity_dict(ptr)
                    except Exception:
                        entity_data = entry_item
                card = _entity_dict_to_card(entity_data) or _search_hit_to_card(entry_item)
                if card is not None:
                    additions.append(card)
                    existing_pointers.add(ptr)
            continue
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

    if only_no_card_actions:
        return resp.model_copy(update={"output": [], "prompt": prompt})

    if not additions and prompt is resp.prompt:
        return resp
    return resp.model_copy(
        update={
            "output": [*resp.output, *additions],
            "prompt": prompt,
        }
    )


def _search_hit_to_card(hit: dict[str, Any]) -> OutputItem | None:
    ptr = hit.get("pointer")
    if not isinstance(ptr, str):
        return None
    title = str(hit.get("title") or hit.get("name") or ptr)
    body = str(hit.get("snippet") or hit.get("description") or "")
    temporal = hit.get("temporal_at")
    meta: dict[str, Any] = {}
    if ptr.startswith("page:"):
        return OutputItem(kind="page_card", pointer=ptr, title=title, body=body, meta=meta)
    if ptr.startswith("book:"):
        return OutputItem(kind="book_card", pointer=ptr, title=title, body=body, meta=meta)
    if ptr.startswith("event:"):
        if temporal:
            meta["start_at"] = temporal
        return OutputItem(kind="event_card", pointer=ptr, title=title, body=body, meta=meta)
    if ptr.startswith("todo:"):
        if temporal:
            meta["due_at"] = temporal
        return OutputItem(kind="todo_card", pointer=ptr, title=title, body=body, meta=meta)
    if ptr.startswith("rem:"):
        if temporal:
            meta["trigger_at"] = temporal
        return OutputItem(
            kind="reminder_card",
            pointer=ptr,
            title=title,
            body=str(temporal or body),
            meta=meta,
        )
    return OutputItem(kind="entity_list", pointer=ptr, title=title, body=body, meta=meta)


def _entity_dict_to_card(
    data: dict[str, Any], *, already_existed: bool = False
) -> OutputItem | None:
    ptr = data.get("pointer")
    if not isinstance(ptr, str):
        return None
    meta: dict[str, Any] = {"already_existed": True} if already_existed else {}
    if ptr.startswith("shelf:"):
        return OutputItem(
            kind="entity_list",
            pointer=ptr,
            title=str(data.get("name", ptr)),
            body=str(data.get("description", "")),
            meta=meta,
        )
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
