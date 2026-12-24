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

from notes_core.agent.planner import (
    ExecutionPlan,
    PlannedTask,
    get_domain_tools,
    parse_execution_plan,
)
from notes_core.agent.prompts import build_planner_prompt, build_subagent_prompt
from notes_core.agent.providers import LLMProvider, build_llm_provider
from notes_core.agent.schemas import (
    AgentPrompt,
    AgentResponse,
    OutputItem,
    PromptOption,
    ToolTraceEntry,
    enforce_suggestion_toggles,
)
from notes_core.agent.tools import TOOL_DEFINITIONS, ToolDispatcher
from notes_core.agent.upsert_agent import UpsertAgent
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
    toggles: Any = None,
    *,
    timezone_name: str | None = "local",
    now_utc: datetime | None = None,
) -> str:
    """Backwards-compatible helper returning the main planner system prompt."""
    time_ctx = _format_time_context(timezone_name, now_utc=now_utc)
    return build_planner_prompt(shelves, time_ctx)


class AgentOrchestrator:
    """Two-step orchestrator: main planner emits typed subtasks; domain sub-agents execute."""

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
        time_ctx = _format_time_context(settings.default_timezone)
        provider = self._get_provider()

        turn_trace: list[ToolTraceEntry] = []

        # Step 1: Main planner (no tools, strict ExecutionPlan JSON schema)
        plan_messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_planner_prompt(shelves, time_ctx)},
            *list(self._history),
            {"role": "user", "content": user_message},
        ]
        t_plan = time.perf_counter()
        plan_completion = await provider.complete(
            plan_messages,
            tools=None,
            json_schema=ExecutionPlan.model_json_schema(),
        )
        plan_ms = int((time.perf_counter() - t_plan) * 1000)
        plan = parse_execution_plan(plan_completion.content or "")

        if plan is None:
            raw_reply = _strip_code_fences(plan_completion.content or "")
            if not raw_reply or _looks_like_json_leak(raw_reply):
                raw_reply = "Could you clarify what you'd like to do?"
            turn_trace.append(
                ToolTraceEntry(
                    agent_id="main",
                    tool="plan",
                    arguments={"message": user_message[:120]},
                    ok=False,
                    action="fallback",
                    summary=raw_reply[:80],
                    duration_ms=plan_ms,
                    input_tokens=plan_completion.input_tokens,
                    output_tokens=plan_completion.output_tokens,
                )
            )
            return AgentResponse(response=raw_reply, prompt=None, output=[], trace=turn_trace)

        if not plan.tasks:
            if plan.mode == "delegate":
                fallback_reply = "Could you clarify what you'd like me to do?"
                turn_trace.append(
                    ToolTraceEntry(
                        agent_id="main",
                        tool="plan",
                        arguments={"mode": "delegate", "tasks": 0},
                        ok=False,
                        action="empty_plan",
                        summary=fallback_reply,
                        duration_ms=plan_ms,
                        input_tokens=plan_completion.input_tokens,
                        output_tokens=plan_completion.output_tokens,
                    )
                )
                return AgentResponse(
                    response=fallback_reply, prompt=None, output=[], trace=turn_trace
                )
            direct_reply = (plan.reply or "How can I help?").strip()
            turn_trace.append(
                ToolTraceEntry(
                    agent_id="main",
                    tool="plan",
                    arguments={"mode": "reply", "tasks": 0},
                    ok=True,
                    action="direct",
                    summary=direct_reply[:80],
                    duration_ms=plan_ms,
                    input_tokens=plan_completion.input_tokens,
                    output_tokens=plan_completion.output_tokens,
                )
            )
            self._history.append({"role": "user", "content": user_message})
            self._history.append({"role": "assistant", "content": direct_reply})
            return AgentResponse(response=direct_reply, prompt=None, output=[], trace=turn_trace)

        plan_summary = " | ".join(f"{t.domain}: {t.instruction}" for t in plan.tasks)[:160]
        turn_trace.append(
            ToolTraceEntry(
                agent_id="main",
                tool="plan",
                arguments={"mode": "delegate", "tasks": [t.model_dump() for t in plan.tasks]},
                ok=True,
                action="delegate",
                summary=plan_summary,
                duration_ms=plan_ms,
                input_tokens=plan_completion.input_tokens,
                output_tokens=plan_completion.output_tokens,
            )
        )

        # Step 2: Run domain sub-agents sequentially with pointer handoff; no final summarizer.
        all_tool_results: list[dict[str, Any]] = []
        sub_replies: list[str] = []
        lookup_counts: list[tuple[str, int]] = []
        all_mechanical_lookups = True
        handoff_pointers: list[str] = []
        combined_output: list[OutputItem] = []
        final_prompt: AgentPrompt | None = None

        for task in plan.tasks:
            sub_reply, sub_results, sub_trace = await self._run_subtask(
                task,
                provider=provider,
                shelves=shelves,
                time_ctx=time_ctx,
                timezone_name=settings.default_timezone,
                handoff_pointers=handoff_pointers,
            )
            turn_trace.extend(sub_trace)
            all_tool_results.extend(sub_results)

            sub_resp = AgentResponse(response=sub_reply, prompt=None, output=[])
            sub_resp = _backfill_from_tool_results(
                sub_resp, sub_results, service=self.service, hub=self.hub
            )
            sub_resp = _strip_hallucinated_tool_cards(sub_resp)
            if sub_resp.prompt is not None:
                final_prompt = sub_resp.prompt

            seen_ptrs = {item.pointer for item in combined_output if item.pointer}
            for item in sub_resp.output:
                if item.pointer and item.pointer in seen_ptrs:
                    continue
                combined_output.append(item)
                if item.pointer:
                    seen_ptrs.add(item.pointer)
                    if item.pointer not in handoff_pointers:
                        handoff_pointers.append(item.pointer)

            for r in sub_results:
                res_obj = (r.get("output") or {}).get("result")
                if isinstance(res_obj, dict) and isinstance(res_obj.get("pointer"), str):
                    p = res_obj["pointer"]
                    if p not in handoff_pointers:
                        handoff_pointers.append(p)
                elif isinstance(res_obj, list):
                    for item in res_obj[:5]:
                        if isinstance(item, dict) and isinstance(item.get("pointer"), str):
                            p = item["pointer"]
                            if p not in handoff_pointers:
                                handoff_pointers.append(p)

            is_pure_lookup_stop = (
                task.intent == "lookup"
                and bool(sub_results)
                and all(
                    e.get("tool") in _LOOKUP_TOOLS and (e.get("output") or {}).get("ok")
                    for e in sub_results
                )
            )
            if is_pure_lookup_stop:
                count = _count_lookup_results(sub_results)
                lookup_counts.append((task.domain, count))
                sub_replies.append(_format_single_lookup_summary(task.domain, count))
            else:
                all_mechanical_lookups = False
                if sub_reply:
                    sub_replies.append(sub_reply)

        if all_mechanical_lookups and len(lookup_counts) > 1:
            combined_reply = " · ".join(
                _format_compact_domain_count(domain, count) for domain, count in lookup_counts
            )
        elif len(sub_replies) > 1:
            combined_reply = "\n".join(sub_replies).strip()
        else:
            combined_reply = (sub_replies[0] if sub_replies else "").strip()
        if not combined_reply:
            combined_reply = _summarize_tool_results(all_tool_results)

        enforced = AgentResponse(
            response=combined_reply,
            prompt=final_prompt,
            output=combined_output,
            trace=turn_trace,
        )
        enforced = enforce_suggestion_toggles(enforced, toggles)

        # Keep compact ephemeral window in RAM only (never written to Library).
        tools_used = list(dict.fromkeys(e["tool"] for e in all_tool_results if e.get("tool")))
        compact_reply = enforced.response
        if tools_used:
            compact_reply = f"[via {', '.join(tools_used)}] {compact_reply}"
        if handoff_pointers:
            compact_reply = f"{compact_reply} [pointers: {', '.join(handoff_pointers[:6])}]"
        self._history.append({"role": "user", "content": user_message})
        self._history.append({"role": "assistant", "content": compact_reply})
        return enforced

    async def _run_subtask(
        self,
        task: PlannedTask,
        *,
        provider: LLMProvider,
        shelves: list[str],
        time_ctx: str,
        timezone_name: str,
        handoff_pointers: list[str],
    ) -> tuple[str, list[dict[str, Any]], list[ToolTraceEntry]]:
        domain_tools = get_domain_tools(task.domain)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": build_subagent_prompt(
                    task.domain,
                    shelves,
                    time_ctx,
                    handoff_pointers=handoff_pointers,
                ),
            },
            {"role": "user", "content": task.instruction},
        ]

        final_content: str | None = None
        sub_tool_results: list[dict[str, Any]] = []
        sub_trace: list[ToolTraceEntry] = []

        for _ in range(self.max_tool_iterations):
            t_llm = time.perf_counter()
            completion = await provider.complete(
                messages,
                tools=domain_tools,
                json_schema=None,
            )
            llm_ms = int((time.perf_counter() - t_llm) * 1000)
            if not completion.tool_calls:
                final_content = completion.content or ""
                if completion.input_tokens is not None or completion.output_tokens is not None:
                    sub_trace.append(
                        ToolTraceEntry(
                            agent_id=task.domain,
                            tool="reply",
                            ok=True,
                            action="reply",
                            summary=_strip_code_fences(final_content)[:80],
                            duration_ms=llm_ms,
                            input_tokens=completion.input_tokens,
                            output_tokens=completion.output_tokens,
                        )
                    )
                break

            messages.append(
                {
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
            )

            all_terminal_ok = True
            for idx, tc in enumerate(completion.tool_calls):
                logger.info("Sub-agent [%s] tool call: %s(%s)", task.domain, tc.name, tc.arguments)
                nested_trace: list[dict[str, Any]] = []
                t0 = time.perf_counter()
                tool_result = await self.dispatcher.adispatch(
                    tc.name, tc.arguments, trace_entries=nested_trace
                )
                duration_ms = int((time.perf_counter() - t0) * 1000)
                logger.info(
                    "Sub-agent [%s] result: %s -> ok=%s action=%s (%dms)",
                    task.domain,
                    tc.name,
                    tool_result.get("ok"),
                    tool_result.get("action"),
                    duration_ms,
                )
                sub_tool_results.append({"tool": tc.name, "output": tool_result})
                sub_trace.append(
                    _build_trace_entry(
                        tc.name,
                        tc.arguments,
                        tool_result,
                        duration_ms,
                        agent_id=task.domain,
                        input_tokens=completion.input_tokens if idx == 0 else None,
                        output_tokens=completion.output_tokens if idx == 0 else None,
                    )
                )
                for st in nested_trace:
                    sub_trace.append(ToolTraceEntry.model_validate(st))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(
                            _compact_tool_result_for_llm(
                                tool_result, timezone_name=timezone_name
                            )
                        ),
                    }
                )
                is_terminal = tc.name in TERMINAL_TOOLS or (
                    task.intent == "lookup" and tc.name in _LOOKUP_TOOLS
                )
                if not is_terminal or not (
                    tool_result.get("ok") or tool_result.get("conflict")
                ):
                    all_terminal_ok = False

            if all_terminal_ok:
                break

        if (
            final_content is None
            and task.intent == "lookup"
            and sub_tool_results
            and all(
                e.get("tool") in _LOOKUP_TOOLS and (e.get("output") or {}).get("ok")
                for e in sub_tool_results
            )
        ):
            count = _count_lookup_results(sub_tool_results)
            return _format_single_lookup_summary(task.domain, count), sub_tool_results, sub_trace

        reply = _parse_agent_response(final_content or "", sub_tool_results).response.strip()
        return reply, sub_tool_results, sub_trace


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


_DOMAIN_LABELS: dict[str, tuple[str, str, str]] = {
    "calendar": ("Calendar", "event", "events"),
    "todo": ("To-dos", "to-do", "to-dos"),
    "reminder": ("Reminders", "reminder", "reminders"),
    "library": ("Library", "item", "items"),
    "search": ("Search", "match", "matches"),
}


def _count_lookup_results(tool_results: list[dict[str, Any]]) -> int:
    seen_ptrs: set[str] = set()
    unnamed = 0
    for entry in tool_results:
        if entry.get("tool") not in _LOOKUP_TOOLS:
            continue
        out = entry.get("output") or {}
        if not out.get("ok"):
            continue
        res = out.get("result")
        if isinstance(res, list):
            for item in res:
                if isinstance(item, dict) and isinstance(item.get("pointer"), str):
                    seen_ptrs.add(item["pointer"])
                else:
                    unnamed += 1
        elif isinstance(res, dict):
            if isinstance(res.get("pointer"), str):
                seen_ptrs.add(res["pointer"])
            else:
                unnamed += 1
    return len(seen_ptrs) + unnamed


def _format_single_lookup_summary(domain: str, count: int) -> str:
    _, singular, plural = _DOMAIN_LABELS.get(domain, ("Results", "item", "items"))
    if count == 0:
        return f"No {plural}."
    return f"{count} {singular if count == 1 else plural}."


def _format_compact_domain_count(domain: str, count: int) -> str:
    label, _, _ = _DOMAIN_LABELS.get(domain, ("Results", "item", "items"))
    return f"{label}: none" if count == 0 else f"{label}: {count}"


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
    if tool in {
        "search_items",
        "search_library",
        "search_all",
        "list_events",
        "list_reminders",
        "list_todos",
        "list_books",
        "list_shelves",
    } and out.get("ok"):
        count = len(out.get("result") or [])
        return f"Found {count} item(s)."
    return "Done."


_LLM_TIME_FIELDS = ("start_at", "end_at", "trigger_at", "due_at")
_LLM_DROP_FIELDS = ("id", "created_at", "updated_at", "version", "shelf_id", "last_triggered_at")


def _format_local_time_for_llm(raw: str, tz_name: str | None) -> str:
    try:
        cleaned = raw.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        tz, tz_label = _resolve_timezone(tz_name)
        local_dt = dt.astimezone(tz)
        return f"{local_dt.strftime('%Y-%m-%d %H:%M')} ({tz_label})"
    except Exception:
        return raw


def _compact_item_for_llm(item: dict[str, Any], tz_name: str | None) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    is_reminder = str(item.get("pointer", "")).startswith("rem:")
    for k, v in item.items():
        if k in _LLM_DROP_FIELDS:
            continue
        if v is None or v == "" or (v == [] and not (is_reminder and k == "targets")):
            continue
        if k in _LLM_TIME_FIELDS and isinstance(v, str):
            cleaned[k] = _format_local_time_for_llm(v, tz_name)
        else:
            cleaned[k] = v
    if is_reminder and isinstance(item.get("targets"), list):
        cleaned["targets"] = [
            t.get("pointer")
            for t in item["targets"]
            if isinstance(t, dict) and t.get("pointer")
        ]
    return cleaned


def _compact_tool_result_for_llm(
    tool_result: dict[str, Any], *, timezone_name: str | None = "local"
) -> dict[str, Any]:
    """Strip empty/internal fields and convert timestamps to local time for the LLM."""
    compact = dict(tool_result)
    res = compact.get("result")
    if isinstance(res, dict):
        compact["result"] = _compact_item_for_llm(res, timezone_name)
    elif isinstance(res, list):
        compact["result"] = [
            _compact_item_for_llm(item, timezone_name) if isinstance(item, dict) else item
            for item in res
        ]
    return compact


def _build_trace_entry(
    tool_name: str,
    arguments: dict[str, Any],
    result: dict[str, Any],
    duration_ms: int,
    *,
    agent_id: str = "main",
    input_tokens: int | None = None,
    output_tokens: int | None = None,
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
        input_tokens=input_tokens,
        output_tokens=output_tokens,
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
    return AgentResponse(
        response=fallback,
        prompt=None,
        output=[],
    )


_LOOKUP_TOOLS: frozenset[str] = frozenset(
    {
        "search_items",
        "search_library",
        "search_all",
        "list_events",
        "list_reminders",
        "list_todos",
        "get_item",
        "list_shelves",
        "list_books",
    }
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
        if data.get("end_at"):
            meta["end_at"] = data["end_at"]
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
        meta["status"] = data.get("status")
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
