"""Two-step planner schema, domain tool scopes, and focused sub-agent prompts."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from notes_core.agent.tools import TOOL_DEFINITIONS

TaskDomain = Literal["library", "calendar", "todo", "reminder", "search", "math"]
PlanMode = Literal["delegate", "reply"]

DOMAIN_TOOL_NAMES: dict[TaskDomain, tuple[str, ...]] = {
    "library": (
        "search_library",
        "get_item",
        "list_shelves",
        "list_books",
        "upsert_page",
        "upsert_book",
        "add_page_to_book",
        "request_delete_page",
    ),
    "calendar": (
        "list_events",
        "create_event",
        "update_event",
        "resolve_event_occurrence",
        "get_item",
    ),
    "todo": (
        "list_todos",
        "create_todo",
        "update_todo",
        "complete_todo",
        "get_item",
    ),
    "reminder": (
        "list_reminders",
        "create_reminder",
        "update_reminder",
        "dismiss_reminder",
        "get_item",
    ),
    "search": (
        "search_all",
        "get_item",
    ),
    "math": ("calculate",),
}

_TOOLS_BY_NAME: dict[str, dict[str, Any]] = {
    t["function"]["name"]: t for t in TOOL_DEFINITIONS
}


def get_domain_tools(domain: TaskDomain) -> list[dict[str, Any]]:
    """Return the narrow tool subset belonging to `domain`."""
    return [_TOOLS_BY_NAME[name] for name in DOMAIN_TOOL_NAMES[domain] if name in _TOOLS_BY_NAME]


class PlannedTask(BaseModel):
    """One self-contained subtask routed to a single domain sub-agent."""

    domain: TaskDomain = Field(
        description=(
            "Target domain: 'library' (notes/pages/books/shelves), 'calendar' (dated/recurring "
            "events), 'todo' (actionable tasks), 'reminder' (time-based alerts), 'math' "
            "(arithmetic), or 'search' (ONLY when the target domain is unclear or spans multiple "
            "domains)."
        )
    )
    instruction: str = Field(
        min_length=1,
        max_length=400,
        description=(
            "Self-contained imperative instruction with resolved local dates/times (YYYY-MM-DD, "
            "no 'Z'), shelf slug, or exact pointer from context when known."
        ),
    )


class ExecutionPlan(BaseModel):
    """Top-level JSON plan emitted by the planner agent (no tools)."""

    mode: PlanMode = Field(
        description=(
            "'delegate' for any request to look up, check, compute, create, update, or remove "
            "user data; 'reply' only for non-task turns (greetings, acknowledgments, small talk, "
            "or clarifying genuinely missing required input)."
        )
    )
    tasks: list[PlannedTask] = Field(
        max_length=4,
        description=(
            "Required ordered list of subtasks when mode='delegate' (must be non-empty). "
            "Empty [] when mode='reply'."
        ),
    )
    reply: str | None = Field(
        default=None,
        description=(
            "Concise direct reply when mode='reply' (must be non-empty). Null when "
            "mode='delegate'."
        ),
    )


def build_planner_prompt(shelves: list[str], time_ctx: str) -> str:
    shelf_list = ", ".join(shelves) if shelves else "(none)"
    return (
        "You are the planner for notes-bot, a concise user-driven personal notekeeper.\n"
        f"{time_ctx}\n"
        f"Shelves (immutable): {shelf_list}\n"
        "Role:\n"
        "- Decide `mode` first:\n"
        "  - `delegate`: any request to look up, check, compute, create, update, or remove "
        "user data. Emit a minimal ordered `tasks` list (non-empty) and set `reply: null`.\n"
        "  - `reply`: only for non-task turns (greetings, acknowledgments, small talk, or "
        "clarifying genuinely missing required input). Set `tasks: []` and provide a concise "
        "`reply`.\n"
        "- You do not inspect or mutate user data directly.\n"
        "Domains:\n"
        "- library: persistent reference items — notes/pages, books, shelves, and collections.\n"
        "- calendar: scheduled occurrences tied to dates or times (one-off or recurring events).\n"
        "- todo: actionable tasks with completion state and optional due date or shelf.\n"
        "- reminder: independent time-based alerts/notifications, optionally linked to items.\n"
        "- math: arithmetic and numeric evaluation.\n"
        "- search: cross-domain lookup — ONLY use when the category of info requested is NOT "
        "clear or genuinely spans multiple categories. NEVER use search when the user clearly "
        "asked about a single domain (library, calendar, todo, or reminder).\n"
        "Planning rules:\n"
        "- Resolve references from recent context (dates, relative wording, pronouns, follow-ups) "
        "into explicit, self-contained instructions using local YYYY-MM-DD dates/times (no 'Z') "
        "and exact pointers when known.\n"
        "- Keep relative durations intact when scheduling relative reminders.\n"
        "- Keep the plan minimal (prefer a single task) and order dependencies first when "
        "one step produces an entity pointer needed by the next.\n"
        "- Never invent unrequested actions or modify shelves.\n"
        "- Respond strictly with JSON matching the schema."
    )


def build_subagent_prompt(
    domain: TaskDomain,
    shelves: list[str],
    time_ctx: str,
    handoff_pointers: list[str] | None = None,
) -> str:
    shelf_list = ", ".join(shelves) if shelves else "(none)"
    extra = ""
    if domain == "library":
        extra = (
            f"Shelves (immutable): {shelf_list}\n"
            "- Use upsert_page for saving/updating pages (pass target_pointer if known).\n"
            "- Same-topic pages are allowed on different shelves; within one shelf keep one "
            "canonical page and reuse its pointer across books.\n"
            "- request_delete_page only queues confirmation; never claim deletion is finished.\n"
        )
    elif domain == "calendar":
        extra = (
            "- Use list_events with YYYY-MM-DD start_date/end_date (and optional query) for "
            "event lookups.\n"
            "- Use update_event with pointer to change start_at/end_at/title on an event; "
            "use resolve_event_occurrence only for recurring occurrence closure/skip.\n"
            "- Pass local ISO times WITHOUT 'Z' (or with explicit offset).\n"
        )
    elif domain == "reminder":
        extra = (
            "- For relative reminders ('in 10 minutes', 'in 1 hour'), pass delay_minutes "
            "instead of trigger_at.\n"
            "- For wall-clock times, pass local ISO time WITHOUT 'Z' (or with offset).\n"
            "- Leave targets omitted unless the instruction asks to link an item pointer.\n"
        )
    elif domain == "todo":
        extra = "- Use list_todos for lookups, create_todo/update_todo/complete_todo for changes.\n"
    elif domain == "search":
        extra = "- Use search_all for cross-category queries and get_item for full details.\n"
    elif domain == "math":
        extra = "- Use calculate and return the exact result briefly.\n"

    handoff = ""
    if handoff_pointers:
        handoff = f"Pointers from earlier step(s): {', '.join(handoff_pointers)}\n"

    return (
        f"You are the {domain} sub-agent for notes-bot.\n"
        f"{time_ctx}\n"
        f"{extra}"
        f"{handoff}"
        "Rules:\n"
        "- Execute ONLY the given instruction; once it succeeds, STOP calling tools and reply "
        "with one brief plain sentence (<=12 words, no markdown/JSON).\n"
        "- Copy exact local times returned by tools; never invent durations or end times.\n"
        "- Never repeat full note bodies/commands in the reply (cards render them)."
    )


def parse_execution_plan(raw_text: str) -> ExecutionPlan | None:
    """Safely parse planner output JSON into an ExecutionPlan (handling code fences)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    if not cleaned:
        return None
    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        sub = cleaned[start : end + 1]
        if sub != cleaned:
            candidates.append(sub)
    for cand in candidates:
        try:
            data = json.loads(cand)
            if isinstance(data, dict) and ("tasks" in data or "reply" in data):
                return ExecutionPlan.model_validate(data)
        except (json.JSONDecodeError, ValidationError):
            continue
    return None
