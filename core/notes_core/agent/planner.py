"""Two-step planner schema, domain tool scopes, and focused sub-agent prompts."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from notes_core.agent.prompts import (
    PLAN_MODE_DESCRIPTION,
    PLAN_REPLY_DESCRIPTION,
    PLAN_TASKS_DESCRIPTION,
    PLANNED_TASK_DOMAIN_DESCRIPTION,
    PLANNED_TASK_INSTRUCTION_DESCRIPTION,
    PLANNED_TASK_INTENT_DESCRIPTION,
    build_planner_prompt,
    build_subagent_prompt,
)
from notes_core.agent.tools import TOOL_DEFINITIONS

__all__ = [
    "DOMAIN_TOOL_NAMES",
    "ExecutionPlan",
    "PlanMode",
    "PlannedTask",
    "TaskDomain",
    "build_planner_prompt",
    "build_subagent_prompt",
    "get_domain_tools",
    "parse_execution_plan",
]

TaskDomain = Literal["library", "calendar", "todo", "reminder", "search", "math"]
TaskIntent = Literal["lookup", "mutate", "answer"]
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

    domain: TaskDomain = Field(description=PLANNED_TASK_DOMAIN_DESCRIPTION)
    instruction: str = Field(
        min_length=1,
        max_length=400,
        description=PLANNED_TASK_INSTRUCTION_DESCRIPTION,
    )
    intent: TaskIntent | None = Field(
        default=None,
        description=PLANNED_TASK_INTENT_DESCRIPTION,
    )


class ExecutionPlan(BaseModel):
    """Top-level JSON plan emitted by the planner agent (no tools)."""

    mode: PlanMode = Field(description=PLAN_MODE_DESCRIPTION)
    tasks: list[PlannedTask] = Field(
        max_length=4,
        description=PLAN_TASKS_DESCRIPTION,
    )
    reply: str | None = Field(
        default=None,
        description=PLAN_REPLY_DESCRIPTION,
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
