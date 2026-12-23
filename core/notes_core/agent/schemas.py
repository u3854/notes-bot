"""Fixed UI-matching JSON response contract & dynamic suggestion-toggle schema."""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, Field

from notes_core.config import SuggestionToggles

ALWAYS_ALLOWED_PROMPT_KINDS: tuple[str, ...] = (
    "disambiguate",
    "confirm_action",
    "confirm_event_closure",
    "reschedule_event",
)

TOGGLEABLE_PROMPT_KINDS: tuple[str, ...] = (
    "suggest_save_note",
    "suggest_new_book",
    "suggest_new_shelf",
)

PromptKind = Literal[
    "disambiguate",
    "confirm_action",
    "confirm_event_closure",
    "reschedule_event",
    "suggest_save_note",
    "suggest_new_book",
    "suggest_new_shelf",
]

OutputKind = Literal[
    "entity_list",
    "page_card",
    "book_card",
    "event_card",
    "todo_card",
    "reminder_card",
    "calculation_result",
    "command_snippet",
]


class PromptOption(BaseModel):
    id: str
    label: str


class AgentPrompt(BaseModel):
    kind: PromptKind
    message: str
    options: list[PromptOption] = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)


class OutputItem(BaseModel):
    kind: OutputKind
    pointer: str | None = None
    title: str
    body: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)


class ToolTraceEntry(BaseModel):
    """Deterministic trace of one tool or sub-agent step during a turn (not LLM-generated)."""

    agent_id: str = "main"
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    action: str | None = None
    summary: str = ""
    duration_ms: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None


class AgentResponse(BaseModel):
    """Fixed top-level schema returned by the main agent to every client UI."""

    response: str = Field(
        default="",
        description=(
            "Brief status phrase only (e.g. 'Saved.', 'Found 1 note.', '42.', "
            "'Shelves are user-managed.'). NEVER repeat note bodies or commands here."
        ),
    )
    prompt: AgentPrompt | None = Field(
        default=None,
        description=(
            "Optional interactive choice prompt. MUST be null when the request is already "
            "complete and no user decision/disambiguation is needed."
        ),
    )
    output: list[OutputItem] = Field(
        default_factory=list,
        description="Primary content: structured cards for items retrieved or created by tools.",
    )
    trace: list[ToolTraceEntry] = Field(
        default_factory=list,
        description="Optional server-populated tool execution trace.",
    )


def get_allowed_prompt_kinds(toggles: SuggestionToggles) -> list[str]:
    allowed = list(ALWAYS_ALLOWED_PROMPT_KINDS)
    if toggles.suggest_save_note:
        allowed.append("suggest_save_note")
    if toggles.suggest_new_book:
        allowed.append("suggest_new_book")
    if toggles.suggest_new_shelf:
        allowed.append("suggest_new_shelf")
    return allowed


def build_response_schema(toggles: SuggestionToggles) -> dict[str, Any]:
    """Generate JSON Schema with disabled `suggest_*` prompt kinds removed structurally."""
    schema = copy.deepcopy(AgentResponse.model_json_schema())
    # Never ask the LLM to generate or hallucinate `trace`; it is populated deterministically.
    props = schema.get("properties")
    if isinstance(props, dict):
        props.pop("trace", None)
    allowed = get_allowed_prompt_kinds(toggles)
    prompt_def = schema.get("$defs", {}).get("AgentPrompt")
    if prompt_def and "properties" in prompt_def and "kind" in prompt_def["properties"]:
        prompt_def["properties"]["kind"]["enum"] = allowed
    return schema


def enforce_suggestion_toggles(
    agent_response: AgentResponse,
    toggles: SuggestionToggles,
) -> AgentResponse:
    """Server-side defense-in-depth: strip any prompt whose kind is currently disabled."""
    if agent_response.prompt is None:
        return agent_response
    allowed = set(get_allowed_prompt_kinds(toggles))
    if agent_response.prompt.kind not in allowed:
        return agent_response.model_copy(update={"prompt": None})
    return agent_response
