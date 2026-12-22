"""Shared domain models, enums, and helpers."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

EntityType = Literal["shelf", "book", "page", "event", "todo", "rem"]
AuthorKind = Literal["user", "agent_approved"]
TodoStatus = Literal["open", "done", "cancelled"]
EventOccurrenceStatus = Literal["pending", "awaiting_closure", "closed", "rescheduled", "skipped"]
ReminderStatus = Literal["active", "triggered", "dismissed", "completed"]
ReminderTargetType = Literal["shelf", "book", "page", "event", "todo"]


def new_id() -> str:
    return str(uuid.uuid4())


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def parse_iso_utc(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def format_iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


class RecurrenceRule(BaseModel):
    """Structured recurrence rule for events and reminders."""

    freq: Literal["daily", "weekly", "monthly", "yearly"]
    interval: int = Field(default=1, ge=1)
    byweekday: list[int] | None = Field(
        default=None, description="Optional weekdays 0=Mon..6=Sun."
    )
    until: str | None = Field(default=None, description="Optional ISO-8601 UTC end bound.")


class ShelfRecord(BaseModel):
    id: str
    pointer: str
    slug: str
    name: str
    description: str = ""
    created_at: str
    updated_at: str
    version: int = 1


class BookPageRef(BaseModel):
    page_id: str
    pointer: str
    title: str
    shelf_id: str
    shelf_slug: str
    is_cross_shelf: bool = False
    position: int = 0
    added_by: AuthorKind = "user"
    added_at: str


class BookRecord(BaseModel):
    id: str
    pointer: str
    shelf_id: str
    shelf_slug: str
    slug: str
    title: str
    description: str = ""
    created_by: AuthorKind = "user"
    pages: list[BookPageRef] = Field(default_factory=list)
    created_at: str
    updated_at: str
    version: int = 1


class PageRecord(BaseModel):
    id: str
    pointer: str
    shelf_id: str
    shelf_slug: str
    slug: str
    title: str
    body: str
    tags: list[str] = Field(default_factory=list)
    book_pointers: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str
    version: int = 1


class EventOccurrenceRecord(BaseModel):
    id: str
    event_id: str
    scheduled_start: str
    status: EventOccurrenceStatus
    rescheduled_to: str | None = None
    prompt_emitted_at: str | None = None
    resolved_at: str | None = None


class EventRecord(BaseModel):
    id: str
    pointer: str
    title: str
    description: str = ""
    start_at: str
    end_at: str | None = None
    timezone: str = "UTC"
    recurrence: RecurrenceRule | None = None
    tags: list[str] = Field(default_factory=list)
    shelf_id: str | None = None
    shelf_slug: str | None = None
    created_at: str
    updated_at: str
    version: int = 1


class TodoRecord(BaseModel):
    id: str
    pointer: str
    title: str
    notes: str = ""
    status: TodoStatus = "open"
    due_at: str | None = None
    shelf_id: str | None = None
    shelf_slug: str | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str
    version: int = 1


class ReminderTargetRef(BaseModel):
    target_type: ReminderTargetType
    target_id: str
    pointer: str


class ReminderRecord(BaseModel):
    id: str
    pointer: str
    message: str
    trigger_at: str
    recurrence: RecurrenceRule | None = None
    status: ReminderStatus = "active"
    targets: list[ReminderTargetRef] = Field(default_factory=list)
    last_triggered_at: str | None = None
    created_at: str
    updated_at: str
    version: int = 1


class PendingPromptRecord(BaseModel):
    id: str
    kind: str
    payload: dict
    status: Literal["open", "resolved", "dismissed"] = "open"
    created_at: str
    resolved_at: str | None = None
