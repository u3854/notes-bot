"""Narrow, high-reliability agent tools (shelves are intentionally agent-immutable)."""

from __future__ import annotations

import ast
import operator
from datetime import UTC, datetime, timedelta, tzinfo
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from notes_core.lifecycle import ACTIVE_REMINDER_STATUSES, is_archived_entity
from notes_core.models import RecurrenceRule, format_iso_utc
from notes_core.service import NotesService

if TYPE_CHECKING:
    from notes_core.agent.upsert_agent import UpsertAgent

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_EXPONENT = 1000


def safe_calculate(expression: str) -> float | int:
    """Safely evaluate basic arithmetic via AST (no eval, no arbitrary names/calls)."""
    tree = ast.parse(expression.strip(), mode="eval")

    def _eval(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                raise ValueError("Booleans are not allowed in arithmetic expressions.")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
                raise ValueError(f"Exponent {right} exceeds safe limit {_MAX_EXPONENT}.")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    return _eval(tree)


def _resolve_tz(tz_name: str | None) -> tzinfo:
    raw = (tz_name or "").strip()
    if not raw or raw.lower() == "local":
        return datetime.now().astimezone().tzinfo or UTC
    try:
        return ZoneInfo(raw)
    except ZoneInfoNotFoundError:
        return UTC


def normalize_tool_timestamp(
    raw: str, tz_name: str | None, *, end_of_day: bool = False
) -> str:
    """Parse ISO timestamp; naive values use the user's local timezone and convert to UTC."""
    cleaned = raw.strip()
    is_date_only = len(cleaned) == 10 and "T" not in cleaned and " " not in cleaned
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if is_date_only and end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_resolve_tz(tz_name))
    return format_iso_utc(dt)


def _fn(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
            },
        },
    }


# Empirically calibrated for BAAI/bge-small-en-v1.5 (unrelated text scores ~0.45-0.60).
# Exact FTS5 keyword matches are always returned regardless of vector score.
AGENT_MIN_VECTOR_SCORE = 0.62

# Note: Intentionally NO create_shelf / delete_shelf tools — shelves are agent-immutable.
TOOL_DEFINITIONS: list[dict[str, Any]] = [
    _fn(
        "list_events",
        "List Calendar events by local YYYY-MM-DD range and/or fuzzy query (e.g. 'birthday').",
        {
            "start_date": {"type": "string"},
            "end_date": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer", "default": 10},
        },
        required=[],
    ),
    _fn(
        "list_reminders",
        "List active/triggered Reminders (archived reminders are strictly excluded). "
        "Pass target=<pointer> to check reminders actually linked to an item, or "
        "start_date/end_date (or single date) in local YYYY-MM-DD.",
        {
            "status": {
                "type": "string",
                "enum": ["active", "triggered"],
            },
            "target": {"type": "string"},
            "date": {"type": "string"},
            "start_date": {"type": "string"},
            "end_date": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer", "default": 10},
        },
        required=[],
    ),
    _fn(
        "list_todos",
        "List open To-dos (done/cancelled to-dos are archived and strictly excluded). "
        "Optionally filter by local YYYY-MM-DD due_start/due_end range, shelf, or query.",
        {
            "shelf": {"type": "string"},
            "due_start": {"type": "string"},
            "due_end": {"type": "string"},
            "query": {"type": "string"},
            "limit": {"type": "integer", "default": 10},
        },
        required=[],
    ),
    _fn(
        "search_library",
        "Hybrid search across Library Pages and Books only.",
        {
            "query": {"type": "string"},
            "shelf": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "limit": {"type": "integer", "default": 10},
        },
        required=["query"],
    ),
    _fn(
        "search_all",
        "Cross-category fuzzy search (pages, books, events, todos, reminders; excludes shelves).",
        {
            "query": {"type": "string"},
            "limit": {"type": "integer", "default": 10},
        },
        required=["query"],
    ),
    _fn(
        "get_item",
        "Get full item by pointer.",
        {"pointer": {"type": "string"}},
        required=["pointer"],
    ),
    _fn("list_shelves", "List shelves.", {}),
    _fn("list_books", "List books (optional shelf).", {"shelf": {"type": "string"}}),
    _fn(
        "upsert_page",
        "Save/update Page (explicit request only).",
        {
            "shelf": {"type": "string"},
            "title": {"type": "string"},
            "body": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "target_pointer": {"type": "string"},
            "allow_duplicate": {"type": "boolean", "default": False},
        },
        required=["shelf", "title", "body"],
    ),
    _fn(
        "upsert_book",
        "Create/update Book (explicit request only).",
        {
            "shelf": {"type": "string"},
            "title": {"type": "string"},
            "description": {"type": "string"},
            "initial_pages": {"type": "array", "items": {"type": "string"}},
            "allow_cross_shelf": {"type": "boolean", "default": False},
            "allow_duplicate": {"type": "boolean", "default": False},
        },
        required=["shelf", "title"],
    ),
    _fn(
        "request_delete_page",
        "Queue delete confirmation prompt for a Page.",
        {"pointer": {"type": "string"}},
        required=["pointer"],
    ),
    _fn(
        "add_page_to_book",
        "Link existing Page to Book (explicit only; never invent pointers).",
        {
            "book_pointer": {"type": "string"},
            "page_pointer": {"type": "string"},
            "allow_cross_shelf": {"type": "boolean", "default": False},
        },
        required=["book_pointer", "page_pointer"],
    ),
    _fn(
        "create_event",
        "Create Calendar event (local ISO without 'Z', no reminder).",
        {
            "title": {"type": "string"},
            "start_at": {"type": "string"},
            "end_at": {"type": "string"},
            "description": {"type": "string"},
            "timezone": {"type": "string"},
            "recurrence": {"type": "object"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "shelf": {"type": "string"},
        },
        required=["title", "start_at"],
    ),
    _fn(
        "update_event",
        "Update Calendar event.",
        {
            "pointer": {"type": "string"},
            "title": {"type": "string"},
            "description": {"type": "string"},
            "start_at": {"type": "string"},
            "end_at": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "shelf": {"type": "string"},
        },
        required=["pointer"],
    ),
    _fn(
        "resolve_event_occurrence",
        "Close/skip/reschedule event occurrence.",
        {
            "occurrence_id": {"type": "string"},
            "action": {"type": "string", "enum": ["closed", "skipped", "rescheduled"]},
            "rescheduled_to": {"type": "string"},
        },
        required=["occurrence_id", "action"],
    ),
    _fn(
        "create_todo",
        "Create To-do (explicit request only).",
        {
            "title": {"type": "string"},
            "notes": {"type": "string"},
            "due_at": {"type": "string"},
            "shelf": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        required=["title"],
    ),
    _fn(
        "update_todo",
        "Update To-do.",
        {
            "pointer": {"type": "string"},
            "title": {"type": "string"},
            "notes": {"type": "string"},
            "status": {"type": "string", "enum": ["open", "done", "cancelled"]},
            "due_at": {"type": "string"},
            "shelf": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        required=["pointer"],
    ),
    _fn(
        "complete_todo",
        "Mark To-do done.",
        {"pointer": {"type": "string"}},
        required=["pointer"],
    ),
    _fn(
        "create_reminder",
        "Create standalone Reminder. Use delay_minutes for relative times; "
        "local ISO without 'Z' for clock times. Pass targets ONLY when the reminder specifically "
        "refers to an existing to-do, event, page, or book (never attach `shelf:` pointers "
        "unless explicitly requested, and never invent pointers).",
        {
            "message": {"type": "string"},
            "delay_minutes": {"type": "integer", "minimum": 1},
            "trigger_at": {"type": "string"},
            "recurrence": {"type": "object"},
            "targets": {"type": "array", "items": {"type": "string"}},
        },
        required=["message"],
    ),
    _fn(
        "update_reminder",
        "Update Reminder.",
        {
            "pointer": {"type": "string"},
            "message": {"type": "string"},
            "trigger_at": {"type": "string"},
            "status": {"type": "string", "enum": ["active", "triggered", "dismissed", "completed"]},
            "targets": {"type": "array", "items": {"type": "string"}},
        },
        required=["pointer"],
    ),
    _fn(
        "dismiss_reminder",
        "Dismiss Reminder.",
        {"pointer": {"type": "string"}},
        required=["pointer"],
    ),
    _fn(
        "calculate",
        "Evaluate arithmetic.",
        {"expression": {"type": "string"}},
        required=["expression"],
    ),
]


class ToolDispatcher:
    """Executes allow-listed agent tools directly against NotesService and sub-agents."""

    def __init__(self, service: NotesService, upsert_agent: UpsertAgent | None = None) -> None:
        self.service = service
        self.upsert_agent = upsert_agent

    async def adispatch(
        self,
        name: str,
        args: dict[str, Any],
        *,
        trace_entries: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Async dispatch supporting sub-agent tools (`upsert_page`, `upsert_book`)."""
        if self.upsert_agent is not None:
            try:
                if name == "upsert_page":
                    return await self.upsert_agent.upsert_page(
                        shelf=args["shelf"],
                        title=args["title"],
                        body=args["body"],
                        tags=args.get("tags"),
                        target_pointer=args.get("target_pointer"),
                        allow_duplicate=bool(args.get("allow_duplicate", False)),
                        trace_entries=trace_entries,
                    )
                if name == "upsert_book":
                    return await self.upsert_agent.upsert_book(
                        shelf=args["shelf"],
                        title=args["title"],
                        description=args.get("description", ""),
                        initial_pages=args.get("initial_pages"),
                        allow_cross_shelf=bool(args.get("allow_cross_shelf", False)),
                        allow_duplicate=bool(args.get("allow_duplicate", False)),
                        trace_entries=trace_entries,
                    )
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        return self.dispatch(name, args)

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            handler = getattr(self, f"_tool_{name}", None)
            if handler is None:
                return {"ok": False, "error": f"Tool not allowed or unknown: {name}"}
            res = handler(args)
            if isinstance(res, dict) and "__tool_response__" in res:
                return res["__tool_response__"]
            return {"ok": True, "result": res}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _tool_list_events(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        tz_name = self.service.get_settings().default_timezone
        after = (
            normalize_tool_timestamp(args["start_date"], tz_name)
            if args.get("start_date")
            else None
        )
        before = (
            normalize_tool_timestamp(args["end_date"], tz_name, end_of_day=True)
            if args.get("end_date")
            else None
        )
        limit = int(args.get("limit", 10))
        query = (args.get("query") or "").strip()
        if not query:
            events = self.service.calendar.list_events(after=after, before=before)
            return [e.model_dump() for e in events[:limit]]
        hits = self.service.search(
            query,
            entity_types=["event"],
            after=after,
            before=before,
            limit=limit,
            min_vector_score=AGENT_MIN_VECTOR_SCORE,
        )
        return [self.service.calendar.get_event(h.pointer).model_dump() for h in hits]

    def _tool_list_reminders(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        tz_name = self.service.get_settings().default_timezone
        raw_status = (args.get("status") or "").strip().lower()
        allowed_statuses: tuple[str, ...] = (
            (raw_status,) if raw_status in ACTIVE_REMINDER_STATUSES else ACTIVE_REMINDER_STATUSES
        )
        date_arg = (args.get("date") or "").strip()
        start_arg = (args.get("start_date") or date_arg).strip()
        end_arg = (args.get("end_date") or date_arg).strip()
        after = normalize_tool_timestamp(start_arg, tz_name) if start_arg else None
        before = (
            normalize_tool_timestamp(end_arg, tz_name, end_of_day=True) if end_arg else None
        )
        limit = int(args.get("limit", 10))
        target_arg = (args.get("target") or "").strip()
        if target_arg:
            resolved = self.service.resolve(target_arg)
            if not resolved:
                return []
            rems = self.service.reminders.list_for_target(
                resolved.entity_type,
                resolved.entity_id,
                statuses=allowed_statuses,  # type: ignore[arg-type]
            )
            if after:
                rems = [r for r in rems if r.trigger_at >= after]
            if before:
                rems = [r for r in rems if r.trigger_at <= before]
            return [r.model_dump() for r in rems[:limit]]

        query = (args.get("query") or "").strip()
        if not query:
            rems = [
                r
                for r in self.service.reminders.list_reminders()
                if r.status in allowed_statuses
            ]
            if after:
                rems = [r for r in rems if r.trigger_at >= after]
            if before:
                rems = [r for r in rems if r.trigger_at <= before]
            return [r.model_dump() for r in rems[:limit]]
        hits = self.service.search(
            query,
            entity_types=["rem"],
            after=after,
            before=before,
            limit=limit,
            min_vector_score=AGENT_MIN_VECTOR_SCORE,
        )
        out: list[dict[str, Any]] = []
        for h in hits:
            rec = self.service.reminders.get_reminder(h.pointer)
            if rec.status in allowed_statuses:
                out.append(rec.model_dump())
        return out

    def _tool_list_todos(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        tz_name = self.service.get_settings().default_timezone
        shelf = args.get("shelf")
        due_start_arg = (args.get("due_start") or "").strip()
        due_end_arg = (args.get("due_end") or "").strip()
        after = normalize_tool_timestamp(due_start_arg, tz_name) if due_start_arg else None
        before = (
            normalize_tool_timestamp(due_end_arg, tz_name, end_of_day=True)
            if due_end_arg
            else None
        )
        has_date_filter = bool(after or before)
        limit = int(args.get("limit", 10))
        query = (args.get("query") or "").strip()

        def _matches_due(due_at: str | None) -> bool:
            if not has_date_filter:
                return True
            if not due_at:
                return False
            if after and due_at < after:
                return False
            if before and due_at > before:
                return False
            return True

        if not query:
            todos = [
                t
                for t in self.service.todos.list_todos(status="open", shelf=shelf)
                if _matches_due(t.due_at)
            ]
            return [t.model_dump() for t in todos[:limit]]
        hits = self.service.search(
            query,
            entity_types=["todo"],
            shelf=shelf,
            after=after,
            before=before,
            limit=limit,
            min_vector_score=AGENT_MIN_VECTOR_SCORE,
        )
        out: list[dict[str, Any]] = []
        for h in hits:
            rec = self.service.todos.get_todo(h.pointer)
            if rec.status == "open" and _matches_due(rec.due_at):
                out.append(rec.model_dump())
        return out

    def _tool_search_library(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        hits = self.service.search(
            args["query"],
            entity_types=["page", "book"],
            shelf=args.get("shelf"),
            tags=args.get("tags"),
            limit=int(args.get("limit", 10)),
            min_vector_score=AGENT_MIN_VECTOR_SCORE,
        )
        return [self.service.get_entity_dict(h.pointer) for h in hits]

    def _tool_search_all(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        hits = self.service.search(
            args["query"],
            entity_types=["page", "book", "event", "todo", "rem"],
            limit=int(args.get("limit", 10)),
            min_vector_score=AGENT_MIN_VECTOR_SCORE,
        )
        out: list[dict[str, Any]] = []
        for h in hits:
            data = self.service.get_entity_dict(h.pointer)
            if is_archived_entity(h.entity_type, data.get("status")):
                continue
            out.append(data)
        return out

    def _tool_search_items(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        """Legacy internal helper kept for backwards compatibility in tests/callers."""
        tz_name = self.service.get_settings().default_timezone
        after = (
            normalize_tool_timestamp(args["after"], tz_name) if args.get("after") else None
        )
        before = (
            normalize_tool_timestamp(args["before"], tz_name, end_of_day=True)
            if args.get("before")
            else None
        )
        results = self.service.search(
            args.get("query") or "",
            entity_types=args.get("entity_types"),
            shelf=args.get("shelf"),
            tags=args.get("tags"),
            after=after,
            before=before,
            limit=int(args.get("limit", 10)),
        )
        return [r.model_dump() for r in results]

    def _tool_get_item(self, args: dict[str, Any]) -> dict[str, Any]:
        resolved = self.service.resolve(args["pointer"])
        data = self.service.get_entity_dict(args["pointer"])
        if resolved and is_archived_entity(resolved.entity_type, data.get("status")):
            raise ValueError("Item is archived and not accessible to the agent.")
        return data

    def _tool_list_shelves(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        return [s.model_dump() for s in self.service.library.list_shelves()]

    def _tool_list_books(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        return [b.model_dump() for b in self.service.library.list_books(shelf=args.get("shelf"))]

    def _tool_upsert_page(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._tool_save_page(args)

    def _tool_upsert_book(self, args: dict[str, Any]) -> dict[str, Any]:
        book = self.service.create_book(
            shelf=args["shelf"],
            title=args["title"],
            description=args.get("description", ""),
            created_by="agent_approved",
            initial_pages=args.get("initial_pages"),
            allow_cross_shelf=bool(args.get("allow_cross_shelf", False)),
        )
        return book.model_dump()

    def _tool_save_page(self, args: dict[str, Any]) -> dict[str, Any]:
        allow_dup = bool(args.get("allow_duplicate", False))
        existing, is_exact = self.service.library.find_duplicate_page(
            args["shelf"], args["title"], args["body"]
        )
        if existing is not None:
            if is_exact:
                return {
                    "__tool_response__": {
                        "ok": True,
                        "already_existed": True,
                        "result": existing.model_dump(),
                    }
                }
            if not allow_dup:
                return {
                    "__tool_response__": {
                        "ok": False,
                        "conflict": True,
                        "existing_pointer": existing.pointer,
                        "existing_title": existing.title,
                        "existing_body": existing.body,
                        "error": (
                            f"A page named '{existing.title}' already exists at "
                            f"{existing.pointer} with different content. Ask the user whether to "
                            "update it or save a new copy."
                        ),
                    }
                }
        page = self.service.create_page(
            shelf=args["shelf"],
            title=args["title"],
            body=args["body"],
            tags=args.get("tags"),
        )
        return page.model_dump()

    def _tool_request_delete_page(self, args: dict[str, Any]) -> dict[str, Any]:
        prompt, impact = self.service.request_delete_page(args["pointer"])
        return {
            "__tool_response__": {
                "ok": True,
                "action": "confirm_delete",
                "prompt_record": prompt.model_dump(),
                "impact": impact,
            }
        }

    def _tool_update_page(self, args: dict[str, Any]) -> dict[str, Any]:
        page = self.service.update_page(
            args["pointer"],
            title=args.get("title"),
            body=args.get("body"),
            tags=args.get("tags"),
            shelf=args.get("shelf"),
        )
        return page.model_dump()

    def _tool_add_page_to_book(self, args: dict[str, Any]) -> dict[str, Any]:
        book = self.service.add_page_to_book(
            args["book_pointer"],
            args["page_pointer"],
            added_by="agent_approved",
            allow_cross_shelf=bool(args.get("allow_cross_shelf", False)),
        )
        return book.model_dump()

    def _tool_create_event(self, args: dict[str, Any]) -> dict[str, Any]:
        tz_name = self.service.get_settings().default_timezone
        start_iso = normalize_tool_timestamp(args["start_at"], tz_name)
        end_iso = normalize_tool_timestamp(args["end_at"], tz_name) if args.get("end_at") else None
        existing = self.service.calendar.find_exact_event(args["title"], start_iso)
        if existing is not None:
            return {
                "__tool_response__": {
                    "ok": True,
                    "already_existed": True,
                    "result": existing.model_dump(),
                }
            }
        rec = RecurrenceRule.model_validate(args["recurrence"]) if args.get("recurrence") else None
        event = self.service.create_event(
            title=args["title"],
            start_at=start_iso,
            end_at=end_iso,
            description=args.get("description", ""),
            timezone=args.get("timezone", tz_name),
            recurrence=rec,
            tags=args.get("tags"),
            shelf=args.get("shelf"),
        )
        return event.model_dump()

    def _tool_update_event(self, args: dict[str, Any]) -> dict[str, Any]:
        tz_name = self.service.get_settings().default_timezone
        event = self.service.update_event(
            args["pointer"],
            title=args.get("title"),
            description=args.get("description"),
            start_at=(
                normalize_tool_timestamp(args["start_at"], tz_name)
                if args.get("start_at")
                else None
            ),
            end_at=(
                normalize_tool_timestamp(args["end_at"], tz_name) if args.get("end_at") else None
            ),
            tags=args.get("tags"),
            shelf=args.get("shelf"),
        )
        return event.model_dump()

    def _tool_resolve_event_occurrence(self, args: dict[str, Any]) -> dict[str, Any]:
        occ = self.service.resolve_event_occurrence(
            args["occurrence_id"],
            args["action"],
            rescheduled_to=args.get("rescheduled_to"),
        )
        return occ.model_dump()

    def _tool_create_todo(self, args: dict[str, Any]) -> dict[str, Any]:
        tz_name = self.service.get_settings().default_timezone
        existing = self.service.todos.find_exact_open_todo(args["title"], shelf=args.get("shelf"))
        if existing is not None:
            return {
                "__tool_response__": {
                    "ok": True,
                    "already_existed": True,
                    "result": existing.model_dump(),
                }
            }
        due_iso = (
            normalize_tool_timestamp(args["due_at"], tz_name, end_of_day=True)
            if args.get("due_at")
            else None
        )
        todo = self.service.create_todo(
            title=args["title"],
            notes=args.get("notes", ""),
            due_at=due_iso,
            shelf=args.get("shelf"),
            tags=args.get("tags"),
        )
        return todo.model_dump()

    def _tool_update_todo(self, args: dict[str, Any]) -> dict[str, Any]:
        tz_name = self.service.get_settings().default_timezone
        due_iso = (
            normalize_tool_timestamp(args["due_at"], tz_name, end_of_day=True)
            if args.get("due_at")
            else None
        )
        todo = self.service.update_todo(
            args["pointer"],
            title=args.get("title"),
            notes=args.get("notes"),
            status=args.get("status"),
            due_at=due_iso,
            shelf=args.get("shelf"),
            tags=args.get("tags"),
        )
        return todo.model_dump()

    def _tool_complete_todo(self, args: dict[str, Any]) -> dict[str, Any]:
        todo = self.service.update_todo(args["pointer"], status="done")
        return todo.model_dump()

    def _tool_create_reminder(self, args: dict[str, Any]) -> dict[str, Any]:
        tz_name = self.service.get_settings().default_timezone
        delay = args.get("delay_minutes")
        if delay is not None:
            mins = max(1, int(delay))
            trig_iso = format_iso_utc(datetime.now(UTC) + timedelta(minutes=mins))
        elif args.get("trigger_at"):
            trig_iso = normalize_tool_timestamp(args["trigger_at"], tz_name)
        else:
            raise ValueError("Provide either delay_minutes or trigger_at.")

        existing = self.service.reminders.find_exact_active_reminder(args["message"], trig_iso)
        if existing is not None:
            return {
                "__tool_response__": {
                    "ok": True,
                    "already_existed": True,
                    "result": existing.model_dump(),
                }
            }
        rec = RecurrenceRule.model_validate(args["recurrence"]) if args.get("recurrence") else None
        rem = self.service.create_reminder(
            message=args["message"],
            trigger_at=trig_iso,
            recurrence=rec,
            targets=args.get("targets"),
        )
        return rem.model_dump()

    def _tool_update_reminder(self, args: dict[str, Any]) -> dict[str, Any]:
        tz_name = self.service.get_settings().default_timezone
        rem = self.service.update_reminder(
            args["pointer"],
            message=args.get("message"),
            trigger_at=(
                normalize_tool_timestamp(args["trigger_at"], tz_name)
                if args.get("trigger_at")
                else None
            ),
            status=args.get("status"),
            targets=args.get("targets"),
        )
        return rem.model_dump()

    def _tool_dismiss_reminder(self, args: dict[str, Any]) -> dict[str, Any]:
        rem = self.service.update_reminder(args["pointer"], status="dismissed")
        return rem.model_dump()

    def _tool_calculate(self, args: dict[str, Any]) -> dict[str, Any]:
        val = safe_calculate(args["expression"])
        return {"expression": args["expression"], "value": val}
