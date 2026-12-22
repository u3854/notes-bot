"""Narrow, high-reliability agent tools (shelves are intentionally agent-immutable)."""

from __future__ import annotations

import ast
import operator
from typing import Any

from notes_core.models import RecurrenceRule
from notes_core.service import NotesService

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


# Note: Intentionally NO create_shelf / delete_shelf tools — shelves are agent-immutable.
TOOL_DEFINITIONS: list[dict[str, Any]] = [
    _fn(
        "search_items",
        "Hybrid keyword + semantic search across Library, Calendar, To-dos, and Reminders.",
        {
            "query": {"type": "string"},
            "entity_types": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": ["shelf", "book", "page", "event", "todo", "rem"],
                },
            },
            "shelf": {"type": "string", "description": "Shelf slug or pointer (e.g. 'work')."},
            "tags": {"type": "array", "items": {"type": "string"}},
            "after": {"type": "string", "description": "ISO-8601 UTC lower bound."},
            "before": {"type": "string", "description": "ISO-8601 UTC upper bound."},
            "limit": {"type": "integer", "default": 10},
        },
        required=["query"],
    ),
    _fn(
        "get_item",
        "Fetch full details of a stored item by readable pointer (e.g. 'page:work/ffmpeg-embed').",
        {"pointer": {"type": "string"}},
        required=["pointer"],
    ),
    _fn(
        "list_shelves",
        "List all user-defined shelves.",
        {},
    ),
    _fn(
        "list_books",
        "List curated books, optionally filtered by shelf.",
        {"shelf": {"type": "string"}},
    ),
    _fn(
        "save_page",
        "Create an atomic Page inside an existing Shelf (ONLY when user explicitly asked to save).",
        {
            "shelf": {"type": "string"},
            "title": {"type": "string"},
            "body": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        required=["shelf", "title", "body"],
    ),
    _fn(
        "update_page",
        "Update an existing Page by pointer.",
        {
            "pointer": {"type": "string"},
            "title": {"type": "string"},
            "body": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "shelf": {"type": "string"},
        },
        required=["pointer"],
    ),
    _fn(
        "add_page_to_book",
        "Link an existing Page pointer into an existing Book (user-approved or explicit command).",
        {
            "book_pointer": {"type": "string"},
            "page_pointer": {"type": "string"},
            "allow_cross_shelf": {"type": "boolean", "default": False},
        },
        required=["book_pointer", "page_pointer"],
    ),
    _fn(
        "create_event",
        "Create a Calendar event (no built-in reminder; schedule reminders separately).",
        {
            "title": {"type": "string"},
            "start_at": {"type": "string", "description": "ISO-8601 timestamp."},
            "end_at": {"type": "string"},
            "description": {"type": "string"},
            "timezone": {"type": "string", "default": "UTC"},
            "recurrence": {"type": "object"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "shelf": {"type": "string"},
        },
        required=["title", "start_at"],
    ),
    _fn(
        "update_event",
        "Update an existing Calendar event by pointer.",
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
        "Close, skip, or reschedule a recurring event occurrence.",
        {
            "occurrence_id": {"type": "string"},
            "action": {"type": "string", "enum": ["closed", "skipped", "rescheduled"]},
            "rescheduled_to": {"type": "string"},
        },
        required=["occurrence_id", "action"],
    ),
    _fn(
        "create_todo",
        "Create a To-do item (4th core entity type).",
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
        "Update an existing To-do by pointer.",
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
        "Mark a To-do as done by pointer.",
        {"pointer": {"type": "string"}},
        required=["pointer"],
    ),
    _fn(
        "create_reminder",
        "Create an independent Reminder pointing to 0 or more entity pointers.",
        {
            "message": {"type": "string"},
            "trigger_at": {"type": "string", "description": "ISO-8601 UTC trigger time."},
            "recurrence": {"type": "object"},
            "targets": {"type": "array", "items": {"type": "string"}},
        },
        required=["message", "trigger_at"],
    ),
    _fn(
        "update_reminder",
        "Update an existing Reminder by pointer.",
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
        "Dismiss a Reminder by pointer.",
        {"pointer": {"type": "string"}},
        required=["pointer"],
    ),
    _fn(
        "calculate",
        "Safely evaluate basic arithmetic expressions.",
        {"expression": {"type": "string"}},
        required=["expression"],
    ),
]


class ToolDispatcher:
    """Executes allow-listed agent tools directly against NotesService."""

    def __init__(self, service: NotesService) -> None:
        self.service = service

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            handler = getattr(self, f"_tool_{name}", None)
            if handler is None:
                return {"error": f"Tool not allowed or unknown: {name}"}
            return {"ok": True, "result": handler(args)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _tool_search_items(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        results = self.service.search(
            args["query"],
            entity_types=args.get("entity_types"),
            shelf=args.get("shelf"),
            tags=args.get("tags"),
            after=args.get("after"),
            before=args.get("before"),
            limit=int(args.get("limit", 10)),
        )
        return [r.model_dump() for r in results]

    def _tool_get_item(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.service.get_entity_dict(args["pointer"])

    def _tool_list_shelves(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        return [s.model_dump() for s in self.service.library.list_shelves()]

    def _tool_list_books(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        return [b.model_dump() for b in self.service.library.list_books(shelf=args.get("shelf"))]

    def _tool_save_page(self, args: dict[str, Any]) -> dict[str, Any]:
        page = self.service.create_page(
            shelf=args["shelf"],
            title=args["title"],
            body=args["body"],
            tags=args.get("tags"),
        )
        return page.model_dump()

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
        rec = RecurrenceRule.model_validate(args["recurrence"]) if args.get("recurrence") else None
        event = self.service.create_event(
            title=args["title"],
            start_at=args["start_at"],
            end_at=args.get("end_at"),
            description=args.get("description", ""),
            timezone=args.get("timezone", "UTC"),
            recurrence=rec,
            tags=args.get("tags"),
            shelf=args.get("shelf"),
        )
        return event.model_dump()

    def _tool_update_event(self, args: dict[str, Any]) -> dict[str, Any]:
        event = self.service.update_event(
            args["pointer"],
            title=args.get("title"),
            description=args.get("description"),
            start_at=args.get("start_at"),
            end_at=args.get("end_at"),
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
        todo = self.service.create_todo(
            title=args["title"],
            notes=args.get("notes", ""),
            due_at=args.get("due_at"),
            shelf=args.get("shelf"),
            tags=args.get("tags"),
        )
        return todo.model_dump()

    def _tool_update_todo(self, args: dict[str, Any]) -> dict[str, Any]:
        todo = self.service.update_todo(
            args["pointer"],
            title=args.get("title"),
            notes=args.get("notes"),
            status=args.get("status"),
            due_at=args.get("due_at"),
            shelf=args.get("shelf"),
            tags=args.get("tags"),
        )
        return todo.model_dump()

    def _tool_complete_todo(self, args: dict[str, Any]) -> dict[str, Any]:
        todo = self.service.update_todo(args["pointer"], status="done")
        return todo.model_dump()

    def _tool_create_reminder(self, args: dict[str, Any]) -> dict[str, Any]:
        rec = RecurrenceRule.model_validate(args["recurrence"]) if args.get("recurrence") else None
        rem = self.service.create_reminder(
            message=args["message"],
            trigger_at=args["trigger_at"],
            recurrence=rec,
            targets=args.get("targets"),
        )
        return rem.model_dump()

    def _tool_update_reminder(self, args: dict[str, Any]) -> dict[str, Any]:
        rem = self.service.update_reminder(
            args["pointer"],
            message=args.get("message"),
            trigger_at=args.get("trigger_at"),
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
