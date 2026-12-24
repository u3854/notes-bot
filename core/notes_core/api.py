"""FastAPI HTTP + SSE local API for notes-core."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from notes_core import __version__
from notes_core.agent.orchestrator import AgentOrchestrator
from notes_core.agent.providers import LLMProvider, build_llm_provider
from notes_core.agent.schemas import AgentResponse, build_response_schema
from notes_core.config import AppConfig
from notes_core.db import Database
from notes_core.models import (
    EntityType,
    RecurrenceRule,
    ReminderStatus,
    TodoStatus,
)
from notes_core.repositories.library import LibraryError, NotFoundError
from notes_core.retrieval.embeddings import EmbeddingProvider
from notes_core.scheduler import DeterministicScheduler, EventHub, format_sse_message
from notes_core.service import NotesService

# ── Request bodies ────────────────────────────────────────────────────────────

class TurnRequest(BaseModel):
    message: str = Field(min_length=1)


class ShelfCreateRequest(BaseModel):
    name: str
    description: str = ""
    slug: str | None = None


class ShelfUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None


class BookCreateRequest(BaseModel):
    shelf: str
    title: str
    description: str = ""
    initial_pages: list[str] = Field(default_factory=list)
    allow_cross_shelf: bool = False


class BookLinkPageRequest(BaseModel):
    page_pointer: str
    allow_cross_shelf: bool = False


class PageCreateRequest(BaseModel):
    shelf: str
    title: str
    body: str
    tags: list[str] = Field(default_factory=list)
    slug: str | None = None


class PageUpdateRequest(BaseModel):
    title: str | None = None
    body: str | None = None
    tags: list[str] | None = None
    shelf: str | None = None


class EventCreateRequest(BaseModel):
    title: str
    start_at: str
    end_at: str | None = None
    description: str = ""
    timezone: str = "UTC"
    recurrence: RecurrenceRule | None = None
    tags: list[str] = Field(default_factory=list)
    shelf: str | None = None


class EventUpdateRequest(BaseModel):
    title: str | None = None
    description: str | None = None
    start_at: str | None = None
    end_at: str | None = None
    clear_end_at: bool = False
    timezone: str | None = None
    recurrence: RecurrenceRule | None = None
    clear_recurrence: bool = False
    tags: list[str] | None = None
    shelf: str | None = None


class OccurrenceResolveRequest(BaseModel):
    action: Literal["closed", "skipped", "rescheduled"]
    rescheduled_to: str | None = None


class TodoCreateRequest(BaseModel):
    title: str
    notes: str = ""
    due_at: str | None = None
    shelf: str | None = None
    tags: list[str] = Field(default_factory=list)


class TodoUpdateRequest(BaseModel):
    title: str | None = None
    notes: str | None = None
    status: TodoStatus | None = None
    due_at: str | None = None
    clear_due_at: bool = False
    shelf: str | None = None
    tags: list[str] | None = None


class ReminderCreateRequest(BaseModel):
    message: str
    trigger_at: str
    recurrence: RecurrenceRule | None = None
    targets: list[str] = Field(default_factory=list)


class ReminderUpdateRequest(BaseModel):
    message: str | None = None
    trigger_at: str | None = None
    recurrence: RecurrenceRule | None = None
    clear_recurrence: bool = False
    status: ReminderStatus | None = None
    targets: list[str] | None = None


class PromptRespondRequest(BaseModel):
    option_id: str
    extra: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = ""
    entity_types: list[EntityType] | None = None
    shelf: str | None = None
    tags: list[str] | None = None
    after: str | None = None
    before: str | None = None
    limit: int = Field(default=10, ge=1, le=100)


# ── App factory ───────────────────────────────────────────────────────────────

def create_app(
    config: AppConfig | None = None,
    *,
    llm_provider: LLMProvider | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> FastAPI:
    app_config = config or AppConfig()
    db = Database(app_config.db_path)
    service = NotesService(db, embedding_provider=embedding_provider)
    hub = EventHub()
    orchestrator = AgentOrchestrator(
        service,
        provider=llm_provider,
        hub=hub,
        max_ephemeral_turns=app_config.max_ephemeral_turns,
    )
    scheduler = DeterministicScheduler(service, hub=hub)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if app_config.scheduler_enabled:
            scheduler.start()
        try:
            yield
        finally:
            await scheduler.stop()
            db.close()

    app = FastAPI(title="notes-core", version=__version__, lifespan=lifespan)
    app.state.db = db
    app.state.service = service
    app.state.orchestrator = orchestrator
    app.state.hub = hub
    app.state.scheduler = scheduler

    def _map_errors(fn):
        try:
            return fn()
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (LibraryError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ── Health & Settings ─────────────────────────────────────────────────────

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        settings = service.get_settings()
        provider = llm_provider or build_llm_provider(settings.llm)
        llm_status = await provider.health_check()
        return {
            "status": "ok",
            "version": __version__,
            "db_path": str(db.db_path),
            "sqlite_vec_enabled": db.vec_enabled,
            "embedding_provider": service.search_index.embedding_provider.name,
            "embedding_model": service.search_index.embedding_provider.model_name,
            "embeddings_enabled": service.search_index.embedding_provider.enabled,
            "llm": llm_status,
        }

    @app.get("/api/v1/settings")
    async def get_settings() -> dict[str, Any]:
        return service.get_settings().model_dump()

    @app.patch("/api/v1/settings")
    async def patch_settings(updates: dict[str, Any]) -> dict[str, Any]:
        updated = _map_errors(lambda: service.patch_settings(updates))
        hub.publish("settings_updated", {"suggestions": updated.suggestions.model_dump()})
        return updated.model_dump()

    @app.get("/api/v1/agent/schema")
    async def get_agent_schema() -> dict[str, Any]:
        return build_response_schema(service.get_settings().suggestions)

    # ── Agent Turn & Ephemeral Reset ──────────────────────────────────────────

    @app.post("/api/v1/turn", response_model=AgentResponse)
    async def agent_turn(body: TurnRequest) -> AgentResponse:
        return await orchestrator.run_turn(body.message)

    @app.post("/api/v1/turn/reset")
    async def reset_turn_history() -> dict[str, str]:
        orchestrator.clear_ephemeral_history()
        return {"status": "cleared"}

    # ── Pending Prompts & SSE ─────────────────────────────────────────────────

    @app.get("/api/v1/prompts")
    async def list_prompts(
        status: Literal["open", "resolved", "dismissed"] | None = Query(default="open"),
    ) -> list[dict[str, Any]]:
        return [p.model_dump() for p in service.prompts.list(status=status)]

    @app.post("/api/v1/prompts/{prompt_id}/respond")
    async def respond_prompt(prompt_id: str, body: PromptRespondRequest) -> dict[str, Any]:
        resolved = _map_errors(
            lambda: service.respond_to_pending_prompt(prompt_id, body.option_id, body.extra)
        )
        hub.publish("prompt_resolved", resolved.model_dump())
        if resolved.kind == "confirm_action" and resolved.status == "resolved":
            entity_kind = resolved.payload.get("entity_kind")
            if entity_kind:
                hub.publish(
                    "entity_updated",
                    {
                        "entity_type": entity_kind,
                        "pointer": resolved.payload.get("pointer")
                        or resolved.payload.get("existing_pointer"),
                    },
                )
        return resolved.model_dump()

    @app.get("/api/v1/events/stream")
    async def events_stream(request: Request) -> StreamingResponse:
        queue = hub.subscribe()

        async def _generator() -> AsyncIterator[str]:
            try:
                yield format_sse_message("connected", {"status": "ok"})
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield format_sse_message(event["event"], event["data"])
                    except TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                hub.unsubscribe(queue)

        return StreamingResponse(
            _generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ── Generic Pointer Lookup & Search ───────────────────────────────────────

    @app.get("/api/v1/resolve/{pointer:path}")
    async def resolve_item(pointer: str) -> dict[str, Any]:
        return _map_errors(lambda: service.get_entity_dict(pointer))

    @app.post("/api/v1/search")
    async def search_items(body: SearchRequest) -> list[dict[str, Any]]:
        results = _map_errors(
            lambda: service.search(
                body.query,
                entity_types=body.entity_types,
                shelf=body.shelf,
                tags=body.tags,
                after=body.after,
                before=body.before,
                limit=body.limit,
            )
        )
        return [r.model_dump() for r in results]

    # ── Library: Shelves, Books, Pages ────────────────────────────────────────

    @app.get("/api/v1/library/shelves")
    async def list_shelves() -> list[dict[str, Any]]:
        return [s.model_dump() for s in service.library.list_shelves()]

    @app.post("/api/v1/library/shelves", status_code=201)
    async def create_shelf(body: ShelfCreateRequest) -> dict[str, Any]:
        shelf = _map_errors(
            lambda: service.create_shelf(body.name, description=body.description, slug=body.slug)
        )
        hub.publish("entity_updated", {"entity_type": "shelf", "pointer": shelf.pointer})
        return shelf.model_dump()

    @app.patch("/api/v1/library/shelves/{pointer:path}")
    async def update_shelf(pointer: str, body: ShelfUpdateRequest) -> dict[str, Any]:
        shelf = _map_errors(
            lambda: service.update_shelf(pointer, name=body.name, description=body.description)
        )
        hub.publish("entity_updated", {"entity_type": "shelf", "pointer": shelf.pointer})
        return shelf.model_dump()

    @app.delete("/api/v1/library/shelves/{pointer:path}", status_code=204)
    async def delete_shelf(pointer: str) -> None:
        _map_errors(lambda: service.delete_shelf(pointer))

    @app.get("/api/v1/library/books")
    async def list_books(shelf: str | None = None) -> list[dict[str, Any]]:
        books = _map_errors(lambda: service.library.list_books(shelf=shelf))
        return [b.model_dump() for b in books]

    @app.post("/api/v1/library/books", status_code=201)
    async def create_book(body: BookCreateRequest) -> dict[str, Any]:
        book = _map_errors(
            lambda: service.create_book(
                shelf=body.shelf,
                title=body.title,
                description=body.description,
                initial_pages=body.initial_pages,
                allow_cross_shelf=body.allow_cross_shelf,
            )
        )
        hub.publish("entity_updated", {"entity_type": "book", "pointer": book.pointer})
        return book.model_dump()

    @app.post("/api/v1/library/books/{pointer:path}/pages")
    async def link_page_to_book(pointer: str, body: BookLinkPageRequest) -> dict[str, Any]:
        book = _map_errors(
            lambda: service.add_page_to_book(
                pointer, body.page_pointer, allow_cross_shelf=body.allow_cross_shelf
            )
        )
        hub.publish("entity_updated", {"entity_type": "book", "pointer": book.pointer})
        return book.model_dump()

    @app.delete("/api/v1/library/books/{book_pointer:path}/pages/{page_pointer:path}")
    async def unlink_page_from_book(book_pointer: str, page_pointer: str) -> dict[str, Any]:
        book = _map_errors(lambda: service.remove_page_from_book(book_pointer, page_pointer))
        hub.publish("entity_updated", {"entity_type": "book", "pointer": book.pointer})
        return book.model_dump()

    @app.get("/api/v1/library/books/{pointer:path}")
    async def get_book(pointer: str) -> dict[str, Any]:
        return _map_errors(lambda: service.library.get_book(pointer)).model_dump()

    @app.delete("/api/v1/library/books/{pointer:path}", status_code=204)
    async def delete_book(pointer: str) -> None:
        _map_errors(lambda: service.delete_book(pointer))

    @app.get("/api/v1/library/pages")
    async def list_pages(shelf: str | None = None, tag: str | None = None) -> list[dict[str, Any]]:
        pages = _map_errors(lambda: service.library.list_pages(shelf=shelf, tag=tag))
        return [p.model_dump() for p in pages]

    @app.post("/api/v1/library/pages", status_code=201)
    async def create_page(body: PageCreateRequest) -> dict[str, Any]:
        page = _map_errors(
            lambda: service.create_page(
                shelf=body.shelf,
                title=body.title,
                body=body.body,
                tags=body.tags,
                slug=body.slug,
            )
        )
        hub.publish("entity_updated", {"entity_type": "page", "pointer": page.pointer})
        return page.model_dump()

    @app.get("/api/v1/library/pages/{pointer:path}")
    async def get_page(pointer: str) -> dict[str, Any]:
        return _map_errors(lambda: service.library.get_page(pointer)).model_dump()

    @app.patch("/api/v1/library/pages/{pointer:path}")
    async def update_page(pointer: str, body: PageUpdateRequest) -> dict[str, Any]:
        page = _map_errors(
            lambda: service.update_page(
                pointer,
                title=body.title,
                body=body.body,
                tags=body.tags,
                shelf=body.shelf,
            )
        )
        hub.publish("entity_updated", {"entity_type": "page", "pointer": page.pointer})
        return page.model_dump()

    @app.delete("/api/v1/library/pages/{pointer:path}", status_code=204)
    async def delete_page(pointer: str) -> None:
        _map_errors(lambda: service.delete_page(pointer))

    # ── Calendar ──────────────────────────────────────────────────────────────

    @app.get("/api/v1/calendar/events")
    async def list_events(
        after: str | None = None,
        before: str | None = None,
        shelf: str | None = None,
    ) -> list[dict[str, Any]]:
        events = _map_errors(
            lambda: service.calendar.list_events(after=after, before=before, shelf=shelf)
        )
        return [e.model_dump() for e in events]

    @app.post("/api/v1/calendar/events", status_code=201)
    async def create_event(body: EventCreateRequest) -> dict[str, Any]:
        event = _map_errors(
            lambda: service.create_event(
                title=body.title,
                start_at=body.start_at,
                end_at=body.end_at,
                description=body.description,
                timezone=body.timezone,
                recurrence=body.recurrence,
                tags=body.tags,
                shelf=body.shelf,
            )
        )
        hub.publish("entity_updated", {"entity_type": "event", "pointer": event.pointer})
        return event.model_dump()

    @app.get("/api/v1/calendar/events/{pointer:path}/occurrences")
    async def list_event_occurrences(pointer: str) -> list[dict[str, Any]]:
        occs = _map_errors(lambda: service.calendar.list_occurrences(pointer))
        return [o.model_dump() for o in occs]

    @app.post("/api/v1/calendar/occurrences/{occurrence_id}/resolve")
    async def resolve_occurrence(
        occurrence_id: str, body: OccurrenceResolveRequest
    ) -> dict[str, Any]:
        occ = _map_errors(
            lambda: service.resolve_event_occurrence(
                occurrence_id, body.action, rescheduled_to=body.rescheduled_to
            )
        )
        return occ.model_dump()

    @app.get("/api/v1/calendar/events/{pointer:path}")
    async def get_event(pointer: str) -> dict[str, Any]:
        return _map_errors(lambda: service.calendar.get_event(pointer)).model_dump()

    @app.patch("/api/v1/calendar/events/{pointer:path}")
    async def update_event(pointer: str, body: EventUpdateRequest) -> dict[str, Any]:
        event = _map_errors(
            lambda: service.update_event(
                pointer,
                title=body.title,
                description=body.description,
                start_at=body.start_at,
                end_at=body.end_at,
                clear_end_at=body.clear_end_at,
                timezone=body.timezone,
                recurrence=body.recurrence,
                clear_recurrence=body.clear_recurrence,
                tags=body.tags,
                shelf=body.shelf,
            )
        )
        hub.publish("entity_updated", {"entity_type": "event", "pointer": event.pointer})
        return event.model_dump()

    @app.delete("/api/v1/calendar/events/{pointer:path}", status_code=204)
    async def delete_event(pointer: str) -> None:
        _map_errors(lambda: service.delete_event(pointer))

    # ── To-dos ────────────────────────────────────────────────────────────────

    @app.get("/api/v1/todos")
    async def list_todos(
        status: TodoStatus | None = None,
        shelf: str | None = None,
    ) -> list[dict[str, Any]]:
        todos = _map_errors(lambda: service.todos.list_todos(status=status, shelf=shelf))
        return [t.model_dump() for t in todos]

    @app.post("/api/v1/todos", status_code=201)
    async def create_todo(body: TodoCreateRequest) -> dict[str, Any]:
        todo = _map_errors(
            lambda: service.create_todo(
                title=body.title,
                notes=body.notes,
                due_at=body.due_at,
                shelf=body.shelf,
                tags=body.tags,
            )
        )
        hub.publish("entity_updated", {"entity_type": "todo", "pointer": todo.pointer})
        return todo.model_dump()

    @app.get("/api/v1/todos/{pointer:path}")
    async def get_todo(pointer: str) -> dict[str, Any]:
        return _map_errors(lambda: service.todos.get_todo(pointer)).model_dump()

    @app.patch("/api/v1/todos/{pointer:path}")
    async def update_todo(pointer: str, body: TodoUpdateRequest) -> dict[str, Any]:
        todo = _map_errors(
            lambda: service.update_todo(
                pointer,
                title=body.title,
                notes=body.notes,
                status=body.status,
                due_at=body.due_at,
                clear_due_at=body.clear_due_at,
                shelf=body.shelf,
                tags=body.tags,
            )
        )
        hub.publish("entity_updated", {"entity_type": "todo", "pointer": todo.pointer})
        return todo.model_dump()

    @app.delete("/api/v1/todos/{pointer:path}", status_code=204)
    async def delete_todo(pointer: str) -> None:
        _map_errors(lambda: service.delete_todo(pointer))

    # ── Reminders ─────────────────────────────────────────────────────────────

    @app.get("/api/v1/reminders")
    async def list_reminders(status: ReminderStatus | None = None) -> list[dict[str, Any]]:
        rems = _map_errors(lambda: service.reminders.list_reminders(status=status))
        return [r.model_dump() for r in rems]

    @app.post("/api/v1/reminders", status_code=201)
    async def create_reminder(body: ReminderCreateRequest) -> dict[str, Any]:
        rem = _map_errors(
            lambda: service.create_reminder(
                message=body.message,
                trigger_at=body.trigger_at,
                recurrence=body.recurrence,
                targets=body.targets,
            )
        )
        hub.publish("entity_updated", {"entity_type": "rem", "pointer": rem.pointer})
        return rem.model_dump()

    @app.get("/api/v1/reminders/{pointer:path}")
    async def get_reminder(pointer: str) -> dict[str, Any]:
        return _map_errors(lambda: service.reminders.get_reminder(pointer)).model_dump()

    @app.patch("/api/v1/reminders/{pointer:path}")
    async def update_reminder(pointer: str, body: ReminderUpdateRequest) -> dict[str, Any]:
        rem = _map_errors(
            lambda: service.update_reminder(
                pointer,
                message=body.message,
                trigger_at=body.trigger_at,
                recurrence=body.recurrence,
                clear_recurrence=body.clear_recurrence,
                status=body.status,
                targets=body.targets,
            )
        )
        hub.publish("entity_updated", {"entity_type": "rem", "pointer": rem.pointer})
        return rem.model_dump()

    @app.delete("/api/v1/reminders/{pointer:path}", status_code=204)
    async def delete_reminder(pointer: str) -> None:
        _map_errors(lambda: service.delete_reminder(pointer))

    return app
