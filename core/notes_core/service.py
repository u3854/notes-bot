"""Unified domain service wiring repositories with automatic search index syncing."""

from __future__ import annotations

from typing import Any, Literal

from notes_core.config import RuntimeSettings
from notes_core.db import Database
from notes_core.lifecycle import (
    ARCHIVED_REMINDER_STATUSES,
    ARCHIVED_TODO_STATUSES,
    is_archived_entity,
    on_todo_deleted,
    on_todo_status_changed,
)
from notes_core.models import (
    AuthorKind,
    BookRecord,
    EntityType,
    EventOccurrenceRecord,
    EventRecord,
    PageRecord,
    PendingPromptRecord,
    RecurrenceRule,
    ReminderRecord,
    ReminderStatus,
    ShelfRecord,
    TodoRecord,
    TodoStatus,
)
from notes_core.pointers import ResolvedEntity, resolve_pointer
from notes_core.repositories.calendar import CalendarRepository
from notes_core.repositories.library import LibraryRepository, NotFoundError
from notes_core.repositories.prompts import PromptRepository, SettingsRepository
from notes_core.repositories.reminders import ReminderRepository
from notes_core.repositories.todos import TodoRepository
from notes_core.retrieval.embeddings import EmbeddingProvider, build_embedding_provider
from notes_core.retrieval.search import SearchIndex, SearchResult


class NotesService:
    """Single entry point ensuring every write keeps the hybrid search index synchronized."""

    def __init__(
        self,
        db: Database,
        *,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self.db = db
        self.library = LibraryRepository(db)
        self.calendar = CalendarRepository(db)
        self.todos = TodoRepository(db)
        self.reminders = ReminderRepository(db)
        self.prompts = PromptRepository(db)
        self.settings_repo = SettingsRepository(db)

        if embedding_provider is None:
            embedding_provider = build_embedding_provider(self.settings_repo.get().embeddings)
        self.search_index = SearchIndex(db, embedding_provider=embedding_provider)
        self.prune_archived_search_docs()

    def prune_archived_search_docs(self) -> int:
        """Remove any archived reminders/todos left in search_docs from earlier versions."""
        removed = 0
        rem_placeholders = ", ".join("?" for _ in ARCHIVED_REMINDER_STATUSES)
        todo_placeholders = ", ".join("?" for _ in ARCHIVED_TODO_STATUSES)
        with self.db.connection() as conn:
            rem_ids = [
                r["id"]
                for r in conn.execute(
                    f"""
                    SELECT r.id FROM reminders r
                    JOIN search_docs sd ON sd.entity_type = 'rem' AND sd.entity_id = r.id
                    WHERE r.deleted_at IS NOT NULL OR r.status IN ({rem_placeholders})
                    """,
                    tuple(ARCHIVED_REMINDER_STATUSES),
                ).fetchall()
            ]
            todo_ids = [
                r["id"]
                for r in conn.execute(
                    f"""
                    SELECT t.id FROM todos t
                    JOIN search_docs sd ON sd.entity_type = 'todo' AND sd.entity_id = t.id
                    WHERE t.deleted_at IS NOT NULL OR t.status IN ({todo_placeholders})
                    """,
                    tuple(ARCHIVED_TODO_STATUSES),
                ).fetchall()
            ]
        for rid in rem_ids:
            self.search_index.remove_document("rem", rid)
            removed += 1
        for tid in todo_ids:
            self.search_index.remove_document("todo", tid)
            removed += 1
        return removed

    def get_settings(self) -> RuntimeSettings:
        return self.settings_repo.get()

    def patch_settings(self, updates: dict[str, Any]) -> RuntimeSettings:
        updated = self.settings_repo.patch(updates)
        if "embeddings" in updates:
            self.search_index.set_embedding_provider(build_embedding_provider(updated.embeddings))
        return updated

    def resolve(
        self, pointer_or_id: str, expected_types: tuple[EntityType, ...] | None = None
    ) -> ResolvedEntity | None:
        with self.db.connection() as conn:
            return resolve_pointer(conn, pointer_or_id, expected_types)

    def get_entity_dict(self, pointer_or_id: str) -> dict[str, Any]:
        resolved = self.resolve(pointer_or_id)
        if not resolved:
            raise NotFoundError(f"Entity not found: {pointer_or_id}")
        if resolved.entity_type == "shelf":
            return self.library.get_shelf(resolved.entity_id).model_dump()
        if resolved.entity_type == "book":
            return self.library.get_book(resolved.entity_id).model_dump()
        if resolved.entity_type == "page":
            return self.library.get_page(resolved.entity_id).model_dump()
        if resolved.entity_type == "event":
            return self.calendar.get_event(resolved.entity_id).model_dump()
        if resolved.entity_type == "todo":
            return self.todos.get_todo(resolved.entity_id).model_dump()
        if resolved.entity_type == "rem":
            return self.reminders.get_reminder(resolved.entity_id).model_dump()
        raise NotFoundError(f"Unsupported entity type: {resolved.entity_type}")

    # ── Library ───────────────────────────────────────────────────────────────

    def create_shelf(
        self, name: str, description: str = "", slug: str | None = None
    ) -> ShelfRecord:
        shelf = self.library.create_shelf(name, description=description, slug=slug)
        self.search_index.upsert_document(
            entity_type="shelf",
            entity_id=shelf.id,
            pointer=shelf.pointer,
            title=shelf.name,
            content=shelf.description,
            shelf_id=shelf.id,
            temporal_at=shelf.updated_at,
        )
        return shelf

    def update_shelf(
        self, pointer_or_id: str, *, name: str | None = None, description: str | None = None
    ) -> ShelfRecord:
        shelf = self.library.update_shelf(pointer_or_id, name=name, description=description)
        self.search_index.upsert_document(
            entity_type="shelf",
            entity_id=shelf.id,
            pointer=shelf.pointer,
            title=shelf.name,
            content=shelf.description,
            shelf_id=shelf.id,
            temporal_at=shelf.updated_at,
        )
        return shelf

    def delete_shelf(self, pointer_or_id: str) -> None:
        shelf = self.library.get_shelf(pointer_or_id)
        self.library.delete_shelf(shelf.id)
        self.search_index.remove_document("shelf", shelf.id)

    def create_book(
        self,
        shelf: str,
        title: str,
        description: str = "",
        created_by: AuthorKind = "user",
        initial_pages: list[str] | None = None,
        allow_cross_shelf: bool = False,
    ) -> BookRecord:
        book = self.library.create_book(
            shelf=shelf,
            title=title,
            description=description,
            created_by=created_by,
            initial_pages=initial_pages,
            allow_cross_shelf=allow_cross_shelf,
        )
        self._index_book(book)
        return book

    def add_page_to_book(
        self,
        book_ref: str,
        page_ref: str,
        *,
        added_by: AuthorKind = "user",
        allow_cross_shelf: bool = False,
    ) -> BookRecord:
        book = self.library.add_page_to_book(
            book_ref, page_ref, added_by=added_by, allow_cross_shelf=allow_cross_shelf
        )
        self._index_book(book)
        return book

    def remove_page_from_book(self, book_ref: str, page_ref: str) -> BookRecord:
        book = self.library.remove_page_from_book(book_ref, page_ref)
        self._index_book(book)
        return book

    def delete_book(self, book_ref: str) -> None:
        book = self.library.get_book(book_ref)
        self.library.delete_book(book.id)
        self.search_index.remove_document("book", book.id)

    def create_page(
        self,
        shelf: str,
        title: str,
        body: str,
        tags: list[str] | None = None,
        slug: str | None = None,
    ) -> PageRecord:
        page = self.library.create_page(shelf=shelf, title=title, body=body, tags=tags, slug=slug)
        self._index_page(page)
        return page

    def update_page(
        self,
        pointer_or_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
        tags: list[str] | None = None,
        shelf: str | None = None,
    ) -> PageRecord:
        page = self.library.update_page(
            pointer_or_id, title=title, body=body, tags=tags, shelf=shelf
        )
        self._index_page(page)
        return page

    def delete_page(self, pointer_or_id: str) -> None:
        page = self.library.get_page(pointer_or_id)
        self.library.delete_page(page.id)
        self.search_index.remove_document("page", page.id)

    def request_delete_page(self, pointer_or_id: str) -> tuple[PendingPromptRecord, dict[str, Any]]:
        """Persist a mechanical confirmation prompt to delete a Page (does NOT delete yet)."""
        impact = self.library.get_page_impact(pointer_or_id)
        page = impact["page"]
        assert isinstance(page, PageRecord)
        affected_books = impact["affected_books"]
        affected_reminders = impact["affected_reminders"]

        details: list[str] = []
        if affected_books:
            details.append(f"linked in {len(affected_books)} book(s)")
        if affected_reminders:
            details.append(f"targeted by {len(affected_reminders)} reminder(s)")
        suffix = f" ({', '.join(details)})" if details else ""
        message = f"Delete page '{page.title}' ({page.pointer}){suffix}?"

        payload: dict[str, Any] = {
            "action": "delete_page",
            "entity_kind": "page",
            "pointer": page.pointer,
            "title": page.title,
            "affected_books": affected_books,
            "affected_reminders": affected_reminders,
            "message": message,
            "options": [
                {"id": "confirm_delete", "label": "Confirm Delete"},
                {"id": "cancel", "label": "Cancel"},
            ],
        }
        prompt = self.prompts.create("confirm_action", payload)
        return prompt, {
            "pointer": page.pointer,
            "title": page.title,
            "affected_books": affected_books,
            "affected_reminders": affected_reminders,
        }

    # ── Calendar ──────────────────────────────────────────────────────────────

    def create_event(
        self,
        title: str,
        start_at: str,
        *,
        end_at: str | None = None,
        description: str = "",
        timezone: str = "UTC",
        recurrence: RecurrenceRule | None = None,
        tags: list[str] | None = None,
        shelf: str | None = None,
    ) -> EventRecord:
        event = self.calendar.create_event(
            title,
            start_at,
            end_at=end_at,
            description=description,
            timezone=timezone,
            recurrence=recurrence,
            tags=tags,
            shelf=shelf,
        )
        self._index_event(event)
        return event

    def update_event(
        self,
        pointer_or_id: str,
        *,
        title: str | None = None,
        description: str | None = None,
        start_at: str | None = None,
        end_at: str | None = None,
        clear_end_at: bool = False,
        timezone: str | None = None,
        recurrence: RecurrenceRule | None = None,
        clear_recurrence: bool = False,
        tags: list[str] | None = None,
        shelf: str | None = None,
    ) -> EventRecord:
        event = self.calendar.update_event(
            pointer_or_id,
            title=title,
            description=description,
            start_at=start_at,
            end_at=end_at,
            clear_end_at=clear_end_at,
            timezone=timezone,
            recurrence=recurrence,
            clear_recurrence=clear_recurrence,
            tags=tags,
            shelf=shelf,
        )
        self._index_event(event)
        return event

    def delete_event(self, pointer_or_id: str) -> None:
        event = self.calendar.get_event(pointer_or_id)
        self.calendar.delete_event(event.id)
        self.search_index.remove_document("event", event.id)

    def resolve_event_occurrence(
        self,
        occurrence_id: str,
        action: Literal["closed", "skipped", "rescheduled"],
        rescheduled_to: str | None = None,
    ) -> EventOccurrenceRecord:
        return self.calendar.resolve_occurrence(occurrence_id, action, rescheduled_to)

    # ── To-dos ────────────────────────────────────────────────────────────────

    def create_todo(
        self,
        title: str,
        *,
        notes: str = "",
        due_at: str | None = None,
        shelf: str | None = None,
        tags: list[str] | None = None,
    ) -> TodoRecord:
        todo = self.todos.create_todo(title, notes=notes, due_at=due_at, shelf=shelf, tags=tags)
        self._index_todo(todo)
        return todo

    def update_todo(
        self,
        pointer_or_id: str,
        *,
        title: str | None = None,
        notes: str | None = None,
        status: TodoStatus | None = None,
        due_at: str | None = None,
        clear_due_at: bool = False,
        shelf: str | None = None,
        tags: list[str] | None = None,
    ) -> TodoRecord:
        previous = self.todos.get_todo(pointer_or_id)
        todo = self.todos.update_todo(
            pointer_or_id,
            title=title,
            notes=notes,
            status=status,
            due_at=due_at,
            clear_due_at=clear_due_at,
            shelf=shelf,
            tags=tags,
        )
        self._index_todo(todo)
        on_todo_status_changed(self, todo, previous_status=previous.status)
        return todo

    def delete_todo(self, pointer_or_id: str) -> None:
        todo = self.todos.get_todo(pointer_or_id)
        on_todo_deleted(self, todo)
        self.todos.delete_todo(todo.id)
        self.search_index.remove_document("todo", todo.id)

    # ── Reminders ─────────────────────────────────────────────────────────────

    def create_reminder(
        self,
        message: str,
        trigger_at: str,
        *,
        recurrence: RecurrenceRule | None = None,
        targets: list[str] | None = None,
    ) -> ReminderRecord:
        rem = self.reminders.create_reminder(
            message, trigger_at, recurrence=recurrence, targets=targets
        )
        self._index_reminder(rem)
        return rem

    def update_reminder(
        self,
        pointer_or_id: str,
        *,
        message: str | None = None,
        trigger_at: str | None = None,
        recurrence: RecurrenceRule | None = None,
        clear_recurrence: bool = False,
        status: ReminderStatus | None = None,
        targets: list[str] | None = None,
    ) -> ReminderRecord:
        rem = self.reminders.update_reminder(
            pointer_or_id,
            message=message,
            trigger_at=trigger_at,
            recurrence=recurrence,
            clear_recurrence=clear_recurrence,
            status=status,
            targets=targets,
        )
        self._index_reminder(rem)
        return rem

    def delete_reminder(self, pointer_or_id: str) -> None:
        rem = self.reminders.get_reminder(pointer_or_id)
        self.reminders.delete_reminder(rem.id)
        self.search_index.remove_document("rem", rem.id)

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        *,
        entity_types: list[EntityType] | None = None,
        shelf: str | None = None,
        tags: list[str] | None = None,
        after: str | None = None,
        before: str | None = None,
        limit: int = 10,
        min_vector_score: float = 0.0,
    ) -> list[SearchResult]:
        shelf_id: str | None = None
        if shelf:
            shelf_id = self.library.get_shelf(shelf).id
        return self.search_index.search(
            query,
            entity_types=entity_types,
            shelf_id=shelf_id,
            tags=tags,
            after=after,
            before=before,
            limit=limit,
            min_vector_score=min_vector_score,
        )

    # ── Prompt resolution helper ──────────────────────────────────────────────

    def respond_to_pending_prompt(
        self,
        prompt_id: str,
        option_id: str,
        extra: dict[str, Any] | None = None,
    ) -> PendingPromptRecord:
        prompt = self.prompts.get(prompt_id)
        payload = prompt.payload
        extra = extra or {}

        if prompt.kind == "confirm_event_closure":
            occ_id = payload.get("occurrence_id")
            if occ_id:
                if option_id == "close":
                    self.resolve_event_occurrence(occ_id, "closed")
                elif option_id == "skip":
                    self.resolve_event_occurrence(occ_id, "skipped")
                elif option_id == "reschedule":
                    new_time = extra.get("rescheduled_to")
                    if not new_time:
                        raise ValueError("rescheduled_to is required to reschedule.")
                    self.resolve_event_occurrence(occ_id, "rescheduled", rescheduled_to=new_time)
            return self.prompts.resolve(prompt_id, "resolved")

        if prompt.kind == "reminder_due":
            rem_pointer = payload.get("reminder_pointer")
            if rem_pointer and option_id in ("complete", "dismiss", "stop"):
                try:
                    rem = self.reminders.get_reminder(rem_pointer)
                    if rem.recurrence is not None:
                        # For recurring reminders, Done/Dismiss only clears this occurrence's
                        # prompt; only explicit 'stop' disables future recurrences.
                        if option_id == "stop":
                            self.update_reminder(rem_pointer, status="dismissed")
                    else:
                        new_status: ReminderStatus = (
                            "completed" if option_id == "complete" else "dismissed"
                        )
                        self.update_reminder(rem_pointer, status=new_status)
                except NotFoundError:
                    pass
            return self.prompts.resolve(
                prompt_id, "dismissed" if option_id in ("dismiss", "stop") else "resolved"
            )

        if prompt.kind == "confirm_action":
            action = payload.get("action")
            if option_id == "cancel":
                return self.prompts.resolve(prompt_id, "dismissed")

            if action == "delete_page":
                ptr = payload.get("pointer")
                if option_id in ("confirm_delete", "confirm", "delete") and isinstance(ptr, str):
                    self.delete_page(ptr)
                    return self.prompts.resolve(prompt_id, "resolved")
                return self.prompts.resolve(prompt_id, "dismissed")

            if action == "upsert_page":
                existing_ptr = payload.get("existing_pointer")
                candidate = payload.get("candidate") or {}
                if option_id == "update" and isinstance(existing_ptr, str):
                    self.update_page(
                        existing_ptr,
                        title=candidate.get("merged_title") or candidate.get("title"),
                        body=candidate.get("merged_body") or candidate.get("body"),
                        tags=candidate.get("tags"),
                    )
                    return self.prompts.resolve(prompt_id, "resolved")
                if option_id == "save_copy" and candidate.get("shelf") and candidate.get("title"):
                    self.create_page(
                        shelf=candidate["shelf"],
                        title=candidate["title"],
                        body=candidate.get("body", ""),
                        tags=candidate.get("tags"),
                    )
                    return self.prompts.resolve(prompt_id, "resolved")

            if action == "upsert_book":
                existing_ptr = payload.get("existing_pointer")
                candidate = payload.get("candidate") or {}
                allow_cross = bool(candidate.get("allow_cross_shelf", False))
                if option_id == "update" and isinstance(existing_ptr, str):
                    for page_ptr in candidate.get("initial_pages") or []:
                        self.add_page_to_book(
                            existing_ptr,
                            page_ptr,
                            added_by="agent_approved",
                            allow_cross_shelf=allow_cross,
                        )
                    return self.prompts.resolve(prompt_id, "resolved")
                if option_id == "save_copy" and candidate.get("shelf") and candidate.get("title"):
                    self.create_book(
                        shelf=candidate["shelf"],
                        title=candidate["title"],
                        description=candidate.get("description", ""),
                        created_by="agent_approved",
                        initial_pages=candidate.get("initial_pages"),
                        allow_cross_shelf=allow_cross,
                    )
                    return self.prompts.resolve(prompt_id, "resolved")

            return self.prompts.resolve(prompt_id, "resolved")

        return self.prompts.resolve(
            prompt_id, "dismissed" if option_id in ("skip", "dismiss", "cancel") else "resolved"
        )

    # ── Indexing helpers ──────────────────────────────────────────────────────

    def _index_page(self, page: PageRecord) -> None:
        self.search_index.upsert_document(
            entity_type="page",
            entity_id=page.id,
            pointer=page.pointer,
            title=page.title,
            content=page.body,
            shelf_id=page.shelf_id,
            tags=page.tags,
            temporal_at=page.updated_at,
        )

    def _index_book(self, book: BookRecord) -> None:
        page_summary = " ".join(f"{p.title} ({p.pointer})" for p in book.pages)
        self.search_index.upsert_document(
            entity_type="book",
            entity_id=book.id,
            pointer=book.pointer,
            title=book.title,
            content=f"{book.description}\n{page_summary}".strip(),
            shelf_id=book.shelf_id,
            temporal_at=book.updated_at,
        )

    def _index_event(self, event: EventRecord) -> None:
        self.search_index.upsert_document(
            entity_type="event",
            entity_id=event.id,
            pointer=event.pointer,
            title=event.title,
            content=event.description,
            shelf_id=event.shelf_id,
            tags=event.tags,
            temporal_at=event.start_at,
        )

    def _index_todo(self, todo: TodoRecord) -> None:
        if is_archived_entity("todo", todo.status):
            self.search_index.remove_document("todo", todo.id)
            return
        self.search_index.upsert_document(
            entity_type="todo",
            entity_id=todo.id,
            pointer=todo.pointer,
            title=todo.title,
            content=todo.notes,
            shelf_id=todo.shelf_id,
            tags=todo.tags,
            temporal_at=todo.due_at or todo.updated_at,
        )

    def _index_reminder(self, rem: ReminderRecord) -> None:
        if is_archived_entity("rem", rem.status):
            self.search_index.remove_document("rem", rem.id)
            return
        target_summary = " ".join(t.pointer for t in rem.targets)
        self.search_index.upsert_document(
            entity_type="rem",
            entity_id=rem.id,
            pointer=rem.pointer,
            title=rem.message,
            content=target_summary,
            temporal_at=rem.trigger_at,
        )
