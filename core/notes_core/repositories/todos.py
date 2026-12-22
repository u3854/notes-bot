"""To-do repository: 4th first-class entity type."""

from __future__ import annotations

import json
import sqlite3

from notes_core.db import Database
from notes_core.models import (
    TodoRecord,
    TodoStatus,
    format_iso_utc,
    new_id,
    parse_iso_utc,
    utc_now_iso,
)
from notes_core.pointers import make_unique_pointer, record_alias, resolve_pointer
from notes_core.repositories.library import LibraryError, NotFoundError, _normalize_tags


class TodoRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create_todo(
        self,
        title: str,
        *,
        notes: str = "",
        due_at: str | None = None,
        shelf: str | None = None,
        tags: list[str] | None = None,
    ) -> TodoRecord:
        clean_title = title.strip()
        if not clean_title:
            raise LibraryError("To-do title cannot be empty.")
        now = utc_now_iso()
        todo_id = new_id()
        due_iso = format_iso_utc(parse_iso_utc(due_at)) if due_at else None
        clean_tags = _normalize_tags(tags)

        with self.db.transaction() as conn:
            shelf_id, shelf_slug = self._resolve_optional_shelf(conn, shelf)
            scope = shelf_slug or "inbox"
            _, pointer = make_unique_pointer(conn, "todo", scope, clean_title)
            conn.execute(
                """
                INSERT INTO todos (
                    id, pointer, title, notes, status, due_at, shelf_id, tags_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 'open', ?, ?, ?, ?, ?)
                """,
                (
                    todo_id,
                    pointer,
                    clean_title,
                    notes.strip(),
                    due_iso,
                    shelf_id,
                    json.dumps(clean_tags),
                    now,
                    now,
                ),
            )
            return self._get_todo_by_id(conn, todo_id)

    def find_exact_open_todo(self, title: str, shelf: str | None = None) -> TodoRecord | None:
        norm_title = " ".join(title.strip().lower().split())
        with self.db.connection() as conn:
            shelf_id, _ = self._resolve_optional_shelf(conn, shelf)
            if shelf_id is None:
                rows = conn.execute(
                    "SELECT id, title FROM todos "
                    "WHERE shelf_id IS NULL AND status = 'open' AND deleted_at IS NULL"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, title FROM todos "
                    "WHERE shelf_id = ? AND status = 'open' AND deleted_at IS NULL",
                    (shelf_id,),
                ).fetchall()
            for row in rows:
                if " ".join(row["title"].strip().lower().split()) == norm_title:
                    return self._get_todo_by_id(conn, row["id"])
            return None

    def get_todo(self, pointer_or_id: str) -> TodoRecord:
        with self.db.connection() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("todo",))
            if not resolved:
                raise NotFoundError(f"To-do not found: {pointer_or_id}")
            return self._get_todo_by_id(conn, resolved.entity_id)

    def list_todos(
        self,
        *,
        status: TodoStatus | None = None,
        shelf: str | None = None,
    ) -> list[TodoRecord]:
        with self.db.connection() as conn:
            clauses = ["t.deleted_at IS NULL"]
            params: list[str] = []
            if status:
                clauses.append("t.status = ?")
                params.append(status)
            if shelf:
                shelf_id, _ = self._resolve_optional_shelf(conn, shelf)
                clauses.append("t.shelf_id = ?")
                params.append(shelf_id or "")
            sql = f"""
                SELECT t.*, s.slug AS shelf_slug
                FROM todos t
                LEFT JOIN shelves s ON s.id = t.shelf_id
                WHERE {' AND '.join(clauses)}
                ORDER BY
                    CASE WHEN t.status = 'open' THEN 0 ELSE 1 END,
                    COALESCE(t.due_at, '9999-12-31T23:59:59Z') ASC,
                    t.updated_at DESC
            """
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_todo(r) for r in rows]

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
        now = utc_now_iso()
        with self.db.transaction() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("todo",))
            if not resolved:
                raise NotFoundError(f"To-do not found: {pointer_or_id}")
            current = self._get_todo_by_id(conn, resolved.entity_id)

            new_title = title.strip() if title is not None else current.title
            if not new_title:
                raise LibraryError("To-do title cannot be empty.")
            new_notes = notes.strip() if notes is not None else current.notes
            new_status = status or current.status
            new_due = (
                None
                if clear_due_at
                else (format_iso_utc(parse_iso_utc(due_at)) if due_at else current.due_at)
            )
            new_tags = _normalize_tags(tags) if tags is not None else current.tags

            if shelf is not None:
                new_shelf_id, new_shelf_slug = self._resolve_optional_shelf(conn, shelf)
            else:
                new_shelf_id, new_shelf_slug = current.shelf_id, current.shelf_slug

            new_pointer = current.pointer
            if new_title != current.title or new_shelf_id != current.shelf_id:
                scope = new_shelf_slug or "inbox"
                _, new_pointer = make_unique_pointer(
                    conn, "todo", scope, new_title, exclude_id=current.id
                )
                if new_pointer != current.pointer:
                    record_alias(conn, current.pointer, "todo", current.id)

            conn.execute(
                """
                UPDATE todos
                SET pointer = ?, title = ?, notes = ?, status = ?, due_at = ?, shelf_id = ?,
                    tags_json = ?, updated_at = ?, version = version + 1
                WHERE id = ?
                """,
                (
                    new_pointer,
                    new_title,
                    new_notes,
                    new_status,
                    new_due,
                    new_shelf_id,
                    json.dumps(new_tags),
                    now,
                    current.id,
                ),
            )
            return self._get_todo_by_id(conn, current.id)

    def delete_todo(self, pointer_or_id: str) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("todo",))
            if not resolved:
                raise NotFoundError(f"To-do not found: {pointer_or_id}")
            conn.execute(
                "UPDATE todos SET deleted_at = ?, updated_at = ?, version = version + 1 "
                "WHERE id = ?",
                (now, now, resolved.entity_id),
            )

    def _get_todo_by_id(self, conn: sqlite3.Connection, todo_id: str) -> TodoRecord:
        row = conn.execute(
            """
            SELECT t.*, s.slug AS shelf_slug
            FROM todos t
            LEFT JOIN shelves s ON s.id = t.shelf_id
            WHERE t.id = ? AND t.deleted_at IS NULL
            """,
            (todo_id,),
        ).fetchone()
        if not row:
            raise NotFoundError(f"To-do not found: {todo_id}")
        return self._row_to_todo(row)

    def _resolve_optional_shelf(
        self, conn: sqlite3.Connection, shelf: str | None
    ) -> tuple[str | None, str | None]:
        if not shelf:
            return None, None
        resolved = resolve_pointer(conn, shelf, ("shelf",))
        if resolved:
            row = conn.execute(
                "SELECT id, slug FROM shelves WHERE id = ?",
                (resolved.entity_id,),
            ).fetchone()
            return (row["id"], row["slug"]) if row else (None, None)
        row = conn.execute(
            "SELECT id, slug FROM shelves WHERE slug = ? AND deleted_at IS NULL",
            (shelf.strip().lower(),),
        ).fetchone()
        if row:
            return row["id"], row["slug"]
        raise NotFoundError(f"Shelf not found: {shelf}")

    @staticmethod
    def _row_to_todo(row: sqlite3.Row) -> TodoRecord:
        return TodoRecord(
            id=row["id"],
            pointer=row["pointer"],
            title=row["title"],
            notes=row["notes"],
            status=row["status"],
            due_at=row["due_at"],
            shelf_id=row["shelf_id"],
            shelf_slug=row["shelf_slug"],
            tags=json.loads(row["tags_json"] or "[]"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            version=row["version"],
        )
