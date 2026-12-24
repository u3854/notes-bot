"""Calendar repository: one-off and recurring events (no built-in reminders, no .ics)."""

from __future__ import annotations

import json
import sqlite3
from typing import Literal

from notes_core.db import Database
from notes_core.models import (
    EventOccurrenceRecord,
    EventRecord,
    RecurrenceRule,
    format_iso_utc,
    new_id,
    parse_iso_utc,
    utc_now_iso,
)
from notes_core.pointers import make_unique_pointer, record_alias, resolve_pointer
from notes_core.recurrence import next_occurrence
from notes_core.repositories.library import LibraryError, NotFoundError, _normalize_tags


class CalendarRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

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
        clean_title = title.strip()
        if not clean_title:
            raise LibraryError("Event title cannot be empty.")
        start_dt = parse_iso_utc(start_at)
        start_iso = format_iso_utc(start_dt)
        end_iso = format_iso_utc(parse_iso_utc(end_at)) if end_at else None
        if end_iso and parse_iso_utc(end_iso) < start_dt:
            raise LibraryError("Event end_at cannot precede start_at.")

        date_scope = start_dt.strftime("%Y-%m-%d")
        now = utc_now_iso()
        event_id = new_id()
        clean_tags = _normalize_tags(tags)

        with self.db.transaction() as conn:
            shelf_id = self._resolve_optional_shelf_id(conn, shelf)
            _, pointer = make_unique_pointer(conn, "event", date_scope, clean_title)
            conn.execute(
                """
                INSERT INTO events (
                    id, pointer, title, description, start_at, end_at, timezone,
                    recurrence_json, tags_json, shelf_id, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    pointer,
                    clean_title,
                    description.strip(),
                    start_iso,
                    end_iso,
                    timezone,
                    recurrence.model_dump_json() if recurrence else None,
                    json.dumps(clean_tags),
                    shelf_id,
                    now,
                    now,
                ),
            )
            if recurrence is not None:
                conn.execute(
                    """
                    INSERT INTO event_occurrences (id, event_id, scheduled_start, status)
                    VALUES (?, ?, ?, 'pending')
                    """,
                    (new_id(), event_id, start_iso),
                )
            return self._get_event_by_id(conn, event_id)

    def find_exact_event(self, title: str, start_at: str) -> EventRecord | None:
        norm_title = " ".join(title.strip().lower().split())
        start_iso = format_iso_utc(parse_iso_utc(start_at))
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT id, title FROM events WHERE start_at = ? AND deleted_at IS NULL",
                (start_iso,),
            ).fetchall()
            for row in rows:
                if " ".join(row["title"].strip().lower().split()) == norm_title:
                    return self._get_event_by_id(conn, row["id"])
            return None

    def get_event(self, pointer_or_id: str) -> EventRecord:
        with self.db.connection() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("event",))
            if not resolved:
                raise NotFoundError(f"Event not found: {pointer_or_id}")
            return self._get_event_by_id(conn, resolved.entity_id)

    def list_events(
        self,
        *,
        after: str | None = None,
        before: str | None = None,
        shelf: str | None = None,
    ) -> list[EventRecord]:
        with self.db.connection() as conn:
            clauses = ["e.deleted_at IS NULL"]
            params: list[str] = []
            if after:
                clauses.append("e.start_at >= ?")
                params.append(format_iso_utc(parse_iso_utc(after)))
            if before:
                clauses.append("e.start_at <= ?")
                params.append(format_iso_utc(parse_iso_utc(before)))
            if shelf:
                shelf_id = self._resolve_optional_shelf_id(conn, shelf)
                clauses.append("e.shelf_id = ?")
                params.append(shelf_id or "")
            sql = f"""
                SELECT e.*, s.slug AS shelf_slug
                FROM events e
                LEFT JOIN shelves s ON s.id = e.shelf_id
                WHERE {' AND '.join(clauses)}
                ORDER BY e.start_at ASC
            """
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_event(r) for r in rows]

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
        now = utc_now_iso()
        with self.db.transaction() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("event",))
            if not resolved:
                raise NotFoundError(f"Event not found: {pointer_or_id}")
            current = self._get_event_by_id(conn, resolved.entity_id)

            new_title = title.strip() if title is not None else current.title
            if not new_title:
                raise LibraryError("Event title cannot be empty.")
            new_desc = description.strip() if description is not None else current.description
            new_start = format_iso_utc(parse_iso_utc(start_at)) if start_at else current.start_at
            new_end = (
                None
                if clear_end_at
                else (format_iso_utc(parse_iso_utc(end_at)) if end_at else current.end_at)
            )
            new_tz = timezone or current.timezone
            new_recurrence = (
                None
                if clear_recurrence
                else (recurrence if recurrence is not None else current.recurrence)
            )
            new_tags = _normalize_tags(tags) if tags is not None else current.tags
            new_shelf_id = (
                self._resolve_optional_shelf_id(conn, shelf)
                if shelf is not None
                else current.shelf_id
            )

            new_pointer = current.pointer
            if new_title != current.title or new_start != current.start_at:
                date_scope = parse_iso_utc(new_start).strftime("%Y-%m-%d")
                _, new_pointer = make_unique_pointer(
                    conn, "event", date_scope, new_title, exclude_id=current.id
                )
                if new_pointer != current.pointer:
                    record_alias(conn, current.pointer, "event", current.id)

            conn.execute(
                """
                UPDATE events
                SET pointer = ?, title = ?, description = ?, start_at = ?, end_at = ?,
                    timezone = ?, recurrence_json = ?, tags_json = ?, shelf_id = ?,
                    updated_at = ?, version = version + 1
                WHERE id = ?
                """,
                (
                    new_pointer,
                    new_title,
                    new_desc,
                    new_start,
                    new_end,
                    new_tz,
                    new_recurrence.model_dump_json() if new_recurrence else None,
                    json.dumps(new_tags),
                    new_shelf_id,
                    now,
                    current.id,
                ),
            )
            return self._get_event_by_id(conn, current.id)

    def delete_event(self, pointer_or_id: str) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("event",))
            if not resolved:
                raise NotFoundError(f"Event not found: {pointer_or_id}")
            conn.execute(
                "UPDATE events SET deleted_at = ?, updated_at = ?, version = version + 1 "
                "WHERE id = ?",
                (now, now, resolved.entity_id),
            )

    def list_occurrences(self, event_ref: str) -> list[EventOccurrenceRecord]:
        with self.db.connection() as conn:
            resolved = resolve_pointer(conn, event_ref, ("event",))
            if not resolved:
                raise NotFoundError(f"Event not found: {event_ref}")
            rows = conn.execute(
                "SELECT * FROM event_occurrences WHERE event_id = ? ORDER BY scheduled_start ASC",
                (resolved.entity_id,),
            ).fetchall()
            return [self._row_to_occurrence(r) for r in rows]

    def resolve_occurrence(
        self,
        occurrence_id: str,
        action: Literal["closed", "skipped", "rescheduled"],
        rescheduled_to: str | None = None,
    ) -> EventOccurrenceRecord:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM event_occurrences WHERE id = ?",
                (occurrence_id,),
            ).fetchone()
            if not row:
                raise NotFoundError(f"Event occurrence not found: {occurrence_id}")
            resched_iso = None
            if action == "rescheduled":
                if not rescheduled_to:
                    raise LibraryError("rescheduled_to is required when action='rescheduled'.")
                resched_iso = format_iso_utc(parse_iso_utc(rescheduled_to))
            conn.execute(
                """
                UPDATE event_occurrences
                SET status = ?, rescheduled_to = ?, resolved_at = ?
                WHERE id = ?
                """,
                (action, resched_iso, now, occurrence_id),
            )
            # If recurring, ensure next occurrence exists
            ev_row = conn.execute(
                "SELECT * FROM events WHERE id = ? AND deleted_at IS NULL",
                (row["event_id"],),
            ).fetchone()
            if ev_row and ev_row["recurrence_json"]:
                rule = RecurrenceRule.model_validate_json(ev_row["recurrence_json"])
                nxt = next_occurrence(row["scheduled_start"], rule)
                if nxt is not None:
                    nxt_iso = format_iso_utc(nxt)
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO event_occurrences
                            (id, event_id, scheduled_start, status)
                        VALUES (?, ?, ?, 'pending')
                        """,
                        (new_id(), row["event_id"], nxt_iso),
                    )
            if resched_iso and ev_row:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO event_occurrences
                        (id, event_id, scheduled_start, status)
                    VALUES (?, ?, ?, 'pending')
                    """,
                    (new_id(), row["event_id"], resched_iso),
                )
            updated = conn.execute(
                "SELECT * FROM event_occurrences WHERE id = ?",
                (occurrence_id,),
            ).fetchone()
            return self._row_to_occurrence(updated)

    def _get_event_by_id(self, conn: sqlite3.Connection, event_id: str) -> EventRecord:
        row = conn.execute(
            """
            SELECT e.*, s.slug AS shelf_slug
            FROM events e
            LEFT JOIN shelves s ON s.id = e.shelf_id
            WHERE e.id = ? AND e.deleted_at IS NULL
            """,
            (event_id,),
        ).fetchone()
        if not row:
            raise NotFoundError(f"Event not found: {event_id}")
        return self._row_to_event(row)

    def _resolve_optional_shelf_id(self, conn: sqlite3.Connection, shelf: str | None) -> str | None:
        if not shelf:
            return None
        resolved = resolve_pointer(conn, shelf, ("shelf",))
        if resolved:
            return resolved.entity_id
        row = conn.execute(
            "SELECT id FROM shelves WHERE slug = ? AND deleted_at IS NULL",
            (shelf.strip().lower(),),
        ).fetchone()
        if row:
            return row["id"]
        raise NotFoundError(f"Shelf not found: {shelf}")

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> EventRecord:
        return EventRecord(
            id=row["id"],
            pointer=row["pointer"],
            title=row["title"],
            description=row["description"],
            start_at=row["start_at"],
            end_at=row["end_at"],
            timezone=row["timezone"],
            recurrence=(
                RecurrenceRule.model_validate_json(row["recurrence_json"])
                if row["recurrence_json"]
                else None
            ),
            tags=json.loads(row["tags_json"] or "[]"),
            shelf_id=row["shelf_id"],
            shelf_slug=row["shelf_slug"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            version=row["version"],
        )

    @staticmethod
    def _row_to_occurrence(row: sqlite3.Row) -> EventOccurrenceRecord:
        return EventOccurrenceRecord(
            id=row["id"],
            event_id=row["event_id"],
            scheduled_start=row["scheduled_start"],
            status=row["status"],
            rescheduled_to=row["rescheduled_to"],
            prompt_emitted_at=row["prompt_emitted_at"],
            resolved_at=row["resolved_at"],
        )
