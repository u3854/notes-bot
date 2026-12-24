"""Independent Reminders repository (supports 0..N targets of any entity type)."""

from __future__ import annotations

import sqlite3

from notes_core.db import Database
from notes_core.models import (
    RecurrenceRule,
    ReminderRecord,
    ReminderStatus,
    ReminderTargetRef,
    ReminderTargetType,
    format_iso_utc,
    new_id,
    parse_iso_utc,
    utc_now_iso,
)
from notes_core.pointers import (
    ENTITY_TABLES,
    make_unique_pointer,
    record_alias,
    resolve_pointer,
)
from notes_core.repositories.library import LibraryError, NotFoundError

ALLOWED_TARGET_TYPES: tuple[ReminderTargetType, ...] = ("shelf", "book", "page", "event", "todo")


class ReminderRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create_reminder(
        self,
        message: str,
        trigger_at: str,
        *,
        recurrence: RecurrenceRule | None = None,
        targets: list[str] | None = None,
    ) -> ReminderRecord:
        clean_msg = message.strip()
        if not clean_msg:
            raise LibraryError("Reminder message cannot be empty.")
        trig_dt = parse_iso_utc(trigger_at)
        trig_iso = format_iso_utc(trig_dt)
        date_scope = trig_dt.strftime("%Y-%m-%d")
        now = utc_now_iso()
        rem_id = new_id()

        with self.db.transaction() as conn:
            _, pointer = make_unique_pointer(conn, "rem", date_scope, clean_msg)
            conn.execute(
                """
                INSERT INTO reminders (
                    id, pointer, message, trigger_at, recurrence_json, status,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 'active', ?, ?)
                """,
                (
                    rem_id,
                    pointer,
                    clean_msg,
                    trig_iso,
                    recurrence.model_dump_json() if recurrence else None,
                    now,
                    now,
                ),
            )
            self._replace_targets(conn, rem_id, targets or [])
            return self._get_reminder_by_id(conn, rem_id)

    def find_exact_active_reminder(self, message: str, trigger_at: str) -> ReminderRecord | None:
        norm_msg = " ".join(message.strip().lower().split())
        trig_iso = format_iso_utc(parse_iso_utc(trigger_at))
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT id, message FROM reminders "
                "WHERE trigger_at = ? AND status = 'active' AND deleted_at IS NULL",
                (trig_iso,),
            ).fetchall()
            for row in rows:
                if " ".join(row["message"].strip().lower().split()) == norm_msg:
                    return self._get_reminder_by_id(conn, row["id"])
            return None

    def get_reminder(self, pointer_or_id: str) -> ReminderRecord:
        with self.db.connection() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("rem",))
            if not resolved:
                raise NotFoundError(f"Reminder not found: {pointer_or_id}")
            return self._get_reminder_by_id(conn, resolved.entity_id)

    def list_reminders(self, status: ReminderStatus | None = None) -> list[ReminderRecord]:
        with self.db.connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT id FROM reminders WHERE status = ? AND deleted_at IS NULL "
                    "ORDER BY trigger_at ASC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id FROM reminders WHERE deleted_at IS NULL ORDER BY trigger_at ASC"
                ).fetchall()
            return [self._get_reminder_by_id(conn, r["id"]) for r in rows]

    def list_for_target(
        self,
        target_type: ReminderTargetType,
        target_id: str,
        *,
        statuses: tuple[ReminderStatus, ...] | None = None,
    ) -> list[ReminderRecord]:
        """Return non-deleted reminders pointing to the given entity, optionally filtered."""
        with self.db.connection() as conn:
            clauses = [
                "rt.target_type = ?",
                "rt.target_id = ?",
                "r.deleted_at IS NULL",
            ]
            params: list[str] = [target_type, target_id]
            if statuses:
                placeholders = ", ".join("?" for _ in statuses)
                clauses.append(f"r.status IN ({placeholders})")
                params.extend(statuses)
            rows = conn.execute(
                f"""
                SELECT r.id
                FROM reminders r
                JOIN reminder_targets rt ON rt.reminder_id = r.id
                WHERE {' AND '.join(clauses)}
                ORDER BY r.trigger_at ASC
                """,
                params,
            ).fetchall()
            return [self._get_reminder_by_id(conn, r["id"]) for r in rows]

    def list_active_for_target(
        self, target_type: ReminderTargetType, target_id: str
    ) -> list[ReminderRecord]:
        """Return active, non-deleted reminders currently pointing to the given entity."""
        return self.list_for_target(target_type, target_id, statuses=("active",))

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
        now = utc_now_iso()
        with self.db.transaction() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("rem",))
            if not resolved:
                raise NotFoundError(f"Reminder not found: {pointer_or_id}")
            current = self._get_reminder_by_id(conn, resolved.entity_id)

            new_msg = message.strip() if message is not None else current.message
            if not new_msg:
                raise LibraryError("Reminder message cannot be empty.")
            new_trig = (
                format_iso_utc(parse_iso_utc(trigger_at)) if trigger_at else current.trigger_at
            )
            new_rec = (
                None
                if clear_recurrence
                else (recurrence if recurrence is not None else current.recurrence)
            )
            new_status = status or current.status

            new_pointer = current.pointer
            if new_msg != current.message or new_trig != current.trigger_at:
                date_scope = parse_iso_utc(new_trig).strftime("%Y-%m-%d")
                _, new_pointer = make_unique_pointer(
                    conn, "rem", date_scope, new_msg, exclude_id=current.id
                )
                if new_pointer != current.pointer:
                    record_alias(conn, current.pointer, "rem", current.id)

            conn.execute(
                """
                UPDATE reminders
                SET pointer = ?, message = ?, trigger_at = ?, recurrence_json = ?, status = ?,
                    updated_at = ?, version = version + 1
                WHERE id = ?
                """,
                (
                    new_pointer,
                    new_msg,
                    new_trig,
                    new_rec.model_dump_json() if new_rec else None,
                    new_status,
                    now,
                    current.id,
                ),
            )
            if targets is not None:
                self._replace_targets(conn, current.id, targets)
            return self._get_reminder_by_id(conn, current.id)

    def delete_reminder(self, pointer_or_id: str) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            resolved = resolve_pointer(conn, pointer_or_id, ("rem",))
            if not resolved:
                raise NotFoundError(f"Reminder not found: {pointer_or_id}")
            conn.execute(
                "UPDATE reminders SET deleted_at = ?, updated_at = ?, version = version + 1 "
                "WHERE id = ?",
                (now, now, resolved.entity_id),
            )

    def _replace_targets(
        self, conn: sqlite3.Connection, reminder_id: str, target_refs: list[str]
    ) -> None:
        conn.execute("DELETE FROM reminder_targets WHERE reminder_id = ?", (reminder_id,))
        seen: set[tuple[str, str]] = set()
        for ref in target_refs:
            resolved = resolve_pointer(conn, ref, ALLOWED_TARGET_TYPES)
            if not resolved:
                raise NotFoundError(f"Reminder target not found: {ref}")
            key = (resolved.entity_type, resolved.entity_id)
            if key in seen:
                continue
            seen.add(key)
            conn.execute(
                """
                INSERT INTO reminder_targets (reminder_id, target_type, target_id)
                VALUES (?, ?, ?)
                """,
                (reminder_id, resolved.entity_type, resolved.entity_id),
            )

    def _get_reminder_by_id(self, conn: sqlite3.Connection, reminder_id: str) -> ReminderRecord:
        row = conn.execute(
            "SELECT * FROM reminders WHERE id = ? AND deleted_at IS NULL",
            (reminder_id,),
        ).fetchone()
        if not row:
            raise NotFoundError(f"Reminder not found: {reminder_id}")
        target_rows = conn.execute(
            "SELECT target_type, target_id FROM reminder_targets WHERE reminder_id = ?",
            (reminder_id,),
        ).fetchall()
        targets: list[ReminderTargetRef] = []
        for tr in target_rows:
            ttype: ReminderTargetType = tr["target_type"]
            table = ENTITY_TABLES[ttype]
            t_row = conn.execute(
                f"SELECT pointer FROM {table} WHERE id = ? AND deleted_at IS NULL",
                (tr["target_id"],),
            ).fetchone()
            if t_row:
                targets.append(
                    ReminderTargetRef(
                        target_type=ttype,
                        target_id=tr["target_id"],
                        pointer=t_row["pointer"],
                    )
                )
        return ReminderRecord(
            id=row["id"],
            pointer=row["pointer"],
            message=row["message"],
            trigger_at=row["trigger_at"],
            recurrence=(
                RecurrenceRule.model_validate_json(row["recurrence_json"])
                if row["recurrence_json"]
                else None
            ),
            status=row["status"],
            targets=targets,
            last_triggered_at=row["last_triggered_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            version=row["version"],
        )
