"""Deterministic background scheduler (zero LLM calls) + SSE event hub."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

from notes_core.models import (
    PendingPromptRecord,
    RecurrenceRule,
    format_iso_utc,
    new_id,
    utc_now_iso,
)
from notes_core.recurrence import next_occurrence
from notes_core.service import NotesService

logger = logging.getLogger(__name__)


class EventHub:
    """Simple asyncio fan-out hub powering Server-Sent Events (SSE)."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        message = {"event": event_type, "data": data}
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                logger.warning("Dropping SSE event for slow subscriber: %s", event_type)


class DeterministicScheduler:
    """Checks due reminders and recurring event closures strictly by timestamps."""

    def __init__(self, service: NotesService, hub: EventHub | None = None) -> None:
        self.service = service
        self.hub = hub or EventHub()
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def tick(self, now: datetime | None = None) -> list[PendingPromptRecord]:
        """Run one deterministic sweep; returns newly emitted prompts."""
        current = (now or datetime.now(UTC)).astimezone(UTC)
        now_iso = format_iso_utc(current)
        emitted: list[PendingPromptRecord] = []

        emitted.extend(self._process_due_reminders(now_iso))
        emitted.extend(self._process_recurring_closures(now_iso))

        for prompt in emitted:
            self.hub.publish("prompt_created", prompt.model_dump())
        return emitted

    def _process_due_reminders(self, now_iso: str) -> list[PendingPromptRecord]:
        emitted: list[PendingPromptRecord] = []
        with self.service.db.connection() as conn:
            due_rows = conn.execute(
                """
                SELECT * FROM reminders
                WHERE deleted_at IS NULL AND status = 'active' AND trigger_at <= ?
                ORDER BY trigger_at ASC
                """,
                (now_iso,),
            ).fetchall()

        for row in due_rows:
            rem = self.service.reminders.get_reminder(row["id"])
            is_recurring = rem.recurrence is not None
            options = [
                {"id": "complete", "label": "Done"},
                {"id": "dismiss", "label": "Dismiss"},
            ]
            if is_recurring:
                options.append({"id": "stop", "label": "Stop recurring"})
            payload = {
                "reminder_id": rem.id,
                "reminder_pointer": rem.pointer,
                "message": rem.message,
                "scheduled_for": rem.trigger_at,
                "is_recurring": is_recurring,
                "targets": [t.model_dump() for t in rem.targets],
                "options": options,
            }
            prompt = self.service.prompts.create("reminder_due", payload)
            emitted.append(prompt)

            with self.service.db.transaction() as conn:
                if rem.recurrence is not None:
                    nxt = next_occurrence(rem.trigger_at, rem.recurrence)
                    if nxt is not None:
                        conn.execute(
                            """
                            UPDATE reminders
                            SET trigger_at = ?, last_triggered_at = ?, updated_at = ?,
                                version = version + 1
                            WHERE id = ?
                            """,
                            (format_iso_utc(nxt), now_iso, utc_now_iso(), rem.id),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE reminders
                            SET status = 'triggered', last_triggered_at = ?, updated_at = ?,
                                version = version + 1
                            WHERE id = ?
                            """,
                            (now_iso, utc_now_iso(), rem.id),
                        )
                else:
                    conn.execute(
                        """
                        UPDATE reminders
                        SET status = 'triggered', last_triggered_at = ?, updated_at = ?,
                            version = version + 1
                        WHERE id = ?
                        """,
                        (now_iso, utc_now_iso(), rem.id),
                    )
        return emitted

    def _process_recurring_closures(self, now_iso: str) -> list[PendingPromptRecord]:
        emitted: list[PendingPromptRecord] = []
        with self.service.db.connection() as conn:
            due_occs = conn.execute(
                """
                SELECT o.*, e.pointer AS event_pointer, e.title AS event_title,
                       e.recurrence_json
                FROM event_occurrences o
                JOIN events e ON e.id = o.event_id
                WHERE e.deleted_at IS NULL
                  AND o.status = 'pending'
                  AND o.scheduled_start <= ?
                ORDER BY o.scheduled_start ASC
                """,
                (now_iso,),
            ).fetchall()

        for row in due_occs:
            payload = {
                "occurrence_id": row["id"],
                "event_id": row["event_id"],
                "event_pointer": row["event_pointer"],
                "event_title": row["event_title"],
                "scheduled_start": row["scheduled_start"],
                "message": f"Did you complete '{row['event_title']}' ({row['scheduled_start']})?",
                "options": [
                    {"id": "close", "label": "Mark Closed"},
                    {"id": "reschedule", "label": "Reschedule"},
                    {"id": "skip", "label": "Skip"},
                ],
            }
            prompt = self.service.prompts.create("confirm_event_closure", payload)
            emitted.append(prompt)

            with self.service.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE event_occurrences
                    SET status = 'awaiting_closure', prompt_emitted_at = ?
                    WHERE id = ?
                    """,
                    (now_iso, row["id"]),
                )
                # Ensure next recurring occurrence is queued if event has recurrence
                if row["recurrence_json"]:
                    rule = RecurrenceRule.model_validate_json(row["recurrence_json"])
                    nxt = next_occurrence(row["scheduled_start"], rule)
                    if nxt is not None:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO event_occurrences
                                (id, event_id, scheduled_start, status)
                            VALUES (?, ?, ?, 'pending')
                            """,
                            (new_id(), row["event_id"], format_iso_utc(nxt)),
                        )
        return emitted

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.tick()
            except Exception as exc:  # pragma: no cover - defensive runtime loop
                logger.exception("Scheduler tick failed: %s", exc)
            interval = max(1.0, self.service.get_settings().scheduler_interval_seconds)
            with suppress(TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval)


def format_sse_message(event_type: str, data: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
