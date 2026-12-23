"""Tests for deterministic background scheduler (zero LLM calls)."""

from datetime import UTC, datetime

from notes_core.db import Database
from notes_core.models import RecurrenceRule
from notes_core.retrieval.embeddings import NullEmbeddingProvider
from notes_core.scheduler import DeterministicScheduler
from notes_core.service import NotesService


def test_scheduler_fires_reminder_and_recurring_closure(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    page = svc.create_page("work", "Agenda", "Review metrics")

    event = svc.create_event(
        "Daily Standup",
        start_at="2026-12-23T09:00:00Z",
        recurrence=RecurrenceRule(freq="daily", interval=1),
    )
    rem = svc.create_reminder(
        "Open standup agenda",
        trigger_at="2026-12-23T08:55:00Z",
        targets=[event.pointer, page.pointer],
    )

    scheduler = DeterministicScheduler(svc)

    # Before trigger time: nothing emitted
    assert scheduler.tick(datetime(2026, 12, 23, 8, 50, tzinfo=UTC)) == []

    # At 08:56: reminder fires, event not yet due
    emitted_1 = scheduler.tick(datetime(2026, 12, 23, 8, 56, tzinfo=UTC))
    assert len(emitted_1) == 1
    assert emitted_1[0].kind == "reminder_due"
    assert emitted_1[0].payload["reminder_pointer"] == rem.pointer
    assert len(emitted_1[0].payload["targets"]) == 2
    assert svc.reminders.get_reminder(rem.pointer).status == "triggered"

    # At 09:05: recurring event closure prompt emitted and next day queued
    emitted_2 = scheduler.tick(datetime(2026, 12, 23, 9, 5, tzinfo=UTC))
    assert len(emitted_2) == 1
    assert emitted_2[0].kind == "confirm_event_closure"
    assert emitted_2[0].payload["event_pointer"] == event.pointer

    occs = svc.calendar.list_occurrences(event.pointer)
    assert len(occs) == 2
    assert occs[0].status == "awaiting_closure"
    assert occs[1].scheduled_start == "2026-12-24T09:00:00Z"
    assert occs[1].status == "pending"

    # Repeated tick at same time does NOT duplicate prompts
    assert scheduler.tick(datetime(2026, 12, 23, 9, 6, tzinfo=UTC)) == []

    # Responding to closure prompt resolves prompt and occurrence
    resolved = svc.respond_to_pending_prompt(emitted_2[0].id, "close")
    assert resolved.status == "resolved"
    assert svc.calendar.list_occurrences(event.pointer)[0].status == "closed"
    db.close()


def test_recurring_reminder_done_or_dismiss_preserves_schedule_until_stop(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    rem = svc.create_reminder(
        "Standup check-in",
        trigger_at="2026-12-23T09:00:00Z",
        recurrence=RecurrenceRule(freq="daily", interval=1),
    )
    scheduler = DeterministicScheduler(svc)

    emitted = scheduler.tick(datetime(2026, 12, 23, 9, 1, tzinfo=UTC))
    assert len(emitted) == 1
    assert emitted[0].payload["is_recurring"] is True
    option_ids = [o["id"] for o in emitted[0].payload["options"]]
    assert "stop" in option_ids

    # Done resolves ONLY this prompt; recurring reminder stays active at next day
    resolved = svc.respond_to_pending_prompt(emitted[0].id, "complete")
    assert resolved.status == "resolved"
    updated = svc.reminders.get_reminder(rem.pointer)
    assert updated.status == "active"
    assert updated.trigger_at == "2026-12-24T09:00:00Z"

    # Next day fires again; explicit 'stop' disables future recurrences
    emitted_next = scheduler.tick(datetime(2026, 12, 24, 9, 1, tzinfo=UTC))
    assert len(emitted_next) == 1
    stopped = svc.respond_to_pending_prompt(emitted_next[0].id, "stop")
    assert stopped.status == "dismissed"
    assert svc.reminders.get_reminder(rem.pointer).status == "dismissed"
    db.close()
