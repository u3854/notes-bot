"""Tests for Calendar events, To-dos (4th type), and independent multi-target Reminders."""

from notes_core.db import Database
from notes_core.models import RecurrenceRule
from notes_core.retrieval.embeddings import NullEmbeddingProvider
from notes_core.service import NotesService


def test_recurring_event_and_independent_multi_target_reminder(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())

    svc.create_shelf("Work")
    page = svc.create_page("work", "Dentist Insurance", "Policy #12345")
    todo = svc.create_todo("Bring X-ray folder", shelf="work", due_at="2026-12-23T09:00:00Z")
    event = svc.create_event(
        title="Weekly Sync",
        start_at="2026-12-23T10:00:00Z",
        recurrence=RecurrenceRule(freq="weekly", interval=1),
        shelf="work",
    )

    # Event has no reminder attributes
    assert not hasattr(event, "reminder_at")
    assert event.pointer.startswith("event:2026-12-23/")

    # Initial occurrence queued for recurring event
    occs = svc.calendar.list_occurrences(event.pointer)
    assert len(occs) == 1
    assert occs[0].status == "pending"

    # Independent reminder links to event + page + todo simultaneously
    rem = svc.create_reminder(
        "Check A and B before sync",
        trigger_at="2026-12-23T09:30:00Z",
        targets=[event.pointer, page.pointer, todo.pointer],
    )
    assert len(rem.targets) == 3
    target_pointers = {t.pointer for t in rem.targets}
    assert target_pointers == {event.pointer, page.pointer, todo.pointer}

    # Resolve occurrence -> queues next weekly occurrence
    resolved = svc.resolve_event_occurrence(occs[0].id, "closed")
    assert resolved.status == "closed"
    occs_after = svc.calendar.list_occurrences(event.pointer)
    assert len(occs_after) == 2
    assert occs_after[1].scheduled_start == "2026-12-30T10:00:00Z"

    # To-do completion
    done_todo = svc.update_todo(todo.pointer, status="done")
    assert done_todo.status == "done"
    db.close()
