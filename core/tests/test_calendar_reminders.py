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

    # To-do completion deactivates reminder when all linked to-dos are closed
    done_todo = svc.update_todo(todo.pointer, status="done")
    assert done_todo.status == "done"
    assert svc.reminders.get_reminder(rem.pointer).status == "completed"
    db.close()


def test_todo_lifecycle_deactivates_reminders_cleanly(tmp_path):
    db = Database(tmp_path / "lifecycle.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())

    svc.create_shelf("Work")
    page = svc.create_page("work", "Assignment Rubric", "Details...")

    # 1. Done -> completed (including recurring reminders) and reopening is one-way
    todo_rec = svc.create_todo("Weekly report", shelf="work")
    rem_rec = svc.create_reminder(
        "Submit weekly report",
        trigger_at="2026-12-26T14:00:00Z",
        recurrence=RecurrenceRule(freq="weekly", interval=1),
        targets=[todo_rec.pointer],
    )
    svc.update_todo(todo_rec.pointer, status="done")
    assert svc.reminders.get_reminder(rem_rec.pointer).status == "completed"
    svc.update_todo(todo_rec.pointer, status="open")
    assert svc.reminders.get_reminder(rem_rec.pointer).status == "completed"

    # 2. Cancelled -> dismissed
    todo_cancel = svc.create_todo("Draft memo", shelf="work")
    rem_cancel = svc.create_reminder(
        "Finish draft memo",
        trigger_at="2026-12-26T15:00:00Z",
        targets=[todo_cancel.pointer],
    )
    svc.update_todo(todo_cancel.pointer, status="cancelled")
    assert svc.reminders.get_reminder(rem_cancel.pointer).status == "dismissed"

    # 3. [todo, page] -> deactivates when todo is done (page is reference context)
    todo_with_page = svc.create_todo("Saturday assignment", shelf="work")
    rem_with_page = svc.create_reminder(
        "Saturday assignment due",
        trigger_at="2026-12-26T14:00:00Z",
        targets=[todo_with_page.pointer, page.pointer],
    )
    svc.update_todo(todo_with_page.pointer, status="done")
    assert svc.reminders.get_reminder(rem_with_page.pointer).status == "completed"

    # 4. Multi-todo [todo_a, todo_b] -> stays active until BOTH are closed
    todo_a = svc.create_todo("Task A", shelf="work")
    todo_b = svc.create_todo("Task B", shelf="work")
    rem_multi = svc.create_reminder(
        "Wrap up A and B",
        trigger_at="2026-12-27T10:00:00Z",
        targets=[todo_a.pointer, todo_b.pointer],
    )
    svc.update_todo(todo_a.pointer, status="done")
    assert svc.reminders.get_reminder(rem_multi.pointer).status == "active"
    svc.update_todo(todo_b.pointer, status="done")
    assert svc.reminders.get_reminder(rem_multi.pointer).status == "completed"

    # 5. Delete sole-target todo -> dismisses reminder
    todo_sole = svc.create_todo("Temporary task", shelf="work")
    rem_sole = svc.create_reminder(
        "Temporary task reminder",
        trigger_at="2026-12-28T10:00:00Z",
        targets=[todo_sole.pointer],
    )
    svc.delete_todo(todo_sole.pointer)
    assert svc.reminders.get_reminder(rem_sole.pointer).status == "dismissed"

    # 6. Delete shared-target todo -> keeps reminder active (non-sole target)
    todo_shared = svc.create_todo("Shared task", shelf="work")
    rem_shared = svc.create_reminder(
        "Shared reminder",
        trigger_at="2026-12-28T11:00:00Z",
        targets=[todo_shared.pointer, page.pointer],
    )
    svc.delete_todo(todo_shared.pointer)
    after_shared = svc.reminders.get_reminder(rem_shared.pointer)
    assert after_shared.status == "active"
    assert [t.pointer for t in after_shared.targets] == [page.pointer]

    # 7. Unlinking target prevents deactivation when todo is later completed
    todo_unlinked = svc.create_todo("Unlinked task", shelf="work")
    rem_unlinked = svc.create_reminder(
        "Independent alert",
        trigger_at="2026-12-29T10:00:00Z",
        targets=[todo_unlinked.pointer],
    )
    svc.update_reminder(rem_unlinked.pointer, targets=[])
    svc.update_todo(todo_unlinked.pointer, status="done")
    assert svc.reminders.get_reminder(rem_unlinked.pointer).status == "active"

    # 8. Unrelated already-triggered reminder is untouched
    todo_trig = svc.create_todo("Past task", shelf="work")
    rem_trig = svc.create_reminder(
        "Already triggered alert",
        trigger_at="2026-12-20T10:00:00Z",
        targets=[todo_trig.pointer],
    )
    svc.update_reminder(rem_trig.pointer, status="triggered")
    svc.update_todo(todo_trig.pointer, status="done")
    assert svc.reminders.get_reminder(rem_trig.pointer).status == "triggered"

    db.close()
