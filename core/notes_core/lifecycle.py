"""Compartmentalized cross-entity lifecycle policies (keeps repositories single-domain)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from notes_core.models import ReminderRecord, ReminderStatus, TodoRecord
from notes_core.repositories.library import NotFoundError

if TYPE_CHECKING:
    from notes_core.service import NotesService

_CLOSED_TODO_STATUSES = frozenset({"done", "cancelled"})


def on_todo_status_changed(
    service: NotesService,
    todo: TodoRecord,
    *,
    previous_status: str,
) -> list[ReminderRecord]:
    """Deactivate active reminders when their linked to-do(s) are all done/cancelled.

    Rules:
    - Only triggers on transition from 'open' -> 'done' | 'cancelled' (one-way; reopening a
      to-do does not automatically re-activate reminders).
    - Non-todo targets (e.g. reference pages/events/books) do not block deactivation.
    - Multi-todo reminders remain active until every linked to-do is done/cancelled.
    - Applies equally to recurring reminders.
    """
    if previous_status != "open" or todo.status not in _CLOSED_TODO_STATUSES:
        return []

    target_rem_status: ReminderStatus = "completed" if todo.status == "done" else "dismissed"
    deactivated: list[ReminderRecord] = []

    for rem in service.reminders.list_active_for_target("todo", todo.id):
        todo_targets = [t for t in rem.targets if t.target_type == "todo"]
        if not todo_targets:
            continue

        all_closed = True
        for ref in todo_targets:
            if ref.target_id == todo.id:
                continue
            try:
                other = service.todos.get_todo(ref.target_id)
            except NotFoundError:
                continue
            if other.status not in _CLOSED_TODO_STATUSES:
                all_closed = False
                break

        if all_closed:
            deactivated.append(service.update_reminder(rem.id, status=target_rem_status))

    return deactivated


def on_todo_deleted(
    service: NotesService,
    todo: TodoRecord,
) -> list[ReminderRecord]:
    """Deactivate active reminders for which the deleted to-do is the sole target.

    Must be called BEFORE soft-deleting the to-do so target membership is still visible.
    """
    deactivated: list[ReminderRecord] = []

    for rem in service.reminders.list_active_for_target("todo", todo.id):
        if (
            len(rem.targets) == 1
            and rem.targets[0].target_type == "todo"
            and rem.targets[0].target_id == todo.id
        ):
            deactivated.append(service.update_reminder(rem.id, status="dismissed"))

    return deactivated
