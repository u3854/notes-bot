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


def test_strict_archived_boundary_and_exact_target_lookup(tmp_path):
    from notes_core.agent.orchestrator import _compact_item_for_llm
    from notes_core.agent.tools import ToolDispatcher

    db = Database(tmp_path / "strict_archive.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    disp = ToolDispatcher(svc)

    svc.create_shelf("Work")
    ev_past = svc.create_event("Past dentist visit", start_at="2020-01-10T10:00:00Z")
    ev_mlp = svc.create_event("MLP class", start_at="2026-12-24T14:15:00Z")
    todo_open = svc.create_todo("Open report", shelf="work")
    todo_done = svc.create_todo("Finished report", shelf="work")
    rem_active = svc.create_reminder(
        "15 minutes before the MLP class",
        trigger_at="2026-12-24T14:00:00Z",
        targets=[],
    )
    rem_trig = svc.create_reminder(
        "Check MLP slides",
        trigger_at="2026-12-24T13:00:00Z",
        targets=[ev_mlp.pointer],
    )
    rem_dismissed = svc.create_reminder(
        "math class",
        trigger_at="2026-12-23T15:00:00Z",
        targets=[ev_mlp.pointer],
    )

    svc.update_reminder(rem_trig.pointer, status="triggered")
    svc.update_reminder(rem_dismissed.pointer, status="dismissed")
    svc.update_todo(todo_done.pointer, status="done")

    # 1. list_reminders strictly excludes dismissed/completed even if caller passes status='all'
    res_all = disp.dispatch("list_reminders", {"status": "all"})
    assert res_all["ok"] is True
    ptrs = {r["pointer"] for r in res_all["result"]}
    assert ptrs == {rem_active.pointer, rem_trig.pointer}

    # 2. Exact target lookup excludes unlinked title-match & dismissed reminder
    res_target = disp.dispatch("list_reminders", {"target": ev_mlp.pointer})
    assert res_target["ok"] is True
    assert [r["pointer"] for r in res_target["result"]] == [rem_trig.pointer]

    # 3. list_todos strictly excludes done/cancelled even if caller passes status='all'
    res_todos = disp.dispatch("list_todos", {"status": "all"})
    assert res_todos["ok"] is True
    assert [t["pointer"] for t in res_todos["result"]] == [todo_open.pointer]

    # 4. search_all excludes archived reminders & todos, keeps past events
    res_rem_search = disp.dispatch("search_all", {"query": "math class"})
    assert all(r["pointer"] != rem_dismissed.pointer for r in res_rem_search["result"])
    res_todo_search = disp.dispatch("search_all", {"query": "Finished report"})
    assert all(r["pointer"] != todo_done.pointer for r in res_todo_search["result"])
    res_ev_search = disp.dispatch("search_all", {"query": "dentist"})
    assert [r["pointer"] for r in res_ev_search["result"]] == [ev_past.pointer]

    # 5. get_item strictly rejects archived items
    res_get_archived = disp.dispatch("get_item", {"pointer": rem_dismissed.pointer})
    assert res_get_archived["ok"] is False
    res_get_done_todo = disp.dispatch("get_item", {"pointer": todo_done.pointer})
    assert res_get_done_todo["ok"] is False

    # 6. _compact_item_for_llm preserves targets=[] for unlinked reminders
    compacted_unlinked = _compact_item_for_llm(rem_active.model_dump(), "UTC")
    assert "targets" in compacted_unlinked
    assert compacted_unlinked["targets"] == []
    compacted_linked = _compact_item_for_llm(rem_trig.model_dump(), "UTC")
    assert compacted_linked["targets"] == [ev_mlp.pointer]

    # 7. Startup prune removes legacy archived rows from search_docs
    svc.search_index.upsert_document(
        entity_type="rem",
        entity_id=rem_dismissed.id,
        pointer=rem_dismissed.pointer,
        title=rem_dismissed.message,
        content="",
        temporal_at=rem_dismissed.trigger_at,
    )
    pruned = svc.prune_archived_search_docs()
    assert pruned == 1
    with db.connection() as conn:
        row = conn.execute(
            "SELECT doc_id FROM search_docs WHERE entity_type = 'rem' AND entity_id = ?",
            (rem_dismissed.id,),
        ).fetchone()
        assert row is None
    assert all(
        r["pointer"] != rem_dismissed.pointer
        for r in disp.dispatch("search_all", {"query": "math class"})["result"]
    )

    db.close()


def test_date_range_filters_and_mechanical_lookup_summaries(tmp_path):
    import asyncio
    import json

    from notes_core.agent.orchestrator import AgentOrchestrator
    from notes_core.agent.providers import LLMCompletion, LLMProvider, ToolCall
    from notes_core.agent.tools import ToolDispatcher

    class _MockProvider(LLMProvider):
        def __init__(self, responses):
            self._responses = list(responses)
            self.calls = 0

        async def complete(self, messages, *, tools=None, json_schema=None):
            self.calls += 1
            return self._responses.pop(0)

        async def health_check(self):
            return {"ok": True}

    db = Database(tmp_path / "lookup.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.patch_settings({"default_timezone": "UTC"})
    disp = ToolDispatcher(svc)

    svc.create_shelf("Work")
    ev_today = svc.create_event("MLP class", start_at="2026-12-24T14:15:00Z")
    todo_overdue = svc.create_todo("Overdue task", shelf="work", due_at="2026-12-22T12:00:00Z")
    todo_later = svc.create_todo("Assignment", shelf="work", due_at="2026-12-26T23:00:00Z")
    svc.create_todo("Undated task", shelf="work")
    rem_today = svc.create_reminder("Before MLP", trigger_at="2026-12-24T14:00:00Z")
    rem_tomorrow = svc.create_reminder("Tomorrow check", trigger_at="2026-12-25T10:00:00Z")
    svc.create_reminder("Next week check", trigger_at="2026-12-30T10:00:00Z")

    # list_todos due_start/due_end excludes undated & out-of-range
    r_todos = disp.dispatch(
        "list_todos", {"due_start": "2026-12-24", "due_end": "2026-12-25"}
    )
    assert r_todos["result"] == []

    # list_todos due_end alone includes overdue open to-dos
    r_overdue = disp.dispatch("list_todos", {"due_end": "2026-12-25"})
    assert [t["pointer"] for t in r_overdue["result"]] == [todo_overdue.pointer]
    assert all(t["pointer"] != todo_later.pointer for t in r_overdue["result"])

    # list_reminders start_date/end_date covers multiple days in one call
    r_rems = disp.dispatch(
        "list_reminders", {"start_date": "2026-12-24", "end_date": "2026-12-25"}
    )
    assert [r["pointer"] for r in r_rems["result"]] == [rem_today.pointer, rem_tomorrow.pointer]

    # Multi-domain intent='lookup' skips all 3 post-tool reply LLM calls (4 calls total)
    mock = _MockProvider(
        [
            LLMCompletion(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "tasks": [
                            {
                                "domain": "calendar",
                                "instruction": "List events 2026-12-24 to 2026-12-25.",
                                "intent": "lookup",
                            },
                            {
                                "domain": "todo",
                                "instruction": "List to-dos due 2026-12-24 to 2026-12-25.",
                                "intent": "lookup",
                            },
                            {
                                "domain": "reminder",
                                "instruction": "List reminders 2026-12-24 to 2026-12-25.",
                                "intent": "lookup",
                            },
                        ],
                        "reply": None,
                    }
                )
            ),
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="list_events",
                        arguments={"start_date": "2026-12-24", "end_date": "2026-12-25"},
                    )
                ]
            ),
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="list_todos",
                        arguments={"due_start": "2026-12-24", "due_end": "2026-12-25"},
                    )
                ]
            ),
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="r1",
                        name="list_reminders",
                        arguments={"start_date": "2026-12-24", "end_date": "2026-12-25"},
                    )
                ]
            ),
        ]
    )
    resp = asyncio.run(
        AgentOrchestrator(svc, provider=mock).run_turn("anything coming up today or tomorrow?")
    )
    assert mock.calls == 4
    assert resp.response == "Calendar: 1 · To-dos: none · Reminders: 2"
    assert {item.pointer for item in resp.output} == {
        ev_today.pointer,
        rem_today.pointer,
        rem_tomorrow.pointer,
    }

    # Single-domain intent='lookup' emits concise count in 2 calls
    mock_single = _MockProvider(
        [
            LLMCompletion(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "tasks": [
                            {
                                "domain": "reminder",
                                "instruction": "List active reminders.",
                                "intent": "lookup",
                            }
                        ],
                        "reply": None,
                    }
                )
            ),
            LLMCompletion(tool_calls=[ToolCall(id="r2", name="list_reminders", arguments={})]),
        ]
    )
    resp_single = asyncio.run(
        AgentOrchestrator(svc, provider=mock_single).run_turn("list reminders")
    )
    assert mock_single.calls == 2
    assert resp_single.response == "3 reminders."

    db.close()
