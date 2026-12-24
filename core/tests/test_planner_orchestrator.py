"""Tests for the 2-step planner + domain sub-agent orchestrator."""

import json

from notes_core.agent.orchestrator import AgentOrchestrator
from notes_core.agent.planner import (
    DOMAIN_TOOL_NAMES,
    ExecutionPlan,
    build_planner_prompt,
    get_domain_tools,
)
from notes_core.agent.providers import LLMCompletion, MockLLMProvider, ToolCall
from notes_core.db import Database
from notes_core.retrieval.embeddings import NullEmbeddingProvider
from notes_core.service import NotesService


def test_domain_tools_and_search_clause():
    # Every domain gets only its narrow subset; search is strictly cross-category.
    cal_names = {t["function"]["name"] for t in get_domain_tools("calendar")}
    assert "update_event" in cal_names
    assert "list_events" in cal_names
    assert "upsert_page" not in cal_names

    search_names = {t["function"]["name"] for t in get_domain_tools("search")}
    assert search_names == {"search_all", "get_item"}

    lib_names = {t["function"]["name"] for t in get_domain_tools("library")}
    assert "create_shelf" not in lib_names
    assert "delete_shelf" not in lib_names
    assert "upsert_page" in lib_names
    assert "request_delete_page" in lib_names

    planner_prompt = build_planner_prompt(["shelf:work"], "Now: 2026-12-23 21:00 +05:30")
    assert "ONLY use when the category of info requested is NOT clear" in planner_prompt
    assert "NEVER use search when the user clearly asked about" in planner_prompt
    assert 'Default to `mode: "delegate"`' in planner_prompt
    assert "stale" in planner_prompt.lower()
    from notes_core.agent import prompts as agent_prompts

    assert callable(agent_prompts.build_planner_prompt)
    assert callable(agent_prompts.build_subagent_prompt)
    assert callable(agent_prompts.build_upsert_system_prompt)
    schema = ExecutionPlan.model_json_schema()
    assert schema["properties"]["mode"]["description"] == agent_prompts.PLAN_MODE_DESCRIPTION
    assert {"mode", "tasks"}.issubset(set(schema.get("required", [])))
    assert schema["properties"]["mode"]["enum"] == ["delegate", "reply"]
    reply_variants = schema["properties"]["reply"].get("anyOf", [])
    assert all("maxLength" not in v for v in reply_variants)
    assert set(DOMAIN_TOOL_NAMES.keys()) == {
        "library",
        "calendar",
        "todo",
        "reminder",
        "search",
        "math",
    }


async def test_direct_reply_skips_subagents(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    mock = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps(
                    {"mode": "reply", "tasks": [], "reply": "Hi! How can I help?"}
                )
            )
        ]
    )
    resp = await AgentOrchestrator(svc, provider=mock).run_turn("hello")
    assert resp.response == "Hi! How can I help?"
    assert resp.output == []
    assert len(mock.recorded_calls) == 1
    assert mock.recorded_calls[0]["tools"] is None
    assert mock.recorded_calls[0]["json_schema"] == ExecutionPlan.model_json_schema()
    assert resp.trace[0].agent_id == "main"
    assert resp.trace[0].action == "direct"
    db.close()


async def test_followup_edit_always_gets_update_event_in_calendar_subagent(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.patch_settings({"default_timezone": "Asia/Kolkata"})
    ev = svc.create_event(
        "MLP class",
        start_at="2026-12-24T14:15:00Z",
        end_at="2026-12-24T15:15:00Z",
        timezone="Asia/Kolkata",
    )

    mock = MockLLMProvider(
        responses=[
            # Turn 1: planner delegates "tomorrow?" -> calendar
            LLMCompletion(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "tasks": [
                            {
                                "domain": "calendar",
                                "instruction": "List events on 2026-12-24.",
                            }
                        ],
                        "reply": None,
                    }
                ),
                input_tokens=400,
                output_tokens=25,
            ),
            # Sub-agent calls list_events
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="list_events",
                        arguments={"start_date": "2026-12-24", "end_date": "2026-12-24"},
                    )
                ],
                input_tokens=300,
                output_tokens=18,
            ),
            # Sub-agent responds cleanly
            LLMCompletion(
                content="MLP class tomorrow from 19:45 to 20:45.",
                input_tokens=340,
                output_tokens=14,
            ),
            # Turn 2: planner rewrites vague follow-up using pointer from history
            LLMCompletion(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "tasks": [
                            {
                                "domain": "calendar",
                                "instruction": (
                                    f"Update {ev.pointer} end_at to 2026-12-24T21:15:00."
                                ),
                            }
                        ],
                        "reply": None,
                    }
                )
            ),
            # Calendar sub-agent calls update_event (terminal -> stops immediately)
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="u1",
                        name="update_event",
                        arguments={"pointer": ev.pointer, "end_at": "2026-12-24T21:15:00"},
                    )
                ]
            ),
        ]
    )
    orch = AgentOrchestrator(svc, provider=mock)
    r1 = await orch.run_turn("tomorrow?")
    assert r1.output[0].pointer == ev.pointer
    assert r1.output[0].meta["end_at"] == "2026-12-24T15:15:00Z"
    assert [(t.tool, t.input_tokens, t.output_tokens) for t in r1.trace] == [
        ("plan", 400, 25),
        ("list_events", 300, 18),
        ("reply", 340, 14),
    ]
    assert ev.pointer in orch._history[-1]["content"]

    r2 = await orch.run_turn("the class actually ends at 9:15pm, please fix that")
    cal_call = mock.recorded_calls[-1]
    cal_tool_names = {t["function"]["name"] for t in cal_call["tools"]}
    assert "update_event" in cal_tool_names
    assert cal_call["json_schema"] is None
    assert any(t.agent_id == "calendar" and t.tool == "update_event" for t in r2.trace)
    updated = svc.calendar.get_event(ev.pointer)
    assert updated.end_at == "2026-12-24T15:45:00Z"  # 21:15 IST
    db.close()


async def test_cross_domain_sequential_pointer_handoff_without_summarizer(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    page = svc.create_page("work", "FFmpeg Cover", "ffmpeg -i in.mp3 -i cover.jpg out.mp3")

    mock = MockLLMProvider(
        responses=[
            # Planner emits 2 ordered subtasks: library -> reminder
            LLMCompletion(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "tasks": [
                            {"domain": "library", "instruction": "Find ffmpeg cover note."},
                            {
                                "domain": "reminder",
                                "instruction": "Remind me in 10 minutes about that note.",
                            },
                        ],
                        "reply": None,
                    }
                )
            ),
            # Library sub-agent searches
            LLMCompletion(
                tool_calls=[
                    ToolCall(id="l1", name="search_library", arguments={"query": "ffmpeg"})
                ]
            ),
            LLMCompletion(content="Found FFmpeg Cover."),
            # Reminder sub-agent receives handed-off pointer and creates reminder (terminal)
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="r1",
                        name="create_reminder",
                        arguments={
                            "message": "Check FFmpeg Cover",
                            "delay_minutes": 10,
                            "targets": [page.pointer],
                        },
                    )
                ]
            ),
        ]
    )
    orch = AgentOrchestrator(svc, provider=mock)
    resp = await orch.run_turn("remind me in 10 minutes about my ffmpeg note")

    # Exactly 4 calls: planner + library(search) + library(reply) + reminder(create) — NO summarizer
    assert len(mock.recorded_calls) == 4
    rem_sys_prompt = mock.recorded_calls[-1]["messages"][0]["content"]
    assert page.pointer in rem_sys_prompt
    assert any(t.agent_id == "main" and t.tool == "plan" for t in resp.trace)
    assert any(t.agent_id == "library" and t.tool == "search_library" for t in resp.trace)
    assert any(t.agent_id == "reminder" and t.tool == "create_reminder" for t in resp.trace)
    assert any(item.kind == "reminder_card" for item in resp.output)
    assert "Found FFmpeg Cover." in resp.response
    assert "Reminder set." in resp.response
    db.close()
