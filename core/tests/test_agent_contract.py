"""Tests for fixed JSON schema, dynamic suggestion toggles, tools, and safe calculator."""

import json

import pytest

from notes_core.agent.orchestrator import AgentOrchestrator
from notes_core.agent.providers import (
    LLMCompletion,
    MockLLMProvider,
    OpenAICompatibleProvider,
    ToolCall,
)
from notes_core.agent.schemas import build_response_schema
from notes_core.agent.tools import TOOL_DEFINITIONS, safe_calculate
from notes_core.config import LLMConfig, SuggestionToggles
from notes_core.db import Database
from notes_core.retrieval.embeddings import NullEmbeddingProvider
from notes_core.service import NotesService


def test_system_prompt_includes_local_weekday_offset_and_utc():
    from datetime import UTC, datetime

    from notes_core.agent.orchestrator import build_system_prompt

    prompt = build_system_prompt(
        ["shelf:work"],
        SuggestionToggles(
            suggest_save_note=False,
            suggest_new_book=False,
            suggest_new_shelf=False,
        ),
        timezone_name="Asia/Kolkata",
        now_utc=datetime(2026, 12, 23, 13, 45, 0, tzinfo=UTC),
    )
    assert "Wednesday, 2026-12-23 19:15:00 +05:30 (Asia/Kolkata)" in prompt
    assert "UTC: 2026-12-23T13:45:00Z" in prompt
    assert "local timezone" in prompt


def test_dynamic_schema_omits_disabled_suggestion_kinds():
    full_schema = build_response_schema(
        SuggestionToggles(
            suggest_save_note=True,
            suggest_new_book=True,
            suggest_new_shelf=True,
        )
    )
    full_enum = full_schema["$defs"]["AgentPrompt"]["properties"]["kind"]["enum"]
    assert "suggest_save_note" in full_enum
    assert "suggest_new_book" in full_enum
    assert "suggest_new_shelf" in full_enum

    restricted = build_response_schema(
        SuggestionToggles(
            suggest_save_note=False,
            suggest_new_book=False,
            suggest_new_shelf=False,
        )
    )
    restricted_enum = restricted["$defs"]["AgentPrompt"]["properties"]["kind"]["enum"]
    assert "confirm_event_closure" in restricted_enum
    assert "disambiguate" in restricted_enum
    assert "suggest_save_note" not in restricted_enum
    assert "suggest_new_book" not in restricted_enum
    assert "suggest_new_shelf" not in restricted_enum


def test_shelves_are_not_exposed_as_writable_agent_tools():
    names = {t["function"]["name"] for t in TOOL_DEFINITIONS}
    assert "create_shelf" not in names
    assert "delete_shelf" not in names
    assert "list_shelves" in names
    # Redundant update_page is removed; upsert_page handles both create & update
    assert "update_page" not in names
    assert "upsert_page" in names
    assert "request_delete_page" in names


def test_safe_calculator_allows_math_and_blocks_code():
    assert safe_calculate("2 + 3 * (4 + 1)") == 17
    assert safe_calculate("2 ** 10") == 1024
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('ls')")
    with pytest.raises(ValueError):
        safe_calculate("9 ** 99999")


async def test_orchestrator_runs_tool_and_strips_disabled_suggestion(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    svc.patch_settings(
        {
            "suggestions": {
                "suggest_save_note": False,
                "suggest_new_book": False,
                "suggest_new_shelf": False,
            }
        }
    )

    page = svc.create_page("work", "FFmpeg Embed", "ffmpeg -i in.mp3 -i cover.jpg out.mp3")

    mock = MockLLMProvider(
        responses=[
            LLMCompletion(
                tool_calls=[
                    ToolCall(id="c1", name="search_items", arguments={"query": "ffmpeg"})
                ]
            ),
            # Plain-text answer after tool call triggers schema-constrained formatting pass
            LLMCompletion(content="Here is your ffmpeg note."),
            # Pretend model ignores prompt and still emits disabled suggest_new_book
            LLMCompletion(
                content=json.dumps(
                    {
                        "response": "Here is your ffmpeg note.",
                        "prompt": {
                            "kind": "suggest_new_book",
                            "message": "Should I create a book?",
                            "options": [{"id": "approve", "label": "Yes"}],
                        },
                        "output": [
                            {
                                "kind": "page_card",
                                "pointer": page.pointer,
                                "title": page.title,
                                "body": page.body,
                            }
                        ],
                    }
                )
            ),
        ]
    )
    orch = AgentOrchestrator(svc, provider=mock)
    resp = await orch.run_turn("what is my ffmpeg command?")

    assert resp.response == "Here is your ffmpeg note."
    assert len(resp.output) == 1
    assert resp.output[0].pointer == page.pointer
    # Server-side enforcement stripped the disabled prompt kind
    assert resp.prompt is None

    # No single provider call may send both `tools` and `json_schema` (llama-server requirement)
    for call in mock.recorded_calls:
        assert not (call["tools"] and call["json_schema"] is not None)

    # Tool-calling calls carry tools only; final formatting call carries dynamic json_schema only
    assert mock.recorded_calls[0]["tools"] is not None
    assert mock.recorded_calls[0]["json_schema"] is None
    final_call = mock.recorded_calls[-1]
    assert final_call["tools"] is None
    sent_enum = final_call["json_schema"]["$defs"]["AgentPrompt"]["properties"]["kind"]["enum"]
    assert "suggest_new_book" not in sent_enum
    assert "suggest_new_shelf" not in sent_enum

    # Ephemeral conversation is NOT persisted as a Page
    assert len(svc.library.list_pages()) == 1
    db.close()


def test_gemma4_and_reasoning_defaults_are_configurable():
    default_cfg = LLMConfig()
    assert default_cfg.temperature == 1.0
    assert default_cfg.top_p == 0.95
    assert default_cfg.top_k == 64
    assert default_cfg.reasoning_effort == "none"
    assert default_cfg.reasoning_budget == 512
    assert default_cfg.timeout_seconds == 180.0

    default_payload = OpenAICompatibleProvider(default_cfg).build_payload(
        [{"role": "user", "content": "hi"}]
    )
    assert default_payload["temperature"] == 1.0
    assert default_payload["top_p"] == 0.95
    assert default_payload["top_k"] == 64
    assert default_payload["reasoning_effort"] == "none"
    assert default_payload["reasoning_budget"] == 0
    assert default_payload["chat_template_kwargs"] == {"enable_thinking": False}

    low_payload = OpenAICompatibleProvider(
        LLMConfig(reasoning_effort="low", reasoning_budget=512)
    ).build_payload([{"role": "user", "content": "hi"}])
    assert low_payload["reasoning_effort"] == "low"
    assert low_payload["reasoning_budget"] == 512
    assert low_payload["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": "low",
    }

    cloud_payload = OpenAICompatibleProvider(
        LLMConfig(
            reasoning_effort="high",
            top_k=None,
            use_chat_template_kwargs=False,
        )
    ).build_payload([{"role": "user", "content": "hi"}])
    assert cloud_payload["reasoning_effort"] == "high"
    assert "chat_template_kwargs" not in cloud_payload
    assert "reasoning_budget" not in cloud_payload
    assert "top_k" not in cloud_payload

    omitted_payload = OpenAICompatibleProvider(
        LLMConfig(reasoning_effort=None, reasoning_budget=None)
    ).build_payload([{"role": "user", "content": "hi"}])
    assert "reasoning_effort" not in omitted_payload
    assert "chat_template_kwargs" not in omitted_payload
    assert "reasoning_budget" not in omitted_payload

    with pytest.raises(ValueError, match="Cannot send both"):
        OpenAICompatibleProvider(default_cfg).build_payload(
            [{"role": "user", "content": "hi"}],
            tools=TOOL_DEFINITIONS,
            json_schema={"type": "object"},
        )


async def test_duplicate_guards_and_deterministic_output_backfill(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")

    # 1. First save creates page and backfills page_card even when LLM returns output: []
    mock = MockLLMProvider(
        responses=[
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="s1",
                        name="save_page",
                        arguments={
                            "shelf": "work",
                            "title": "FFmpeg Cover",
                            "body": "ffmpeg -i in.mp3 -i cover.jpg out.mp3",
                        },
                    )
                ]
            ),
            LLMCompletion(
                content=json.dumps({"response": "Saved.", "prompt": None, "output": []})
            ),
        ]
    )
    orch = AgentOrchestrator(svc, provider=mock)
    r1 = await orch.run_turn("remember ffmpeg cover")
    assert len(svc.library.list_pages()) == 1
    assert len(r1.output) == 1
    assert r1.output[0].kind == "page_card"
    assert r1.output[0].pointer == "page:work/ffmpeg-cover"

    # 2. Exact duplicate returns existing page without creating -2
    res_dup = orch.dispatcher.dispatch(
        "save_page",
        {
            "shelf": "work",
            "title": "  ffmpeg   cover ",
            "body": "ffmpeg -i in.mp3 -i cover.jpg out.mp3",
        },
    )
    assert res_dup["ok"] is True
    assert res_dup["already_existed"] is True
    assert res_dup["result"]["pointer"] == "page:work/ffmpeg-cover"
    assert len(svc.library.list_pages()) == 1

    # 3. Same title, different body returns conflict and triggers confirm_action prompt
    mock_conflict = MockLLMProvider(
        responses=[
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="s2",
                        name="save_page",
                        arguments={
                            "shelf": "work",
                            "title": "FFmpeg Cover",
                            "body": "ffmpeg -i in.mp3 -i new.png out.mp3",
                        },
                    )
                ]
            ),
            LLMCompletion(
                content=json.dumps({"response": "Already exists.", "prompt": None, "output": []})
            ),
        ]
    )
    r_conflict = await AgentOrchestrator(svc, provider=mock_conflict).run_turn("save updated")
    assert r_conflict.prompt is not None
    assert r_conflict.prompt.kind == "confirm_action"
    assert r_conflict.prompt.payload["existing_pointer"] == "page:work/ffmpeg-cover"
    assert len(svc.library.list_pages()) == 1

    # 4. Exact duplicate todo / event / reminder are idempotent
    t1 = orch.dispatcher.dispatch("create_todo", {"title": "Buy milk", "shelf": "work"})
    t2 = orch.dispatcher.dispatch("create_todo", {"title": "  buy milk ", "shelf": "work"})
    assert t2["already_existed"] is True and t1["result"]["id"] == t2["result"]["id"]

    e1 = orch.dispatcher.dispatch(
        "create_event", {"title": "Standup", "start_at": "2026-12-23T09:00:00Z"}
    )
    e2 = orch.dispatcher.dispatch(
        "create_event", {"title": "standup", "start_at": "2026-12-23T09:00:00Z"}
    )
    assert e2["already_existed"] is True and e1["result"]["id"] == e2["result"]["id"]

    m1 = orch.dispatcher.dispatch(
        "create_reminder", {"message": "Ping Bob", "trigger_at": "2026-12-23T12:00:00Z"}
    )
    m2 = orch.dispatcher.dispatch(
        "create_reminder", {"message": "ping bob", "trigger_at": "2026-12-23T12:00:00Z"}
    )
    assert m2["already_existed"] is True and m1["result"]["id"] == m2["result"]["id"]

    # 5. Calculator output backfill works even when LLM leaves output empty
    mock_calc = MockLLMProvider(
        responses=[
            LLMCompletion(
                tool_calls=[
                    ToolCall(id="calc1", name="calculate", arguments={"expression": "6 * 7"})
                ]
            ),
            LLMCompletion(content=json.dumps({"response": "42", "prompt": None, "output": []})),
        ]
    )
    r_calc = await AgentOrchestrator(svc, provider=mock_calc).run_turn("6 * 7")
    assert len(r_calc.output) == 1
    assert r_calc.output[0].kind == "calculation_result"
    assert r_calc.output[0].body == "42"
    db.close()
