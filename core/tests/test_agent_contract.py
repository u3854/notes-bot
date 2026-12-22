"""Tests for fixed JSON schema, dynamic suggestion toggles, tools, and safe calculator."""

import json

import pytest

from notes_core.agent.orchestrator import AgentOrchestrator
from notes_core.agent.providers import LLMCompletion, MockLLMProvider, ToolCall
from notes_core.agent.schemas import build_response_schema
from notes_core.agent.tools import TOOL_DEFINITIONS, safe_calculate
from notes_core.config import SuggestionToggles
from notes_core.db import Database
from notes_core.retrieval.embeddings import NullEmbeddingProvider
from notes_core.service import NotesService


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

    # Schema passed to provider also excluded disabled suggestion kinds
    sent_schema = mock.recorded_calls[0]["json_schema"]
    sent_enum = sent_schema["$defs"]["AgentPrompt"]["properties"]["kind"]["enum"]
    assert "suggest_new_book" not in sent_enum
    assert "suggest_new_shelf" not in sent_enum

    # Ephemeral conversation is NOT persisted as a Page
    assert len(svc.library.list_pages()) == 1
    db.close()
