"""Tests for the UpsertAgent sub-agent (search-before-write for Pages and Books)."""

import json

from notes_core.agent.orchestrator import AgentOrchestrator
from notes_core.agent.providers import LLMCompletion, MockLLMProvider, ToolCall
from notes_core.agent.upsert_agent import UpsertAgent
from notes_core.db import Database
from notes_core.retrieval.embeddings import NullEmbeddingProvider
from notes_core.service import NotesService


async def test_upsert_page_fast_paths_use_zero_llm_calls(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")

    mock = MockLLMProvider()
    agent = UpsertAgent(svc, provider_getter=lambda: mock)

    # Zero related pages -> create_new immediately with 0 LLM calls
    r1 = await agent.upsert_page(
        shelf="work",
        title="FFmpeg Cover",
        body="ffmpeg -i in.mp3 -i cover.jpg out.mp3",
    )
    assert r1["ok"] is True
    assert r1["action"] == "create_new"
    assert r1["result"]["pointer"] == "page:work/ffmpeg-cover"
    assert len(mock.recorded_calls) == 0

    # Exact duplicate -> noop immediately with 0 LLM calls
    r2 = await agent.upsert_page(
        shelf="work",
        title="  ffmpeg cover ",
        body="ffmpeg -i in.mp3 -i cover.jpg out.mp3",
    )
    assert r2["ok"] is True
    assert r2["action"] == "noop"
    assert r2["already_existed"] is True
    assert len(svc.library.list_pages()) == 1
    assert len(mock.recorded_calls) == 0
    db.close()


async def test_upsert_page_conservative_default_downgrades_update_to_ask_user(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    existing = svc.create_page(
        "work",
        "FFmpeg Cover Art",
        "ffmpeg -i in.mp3 -i cover.jpg -c copy out.mp3",
    )

    # Default upsert.auto_update_existing is False (conservative)
    assert svc.get_settings().upsert.auto_update_existing is False

    mock = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps(
                    {
                        "action": "update_existing",
                        "target_pointer": existing.pointer,
                        "merged_body": "ffmpeg -i in.mp3 -i cover.jpg -id3v2_version 3 out.mp3",
                        "reason": "Updates the existing ffmpeg cover command.",
                    }
                )
            )
        ]
    )
    agent = UpsertAgent(svc, provider_getter=lambda: mock)
    res = await agent.upsert_page(
        shelf="work",
        title="FFmpeg MP3 Cover",
        body="ffmpeg -i in.mp3 -i cover.jpg -id3v2_version 3 out.mp3",
    )
    assert res["ok"] is False
    assert res["action"] == "ask_user"
    assert res["conflict"] is True
    assert res["existing_pointer"] == existing.pointer
    # Existing note must NOT be overwritten
    assert svc.library.get_page(existing.pointer).body == existing.body
    assert len(svc.library.list_pages()) == 1
    db.close()


async def test_upsert_page_autonomous_mode_updates_existing_in_place(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    svc.patch_settings({"upsert": {"auto_update_existing": True}})
    existing = svc.create_page(
        "work",
        "FFmpeg Cover Art",
        "ffmpeg -i in.mp3 -i cover.jpg out.mp3",
    )

    new_body = "ffmpeg -i in.mp3 -i cover.jpg -id3v2_version 3 out.mp3"
    mock = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps(
                    {
                        "action": "update_existing",
                        "target_pointer": existing.pointer,
                        "merged_body": new_body,
                        "reason": "Same ffmpeg cover note with updated flag.",
                    }
                )
            )
        ]
    )
    agent = UpsertAgent(svc, provider_getter=lambda: mock)
    res = await agent.upsert_page(
        shelf="work",
        title="FFmpeg Cover Art",
        body=new_body,
    )
    assert res["ok"] is True
    assert res["action"] == "update_existing"
    assert res["result"]["pointer"] == existing.pointer
    assert svc.library.get_page(existing.pointer).body == new_body
    assert len(svc.library.list_pages()) == 1
    db.close()


async def test_upsert_page_handles_hallucinated_target_pointer_safely(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    existing = svc.create_page("work", "FFmpeg Cover", "ffmpeg -i in.mp3 out.mp3")

    mock = MockLLMProvider(
        responses=[
            LLMCompletion(
                content=json.dumps(
                    {
                        "action": "update_existing",
                        "target_pointer": "page:work/does-not-exist",
                        "reason": "Hallucinated pointer",
                    }
                )
            )
        ]
    )
    agent = UpsertAgent(svc, provider_getter=lambda: mock)
    res = await agent.upsert_page(
        shelf="work",
        title="FFmpeg Audio",
        body="ffmpeg -i a.mp3 b.mp3",
    )
    # Conservative mode + validated pointer falls back to real existing pointer
    assert res["action"] == "ask_user"
    assert res["existing_pointer"] == existing.pointer
    db.close()


async def test_upsert_book_conservative_overlap_and_orchestrator_wiring(tmp_path):
    db = Database(tmp_path / "test.db")
    svc = NotesService(db, embedding_provider=NullEmbeddingProvider())
    svc.create_shelf("Work")
    p = svc.create_page("work", "FFmpeg Tips", "ffmpeg -version")
    book = svc.create_book("work", "Media Tools", "CLI tools for audio and video")

    mock = MockLLMProvider(
        responses=[
            # 1. Main agent chooses upsert_book
            LLMCompletion(
                tool_calls=[
                    ToolCall(
                        id="b1",
                        name="upsert_book",
                        arguments={
                            "shelf": "work",
                            "title": "Media CLI Tools",
                            "description": "ffmpeg and audio helpers",
                            "initial_pages": [p.pointer],
                        },
                    )
                ]
            ),
            # 2. UpsertAgent sub-agent suggests updating existing book -> downgraded to ask_user
            LLMCompletion(
                content=json.dumps(
                    {
                        "action": "update_existing",
                        "target_pointer": book.pointer,
                        "reason": "Overlaps existing Media Tools book.",
                    }
                )
            ),
            # 3. Main agent formatting pass leaves prompt null; orchestrator backfills it
            LLMCompletion(
                content=json.dumps(
                    {"response": "Found similar book.", "prompt": None, "output": []}
                )
            ),
        ]
    )
    orch = AgentOrchestrator(svc, provider=mock)
    resp = await orch.run_turn("create a book Media CLI Tools in work with ffmpeg tips")
    assert resp.prompt is not None
    assert resp.prompt.kind == "confirm_action"
    assert resp.prompt.payload["entity_kind"] == "book"
    assert resp.prompt.payload["existing_pointer"] == book.pointer
    assert len(svc.library.list_books()) == 1
    db.close()
